"""
LeRobot Recorder - joints + tau + EE pose format
=================================================

Records teleoperation data in LeRobot format with configurable observation state:
- 8 DOF: joints + tau [j1..j6, gripper.pos, gripper.tau]
- 14 DOF: joints + tau + EE pose [j1..j6, gripper.pos, gripper.tau, ee.x..ee.yaw]
"""

import threading
import queue
import time
import traceback
import inspect
import json
from pathlib import Path
from typing import Dict, Any

import torch
import numpy as np

from piper_harvest_lab.lerobot_runtime import guard_lerobot_runtime

guard_lerobot_runtime()
from lerobot.datasets.lerobot_dataset import LeRobotDataset
guard_lerobot_runtime()


_DEFERRED_BATCH_ENCODING_SIZE = 1_000_000


class LeRobotRecorder:
    """
    Records teleoperation episodes to LeRobot dataset format.

    Uses joints + tau or joints + tau + EE pose:
    - observation.state: (8,) - [joint1..6, gripper.pos, gripper.tau]
    - observation.state: (14,) - [joint1..6, gripper.pos, gripper.tau, ee.x, ee.y, ee.z, ee.roll, ee.pitch, ee.yaw]
    - action: (7,) - [joint1..6, gripper.pos]
    - observation.images.*: RGB frames (video or image format)

    Usage:
        recorder = LeRobotRecorder(...)
        recorder.init_dataset()

        # In main loop:
        if recording:
            recorder.push_frame(action_7, obs_state, images)

        # When done recording:
        recorder.save_episode()

        # Or to cancel:
        recorder.cancel_episode()
    """

    # Joint names for action (7 DOF)
    ACTION_NAMES_7DOF = [
        "joint_1.pos",
        "joint_2.pos",
        "joint_3.pos",
        "joint_4.pos",
        "joint_5.pos",
        "joint_6.pos",
        "gripper.pos",
    ]

    # Joint names for observation state (14 DOF - joints + tau + EE pose)
    OBS_NAMES_14DOF = [
        "joint_1.pos",
        "joint_2.pos",
        "joint_3.pos",
        "joint_4.pos",
        "joint_5.pos",
        "joint_6.pos",
        "gripper.pos",
        "gripper.tau",
        "ee.x",
        "ee.y",
        "ee.z",
        "ee.roll",
        "ee.pitch",
        "ee.yaw",
    ]

    # Joint names for observation state (8 DOF - joints + tau)
    OBS_NAMES_8DOF = [
        "joint_1.pos",
        "joint_2.pos",
        "joint_3.pos",
        "joint_4.pos",
        "joint_5.pos",
        "joint_6.pos",
        "gripper.pos",
        "gripper.tau",
    ]


    def __init__(
        self,
        dataset_root: str,
        fps: int,
        device: str,
        cameras: dict,
        task_name: str = "apple_picking_teleop",
        repo_id: str | None = None,
        include_ee_pose: bool = True,
        use_videos: bool = True,
        batch_encoding_size: int = 1,
        vcodec: str = "libsvtav1",
        streaming_encoding: bool = False,
        encoder_queue_maxsize: int = 30,
        encoder_threads: int | None = None,
        image_writer_processes: int = 0,
        image_writer_threads_per_camera: int = 4,
        extra_features: dict[str, dict] | None = None,
        observation_names: list[str] | None = None,
        action_names: list[str] | None = None,
        smooth_arm_actions: bool = False,
        smooth_arm_passes: int = 2,
        smooth_arm_dof: int = 6,
        gripper_open_travel_mm: float | None = None,
        push_queue_frames: int = 0,
    ):
        self.fps = fps
        self.dt = 1 / self.fps
        self.task_name = task_name
        self.dataset_root = dataset_root
        self.gripper_open_travel_mm = gripper_open_travel_mm
        # Derive repo_id from dataset_root if not provided
        if repo_id is None:
            self.repo_id = f"local/{Path(dataset_root).name}"
        else:
            self.repo_id = repo_id
        self.device = device
        self.cameras = cameras
        self.include_ee_pose = bool(include_ee_pose)
        self.use_videos = bool(use_videos)
        self.batch_encoding_size = int(batch_encoding_size)
        self._defer_video_encoding = self.batch_encoding_size > 1
        self._runtime_batch_encoding_size = (
            _DEFERRED_BATCH_ENCODING_SIZE if self._defer_video_encoding else self.batch_encoding_size
        )
        self.vcodec = str(vcodec)
        self.streaming_encoding = bool(streaming_encoding)
        self.encoder_queue_maxsize = int(encoder_queue_maxsize)
        self.encoder_threads = encoder_threads
        self.image_writer_processes = int(image_writer_processes)
        self.image_writer_threads_per_camera = int(image_writer_threads_per_camera)
        self.image_writer_threads_total = self.image_writer_threads_per_camera * max(1, len(self.cameras))
        self._image_uint8_mode: dict[str, str | None] = {name: None for name in self.cameras.keys()}
        self.extra_features = dict(extra_features or {})
        self.extra_feature_keys = list(self.extra_features.keys())

        default_obs_names = self.OBS_NAMES_14DOF if self.include_ee_pose else self.OBS_NAMES_8DOF
        self.obs_names = list(observation_names or default_obs_names)
        self.action_names = list(action_names or self.ACTION_NAMES_7DOF)
        self.obs_shape = (len(self.obs_names),)
        self.action_shape = (len(self.action_names),)

        # Optional de-notch smoothing of the recorded ARM action label. cuRobo
        # collection inserts single-frame anchor-lag holds (action delta == 0 mid
        # cruise) and leaves velocity discontinuities at planned-leg boundaries;
        # both show up as isolated jerk spikes in the action stream while the
        # physical arm (PD-filtered observation.state) moves smoothly through
        # them. A symmetric 3-tap [0.25,0.5,0.25] moving average applied
        # smooth_arm_passes times to the arm joints only (gripper untouched,
        # endpoints fixed) removes the spikes, and is convex so it cannot
        # overshoot the velocity cap. Default off -> teleop record_dataset and
        # dagger_collect are unaffected; the cuRobo collector opts in.
        self.smooth_arm_actions = bool(smooth_arm_actions)
        self.smooth_arm_passes = int(smooth_arm_passes)
        self.smooth_arm_dof = int(smooth_arm_dof)

        self.dataset = None
        self.supports_timestamp_feature = False

        # Build dataset features
        self._build_features()

        self.num_recorded_episodes = 0
        self.capacity = 3 * 60 * self.fps  # 3 minutes max per episode
        self.current_frame = 0

        # Buffers (CPU to avoid GPU OOM)
        self.action_buffer = None
        self.observation_buffer = None
        self.timestamp_buffer = None

        self.rgb_buffers = {}
        self.extra_buffers = {}

        # Async processing
        self.episode_queue = queue.Queue()
        self.stop_event = threading.Event()
        self._failed_event = threading.Event()
        self._async_error_lock = threading.Lock()
        self._async_errors: list[BaseException] = []

        # Start processor thread
        self.processor_thread = threading.Thread(
            target=self._async_processor,
            daemon=True,
        )
        self.processor_thread.start()

        # Frame storage off the control loop (push_queue_frames > 0): push_frame validates a
        # frame and copies it to the CPU on the caller's thread, then the push worker runs
        # _finish_images and appends it to the buffers, one frame at a time in push order.
        # The queue holds at most push_queue_frames frames: when it is full push_frame waits.
        # 0 = everything on the caller's thread.
        self.push_queue_frames = int(push_queue_frames)
        self._push_queue = None
        self._push_thread = None
        if self.push_queue_frames > 0:
            self._push_queue = queue.Queue(maxsize=self.push_queue_frames)
            self._push_thread = threading.Thread(
                target=self._push_worker, name="recorder-push", daemon=True)
            self._push_thread.start()

    def raise_if_failed(self) -> None:
        """Raise the first background save error in the control thread."""
        if not self._failed_event.is_set():
            return
        with self._async_error_lock:
            error = self._async_errors[0] if self._async_errors else None
        if error is None:
            raise RuntimeError("Recorder background processor failed.")
        raise RuntimeError(
            f"Recorder background processor failed: {type(error).__name__}: {error}"
        ) from error

    def _build_features(self):
        """Build dataset feature specification for selected observation mode."""

        # Observation features (8 or 14 DOF)
        self.obs_features = {
            "observation.state": {
                "dtype": "float32",
                "fps": self.fps,
                "shape": self.obs_shape,
                "names": self.obs_names,
            }
        }

        # Add camera features
        camera_dtype = "video" if self.use_videos else "image"
        for camera_name, camera_cfg in self.cameras.items():
            self.obs_features[f"observation.images.{camera_name}"] = {
                "dtype": camera_dtype,
                "shape": (camera_cfg["height"], camera_cfg["width"], 3),
                "names": ["height", "width", "channels"],
            }

        # Action features (joint-space or EE-space, selected by the caller)
        self.action_features = {
            "action": {
                "dtype": "float32",
                "fps": self.fps,
                "shape": self.action_shape,
                "names": self.action_names,
            }
        }

        # Combined features
        self.dataset_features = {
            **self.obs_features,
            **self.action_features,
            **self.extra_features,
        }

    @staticmethod
    def _filter_supported_kwargs(callable_obj, kwargs: dict) -> dict:
        """Keep only kwargs supported by the installed LeRobot API."""
        try:
            params = inspect.signature(callable_obj).parameters
        except Exception:
            return kwargs
        filtered = {k: v for k, v in kwargs.items() if k in params}
        dropped = [k for k in kwargs.keys() if k not in params]
        if dropped:
            target_name = getattr(callable_obj, "__qualname__", repr(callable_obj))
            print(
                "[RECORDER] Runtime ignores unsupported dataset options for "
                f"{target_name}: {', '.join(sorted(dropped))}"
            )
        return filtered

    def _validate_resume_metadata(self, meta_file: Path) -> None:
        """Reject appends whose FPS or feature schema differs from this recorder."""
        with meta_file.open("r", encoding="utf-8") as f:
            info = json.load(f)

        errors = []
        mapping_file = meta_file.with_name("gripper_mapping.json")
        requested_opening = getattr(self, "gripper_open_travel_mm", None)
        existing_opening = None
        if mapping_file.exists():
            existing_opening = json.loads(mapping_file.read_text())["open_travel_mm"]
        if requested_opening != existing_opening:
            errors.append(
                f"gripper calibration existing={existing_opening}, requested={requested_opening}; "
                "use a new output directory when changing normalization"
            )
        existing_fps = int(info.get("fps", 0) or 0)
        if existing_fps != int(self.fps):
            errors.append(f"fps existing={existing_fps}, requested={self.fps}")

        existing_features = info.get("features", {})
        for key, expected in self.dataset_features.items():
            actual = existing_features.get(key)
            if actual is None:
                errors.append(f"missing feature {key}")
                continue
            expected_shape = tuple(expected.get("shape", ()))
            actual_shape = tuple(actual.get("shape", ()))
            if actual_shape != expected_shape:
                errors.append(
                    f"{key} shape existing={actual_shape}, requested={expected_shape}"
                )
            expected_names = expected.get("names")
            actual_names = actual.get("names")
            if expected_names is not None and list(actual_names or []) != list(expected_names):
                errors.append(
                    f"{key} names existing={actual_names}, requested={expected_names}"
                )

        if errors:
            raise RuntimeError(
                "Cannot resume into an incompatible dataset: " + "; ".join(errors)
            )

    def _load_local_dataset_for_recording(self, dataset_path: Path):
        """Open an existing local LeRobot dataset without touching Hugging Face.

        Some LeRobot releases route ``LeRobotDataset(repo_id, root=...)`` through
        Hub revision discovery when local metadata is incomplete or the dataset is
        still empty. For recording we only need the append-oriented state that
        ``LeRobotDataset.create()`` installs, seeded from the local ``info.json``
        and any local episode metadata.
        """
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
        from lerobot.datasets.utils import load_info, load_stats, load_tasks
        from lerobot.datasets.video_utils import get_safe_default_codec

        info = load_info(dataset_path)

        meta = LeRobotDatasetMetadata.__new__(LeRobotDatasetMetadata)
        meta.repo_id = self.repo_id
        meta.root = dataset_path
        meta.revision = None
        meta.writer = None
        meta.latest_episode = None
        meta.metadata_buffer = []
        meta.metadata_buffer_size = 10
        meta.info = info

        # `LeRobotDatasetMetadata.create()` sets tasks/subtasks/stats together; this
        # path rebuilds the object by hand, so every one of them has to be assigned
        # here or it simply does not exist. `subtasks` has no loader and no local
        # file: None is what the library itself installs.
        meta.subtasks = None
        try:
            meta.tasks = load_tasks(dataset_path)
        except (FileNotFoundError, NotADirectoryError):
            meta.tasks = None
        if int(info.get("total_tasks", 0) or 0) > 0 and meta.tasks is None:
            raise RuntimeError(
                "Cannot resume local dataset: task metadata is missing, "
                "so appending could corrupt task indices."
            )

        try:
            episode_records = self._load_episode_records_direct(dataset_path)
        except (FileNotFoundError, NotADirectoryError):
            episode_records = []
        if int(info.get("total_episodes", 0) or 0) > 0 and not episode_records:
            raise RuntimeError(
                "Cannot resume local dataset: episode metadata is missing, "
                "so appending could overwrite existing data."
            )
        meta.episodes = episode_records if episode_records else None

        try:
            meta.stats = load_stats(dataset_path)
        except (FileNotFoundError, NotADirectoryError):
            meta.stats = None
        if int(info.get("total_frames", 0) or 0) > 0 and meta.stats is None:
            raise RuntimeError(
                "Cannot resume local dataset: stats metadata is missing, "
                "so appending could replace existing statistics."
            )

        dataset = LeRobotDataset.__new__(LeRobotDataset)
        dataset.meta = meta
        dataset.repo_id = meta.repo_id
        dataset.root = meta.root
        dataset.revision = None
        dataset.tolerance_s = 1e-4
        dataset.image_writer = None
        dataset.batch_encoding_size = self._runtime_batch_encoding_size
        dataset.episodes_since_last_encoding = 0
        dataset.episodes = None
        dataset.hf_dataset = dataset.create_hf_dataset()
        dataset.image_transforms = None
        dataset.delta_timestamps = None
        dataset.delta_indices = None
        dataset.video_backend = get_safe_default_codec()
        dataset.writer = None
        dataset.latest_episode = None
        dataset._current_file_start_frame = None
        dataset._lazy_loading = False
        # This path constructs the object via __new__, so LeRobotDataset.__init__ never
        # runs and its attributes must be replicated by hand below. A missing one fails
        # late: add_frame() reads ``_streaming_encoder`` directly, without getattr
        # (lerobot_dataset.py:1195), so without it a resumed collection crashes on its
        # first frame. If lerobot is upgraded, diff the attributes assigned by its
        # __init__ (and by its own LeRobotDataset.create()) against the ones here.
        from lerobot.datasets.video_utils import resolve_vcodec
        dataset.vcodec = resolve_vcodec(self.vcodec)
        dataset._encoder_threads = self.encoder_threads
        dataset._absolute_to_relative_idx = None
        # Streaming encoding must survive a resume: LeRobotDataset.create() builds a real
        # StreamingVideoEncoder when asked, and hard-coding None here would silently drop
        # the fast save_episode() path for every resumed session while the first session of
        # the same collection had it.
        dataset._streaming_encoder = None
        if self.streaming_encoding and len(meta.video_keys) > 0:
            try:
                from lerobot.datasets.video_utils import StreamingVideoEncoder
                dataset._streaming_encoder = StreamingVideoEncoder(
                    fps=meta.fps,
                    vcodec=dataset.vcodec,
                    pix_fmt="yuv420p",
                    g=2,
                    crf=30,
                    preset=None,
                    queue_maxsize=self.encoder_queue_maxsize,
                    encoder_threads=self.encoder_threads,
                )
            except Exception as exc:
                print("[RECORDER] Streaming encoder unavailable on resume "
                      f"({exc}); falling back to the non-streaming save path")
        dataset._recorded_frames = int(info.get("total_frames", 0) or 0)
        dataset._writer_closed_for_reading = False

        if self.image_writer_processes or self.image_writer_threads_total:
            dataset.start_image_writer(
                self.image_writer_processes,
                self.image_writer_threads_total,
            )

        dataset.episode_buffer = dataset.create_episode_buffer()
        return dataset

    def init_dataset(self, resume: bool = False):
        """Initialize or load existing dataset.

        Args:
            resume: If True and output_dir exists with a valid dataset, continue
                recording into it. If False and output_dir exists, raise an error.
                Never deletes existing data automatically.
        """
        dataset_path = Path(self.dataset_root)

        if dataset_path.exists():
            meta_file = dataset_path / "meta" / "info.json"

            if meta_file.exists():
                if not resume:
                    raise FileExistsError(
                        f"Dataset already exists at {dataset_path}. "
                        f"Pass resume=True (or --resume) to continue recording."
                    )
                try:
                    self._validate_resume_metadata(meta_file)
                    repaired_rows = self._repair_orphan_video_episode_metadata(dataset_path)
                    if repaired_rows:
                        print(
                            "[RECORDER] Repaired deferred video metadata for "
                            f"{repaired_rows} episode row(s) before resume."
                        )
                    self.dataset = self._load_local_dataset_for_recording(dataset_path)
                    self._refresh_dataset_capabilities()
                    self.num_recorded_episodes = int(self.dataset.meta.total_episodes)
                    print(f"[RECORDER] Loaded existing dataset: {self.dataset.root}")
                    print(f"[RECORDER] Episodes: {self.dataset.meta.total_episodes}")
                    print(f"[RECORDER] Frames: {self.dataset.meta.total_frames}")
                    # Also on resume: the sidecar records how the actions were
                    # post-processed, and resuming with different smoothing settings
                    # would otherwise leave it describing the first half of the run.
                    self._write_action_postproc_sidecar()
                    return
                except Exception as e:
                    raise RuntimeError(
                        f"Dataset at {dataset_path} exists but could not be loaded: {e}. "
                        f"The directory will NOT be deleted automatically."
                    ) from e
            else:
                # Directory exists but no valid dataset
                if resume:
                    raise RuntimeError(
                        f"Directory {dataset_path} exists but does not contain a valid dataset "
                        f"(missing meta/info.json). Cannot resume."
                    )
                raise FileExistsError(
                    f"Directory {dataset_path} already exists but is not a valid dataset. "
                    f"Remove it manually or choose a different --output_dir."
                )

        # Create new dataset
        create_kwargs = {
            "repo_id": self.repo_id,
            "fps": self.fps,
            "features": self.dataset_features,
            "root": self.dataset_root,
            "robot_type": "piper_full",
            "use_videos": self.use_videos,
            "image_writer_processes": self.image_writer_processes,
            "image_writer_threads": self.image_writer_threads_total,
            "batch_encoding_size": self._runtime_batch_encoding_size,
            "vcodec": self.vcodec,
            "streaming_encoding": self.streaming_encoding,
            "encoder_queue_maxsize": self.encoder_queue_maxsize,
            "encoder_threads": self.encoder_threads,
        }
        create_kwargs = self._filter_supported_kwargs(LeRobotDataset.create, create_kwargs)
        self.dataset = LeRobotDataset.create(**create_kwargs)
        self._refresh_dataset_capabilities()
        print(f"[RECORDER] Created new dataset: {self.dataset.root}")
        self._write_action_postproc_sidecar()
        if self.gripper_open_travel_mm is not None:
            (Path(self.dataset_root) / "meta" / "gripper_mapping.json").write_text(
                json.dumps({"open_travel_mm": self.gripper_open_travel_mm,
                            "convention": "0=closed,100=open; applies to state and action"}, indent=2)
            )

    def _write_action_postproc_sidecar(self) -> None:
        """Record action post-processing config as a meta/ sidecar (audit/ablation).

        Non-critical: wrapped so a failure never aborts a collection. Written as a
        separate file so it cannot corrupt LeRobot's info.json schema.
        """
        try:
            import json
            meta_dir = Path(self.dataset_root) / "meta"
            meta_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "smooth_arm_actions": bool(self.smooth_arm_actions),
                "smooth_arm_passes": int(self.smooth_arm_passes),
                "smooth_arm_dof": int(self.smooth_arm_dof),
                "smooth_kernel": [0.25, 0.5, 0.25],
                "note": ("symmetric 3-tap moving average on ARM action columns only "
                         "(gripper + endpoints preserved); de-notches anchor-lag holds and "
                         "planned-leg-boundary velocity discontinuities. Label-only: the sim "
                         "rollout / observation.state is unchanged."),
            }
            (meta_dir / "action_postprocessing.json").write_text(json.dumps(payload, indent=2))
            if self.smooth_arm_actions:
                print(f"[RECORDER] Arm-action de-notch ON (3-tap x{self.smooth_arm_passes}, "
                      f"dof={self.smooth_arm_dof}); logged to meta/action_postprocessing.json")
        except Exception as e:  # pragma: no cover - metadata is best-effort
            print(f"[RECORDER] WARN: could not write action_postprocessing.json: {e}")

    def _prepare_deferred_video_encoding(self) -> None:
        """Flush metadata so LeRobot's batch video encoder can read episodes."""
        if self.dataset is None:
            return
        close_writer = getattr(self.dataset, "_close_writer", None)
        if callable(close_writer):
            close_writer()
        meta = getattr(self.dataset, "meta", None)
        meta_close_writer = getattr(meta, "_close_writer", None)
        if callable(meta_close_writer):
            meta_close_writer()
        if meta is not None:
            self._install_direct_episode_loader()

    @staticmethod
    def _load_episode_records_direct(root) -> list[dict]:
        import pandas as pd

        episodes_dir = Path(root) / "meta" / "episodes"
        paths = sorted(episodes_dir.glob("chunk-*/file-*.parquet"))
        if not paths:
            return []
        episode_df = pd.concat((pd.read_parquet(path) for path in paths), ignore_index=True)
        if "episode_index" in episode_df.columns:
            episode_df = episode_df.sort_values("episode_index").reset_index(drop=True)
        return episode_df.to_dict("records")

    @staticmethod
    def _repair_orphan_video_episode_metadata(root) -> int:
        """Merge video-only orphan rows (no episode_index) into their episode rows.

        An orphan's row position in the file is read as its episode index: its video
        columns are copied onto that episode's row and the orphan is dropped. Returns
        the number of rows merged.
        """
        import pandas as pd

        episodes_dir = Path(root) / "meta" / "episodes"
        paths = sorted(episodes_dir.glob("chunk-*/file-*.parquet"))
        repaired_rows = 0

        for path in paths:
            episode_df = pd.read_parquet(path)
            if "episode_index" not in episode_df.columns:
                continue

            video_cols = [col for col in episode_df.columns if col.startswith("videos/")]
            if not video_cols:
                continue

            orphan_mask = episode_df["episode_index"].isna() & episode_df[video_cols].notna().any(axis=1)
            if not bool(orphan_mask.any()):
                continue

            episode_numbers = pd.to_numeric(episode_df["episode_index"], errors="coerce")
            drop_indices = []

            for orphan_idx, orphan in episode_df.loc[orphan_mask].iterrows():
                try:
                    episode_index = int(orphan_idx)
                except (TypeError, ValueError):
                    continue

                target_mask = episode_numbers.eq(episode_index)
                if not bool(target_mask.any()):
                    continue

                target_idx = episode_df.index[target_mask][0]
                for col in video_cols:
                    value = orphan[col]
                    if pd.notna(value):
                        episode_df.at[target_idx, col] = value
                drop_indices.append(orphan_idx)

            if not drop_indices:
                continue

            episode_df = episode_df.drop(index=drop_indices).reset_index(drop=True)
            episode_df = episode_df.convert_dtypes(dtype_backend="pyarrow")
            episode_df.to_parquet(path, index=False)
            repaired_rows += len(drop_indices)

        return repaired_rows

    def _install_direct_episode_loader(self) -> None:
        """Avoid HuggingFace dataset cache writes while batch-encoding videos."""
        try:
            import lerobot.datasets.lerobot_dataset as lerobot_dataset_module

            lerobot_dataset_module.load_episodes = self._load_episode_records_direct
            self.dataset.meta.episodes = self._load_episode_records_direct(self.dataset.root)
        except Exception as e:
            print(f"[RECORDER] Warning: direct episode metadata reload failed: {e}")

    def _flush_deferred_videos(self, start_ep: int, end_ep: int) -> None:
        """Encode pending videos without LeRobot's mid-session batch bug."""
        import pandas as pd
        from lerobot.datasets.lerobot_dataset import DEFAULT_EPISODES_PATH

        if self.dataset is None or self.dataset.meta is None:
            return

        records = self._load_episode_records_direct(self.dataset.root)
        if not records:
            return

        meta = self.dataset.meta
        previous = records[start_ep - 1] if start_ep > 0 and start_ep - 1 < len(records) else None
        if previous and all(f"videos/{key}/chunk_index" in previous for key in meta.video_keys):
            meta.latest_episode = {key: [value] for key, value in previous.items()}
        else:
            meta.latest_episode = None

        # Force _save_episode_video() down the new/append path controlled by
        # latest_episode. The stock implementation otherwise indexes
        # meta.episodes for video columns that do not exist yet.
        meta.episodes = None
        episode_file_cache: dict[Path, pd.DataFrame] = {}

        for ep_idx in range(start_ep, end_ep):
            if ep_idx >= len(records):
                break
            ep_record = records[ep_idx]
            video_ep_metadata = {}
            for video_key in meta.video_keys:
                video_ep_metadata.update(self.dataset._save_episode_video(video_key, ep_idx))

            video_ep_metadata.pop("episode_index", None)
            chunk_idx = int(ep_record.get("meta/episodes/chunk_index", ep_record.get("data/chunk_index", 0)))
            file_idx = int(ep_record.get("meta/episodes/file_index", ep_record.get("data/file_index", 0)))
            episode_df_path = self.dataset.root / DEFAULT_EPISODES_PATH.format(
                chunk_index=chunk_idx,
                file_index=file_idx,
            )
            episode_df = episode_file_cache.get(episode_df_path)
            if episode_df is None:
                episode_df = pd.read_parquet(episode_df_path).reset_index(drop=True)

            episode_numbers = pd.to_numeric(episode_df["episode_index"], errors="coerce")
            target_mask = episode_numbers.eq(ep_idx)
            if not bool(target_mask.any()):
                raise RuntimeError(
                    f"Could not find episode_index={ep_idx} in {episode_df_path} "
                    "while writing video metadata."
                )
            for key, value in video_ep_metadata.items():
                episode_df.loc[target_mask, key] = value

            episode_file_cache[episode_df_path] = episode_df.convert_dtypes(dtype_backend="pyarrow")
            meta.latest_episode = {
                "episode_index": [ep_idx],
                **{key: [value] for key, value in video_ep_metadata.items()},
            }

        for episode_df_path, episode_df in episode_file_cache.items():
            episode_df.to_parquet(episode_df_path)

        meta.episodes = self._load_episode_records_direct(self.dataset.root)

    def _refresh_dataset_capabilities(self):
        """Detect optional frame keys supported by current LeRobotDataset runtime."""
        # The installed LeRobot's validate_frame() rejects default keys
        # (including "timestamp") when passed in the frame dict.
        # Keep timestamp only for internal metrics, never push it to add_frame().
        self.supports_timestamp_feature = False
        print(f"[RECORDER] Feature support: timestamp={self.supports_timestamp_feature} (forced compatibility mode)")

    def allocate_buffers(self):
        """Initialize CPU buffers for recording (after the frames still queued are stored)."""
        self.flush_frames()
        self.action_buffer = []
        self.observation_buffer = []
        self.timestamp_buffer = []
        self.rgb_buffers = {name: [] for name in self.cameras.keys()}
        self.extra_buffers = {name: [] for name in self.extra_feature_keys}

    def _coerce_extra_value(self, key: str, value: Any) -> np.ndarray:
        spec = self.extra_features[key]
        dtype = np.dtype(spec.get("dtype", "float32"))
        shape = tuple(spec.get("shape", (1,)))

        if isinstance(value, torch.Tensor):
            arr = value.detach().cpu().numpy()
        else:
            arr = np.asarray(value)

        if arr.shape == ():
            arr = arr.reshape(1)
        arr = arr.astype(dtype, copy=False)
        if arr.shape != shape:
            try:
                arr = arr.reshape(shape)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid extra feature '{key}' shape {arr.shape}, expected {shape}"
                ) from exc
        return arr

    def push_frame(
        self,
        action_7dof: torch.Tensor,
        observation_state: torch.Tensor,
        visual_buffers: dict,
        timestamp_s: float | None = None,
        extra_values: dict[str, Any] | None = None,
    ):
        """
        Push a frame to the recording buffer.

        Canonical (o_t, a_t) pre-step pairing: the caller must pass the
        observation read before the env step together with the action computed
        from that observation, i.e. the frame stores (o_t, a_t) where a_t is the
        response to o_t. Do not pass the post-step observation with a_t (that
        would shift the labels by one control tick and teach the policy the wrong
        state->action map). Every recording loop (teleop, dagger, cuRobo collect)
        obeys this ordering.

        Args:
            action_7dof: (7,) tensor - leader arm action (joints + gripper)
            observation_state: (8,) or (14,) tensor - robot state
            visual_buffers: dict of camera_name -> (H, W, 3) tensor
            timestamp_s: optional sample timestamp in seconds. If omitted,
                a wall-clock timestamp is used for throughput diagnostics.

        With a push worker (push_queue_frames > 0) the frame is validated and copied to the
        CPU here, current_frame advances here, and the worker stores it; a frame that fails
        validation raises here, as without the worker. An error in the worker is raised by
        the next push_frame, save_episode or allocate_buffers.
        """
        self.raise_if_failed()
        if self.current_frame >= self.capacity:
            return

        if self.observation_buffer is None:
            self.allocate_buffers()

        frame = self._capture_frame(action_7dof, observation_state, visual_buffers, timestamp_s, extra_values)
        if getattr(self, "_push_queue", None) is None:
            self._store_frame(frame)
            self._image_uint8_mode = frame["image_modes"]
        else:
            self._image_uint8_mode = frame["image_modes"]   # the next capture reads it
            self._enqueue_frame(frame)
        self.current_frame += 1

    def _image_context(self):
        """What _finish_images needs from the moment of the push (read on the caller's thread)."""
        return None

    def _finish_images(self, images: dict, context) -> dict:
        """Last CPU step on a captured frame's images before they are stored, on the thread that
        stores the frame: the push worker when there is one. The recorder's own frames are final."""
        return images

    def _capture_frame(self, action_7dof, observation_state, visual_buffers, timestamp_s, extra_values) -> dict:
        """Validate one sample and copy it to the CPU, on the caller's thread (the only one that
        reads GPU tensors); raises ValueError before anything is stored."""
        # Store data on CPU to avoid GPU OOM
        action_cpu = action_7dof.detach().to("cpu").numpy().astype(np.float32)
        obs_cpu = observation_state.detach().to("cpu").numpy().astype(np.float32)
        if action_cpu.shape != self.action_shape:
            raise ValueError(
                f"Invalid action shape {action_cpu.shape}, expected {self.action_shape}"
            )
        if obs_cpu.shape != self.obs_shape:
            raise ValueError(
                f"Invalid observation shape {obs_cpu.shape}, expected {self.obs_shape} "
                f"(include_ee_pose={self.include_ee_pose})"
            )
        if not np.isfinite(action_cpu).all() or not np.isfinite(obs_cpu).all():
            raise ValueError("Action and observation must contain only finite values")
        missing_cameras = set(self.cameras) - set(visual_buffers)
        if missing_cameras:
            raise ValueError(f"Missing visual buffers for cameras: {sorted(missing_cameras)}")
        timestamp = float(time.perf_counter() if timestamp_s is None else timestamp_s)
        if not np.isfinite(timestamp):
            raise ValueError("Frame timestamp must be finite")

        # The whole sample is validated and copied before any buffer advances: a rejected
        # feature or image leaves every buffer as it was, so states, actions and images stay
        # paired, and no recorded array shares memory with an input the caller may reuse.
        extras = {}
        if self.extra_feature_keys:
            extra_values = extra_values or {}
            missing = set(self.extra_feature_keys) - set(extra_values)
            if missing:
                raise ValueError(f"Missing extra feature values: {sorted(missing)}")
            for key in self.extra_feature_keys:
                extras[key] = self._coerce_extra_value(key, extra_values[key]).copy()

        images = {}
        image_modes = dict(self._image_uint8_mode)
        for name in self.cameras.keys():
            img = visual_buffers[name]
            if isinstance(img, torch.Tensor):
                img = img.detach()
                mode = image_modes.get(name)
                if mode is None:
                    if img.dtype == torch.uint8:
                        mode = "uint8"
                    elif img.is_floating_point():
                        try:
                            mode = "unit_float" if float(img.amax().item()) <= 1.0 + 1e-6 else "float_255"
                        except Exception:
                            mode = "float_255"
                    else:
                        mode = "integer"
                    image_modes[name] = mode

                if mode == "unit_float":
                    img = (img * 255.0).to(torch.uint8)
                elif mode != "uint8":
                    img = img.to(torch.uint8)
                img = img.to("cpu").numpy()
            else:
                img = np.asarray(img)
            expected_shape = (self.cameras[name]["height"], self.cameras[name]["width"], 3)
            if img.shape != expected_shape:
                raise ValueError(f"Invalid camera '{name}' shape {img.shape}, expected {expected_shape}")
            images[name] = img.copy()

        return {"index": int(self.current_frame), "action": action_cpu, "observation": obs_cpu,
                "timestamp": timestamp, "extras": extras, "images": images, "image_modes": image_modes,
                "context": self._image_context()}

    def _store_frame(self, frame: dict) -> None:
        """Append one captured frame to the buffers, after _finish_images. Frames arrive in push
        order: a frame whose index is not the next buffer slot is an error (dropped, duplicated or
        reordered), never stored."""
        if frame["index"] != len(self.action_buffer):
            raise RuntimeError(
                f"recorder frame {frame['index']} would be stored as frame {len(self.action_buffer)}: "
                f"a frame was dropped, duplicated or reordered"
            )
        images = self._finish_images(frame["images"], frame["context"])
        for name in self.cameras.keys():
            expected_shape = (self.cameras[name]["height"], self.cameras[name]["width"], 3)
            if images[name].shape != expected_shape:
                raise ValueError(f"Finished camera '{name}' shape {images[name].shape}, expected {expected_shape}")
        self.action_buffer.append(frame["action"])
        self.observation_buffer.append(frame["observation"])
        self.timestamp_buffer.append(frame["timestamp"])
        for key, value in frame["extras"].items():
            self.extra_buffers[key].append(value)
        for name in self.cameras.keys():
            self.rgb_buffers[name].append(images[name])

    def _enqueue_frame(self, frame: dict) -> None:
        """Hand a captured frame to the push worker; waits while the queue is full."""
        while True:
            self.raise_if_failed()
            if not self._push_thread.is_alive():
                raise RuntimeError("Recorder push worker is not running: frame not recorded")
            try:
                self._push_queue.put(frame, timeout=0.5)
                return
            except queue.Full:
                continue

    def _push_worker(self):
        """Store queued frames in order. After an error it keeps taking frames off the queue without
        storing them, so push_frame never waits on a full queue: the error is raised there."""
        while True:
            frame = self._push_queue.get()
            try:
                if frame is None:
                    return
                if not self._failed_event.is_set():
                    self._store_frame(frame)
            except BaseException as e:
                with self._async_error_lock:
                    self._async_errors.append(e)
                self._failed_event.set()
                print(f"[RECORDER] Error storing frame {frame['index']}: {type(e).__name__}: {e}")
                traceback.print_exc()
            finally:
                self._push_queue.task_done()

    def flush_frames(self, raise_errors: bool = True) -> None:
        """Wait until every pushed frame is in the buffers; then raise a worker error (raise_errors)."""
        q = getattr(self, "_push_queue", None)
        if q is not None:
            with q.all_tasks_done:
                while q.unfinished_tasks:
                    if not self._push_thread.is_alive():
                        raise RuntimeError(
                            f"Recorder push worker stopped with {q.unfinished_tasks} frame(s) not stored")
                    q.all_tasks_done.wait(timeout=0.5)
        if raise_errors:
            self.raise_if_failed()

    def _stop_push_worker(self, wait: bool = True) -> None:
        thread = getattr(self, "_push_thread", None)
        if thread is None or not thread.is_alive():
            return
        try:
            if wait:
                self._push_queue.put(None)
                thread.join(timeout=5.0)
            else:
                self._push_queue.put_nowait(None)
        except Exception:
            pass

    def save_episode(self):
        """Save the current recording as an episode."""
        self.flush_frames()
        if self.current_frame == 0:
            return

        num_frames = self.current_frame
        actions = self.action_buffer[:num_frames]
        observations = self.observation_buffer[:num_frames]
        timestamps = self.timestamp_buffer[:num_frames]
        rgb = {
            name: self.rgb_buffers[name][:num_frames]
            for name in self.cameras.keys()
        }
        extras = {
            name: self.extra_buffers[name][:num_frames]
            for name in self.extra_feature_keys
        }

        if num_frames > 1:
            elapsed_s = float(timestamps[-1] - timestamps[0])
            effective_fps = float((num_frames - 1) / elapsed_s) if elapsed_s > 1e-6 else float("inf")
        else:
            elapsed_s = 0.0
            effective_fps = 0.0

        # Queue raw CPU buffers for async collation + save to minimize pause on the control loop.
        self.episode_queue.put({
            "actions": actions,
            "observations": observations,
            "timestamps": timestamps,
            "rgb": rgb,
            "extras": extras,
            "num_frames": num_frames,
            "task_name": self.task_name,
            "effective_fps": effective_fps,
            "elapsed_s": elapsed_s,
        })

        if num_frames > 1:
            print(
                f"[RECORDER] Episode queued ({num_frames} frames, "
                f"target={num_frames / self.fps:.1f}s, timeline={elapsed_s:.2f}s, "
                f"effective_fps={effective_fps:.2f}Hz)"
            )
        else:
            print(f"[RECORDER] Episode queued ({num_frames} frame)")
        self._clear_buffers()

    def cancel_episode(self):
        """Cancel the current recording and discard all frames."""
        self.flush_frames(raise_errors=False)
        if self.current_frame > 0:
            print(f"[RECORDER] Recording cancelled ({self.current_frame} frames discarded)")
        self._clear_buffers()

    def export_pending_video(self, out_dir, stem: str) -> Dict[str, Path]:
        """Encode the current (not-yet-saved) per-camera frame buffers to standalone mp4s.

        For inspecting episodes that are about to be cancelled (discarded) and so never
        reach ``save_episode()`` / the dataset's own (async, batched) video encoder --
        e.g. ``--keep_all_videos`` in auto_collect_curobo.py. Call this before
        ``cancel_episode()``, which clears ``self.rgb_buffers``.

        Synchronous on the calling thread: fine for the occasional discarded episode this
        is meant for, unlike the dataset's async encode path. Writes
        ``<out_dir>/<stem>_<camera>.mp4`` (mp4v fourcc, ``self.fps``) for every camera with
        at least one buffered frame. Best-effort -- a camera whose buffered frames have an
        unexpected shape, or whose ``cv2.VideoWriter`` fails to open, is skipped with a
        printed warning instead of raising, since this must never block the discard path
        it is called from.

        Returns ``{camera_name: path}`` for the files actually written (cameras with zero
        buffered frames, or that failed to encode, are simply absent from the dict).
        """
        written: Dict[str, Path] = {}
        self.flush_frames(raise_errors=False)
        num_frames = int(self.current_frame)
        if num_frames <= 0:
            return written
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        import cv2

        for name in self.cameras.keys():
            frames = (self.rgb_buffers.get(name) or [])[:num_frames]
            if not frames:
                continue
            first = np.asarray(frames[0])
            if first.ndim != 3 or first.shape[2] != 3:
                print(f"[RECORDER] export_pending_video: skip camera '{name}' "
                      f"(unexpected frame shape {first.shape})")
                continue
            height, width = int(first.shape[0]), int(first.shape[1])
            path = out_dir / f"{stem}_{name}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(path), fourcc, float(self.fps), (width, height))
            if not writer.isOpened():
                print(f"[RECORDER] export_pending_video: could not open writer for {path}")
                continue
            try:
                for frame in frames:
                    arr = np.asarray(frame)
                    if arr.dtype != np.uint8:
                        arr = np.clip(arr, 0, 255).astype(np.uint8)
                    writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
            finally:
                writer.release()
            written[name] = path
        if written:
            print(f"[RECORDER] export_pending_video: wrote {len(written)} camera(s) "
                  f"({num_frames} frames each) to {out_dir}")
        return written

    def _clear_buffers(self):
        """Clear recording buffers."""
        self.action_buffer = None
        self.observation_buffer = None
        self.timestamp_buffer = None

        self.rgb_buffers = {}
        self.extra_buffers = {}
        self.current_frame = 0

    def _async_processor(self):
        """Process queued episodes asynchronously."""
        while True:
            try:
                episode = self.episode_queue.get(timeout=1)
            except queue.Empty:
                if self.stop_event.is_set():
                    break
                continue

            try:
                if not self._failed_event.is_set():
                    self._process_episode(episode)
            except Exception as e:
                with self._async_error_lock:
                    self._async_errors.append(e)
                self._failed_event.set()
                print(f"[RECORDER] Error processing episode: {e}")
                traceback.print_exc()
            finally:
                self.episode_queue.task_done()

    @staticmethod
    def _smooth_arm_action_denotch(actions: np.ndarray, n_dof: int, passes: int) -> np.ndarray:
        """De-notch the ARM columns of an action array with a 3-tap moving average.

        Symmetric [0.25, 0.5, 0.25] filter, ``passes`` times, applied to columns
        [0:n_dof] only (gripper and any trailing channels untouched). Endpoints
        (first/last frame) are preserved exactly so the start/final commanded pose
        is unchanged. Convex weights => output stays within the input velocity
        envelope (cannot overshoot the vmax cap). Flat (dwell) and constant-velocity
        segments come out unchanged.
        """
        n = int(actions.shape[0])
        d = max(0, min(int(n_dof), int(actions.shape[1])))
        if d == 0 or n < 3 or passes <= 0:
            return actions
        out = actions.astype(np.float32, copy=True)
        arm = out[:, :d]
        for _ in range(int(passes)):
            arm[1:-1] = 0.25 * arm[:-2] + 0.5 * arm[1:-1] + 0.25 * arm[2:]
        out[:, :d] = arm
        return out

    def _process_episode(self, episode: Dict[str, Any]):
        """Process and save a single episode."""
        actions = np.stack(episode["actions"], axis=0).astype(np.float32, copy=False)
        if self.smooth_arm_actions:
            actions = self._smooth_arm_action_denotch(
                actions, self.smooth_arm_dof, self.smooth_arm_passes
            )
        observations = np.stack(episode["observations"], axis=0).astype(np.float32, copy=False)
        rgb = {
            name: np.stack(frames, axis=0)
            for name, frames in episode["rgb"].items()
        }
        extras = {
            name: np.stack(values, axis=0)
            for name, values in episode.get("extras", {}).items()
        }
        num_frames = episode["num_frames"]
        task_name = episode["task_name"]
        effective_fps = float(episode.get("effective_fps", 0.0))
        elapsed_s = float(episode.get("elapsed_s", 0.0))

        # Add frames to dataset
        for i in range(num_frames):
            frame = {
                "action": actions[i].astype(np.float32),
                "observation.state": observations[i].astype(np.float32),
                "task": task_name,
            }
            for key, values in extras.items():
                frame[key] = values[i]

            # Add images as numpy arrays
            for cam_name in self.cameras.keys():
                frame[f"observation.images.{cam_name}"] = rgb[cam_name][i]

            self.dataset.add_frame(frame)

        # LeRobot has the images now (its image writer keeps the ones it has still to write). The episode's
        # arrays are dropped before the save: a frame of this call that something keeps alive after it (an
        # import hook of Kit does, in a session of many units) holds no images.
        episode.clear()
        rgb = extras = frame = None

        try:
            self.dataset.save_episode()
        except Exception:
            # LeRobot mutates episode_buffer before some save failures. Reset it
            # so a failed save does not poison the next episode with KeyError:
            # 'size'. The original exception is still reported by the caller.
            try:
                self.dataset.episode_buffer = self.dataset.create_episode_buffer()
            except Exception:
                self.dataset.episode_buffer = None
            raise
        self.num_recorded_episodes += 1

        if num_frames > 1:
            print(
                f"[RECORDER] Episode {self.num_recorded_episodes} saved "
                f"({num_frames} frames, effective_fps={effective_fps:.2f}Hz, "
                f"elapsed={elapsed_s:.2f}s, "
                f"total_frames={self.dataset.meta.total_frames})"
            )
        else:
            print(
                f"[RECORDER] Episode {self.num_recorded_episodes} saved "
                f"({num_frames} frame, total_frames={self.dataset.meta.total_frames})"
            )

    def finalize(self):
        """Wait for all episodes to be processed and finalize dataset writers."""
        print("[RECORDER] Finalizing dataset...")
        finalize_errors: list[BaseException] = []
        # frames pushed after the last save_episode are not saved, but none is left half stored
        try:
            self.flush_frames(raise_errors=False)
        except Exception as e:
            finalize_errors.append(e)
        self._stop_push_worker()

        # Stop accepting new episodes
        self.stop_event.set()

        # Wait for the queue to drain -- bounded. Queue.join() takes no
        # timeout: one episode hung inside video encoding (task_done never
        # reached) would block finalize forever and cost the whole collection.
        # Poll unfinished_tasks instead: keep waiting while progress is being
        # made; after _FINALIZE_STALL_S with no progress, log, record the
        # error, and finalize what completed (loss of one episode, not the run).
        _FINALIZE_STALL_S = 300.0
        try:
            _last = int(self.episode_queue.unfinished_tasks)
            _t0 = time.monotonic()
            while int(self.episode_queue.unfinished_tasks) > 0:
                time.sleep(0.5)
                _now = int(self.episode_queue.unfinished_tasks)
                if _now < _last:
                    _last, _t0 = _now, time.monotonic()
                elif time.monotonic() - _t0 > _FINALIZE_STALL_S:
                    print(
                        f"[RECORDER] WARNING: episode queue stalled with {_now} "
                        f"unfinished task(s) after {_FINALIZE_STALL_S:.0f}s without "
                        "progress; finalizing without them."
                    )
                    finalize_errors.append(
                        RuntimeError(f"episode queue stalled: {_now} unfinished task(s)")
                    )
                    break
        except Exception:
            pass

        # Wait for processor thread to finish
        if self.processor_thread.is_alive():
            self.processor_thread.join(timeout=5.0)

        if self.dataset is not None:
            wait_image_writer = getattr(self.dataset, "_wait_image_writer", None)
            if callable(wait_image_writer):
                try:
                    wait_image_writer()
                except Exception as e:
                    print(f"[RECORDER] Warning: Could not wait for image writer: {e}")
                    finalize_errors.append(e)

        # With batch_encoding_size > 1 the recorder gives LeRobot a batch size of
        # _DEFERRED_BATCH_ENCODING_SIZE, so no video is encoded during the
        # session: every episode saved since the last encoding is sitting on
        # disk as PNGs without an MP4 yet; encode them now, otherwise the
        # dataset is unloadable.
        if self.dataset is not None:
            try:
                pending = int(getattr(self.dataset, "episodes_since_last_encoding", 0) or 0)
                if pending > 0:
                    self._prepare_deferred_video_encoding()
                    total_eps = int(getattr(self.dataset, "num_episodes", 0) or 0)
                    start_ep = max(0, total_eps - pending)
                    end_ep = total_eps
                    print(
                        f"[RECORDER] Flushing {pending} pending video batch(es) "
                        f"(episodes {start_ep}..{end_ep - 1})"
                    )
                    self._flush_deferred_videos(start_ep, end_ep)
                    self.dataset.episodes_since_last_encoding = 0
            except Exception as e:
                print(f"[RECORDER] Warning: pending batch flush failed: {e}")
                finalize_errors.append(e)

        # Close dataset writers to keep parquet valid. LeRobotDataset.finalize()
        # only closes parquet/meta writers in some versions, so stop the async
        # image writer explicitly below as well.
        if self.dataset is not None:
            try:
                self.dataset.finalize()
                print(f"[RECORDER] Dataset finalized: {self.dataset.meta.total_episodes} episodes, {self.dataset.meta.total_frames} frames")
            except Exception as e:
                print(f"[RECORDER] Warning: Could not finalize dataset: {e}")
                finalize_errors.append(e)
            finally:
                stop_image_writer = getattr(self.dataset, "stop_image_writer", None)
                if callable(stop_image_writer):
                    try:
                        stop_image_writer()
                    except Exception as e:
                        print(f"[RECORDER] Warning: Could not stop image writer: {e}")
                        finalize_errors.append(e)

        self._write_dataset_card()
        print("[RECORDER] Finalization complete")
        self.raise_if_failed()
        if finalize_errors:
            error = finalize_errors[0]
            raise RuntimeError(
                f"Recorder finalization failed: {type(error).__name__}: {error}"
            ) from error

    def _write_dataset_card(self):
        """Write the dataset card next to the data, the way push_to_hub would.

        Without it, a dataset that later reaches the Hub has no README and its
        contents are undocumented. The version tag cannot be created here -- it
        only exists on the Hub, created by the push step
        (scripts/collect/push_dataset_hf.py); without that tag, lerobot-train
        refuses the dataset after downloading it in full.

        Never overwrites an existing card: a hand-written one takes precedence.
        """
        if self.dataset is None:
            return
        try:
            readme_path = Path(self.dataset.root) / "README.md"
            if readme_path.exists():
                return
            from lerobot.datasets.utils import create_lerobot_dataset_card
            card = create_lerobot_dataset_card(
                tags=None, dataset_info=self.dataset.meta.info, license="apache-2.0"
            )
            card.save(str(readme_path))
            print(f"[RECORDER] Dataset card written to {readme_path}")
        except Exception as e:               # the card is useful, not required
            print(f"[RECORDER] Card not written ({e}); dataset remains valid")

    def __del__(self):
        """Cleanup."""
        self._stop_push_worker(wait=False)
        self.stop_event.set()
        if hasattr(self, 'processor_thread') and self.processor_thread.is_alive():
            self.processor_thread.join(timeout=2)
