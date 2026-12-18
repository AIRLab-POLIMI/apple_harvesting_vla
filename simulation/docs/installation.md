# Installation

What you need depends on what you want to do. Most people need only the first
tier.

| I want to... | conda envs | LeRobot overlay | hardware |
| --- | --- | --- | --- |
| generate scenes, **evaluate policies**, replay datasets, render | **isaac** | not needed | none |
| ...and **collect datasets** with the autonomous cuRobo collector | **isaac** | not needed | none |
| ...and **record by teleoperation** | **isaac** + overlay | 7dof only (see below) | SO-101 leader |

| Env | Built by | Contains |
| --- | --- | --- |
| **isaac** | `envs/setup_isaac_env.sh` | Isaac Sim 5.1 + Isaac Lab + LeRobot + cuRobo + this package |

One environment, ~35 GB. The autonomous collector still runs its planner as a
**second process** out of this same env: read the next section before assuming
that is optional.

## Why the planner is a separate process

`SimulationApp` loads Isaac's own bundled Warp (1.8.2, from
`isaacsim/extscache/omni.warp.core-*`), which shadows the pip-installed
`warp-lang` 1.15.0. Warp 1.8.2's `wp.func()` has no `module=` keyword, while
cuRobo registers its collision kernels with `wp.func(..., module=__name__)`, so
importing cuRobo after Isaac has started fails with:

```
TypeError: func() got an unexpected keyword argument 'module'
```

The shadowing is confined to the Isaac process: Isaac injects its bundled Warp
into that process's `sys.path`, but never exports it on `PYTHONPATH`. A freshly
spawned **child of the very same interpreter** therefore resolves `warp-lang`
1.15.0 from `site-packages` normally and imports cuRobo without trouble.

This requires two **processes**, not two **environments**. The repository ships
one environment, and cuRobo installs into it with
`--no-deps` and, at the pinned commit, builds as a **pure-Python wheel**
(`CUROBO_USE_PYBIND` defaults to `0`, kernels are compiled by NVRTC at runtime),
so there is no CUDA toolkit to install and no numpy ABI to match.

The supported default is the environment's own interpreter. To use a separate
planner environment, point `PHL_CUROBO_PYTHON` or `--curobo_python` at its
interpreter.

## Why the LeRobot overlay is hardware-only

`envs/apply_lerobot_patch.sh` overlays 16 files onto a `lerobot==0.4.0` install
(manifest: `vendor_patch/lerobot-0.4.0-overlay.tsv`). Every one of them is under
`robots/`, `teleoperators/`, or LeRobot's own hardware CLI scripts: the 7-DOF
`so101_leader_7dof` / `so101_follower_7dof` / `piper_7dof` drivers, plus the
registries that expose them.

Simulation never goes through any of them. In sim the arm is moved by Isaac
Lab's action terms; LeRobot is used only for the **dataset format**
(`lerobot.datasets.*`) and for **policy inference** (`lerobot.policies.*`).
Verified by import: `eval_policy.py`, `auto_collect_curobo.py`,
`scene_picker.py`, `replay_dataset.py` and the recorder import nothing from
`lerobot.robots` or `lerobot.teleoperators`.

So: skip the overlay unless you are connecting the physical leader. Even then,
`record_dataset.py --leader_type 6dof` uses upstream's stock leader and needs no
overlay; only the default `--leader_type 7dof` requires it.

**The install ships `lerobot==0.4.4`, so step 6 skips the overlay and says so.**
That is expected, not a failure: 0.4.4 renamed the device modules the overlay
patches (`so101_follower` -> `so_follower`, and more), so it does not apply. The
consequence is that `--leader_type 7dof` teleop is not available from a stock
install; everything else is.

---

## Prerequisites

- **GPU / driver**: NVIDIA GPU with driver **570-589**. Not 590 or newer: on
  595 Isaac Sim 5.1 dies at startup inside `librtx.scenedb.plugin.so`, leaving
  only a minidump. Validated on an RTX 5070 Ti (Blackwell), driver 580,
  Ubuntu 24.04. `setup_isaac_env.sh` warns when the driver is out of band.
- **Disk**: ~35 GB free for the isaac env (Isaac Sim wheels are large); a few
  more GB for the cuRobo build.
- **Internet**: required during setup (~11 GB of wheels, plus the Isaac Lab and
  cuRobo git clones) **and on first run**: some scene props resolve from the
  NVIDIA Omniverse content servers (`Apple.usd`, the parquet MDL material).
  Everything else (robot USD/URDF, hedge assets, textures) is vendored in-repo.
- **Serial access** for teleop only: the leader arm shows up on
  `/dev/ttyACM0`; add your user to the `dialout` group
  (`sudo usermod -aG dialout $USER`, then re-login).

### System packages

`setup_isaac_env.sh` installs Python packages only. Install these first: on a
bare container (no desktop) none of them are there, and Isaac fails at startup
rather than at install time:

```bash
sudo apt-get install -y --no-install-recommends \
  build-essential git ffmpeg \
  libvulkan1 vulkan-tools \
  libegl1 libgl1 libglu1-mesa libglib2.0-0 \
  libxrandr2 libxinerama1 libxcursor1 libxi6 libxext6 libx11-6 libxt6 libsm6 libice6 \
  libxkbcommon-x11-0 libfreetype6 libfontconfig1 libgomp1 libatomic1
```

**Do not install `mesa-vulkan-drivers`.** It adds llvmpipe to the Vulkan device
list, and Isaac can pick the software rasteriser instead of the GPU.

Check Vulkan really sees the card before installing anything else:

```bash
vulkaninfo --summary | grep deviceName     # must name your NVIDIA GPU
```

In a container, `NVIDIA_DRIVER_CAPABILITIES=all` is required: without it the
graphics libraries are not mounted and Vulkan sees nothing.

`ffmpeg` (with `ffprobe`) is in the list above; only
`scripts/rendering/render_episode_video.py` needs it.

### conda

The setup script calls `conda create` but **does not install conda**. Put
miniforge on `PATH` first:

```bash
curl -fsSL -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash /tmp/miniforge.sh -b -p /opt/miniforge3
export PATH=/opt/miniforge3/bin:$PATH
```

---

## 1. Isaac Lab + LeRobot environment

```bash
bash envs/setup_isaac_env.sh [ENV_PREFIX] [ISAACLAB_DIR] [CUROBO_SRC]
```

- `ENV_PREFIX`: conda env location (default
  `~/miniforge3/envs/piper-harvest-isaac`).
- `ISAACLAB_DIR`: where to clone Isaac Lab (default: `IsaacLab/` beside
  `simulation/`).
- `CUROBO_SRC`: where to clone cuRobo (default: `curobo/` beside
  `simulation/`).

The script performs, in order:

1. Create a Python **3.11** conda env.
2. Install **PyTorch 2.7.0** (`cu128` wheels).
3. Install **Isaac Sim 5.1.0.0** from the NVIDIA pip index (`isaacsim[all,extscache]`).
4. Install `flatdict==4.0.1` with `--no-build-isolation` (its `setup.py` still
   imports `pkg_resources`, gone from setuptools >= 81), clone **Isaac Lab** at
   the pinned commit `3c6e67bb5c` (v2.3.0), run `./isaaclab.sh --install none`,
   then check all five `isaaclab*` packages are installed: that script does not
   propagate pip failures.
5. Install `lerobot[feetech]==0.4.4` + the pins in
   `envs/requirements_isaac_extra.txt`, then **pinocchio** (`pin==2.7.0`) in a
   **separate** pip pass, then force `numpy==1.26.0` last (see troubleshooting).
6. Apply the **7-DOF SO-101 leader/follower patch** to LeRobot
   (`envs/apply_lerobot_patch.sh`).
7. Clone **NVlabs/curobo** at the pinned commit `2fefa17` and install it plus
   its missing runtime packages, all with `--no-deps` (`setuptools-scm` needs
   `vcs-versioning` alongside it, or the build dies on
   `ModuleNotFoundError: vcs_versioning`); re-pin `numpy==1.26.0`,
   `packaging==25.0` and `warp-lang==1.15.0` afterwards.
8. `pip install -e source/piper_harvest_lab --no-deps`.

The **EULA** for Isaac Sim is pre-accepted non-interactively via
`OMNI_KIT_ACCEPT_EULA=YES`; running the script implies acceptance.

Before step 1 it checks conda and the driver band; after step 4 it checks that
Isaac Lab is really installed (`isaaclab.sh` swallows pip errors); at the end it
checks the seven version pins, `import isaaclab`, `import piper_harvest_lab`,
torch on the GPU, and cuRobo in a child process. **Any failed check stops the
script** and says the environment is incomplete: a step that fails is never
walked past. The last line prints the interpreter path: note it, you launch
every entry point with that interpreter.

Step 6 is the one exception, and it announces itself: when the LeRobot overlay
does not apply, the script prints `SKIPPED` and carries on. See "The LeRobot
vendor patch" below.

## 2. The cuRobo planner (no second env, no configuration)

Step 7 of `setup_isaac_env.sh` already installed it: cuRobo at the pinned commit
`2fefa17`, plus the handful of runtime packages Isaac does not ship
(`cuda-bindings`, `cuda-core`, `cuda-pathfinder`, `yourdfpy`, `numpy-quaternion`,
`setuptools-scm`, `vcs-versioning`), every one of them with `--no-deps`, so none
of them can re-resolve the six versions this project is validated against:

| package | pinned |
| --- | --- |
| numpy | 1.26.0 |
| torch | 2.7.0+cu128 |
| scipy | 1.15.3 |
| warp-lang | 1.15.0 |
| trimesh | 4.5.1 |
| networkx | 3.3 |

Five of the six come pinned by `isaacsim-core` itself. `warp-lang` does not:
`isaaclab` asks for it with no upper bound, so `setup_isaac_env.sh` re-pins it
explicitly. The final check verifies all six plus `lerobot==0.4.4`.

There is **no `TORCH_CUDA_ARCH_LIST` to set and no build to wait for**: at this
commit cuRobo is a pure-Python wheel and NVRTC compiles the kernels for your
actual card the first time the planner starts (~3 s).

The robot YAMLs need no install step either: `curobo_server.py` materialises
the one it is asked for into cuRobo's `content/configs/robot/` at startup, with
the URDF path rewritten to the vendored absolute path.

The auto-collector finds the planner interpreter by itself (it is the one
running the collector). `PHL_CUROBO_PYTHON` / `--curobo_python` remain available
to point at a different interpreter, e.g. a pre-existing separate planner env.

---

## The LeRobot vendor patch

Stock LeRobot ships only the 6-joint SO-101/Piper device classes. This project
drives a **custom 7-DOF SO-101 leader** into a **7-joint Piper follower**, so
`record_dataset.py` and `dagger_collect.py` import three device modules upstream
does not have. The overlay adds them (`so101_leader_7dof`,
`so101_follower_7dof`, `piper_7dof`) plus additive edits to the stock factory
and CLI files that expose them; `vendor_patch/lerobot-0.4.0-overlay.tsv` is the
exact list and the hash of every file.

**The overlay applies to `lerobot==0.4.0` only, and the install ships 0.4.4.**
`setup_isaac_env.sh` therefore skips step 6 with a `SKIPPED` line. Nothing else
is affected: simulation, collection and evaluation never import
`lerobot.robots` or `lerobot.teleoperators`. `--leader_type 6dof` teleop also
works without it; `--leader_type 7dof` does not.

To apply it anyway, on an env that really has 0.4.0:

```bash
bash envs/apply_lerobot_patch.sh <ENV_PREFIX>
```

Its exit code is the whole contract: `0` applied, `3` not applicable (wrong
LeRobot release; nothing was touched), anything else means the vendored overlay
disagrees with its manifest and **must not** be ignored.

**Verify** it took (also run by the script):

```bash
<ENV_PREFIX>/bin/python -c "
from lerobot.teleoperators.so101_leader_7dof import SO101Leader7dof
from lerobot.robots.so101_follower_7dof import SO101Follower7dof
from lerobot.robots.piper_7dof import Piper_7dof
print('7-DOF patch OK')"
```

## Supported policy runtime

The runtime loads full **SmolVLA** (non-reasoning), **X-VLA**, **ACT** and
**Diffusion Policy** checkpoints with the installed `lerobot==0.4.4` distribution. At process startup the entry points
verify the distribution version and ensure every loaded `lerobot.*.__file__`
belongs to that one installed package root. RLT, PI05, reasoning SmolVLA, PEFT
checkpoints, source-tree overrides and vendored LeRobot fallbacks are unsupported
and fail before Isaac boots.

X-VLA checkpoints must come from a LeRobot whose X-VLA bundles its own Florence2
(LeRobot <= 0.6.0). LeRobot 0.6.1 moved X-VLA onto the
transformers-5 Florence2, which needs Python 3.12 and numpy 2 and cannot share a
process with Isaac Sim. Camera names follow the checkpoint's own
`rename_observations_processor` (for example `ego -> image`, `front -> image2`).

X-VLA checkpoints saved by LeRobot 0.6.1 or later (transformers-5 Florence2 weight
layout, detected from the weight names) run in a separate worker process under
the interpreter named by `PHL_REMOTE_POLICY_PYTHON`, an environment with that
LeRobot. The worker runs the checkpoint's own pre/post-processors and
`select_action`; its actions are identical to LeRobot run directly, and it is
seeded from the eval's per-scene seed.

---

## Environment variables (`PHL_` prefix)

| Variable | Required for | Meaning |
| --- | --- | --- |
| `PHL_REMOTE_POLICY_PYTHON` | X-VLA from LeRobot >= 0.6.1 | Interpreter of an environment with the LeRobot the checkpoint was trained with; the eval runs that policy in a worker process under it. |
| `PHL_REMOTE_POLICY` | optional | `always` runs every checkpoint in the worker process; `auto` or unset runs there only X-VLA checkpoints saved by LeRobot >= 0.6.1. |
| `PHL_CUROBO_PYTHON` | auto-collector (**optional**) | Interpreter that runs the cuRobo planner subprocess. Unset is the normal case: the collector uses its own interpreter, which has cuRobo. Set it only to point at a separate planner environment. Also settable per-run via `--curobo_python`; `$CUROBO_PY` is accepted as an alias. |

The `hedge_v1` and `hedge_v2` scenes need **no** external assets (beyond the first-run
Omniverse content-server props above).

---

## Troubleshooting

- **numpy / pinocchio resolver conflict.** pinocchio's `cmeel-boost` wants
  `numpy~=1.26` while LeRobot's `rerun-sdk` wants `numpy>=2`; pip cannot solve
  both in one pass, though the combination works at runtime. The setup script
  installs `pin==2.7.0` in its own pip step and forces `numpy==1.26.0` **last**.
  If you install manually, do the same ordering. numpy must stay on 1.26:
  numpy 2.x breaks parts of Isaac Lab 0.47.
- **EULA prompt on first launch.** Handled by `OMNI_KIT_ACCEPT_EULA=YES` in the
  setup script. If you launch Isaac Sim by other means and hit the prompt,
  export that variable.
- **`TypeError: func() got an unexpected keyword argument 'module'`.** Something
  imported cuRobo *inside* a process that had already started `SimulationApp`,
  where Isaac's bundled Warp 1.8.2 shadows warp-lang 1.15.0. cuRobo must only
  ever be imported in the planner **subprocess**; see "Why the planner is a
  separate process" above.
- **cuRobo GPU architecture.** Nothing to configure: at the pinned commit the
  kernels are compiled by NVRTC at runtime for the available GPU.
- **Isaac dies at startup inside `librtx.scenedb.plugin.so`.** The driver is
  590 or newer. Isaac Sim 5.1 needs 570-589; there is no error message worth
  reading, only a minidump. Check the driver before anything else.
- **Vulkan does not see the GPU** (`vulkaninfo --summary` lists llvmpipe, or
  nothing). Either `mesa-vulkan-drivers` is installed (remove it) or, in a
  container, `NVIDIA_DRIVER_CAPABILITIES=all` was not set when it was created.
- **`ModuleNotFoundError: vcs_versioning` while building cuRobo.**
  `setuptools-scm` 10.x is installed `--no-deps` and needs `vcs-versioning`:
  `pip install --no-deps vcs-versioning==2.4.0`, then re-run step 7.
- **`Unsupported LeRobot version` from every entry point.** The installed
  lerobot is not the one `lerobot_runtime.LEROBOT_VERSION` demands. Reinstall
  from `envs/requirements_isaac_extra.txt`, which pins the same version.
- **First-run shader compile slowness.** The first render after install (and
  after Isaac Sim updates) compiles RTX shaders and downloads Omniverse content
  props: expect a long, apparently-stalled startup once. Subsequent runs are
  cached and fast.
- **`num2words` missing → silent garbage actions.** SmolVLA's language
  tokenizer needs `num2words`; it is pinned in `requirements_isaac_extra.txt`.
  If a policy produces nonsense actions with no error, confirm it is installed.
- **Leader not found on `/dev/ttyACM0`.** Check the cable/port and that you are
  in the `dialout` group. Only `record_dataset` and `dagger_collect` need the
  leader; override the port with `--leader_port`.
