"""Apple-picking environment: scene, actions and observations.

One configclass per manager, as in Isaac Lab's lift task. `scene.num_envs` arms run side by side, each in its own
copy of the scene; all copies share the sun, the sky dome, the distant light of the robot asset and the backdrop
material. The apples and their stems are in `mdp`, scene staging is in `staging`.
"""
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedEnvCfg
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils import configclass

from harvest.env import mdp, staging
from harvest.robot import ASSETS, JOINTS, PIPER_CFG
from harvest.scenes import DEFAULT_SCALE

IMAGE_HW = (360, 640)
NEAR_CLIP_M = 0.01      # nearer than the camera default, so that apples in the gripper are not clipped
ROBOT = "{ENV_REGEX_NS}/Robot/piper_camera"


def camera(prim: str, lens: dict, pos: tuple, rot: tuple, convention: str) -> CameraCfg:
    # One render per camera: with a single tiled render for all cameras (TiledCameraCfg, faster), Isaac Sim 5.1 lights
    # every environment after the first with less sunlight.
    return CameraCfg(
        prim_path=f"{ROBOT}/{prim}", update_period=0.0, height=IMAGE_HW[0], width=IMAGE_HW[1], data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focus_distance=400.0, f_stop=0.0, clipping_range=(NEAR_CLIP_M, 100.0), **lens),
        offset=CameraCfg.OffsetCfg(pos=pos, rot=rot, convention=convention))


@configclass
class SceneCfg(InteractiveSceneCfg):
    sun = AssetBaseCfg(
        prim_path="/World/Sun",
        spawn=sim_utils.DistantLightCfg(intensity=12000.0, color=(1.0, 0.97, 0.93), angle=0.53),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.906, -0.298, 0.298, 0.059)))
    dome = AssetBaseCfg(prim_path="/World/Dome", spawn=sim_utils.DomeLightCfg(intensity=9000.0, color=(1.0, 1.0, 1.0)))
    lamp = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Lamp",
        spawn=sim_utils.DiskLightCfg(intensity=3000.0, radius=0.20, color=(1.0, 0.96, 0.90)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.30, 0.0, 1.20)))
    environment = AssetBaseCfg(     # hedge and ground; collisions off except for floor and backdrop (events)
        prim_path="{ENV_REGEX_NS}/Environment",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(ASSETS / "usd" / "env_hedge.usd"),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.75, 0.0, 0.0)))
    robot = PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    camera_ego = camera("camera_link/ego_cam", {"focal_length": 18.0},      # on the wrist, looking over the gripper
                        (-0.00023, 0.01157, 0.00085), (0.46588693, -0.53168061, 0.53215271, -0.46591693), "ros")
    camera_front = camera("front_cam", {"focal_length": 19.0, "horizontal_aperture": 25.0},     # on the arm base
                          (0.03, 0.0, 0.029), (0.342812170061, 0.618449525878, -0.618449525878, -0.342812170061), "opengl")
    finger_left = ContactSensorCfg(prim_path=f"{ROBOT}/link7", update_period=0.0, history_length=0)
    finger_right = ContactSensorCfg(prim_path=f"{ROBOT}/link8", update_period=0.0, history_length=0)
    apples = mdp.APPLES_CFG     # five slots per environment, hidden until an episode is staged


@configclass
class ActionsCfg:
    joints = mdp.JointPositionActionCfg(      # absolute targets for the eight joints
        asset_name="robot", joint_names=JOINTS, scale=1.0, preserve_order=True, use_default_offset=False)


@configclass
class ObservationsCfg:
    @configclass
    class Joints(ObservationGroupCfg):
        position = ObservationTermCfg(func=mdp.joint_pos)       # (N, 8)

    @configclass
    class Cameras(ObservationGroupCfg):
        concatenate_terms = False
        ego = ObservationTermCfg(func=mdp.image, params={"sensor_cfg": SceneEntityCfg("camera_ego"), "normalize": False})
        front = ObservationTermCfg(func=mdp.image, params={"sensor_cfg": SceneEntityCfg("camera_front"), "normalize": False})

    @configclass
    class Apples(ObservationGroupCfg):        # observations that decide the episode outcome
        concatenate_terms = False
        detached = ObservationTermCfg(func=mdp.detached)        # (N, 5) bool
        in_basket = ObservationTermCfg(func=mdp.in_basket)      # (N, 5) bool
        finger_force = ObservationTermCfg(func=mdp.finger_force, params={
            "left": SceneEntityCfg("finger_left"), "right": SceneEntityCfg("finger_right")})     # (N,) newtons

    joints: Joints = Joints()
    cameras: Cameras = Cameras()        # each (N, 360, 640, 3) uint8
    apples: Apples = Apples()


@configclass
class EventsCfg:
    # joints only: the arm root sits 0.376 m up on the Scout, and the root pose written by reset_scene_to_default
    # (the spawn origin) would sink it into the Scout
    arm_home = EventTermCfg(func=mdp.reset_joints_by_offset, mode="reset",
                            params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)})
    # scale of each apple, fixed for the whole run: DEFAULT_SCALE unless the run sets its own
    apples = EventTermCfg(func=mdp.make_apples, mode="prestartup", params={"scales": (DEFAULT_SCALE,) * mdp.APPLES})
    backdrop = EventTermCfg(func=staging.make_backdrop, mode="prestartup")     # colour set by each scene
    asset_lights = EventTermCfg(func=staging.one_copy_of_asset_lights, mode="prestartup",
                                params={"lights": ("Robot/defaultLight",)})
    floor_and_backdrop = EventTermCfg(func=staging.solid_floor_and_backdrop, mode="prestartup")
    # runs at every control step (interval 0 s), after physics and before the observations
    stems = EventTermCfg(func=mdp.Stems, mode="interval", interval_range_s=(0.0, 0.0), is_global_time=True,
                         params={"stem": "eval"})      # or "collection": see harvest.stems.STEMS


@configclass
class HarvestEnvCfg(ManagerBasedEnvCfg):
    kind: str = "hedge_v1"      # kind of scene staged (harvest.scenes.KINDS); other kinds are in harvest.env.variants
    lemons: bool = False        # each apple also carries a lemon that a scene can show instead (variants.with_lemons)
    # 50 m apart: the hedge is 4.9 m wide and its floor 50 m, so closer environments overlap and shade each other
    scene: SceneCfg = SceneCfg(num_envs=1, env_spacing=50.0, replicate_physics=False)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()

    def __post_init__(self):
        # initial viewpoint of the Isaac window: behind the arm of environment 0, which faces its apples along x;
        # anchored to the environment frame so that the mouse can move it
        self.viewer.origin_type, self.viewer.env_index = "env", 0
        self.viewer.eye, self.viewer.lookat = (-1.6, 1.0, 1.5), (0.6, 0.0, 0.6)
        self.sim.dt = 1 / 120
        self.decimation = 4                     # arm commands at 30 Hz, the dataset frame rate
        self.sim.render_interval = self.decimation
        self.sim.physx.solver_type = 1          # TGS; solver iterations are set on the robot (harvest.robot)
