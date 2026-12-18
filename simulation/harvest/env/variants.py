"""Environments other than the hedge: each config changes only what differs from harvest.env.cfg.

The orchard is a row of six apple trees on their own ground under their own sky dome, placed by every scene
(`Setup.environment`). Its apples hang on the evaluation stems, held 1 mm lower (`harvest.stems.STEMS["orchard"]`),
and break by the same rule.

hedge_v2 is the hedge with another appearance (`harvest.env.looks`), a peg drawn above each apple that has room for
one, and a front camera that renders like the real one (`looks.front_image`). The arm, the stems, the basket and the
task are those of the hedge.
"""
from isaaclab.managers import EventTermCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from harvest import scenes
from harvest.env import fruits, looks, mdp
from harvest.env.cfg import HarvestEnvCfg
from harvest.robot import ASSETS


@configclass
class OrchardEnvCfg(HarvestEnvCfg):
    kind: str = "orchard"

    def __post_init__(self):
        super().__post_init__()
        self.scene.environment.spawn.usd_path = str(ASSETS / "usd" / "env_orchard" / "env_orchard.usd")
        self.scene.environment.init_state.pos = (0.65, 0.0, 0.0)        # until a scene places it
        self.events.backdrop = None         # no backdrop behind the trees
        self.events.asset_lights.params["lights"] += ("Environment/DomeLight",)
        self.events.stems.params["stem"] = "orchard"


@configclass
class HedgeV2EnvCfg(HarvestEnvCfg):
    kind: str = "hedge_v2"

    def __post_init__(self):
        super().__post_init__()
        e = self.events
        e.backdrop = None       # replaced by two panels of patches in front of the plane (`looks.panels`)
        e.leaves = EventTermCfg(func=looks.leaves, mode="prestartup")
        e.basket = EventTermCfg(func=looks.basket, mode="prestartup")
        e.gloss = EventTermCfg(func=looks.gloss, mode="prestartup")
        e.panels = EventTermCfg(func=looks.panels, mode="prestartup")
        e.dome = EventTermCfg(func=looks.dome, mode="prestartup", params={"specular": 0.10})
        e.tone = EventTermCfg(func=looks.tone, mode="prestartup")
        for slot in range(scenes.APPLES):
            setattr(self.scene, f"branch_{slot + 1}", looks.branch(slot))
        self.observations.cameras.front = ObservationTermCfg(
            func=looks.front_image, params={"sensor_cfg": SceneEntityCfg("camera_front")})


@configclass
class CollectEnvCfg(HarvestEnvCfg):
    """Hedge for automatic collection: collection stems, and a wrist camera that also labels the apple at each
    pixel."""

    def __post_init__(self):
        super().__post_init__()
        collecting(self)


@configclass
class HedgeV2CollectEnvCfg(HedgeV2EnvCfg):
    """hedge_v2 for automatic collection, the counterpart of CollectEnvCfg."""

    def __post_init__(self):
        super().__post_init__()
        collecting(self)


def collecting(cfg: HarvestEnvCfg):
    cfg.events.stems.params["stem"] = "collection"
    segment_wrist(cfg)


def segment_wrist(cfg: HarvestEnvCfg):
    """Make the wrist camera also output the apple slot at each pixel (`mdp.apple_slots`), so that the expert can
    choose its target from the wrist image: every apple is labelled with its slot name."""
    for name, apple in cfg.scene.apples.rigid_objects.items():
        apple.spawn.semantic_tags = [("class", name)]
    cfg.scene.camera_ego.data_types = ["rgb", "semantic_segmentation"]
    cfg.scene.camera_ego.colorize_semantic_segmentation = False
    cfg.observations.cameras.ego_apples = ObservationTermCfg(       # (N, 360, 640) uint8
        func=mdp.apple_slots, params={"sensor_cfg": SceneEntityCfg("camera_ego")})


def with_lemons(cfg: HarvestEnvCfg):
    """Give every apple a lemon that a scene can show instead (`harvest.env.fruits`); hedges only."""
    assert cfg.kind in ("hedge_v1", "hedge_v2"), f"lemons hang on the hedges' apples, not in {cfg.kind}"
    cfg.lemons = True
    cfg.events.lemons = EventTermCfg(func=fruits.lemons, mode="prestartup")


ENVS = {"hedge_v1": HarvestEnvCfg, "hedge_v2": HedgeV2EnvCfg, "orchard": OrchardEnvCfg}   # env cfg of each scene kind
COLLECT = {"hedge_v1": CollectEnvCfg, "hedge_v2": HedgeV2CollectEnvCfg}      # collection cfgs of the hedges
