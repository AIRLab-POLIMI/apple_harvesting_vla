# Third-party notices

This file records the sources of the included 3D assets and the third-party code
present in the tree. `LICENSES/` contains the corresponding licence texts.

---

# Asset sources

The hedge (`usd/vendored/hedge/`, with the leaf textures in `usd/textures/hedge_leaf_*` and
`branch_brown_v0.jpg`) and the basket under `BUCKET` in `usd/Final_PiperAndScout_v2.usd`, with
`usd/vendored/scout_textures/basket_green_plastic.png`, were made for this repository from scratch, geometry and
textures. The paper's experiments ran on a boxwood hedge from
[TurboSquid](https://www.turbosquid.com/3d-models/free-boxwood-hedge-3d-model/1067371) and a basket from
[3D Warehouse](https://3dwarehouse.sketchup.com/model/1a4c4d5a-391d-4a48-93bc-7a37f7bf1bc1/RISATORP), which are not
redistributed here; `scripts/paper_assets.sh` puts them back from a copy of the original files.

The other 3D assets were downloaded and adapted for Isaac Sim. They keep their own licenses. Where they come from:

- AgileX Scout v2 base: [leonlime/scout_v2_isaac](https://github.com/leonlime/scout_v2_isaac/tree/main/Isaac_models),
  MIT License, Copyright (c) 2024 Leonardo Mendes de Souza Lima ([`LICENSES/MIT-scout_v2_isaac.txt`](LICENSES/MIT-scout_v2_isaac.txt))
- Textures of the Scout's parts (`usd/vendored/scout_textures/`, the basket's aside): textures made for this repository,
  one solid colour each
- AgileX Piper arm: [agilexrobotics/piper_isaac_sim](https://github.com/agilexrobotics/piper_isaac_sim); the repository
  has no license file, so AgileX's terms apply
- Piper URDF (`assets/urdf/piper_no_gripper_description.urdf`, copied in `scripts/collect/curobo_assets/urdf/`):
  `piper_no_gripper_description.urdf` of AgileX [piper_ros](https://github.com/agilexrobotics/piper_ros/tree/main/src/piper_description)
  without the mesh references and the dummy root link, with the joint limits of the manufacturer's specification.
  MIT License, Copyright (c) 2024 RosenYin ([`LICENSES/MIT-piper_ros.txt`](LICENSES/MIT-piper_ros.txt))
- Syslogic RPC-RML-A4AGX computer (`usd/vendored/scout_parts/RPC-RMLA4AGX64-H202S-20.usd`): the manufacturer's 3D model,
  from [Syslogic](https://www.syslogic.com/jetson-agx-orin/rugged-edge-ai-computer-rpc-rml-a4agx)
- Apple skins: the textures in `usd/apple_texture/` and `usd/extra/textures_apples/`, and their copies and recoloured
  versions in `examples/scenes/paper/`, were generated with image-generation models; `usd/hedge_v2/apple_albedo_yellow_crown.png`
  was derived from `usd/apple_texture/apple_albedo2_r13f.png` with an image-editing model
- Shape distractors (F1/F2 scenes only): unmodified copies of NVIDIA Omniverse assets in `examples/scenes/paper/distractors_shape/`, from `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/ArchVis/Residential/`: `Food/Fruit/Apple.usd` with `Food/Fruit/Textures/apple_{albedo,metal,normal,rough}.png`, and `Decor/Tchotchkes/{Lemon_02,Orange_03}.usd` with the 10 textures they reference in `Decor/Tchotchkes/Textures/`

The apples of the scenes load NVIDIA's mesh from the Omniverse servers: `usd/apple*.usda`
resolve `Assets/ArchVis/Residential/Food/Fruit/Apple.usd` at load time, so the first run
needs network access. The same goes for the parquet MDL material. Only the
shape-distractor scenes use the local copy listed above.

---

# Third-party code

The third-party code present in the tree is mapped below. Full licence texts are
in [`LICENSES/`](LICENSES/).

## Isaac Lab (BSD-3-Clause)

Copyright (c) 2022-2025, The Isaac Lab Project Developers.
Full text: [`LICENSES/BSD-3-Clause.txt`](LICENSES/BSD-3-Clause.txt).

These carry an explicit `SPDX-License-Identifier: BSD-3-Clause` header
(3 files):

- `source/piper_harvest_lab/piper_harvest_lab/__init__.py`
- `source/piper_harvest_lab/piper_harvest_lab/tasks/__init__.py`
- `source/piper_harvest_lab/piper_harvest_lab/tasks/manager_based/__init__.py`

The extension scaffold under `source/piper_harvest_lab/` follows Isaac Lab's
template layout, and the task/environment configs are written against Isaac
Lab's manager-based API.

## LeRobot (Apache-2.0)

Copyright 2024 The HuggingFace Inc. team.
Full text: [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt).

These 17 files retain the upstream Hugging Face copyright and Apache-2.0
licence notice:

- `scripts/qp_rtc/chunk_smoother/qp_smoother.py`
- `scripts/qp_rtc/inference_engine/__init__.py`
- `scripts/qp_rtc/inference_engine/base.py`
- `scripts/qp_rtc/inference_engine/factory.py`
- `scripts/qp_rtc/inference_engine/qp_rtc.py`
- `scripts/qp_rtc/inference_engine/rtc.py`
- `scripts/qp_rtc/inference_engine/sync.py`
- `scripts/qp_rtc/robot_wrapper.py`
- `vendor_patch/lerobot_site/rl/eval_policy.py`
- `vendor_patch/lerobot_site/robots/so101_follower_7dof/config_so101_follower_7dof.py`
- `vendor_patch/lerobot_site/robots/so101_follower_7dof/so101_follower_7dof.py`
- `vendor_patch/lerobot_site/robots/utils.py`
- `vendor_patch/lerobot_site/scripts/lerobot_calibrate.py`
- `vendor_patch/lerobot_site/scripts/lerobot_record.py`
- `vendor_patch/lerobot_site/scripts/lerobot_setup_motors.py`
- `vendor_patch/lerobot_site/scripts/lerobot_teleoperate.py`
- `vendor_patch/lerobot_site/teleoperators/utils.py`

`vendor_patch/lerobot_site/` is an overlay applied onto an installed
`lerobot==0.4.0`; `vendor_patch/lerobot-0.4.0-overlay.tsv` records which
upstream path each file replaces.

## lerobot_so101_teleop (MIT)

Copyright 2025 Lior Ben Horin.
Full text: [`LICENSES/MIT.txt`](LICENSES/MIT.txt).

`source/piper_harvest_lab/piper_harvest_lab/keyboard.py` and
`source/piper_harvest_lab/piper_harvest_lab/lerobot_recorder.py` are adapted from `utils/keyboard.py` and
`utils/lerobot_recorder.py` of [liorbenhorin/lerobot_so101_teleop](https://github.com/liorbenhorin/lerobot_so101_teleop).
