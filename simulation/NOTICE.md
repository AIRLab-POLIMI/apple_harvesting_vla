# Asset sources

The 3D assets in `harvest/assets/`. Third-party assets keep their own licenses; the license texts are in
[`LICENSES/`](LICENSES/).

- **Hedge and basket** (`usd/vendored/hedge/`, `usd/textures/hedge_leaf_*`, `branch_brown_v0.jpg`, the basket in
  `usd/Final_PiperAndScout_v2.usd` and `usd/vendored/scout_textures/basket_green_plastic.png`): made for this
  repository, geometry and textures.
- **AgileX Scout v2 base**: [leonlime/scout_v2_isaac](https://github.com/leonlime/scout_v2_isaac/tree/main/Isaac_models),
  MIT License, Copyright (c) 2024 Leonardo Mendes de Souza Lima ([`LICENSES/MIT-scout_v2_isaac.txt`](LICENSES/MIT-scout_v2_isaac.txt)).
- **Textures of the Scout's parts** (`usd/vendored/scout_textures/`, the basket's aside): textures made for this
  repository, one solid colour each.
- **AgileX PiPER arm**: [agilexrobotics/piper_isaac_sim](https://github.com/agilexrobotics/piper_isaac_sim); the
  repository has no license file, so AgileX's terms apply.
- **PiPER URDF** (`piper_arm.urdf`): `piper_no_gripper_description.urdf` of AgileX
  [piper_ros](https://github.com/agilexrobotics/piper_ros/tree/main/src/piper_description) without the mesh references
  and the dummy root link, with the joint limits of the manufacturer's specification. MIT License, Copyright (c) 2024
  RosenYin ([`LICENSES/MIT-piper_ros.txt`](LICENSES/MIT-piper_ros.txt)).
- **Syslogic RPC-RML-A4AGX computer** (`usd/vendored/scout_parts/RPC-RMLA4AGX64-H202S-20.usd`): the manufacturer's 3D
  model, from [Syslogic](https://www.syslogic.com/jetson-agx-orin/rugged-edge-ai-computer-rpc-rml-a4agx).
- **Orchard rows** (`row/`, `snap/`, `spindles/`, `batteries/`): trees, skies, bark, leaf and ground textures made by
  the authors' generators.
- **Orchard scene** (`usd/env_orchard/` and `usd/vendored/orchard_textures/`): the tree, its leaf and trunk textures
  were made by the authors; the backdrop panoramas `background1.jpg` and `background2.png` are photographs taken by
  the authors.
- **Apple and lemon meshes**: unmodified copies of NVIDIA Omniverse assets from
  `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/ArchVis/Residential/`:
  `Food/Fruit/Apple.usd` with its four textures in `usd/apple0_mesh/` (the mesh of the hedge apples, `usd/apple0.usda`)
  and in `snap/apple/Apple.usd` (read for its geometry only), and `Decor/Tchotchkes/Lemon_02.usd` with its three
  textures in `usd/fruits/lemon/`. The Fuji mesh in `row/apple_fuji.usda` and `spindles/apple/fuji.usda` is derived
  from the apple, and `spindles/apple/textures/apple_normal.png` is its normal map, unchanged. The grass and parquet MDL
  materials load from NVIDIA's servers, so the first run needs network access.
- **Apple skins**: the textures in `usd/apple_texture/` and `usd/extra/textures_apples/` and the skins from which the
  `*_tint.png` of `spindles/apple/textures/` are hue-shifted were generated with image-generation models;
  `apple_albedo_yellow_crown.png` (`usd/hedge_v2/`, `spindles/apple/textures/`) was derived from one of them with an
  image-editing model. `apples_v2/` holds colour-scaled copies made by `scripts/build_apple_textures.py`.
