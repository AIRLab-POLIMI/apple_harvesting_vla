# LeRobot hardware overlay

Custom 7-DOF SO-101 leader and follower and Piper device modules, plus the LeRobot
factory/CLI changes that expose them.

The overlay targets LeRobot 0.4.0 only. The project's simulation, collection and
evaluation environment uses LeRobot 0.4.4: its installer skips this overlay, and applying it
to 0.4.4 is not a supported upgrade path. Stock 6-DOF leader operation uses
`--leader_type 6dof` without this overlay.

On an env that has LeRobot 0.4.0:

```bash
bash envs/apply_lerobot_patch.sh <ENV_PREFIX>
```

The script validates the complete manifest and the installed version before changing files.
Exit status 3 means the installed LeRobot version is not applicable and no files were changed.

`lerobot-0.4.0-overlay.tsv` records each upstream path, its pristine hash when applicable, and
the bundled replacement hash. The overlay's device code and hash manifest must stay
synchronized. Installation and checks:
[installation and compatibility](../docs/installation.md#the-lerobot-vendor-patch).
Third-party notices are in [NOTICE.md](../NOTICE.md).
