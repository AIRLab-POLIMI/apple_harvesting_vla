"""
Task preset definitions for Isaac Lab apple-picking environments.

Maps short task names to Gymnasium env IDs and configuration flags.
"""

TASK_PRESETS = {
    "hedge_v2": {
        "gym_id": "Lerobot-Piper-Apple-Picking-HedgeV2",
        "include_ee_pose": False,
        "description": "static hedge with sim-to-real visual randomization",
    },
    "hedge_v1": {
        "gym_id": "Lerobot-Piper-Apple-Picking-HedgeV1",
        "include_ee_pose": False,
        "description": (
            "simple static hedge with solid ground color, two-mode lighting, "
            "textured matte apples and authored leaf materials"
        ),
    },
}


def resolve_task(task_name: str) -> dict:
    """Resolve a task name to its configuration dict.

    Returns dict with keys: task_name, gym_id, include_ee_pose, description.
    Raises KeyError if task_name is not recognized.
    """
    preset = TASK_PRESETS[str(task_name)]
    return {
        "task_name": str(task_name),
        "gym_id": str(preset["gym_id"]),
        "include_ee_pose": bool(preset["include_ee_pose"]),
        "description": str(preset["description"]),
    }
