"""Optional attempt-based collector resume; no Isaac or dataset writes."""
from pathlib import Path
import re


def resume_counters(resume: bool, progress: tuple[int, int]) -> tuple[int, int]:
    """(saved episodes, frames) the stopping budgets of a run start from: zero for a new
    dataset, the validated totals of the dataset when resuming, so --target_saved and
    --target_frames both count the whole dataset."""
    if not resume:
        return 0, 0
    saved, frames = progress
    return int(saved), int(frames)


def next_audited_attempt(output_dir: str, saved_episodes: int) -> int:
    """Opt-in resume cursor in attempt space, after validating the audit inventory.

    Saved dataset indices and attempt/seed indices diverge after the first discard.
    Filename inventories suffice; reading hundreds of large audit JSONs is unnecessary.
    Require complete audit + failure inventories rather than guessing missing outcomes.
    """
    root = Path(output_dir)
    def indices(directory):
        return {int(m.group(1)) for p in (root / directory).glob('ep*.json')
                if (m := re.fullmatch(r'ep(\d+)\.json', p.name))}
    audited, failed = indices('ego_audit'), indices('failed_episodes')
    attempts = audited | failed
    if not attempts or len(audited - failed) != int(saved_episodes):
        raise RuntimeError('resume_from_audit requires ego_audit and failed_episodes '
                           'inventories matching the saved dataset episode count')
    return max(attempts) + 1


