#!/usr/bin/env python3
"""Summarise one collection run from its --diag log.

A production run has no paired twin to compare against, so the questions it has to
answer are internal: what fraction of fruit came off, where the failures cluster, and
how often each mechanism fires, next to the reference rate printed for it.

Ranking is by apples, never by episode success: the full-success rate swings widely
between identical repetitions, so a per-episode rate is not a stable statistic.
"""
import re
import sys
from collections import Counter
from pathlib import Path

OUT = re.compile(
    r"\[EP (\d+)\] OUTCOME bucketed=(\d+)/(\d+) (?:left_on_tree=(\d+) )?picks=(\d+) "
    r"fallen_unpicked=\[([^\]]*)\] lost_picks=(\d+) abort=(\S+?) ")


def main(path):
    txt = Path(path).read_text(errors="ignore")
    eps = [(int(a), int(b), int(c), int(d or 0), int(e), f, int(g), h)
           for a, b, c, d, e, f, g, h in OUT.findall(txt)]
    if not eps:
        sys.exit("no episode in the log")

    got = sum(b for _, b, _, _, _, _, _, _ in eps)
    tot = sum(c for _, _, c, _, _, _, _, _ in eps)
    full = sum(1 for _, b, c, _, _, _, _, _ in eps if b == c)
    print(f"{Path(path).stem}: {len(eps)} episodes\n")
    print(f"  apples harvested  {got}/{tot} = {100 * got / tot:.1f}%")
    print(f"  full episodes     {full}/{len(eps)} = {100 * full / len(eps):.1f}%")

    # Where the losses go. A fallen apple is one the arm knocked off without picking it
    # (detached, never a target, not in the basket), so it is counted apart from a lost
    # pick, which the gripper closed on but did not bring to the basket.
    fallen = sum(len([x for x in f.split(",") if x.strip()])
                 for _, _, _, _, _, f, _, _ in eps)
    lost = sum(g for _, _, _, _, _, _, g, _ in eps)
    left = sum(d for _, _, _, d, _, _, _, _ in eps)
    if left:
        print(f"\n  left on the tree  {left}   (deliberate: truncated episodes)")
    print(f"\n  apples lost       {tot - got}")
    print(f"    fell off the tree    {fallen}")
    print(f"    grasp failed         {lost}")
    print(f"    never attempted      {tot - got - fallen - lost}")

    ab = Counter(h for _, _, _, _, _, _, _, h in eps if h != "None")
    print(f"\n  episodes aborted    {sum(ab.values())}")
    for k, n in ab.most_common():
        print(f"    {n:4d}  {k}")

    # How often each collector mechanism fired in this run, counted from its log line.
    print("\n  mechanisms:")
    for label, pat in (
        ("order bypass", r"top_down_fallback"),
        ("blind-camera opening", r"vote\): NONE"),
        ("gate rejections", r"gate FAIL"),
        ("retreat shortened", r"RETREAT shortened"),
        ("angled descent failed", r"plan TUG_BACK.*plan_failed"),
        ("clear-side", r"via [-+]?\d+mm lateral"),
        ("stalls (py-spy)", r"\[watchdog"),
    ):
        print(f"    {label:26s} {len(re.findall(pat, txt)):5d}")

    worst = sorted(((b - c, a, b, c, h) for a, b, c, _, _, _, _, h in eps))[:8]
    print("\n  worst episodes:")
    for d, a, b, c, g in worst:
        if d == 0:
            break
        print(f"    EP{a:<4d} {b}/{c}   {g if g != 'None' else ''}")


if __name__ == "__main__":
    # argparse rather than sys.argv, so --help answers instead of trying to open
    # "--help" as a log file.
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="the collector's --diag log")
    main(ap.parse_args().log)
