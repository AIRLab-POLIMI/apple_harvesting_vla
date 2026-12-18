"""Check the apples on their stems in the simulator: they settle, hold still, and break off under a growing pull.

    python scripts/check_stems.py --num_envs 4 --stem eval --headless --enable_cameras

Every environment gets the same three apples, plus a fourth inside the basket. After settling, the apples hang for 2 s
and their motion is printed; then one apple per environment (apple 1, 2, 3, 1, ...) is pushed sideways for one second,
to measure how far its stem lets it move, and pulled down by a force that grows every step until its stem breaks.
Every further episode stages the same apples on the same stems (broken ones too) and must give the same numbers.

After printing every number, the script fails if a pulled stem did not break, an apple that was not pulled left its
stem, the basket counted an apple other than the fourth, an episode gave numbers different from the first, or the
number of stem joints changed over the episodes. The sag, motion and give of the apples, and the break force, are for
a person to read.
"""
import argparse

from isaaclab.app import AppLauncher

from harvest import screen

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--stem", choices=("eval", "collection"), default="eval")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
screen.guard()

import isaaclab.sim as sim_utils
import torch
from isaaclab.envs import ManagerBasedEnv

from harvest import stems
from harvest.env import mdp
from harvest.env.cfg import HarvestEnvCfg

APPLES = ((0.45, -0.12, 0.30), (0.52, 0.00, 0.38), (0.58, 0.12, 0.25))     # roots relative to the arm root, upright
SCALES = (0.74, 0.80, 0.86, 0.80, 0.80)
STILL_STEPS = 60            # 2 s at 30 Hz
PULL_STEPS = 300
PUSH_N, PUSH_STEPS = 1.0, 30    # sideways push, far below the force that breaks a stem


def basket_centre(env) -> torch.Tensor:
    """Centre of each basket cavity, (N, 3) relative to the arm root: where the root of the fourth apple goes."""
    centres = []
    for env_path in env.scene.env_prim_paths:
        to_basket, low, high = mdp.basket(f"{env_path}/{mdp.BASKET}")
        to_world = torch.linalg.inv(to_basket)
        centres.append((low + high) / 2 @ to_world[:3, :3] + to_world[3, :3])
    return torch.stack(centres).to(env.device) - env.scene["robot"].data.root_link_pos_w


def episode(env, hold, pose, present, pulled, rate):
    """Stage, settle, watch the apples for 2 s, then pull until every pulled apple breaks off. Returns the numbers."""
    term, apples, n = mdp.stems_of(env), env.scene["apples"], env.num_envs
    ids = torch.arange(n, device=env.device)
    apples.set_external_force_and_torque(torch.zeros(n, mdp.APPLES, 3, device=env.device),
                                         torch.zeros(n, mdp.APPLES, 3, device=env.device), is_global=True)
    term.stage(ids, pose, present)
    staged_z = pose[:, :3, 2] + env.scene["robot"].data.root_link_pos_w[:, None, 2]
    for _ in range(stems.SAG_STEPS):
        screen.step(env, hold)
    settled = apples.data.object_link_pos_w[:, :3].clone()
    moved = torch.zeros(n, device=env.device)
    for _ in range(STILL_STEPS):
        obs, _ = screen.step(env, hold)
        moved = torch.maximum(moved, (apples.data.object_link_pos_w[:, :3] - settled).norm(dim=-1).max(dim=-1).values)
    result = {"sag_mm": 1000 * (staged_z - settled[..., 2]), "moved_mm": 1000 * moved,
              "basket": obs["apples"]["in_basket"]}
    push = torch.zeros(n, mdp.APPLES, 3, device=env.device)
    push[ids, pulled, 1] = PUSH_N
    apples.set_external_force_and_torque(push, torch.zeros_like(push), is_global=True)
    for _ in range(PUSH_STEPS):
        screen.step(env, hold)
    result["pushed_mm"] = 1000 * (apples.data.object_link_pos_w[ids, pulled] - settled[ids, pulled]).norm(dim=-1)
    apples.set_external_force_and_torque(torch.zeros_like(push), torch.zeros_like(push), is_global=True)
    for _ in range(PUSH_STEPS):
        screen.step(env, hold)
    broke = torch.full((n,), -1, device=env.device)
    drop_mm, force_n = torch.zeros(n, device=env.device), torch.zeros(n, device=env.device)
    for step in range(1, PULL_STEPS + 1):
        force = torch.zeros(n, mdp.APPLES, 3, device=env.device)
        force[ids, pulled, 2] = -rate * step * (broke < 0)
        apples.set_external_force_and_torque(force, torch.zeros_like(force), is_global=True)
        obs, _ = screen.step(env, hold)
        now = obs["apples"]["detached"][ids, pulled] & (broke < 0)
        drop = term.anchor[ids, pulled, 2] - term.sockets()[ids, pulled, 2]
        broke[now], drop_mm[now], force_n[now] = step, 1000 * drop[now], rate * step
        if (broke > 0).all():
            break
    others = obs["apples"]["detached"].clone()
    others[ids, pulled] = False
    return {**result, "step": broke, "drop_mm": drop_mm, "force_n": force_n, "others_held": ~others.any(dim=-1)}


def main():
    cfg = HarvestEnvCfg()
    cfg.scene.num_envs, cfg.sim.device = args.num_envs, args.device
    cfg.events.apples.params["scales"] = SCALES
    cfg.events.stems.params["stem"] = args.stem
    env = ManagerBasedEnv(cfg)
    env.reset()
    n, device, stem = env.num_envs, env.device, stems.STEMS[args.stem]
    hold = env.scene["robot"].data.default_joint_pos.clone()      # (N, 8): the arm stays home
    pose = torch.zeros(n, mdp.APPLES, 7, device=device)
    pose[:, :3, :3] = torch.tensor(APPLES, device=device)
    pose[:, 3, :3] = basket_centre(env)
    pose[..., 3] = 1.0
    present = torch.tensor([True, True, True, True, False], device=device).expand(n, -1)
    pulled = torch.arange(n, device=device) % 3
    rate = stem.along_stiffness * 1e-4      # N per step: the socket sinks about 0.1 mm per step
    stem_prims = lambda: len(sim_utils.find_matching_prim_paths(f"{env.scene.env_regex_ns}/Stem_.*"))
    before = stem_prims()
    print(f"CHECK stems {args.stem}  {n} envs  apples 1-3 at scales {SCALES[:3]}, apple 4 in the basket  "
          f"pull grows {rate:.2f} N per step")
    alone = [n if slot == 3 else 0 for slot in range(mdp.APPLES)]       # the basket holds only apple 4, in every env
    shown, failed = [], []      # printed numbers of each episode; failed criteria
    for number in (1, 2, 3):
        r = episode(env, hold, pose, present, pulled, rate)
        breaks = "  ".join(f"apple {int(p) + 1}: step {int(s)} drop {d:.2f} mm {f:.1f} N"
                           for p, s, d, f in zip(pulled, r["step"], r["drop_mm"].tolist(), r["force_n"].tolist()))
        mean = r["sag_mm"].mean(dim=0)
        sag = " ".join(f"{v:.2f}" for v in mean.tolist())
        shown.append(f"sag {sag} mm (apples 1-3; envs differ by up to {(r['sag_mm'] - mean).abs().max():.3f})"
                     f"  moved in 2 s {r['moved_mm'].max():.3f} mm"
                     f"  in basket {r['basket'].sum(dim=0).tolist()} of {n}\n"
                     f"          pushed sideways with {PUSH_N} N for {PUSH_STEPS / 30:.0f} s, the pulled apples move "
                     f"{' '.join(f'{v:.2f}' for v in r['pushed_mm'].tolist())} mm\n"
                     f"          breaks  {breaks}\n"
                     f"          the other apples held: {int(r['others_held'].sum())} of {n} envs")
        print(f"episode {number}  {shown[-1]}")
        failed += [f"episode {number}: {what}" for what, holds in (
            ("a pulled stem did not break", bool((r["step"] > 0).all())),
            ("an apple not pulled left its stem", bool(r["others_held"].all())),
            ("the basket did not count apple 4 alone", r["basket"].sum(dim=0).tolist() == alone)) if not holds]
    after = stem_prims()
    print(f"stems: {before} joints before the first episode, {after} after the last")
    view = env.scene["apples"].root_physx_view      # bodies by slot: apple 1 of every env, then apple 2, ...
    mass = view.get_masses().view(mdp.APPLES, n)[:3, 0].tolist()
    skin = view.get_material_properties().view(mdp.APPLES, n, -1, 3)[0, 0, 0].tolist()
    _, low, high = mdp.basket(f"{env.scene.env_prim_paths[0]}/{mdp.BASKET}")
    print(f"apples 1-3 weigh {' '.join(f'{m:.4f}' for m in mass)} kg; skin friction static, dynamic and restitution "
          f"{' '.join(f'{v:.2f}' for v in skin)}; basket cavity from {low.tolist()} to {high.tolist()} m")
    env.close()
    failed += [f"episode {k} showed other numbers than episode 1" for k, lines in enumerate(shown[1:], 2)
               if lines != shown[0]]
    if after != before:
        failed.append(f"the stems' joints went from {before} to {after}")
    assert not failed, "the stems failed the check: " + "; ".join(failed)


if __name__ == "__main__":
    screen.run(main, app)
