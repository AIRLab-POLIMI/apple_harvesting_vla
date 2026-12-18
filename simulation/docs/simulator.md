# What is in the simulator

A visual tour of the scenes, the cameras, one episode, the fruit, the scene
layouts, what a recorded row contains, and the real-time chunking the policies
run under. For how to *run* the pipeline see [usage.md](usage.md); for scene
presets and the JSON schema see [scenes.md](scenes.md).

---

## The scenes

![The two scenes](img/scenes.png)

Two environments share the same robot: an **AgileX Piper** arm on a **Scout**
base, carrying the basket it fills.

| preset | gym id | what it is |
|---|---|---|
| `hedge_v1` | `Lerobot-Piper-Apple-Picking-HedgeV1` | **the scene the dataset uses.** A dense hedge with dataset-faithful lighting, materials and stem physics |
| `hedge_v2` | `Lerobot-Piper-Apple-Picking-HedgeV2` | a real-oriented graphical profile: green leaf materials, glossy apples, aimed soft key lighting and randomized white/saturated-colour backgrounds; separate from the V1 appearance |

Pick one with `--scene` (the collector takes `hedge_v1` or `hedge_v2`). The
figure above was rendered with:

```bash
python scripts/rendering/render_scene.py --capture_doc_view --headless \
    --scene hedge_v1 --seed 7 --min_apples 4 --max_apples 5 --natural_ground \
    --doc_eye=-1.55,-1.80,1.35 --doc_target=0.42,0.00,0.34 --doc_focal 20 \
    --resolution 1600x1000 --output_dir outputs/rendering/fig_hedge_v1
```

`--natural_ground` matters for a figure. Without it, `reset_ground_color`
repaints the backdrop from a vivid palette on every reset, so the same scene
photographs a different colour each run. That is deliberate domain
randomisation for training, and noise in a picture.

---

## The cameras

![The three cameras](img/cameras.png)

**`front` and `ego` are the two streams that go into the dataset**, at
640×360, the resolution the policy is given. `front` is fixed to the base and
sees the whole hedge; `ego` rides on the wrist and sees what the gripper is
about to do (above it is at the start pose, so it is looking at leaves; the
next figure follows it through a pick).

`right` is not a third stream: it is the other mount for the fixed camera, a
Scout base right-side mount, selected with `--aux_cam right`. Curated scenes
carry their own choice in the scene JSON.

```bash
python scripts/rendering/render_scene.py --capture_policy_views --headless \
    --scene hedge_v1 --seed 7 --aux_cam front --natural_ground \
    --output_dir outputs/rendering/fig_cam_front
```

---

## One episode, end to end

The arm reaches into the hedge, closes on an apple, pulls it off its stem,
carries it to the basket and returns. It repeats that until the scene is clear
or something goes wrong, and the episode is kept only if every apple reached
the basket.

![One pick, both cameras](img/pick.png)

The moments above are read off the gripper signal, not chosen by eye: the
wrist camera is open at the approach, closed on the fruit from `close` onward,
and open again over the basket.

Detachment is physical, not scripted: each apple hangs on a compliant D6 stem
that breaks at **30 N** of vertical force, so the arm has to actually pull.

---

## The fruit

![The apples](img/apples.png)

Five USD variants of the red apple, each with its own texture, drawn at random
per apple per episode, at a scale between **0.70 and 0.90**. The crops on the
left are cut from the front camera with the dataset's own bounding boxes.

The asset is a **spheroid, not a sphere**: 44.6 × 43.7 × 52.4 mm of semi-axis
at scale 1, so taller than it is wide. That matters more than it sounds:
a single scalar radius is wrong in both directions at once: with the nominal
50 mm a "touching" row sits 12–14 mm apart while a stack of two overlaps. Anything that places, measures or aims at fruit works from the
measured semi-axes; see `piper_harvest_lab.cluster_layout`.

---

## Scene layouts

Most episodes place the apples at random inside the reachable volume. A
configurable share instead draws one of seventeen deliberate **special
layouts**, because a random draw almost never produces the arrangement that
makes the task hard: fruit close enough together that the gripper has to thread
a finger into the gap between them.

![The seventeen special layouts](img/layouts.png)

The percentage under each name is measured: the share of apples in that layout
that have a neighbour close enough to require the gap-threading manoeuvre,
within 25 mm of skin and 40 mm of depth, which are the collector's own
trigger thresholds. **A plain random scene scores 12%.** The layouts in black
buy contact; the ones in grey are, for this purpose, ordinary scenes with a
name.

### How the frequency is set

Two knobs, and they answer different questions.

`--tune special_config_prob` decides **how often** an episode leaves the random
draw. It is not a difficulty dial: a layout can score *below* the random
baseline, so raising the probability alone can add dilution as well as contact.

The **weights** in `weighted_configs` decide **what you get** when it does
fire, and they follow two measurements:

- **contact content**: the percentages in the figure, which is the reason to
  draw a special layout instead of a random scene at all;
- **shape variety**: how many genuinely different arrangements the layout can
  produce. A layout that always makes the same shape saturates: after a handful
  of draws, more of them add nothing. `touching_line` scores 24, `l_shape` 21,
  `horizontal_line` 11: a row is a row.

Where the two disagree, contact decides the weight and variety caps it. And
where a layout scores low on *both*, the answer is to fix the layout rather than
to draw it less. `horizontal_line` and `vertical_stack` draw each gap separately
for that reason: spreading the apples across the whole volume in one draw gives
either 2.5 mm of skin gap or 107 mm and nothing in between, while the regime
that decides the manoeuvre, where the finger only just fits, is exactly in
between. Drawing gap by gap covers 11–77 mm.

With these weights the special mix scores **45%** against the random 12%.

---

## What a recorded row contains

LeRobot v3 format. Per frame:

| column | shape | what it is |
|---|---|---|
| `observation.state` | 8 | `joint_1..6`, `gripper.pos`, `gripper.tau` |
| `action` | 7 | the commanded `joint_1..6` and gripper |
| `observation.images.front` | image | the fixed camera |
| `observation.images.ego` | image | the wrist camera |
| `apple_bbox`, `apple_bbox_ego` | 5×5 | per apple: visible flag plus a normalised box |
| `target_idx` | 1 | which apple this pick is aimed at |

> **The joint columns are not in degrees.** They are normalised to
> `[-100, 100]` per joint over that joint's own limits, with the arm's sign
> convention applied and a clamp, which is what puts the exact `-100.00` and
> `+100.00` values in the data. Reading them as degrees produces plausible,
> wrong answers. `piper_harvest_lab.joint_mapping` performs the conversion.

An EE-space variant is produced from the joint dataset by
`scripts/convert_joint_to_ee.py`. Use `--rot ref_rpy` or `--rot rot6d`, not the
plain `rpy`: the wrist works with its pitch pinned near 90°, which is exactly
where an Euler decomposition stops being unique, and a plain-`rpy` conversion
contains frames where roll and yaw jump by 360° while the wrist itself barely
moves.

The converter writes `meta/stats.json` in float64 and recomputes the per-episode
statistics in `meta/episodes` for the EE features. A dataset with float32 means
or joint-space episode stats for the EE features must be
re-converted, or at least run through
`scripts/dataset/override_norm_stats.py <dataset> --recompute-float64` before
training.

---

## Real-time chunking

The policies emit a **chunk** of future actions rather than one action at a
time. The next chunk is computed while the current one is still executing, so
it always arrives late, and a chunk that ignores what has already been
committed produces a step at the seam.

![Real-time chunking](img/rtc.png)

Real-time chunking makes the incoming chunk agree with the part of the previous
one already executed, over the overlap window. Two implementations are
available: the LeRobot fork's guidance, which steers the diffusion
denoiser through its Jacobian, and a QP formulation
(`scripts/qp_rtc/`) that solves for the correction directly. `eval_policy.py`
can run either, or none.

---

## Where to look next

| | |
|---|---|
| [installation.md](installation.md) | environments, Isaac Lab, cuRobo |
| [usage.md](usage.md) | the commands, end to end |
| [scenes.md](scenes.md) | presets, the scene JSON schema, batteries |
| [api_spec.md](api_spec.md) | the options of the entry points |
| `scripts/collect/AUTOCOLLECT_GUIDE.md` | the autonomous collector in detail |
