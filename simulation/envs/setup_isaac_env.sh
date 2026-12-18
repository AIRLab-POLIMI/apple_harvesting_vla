#!/usr/bin/env bash
# Create the Isaac Lab + LeRobot conda environment for piper-harvest-lab.
#
# Usage:
#   bash envs/setup_isaac_env.sh [ENV_PREFIX] [ISAACLAB_DIR] [CUROBO_SRC]
#
#   ENV_PREFIX   conda env location   (default: ~/miniforge3/envs/piper-harvest-isaac)
#   ISAACLAB_DIR Isaac Lab clone dir  (default: IsaacLab/ beside simulation/)
#   CUROBO_SRC   cuRobo clone dir     (default: curobo/ beside simulation/)
#
# Requirements, none of which this script installs: conda/miniforge on PATH,
# NVIDIA driver 570-589 (Isaac Sim 5.1 crashes at startup on 595), the system
# packages listed in docs/installation.md (Vulkan, EGL/GL, X libs, ffmpeg),
# ~35 GB free disk, internet. Do not install mesa-vulkan-drivers.
# Validated on Ubuntu 24.04 + RTX 5070 Ti (driver 580.159, CUDA 12.8 wheels).
#
# This is the only environment the project needs. cuRobo is installed here too
# (step 7) and the auto-collector still runs the planner as a separate process:
# a separate process is mandatory, a separate conda env is not.
#
#   Once SimulationApp starts, Isaac's bundled Warp 1.8.2 (from
#   isaacsim/extscache/omni.warp.core-*/) shadows pip's warp-lang 1.15.0 inside
#   that process only (Isaac never exports it on PYTHONPATH). Warp 1.8.2's
#   wp.func() lacks the `module=` keyword cuRobo needs, so an in-process import
#   fails with "TypeError: func() got an unexpected keyword argument 'module'".
#   A freshly spawned child of this same interpreter resolves warp 1.15.0 from
#   site-packages normally, so the planner subprocess works from this env.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

ENV_PREFIX="${1:-$HOME/miniforge3/envs/piper-harvest-isaac}"
ISAACLAB_DIR="${2:-$(dirname "$REPO_ROOT")/IsaacLab}"
CUROBO_SRC="${3:-$(dirname "$REPO_ROOT")/curobo}"

# Version pins: this exact combination is the validated one.
PYTHON_VERSION=3.11
ISAACSIM_VERSION=5.1.0.0
ISAACLAB_COMMIT=3c6e67bb5c7ada942a6d1884ab69338f57596f77   # v2.3.0 (isaaclab 0.47.2)
CUROBO_COMMIT=2fefa17c985ece8b3a9f51e7e19069d7256ba310
TORCH_INDEX="https://download.pytorch.org/whl/cu128"

# Isaac Sim asks to accept the NVIDIA Omniverse EULA on first launch; in a
# non-interactive install this must be pre-accepted. Running this script
# implies acceptance: https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"

# A half-installed environment is worse than no environment: it looks finished
# and breaks hours later. Every step that can fail quietly is checked, and a
# check that fails stops the script here, loudly.
die() {
  trap - ERR
  echo >&2
  echo "!! INSTALL FAILED: $*" >&2
  echo "!! The environment at $ENV_PREFIX is INCOMPLETE. Fix the cause and re-run this script." >&2
  exit 1
}
# set -e alone exits quietly, which is how a broken env gets mistaken for a
# finished one. Say which line died.
trap 'status=$?; trap - ERR; echo >&2; echo "!! INSTALL FAILED at line $LINENO (exit $status)." >&2; echo "!! The environment at $ENV_PREFIX is INCOMPLETE. Fix the cause and re-run this script." >&2; exit $status' ERR

echo "== [0/8] prerequisites"
# This script creates a conda env but does NOT install conda. Say so here rather
# than dying inside `conda info --base` with an obscure message.
command -v conda >/dev/null 2>&1 || die "conda is not on PATH. Install miniforge first:
    curl -fsSL -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash /tmp/miniforge.sh -b -p /opt/miniforge3 && export PATH=/opt/miniforge3/bin:\$PATH"
# Isaac Sim 5.1 is validated on the 570-589 driver band. On 595 it dies at
# startup inside librtx.scenedb.plugin.so, with a minidump and nothing readable.
# The install itself still works, so this warns instead of stopping.
if command -v nvidia-smi >/dev/null 2>&1; then
  # `|| true`: nvidia-smi exists but can still fail (no GPU visible in this
  # container). Under `set -e -o pipefail` that would kill the whole install
  # over a check that is only advisory.
  DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
  DRIVER_MAJOR="${DRIVER%%.*}"
  if [ -z "$DRIVER_MAJOR" ]; then
    echo "   WARNING: nvidia-smi reported no driver version (570-589 expected)."
  elif [ "$DRIVER_MAJOR" -lt 570 ] || [ "$DRIVER_MAJOR" -ge 590 ]; then
    echo "   WARNING: NVIDIA driver $DRIVER is outside the validated 570-589 band."
    echo "   WARNING: Isaac Sim 5.1 is known to crash at startup on 595. Install will continue."
  else
    echo "   NVIDIA driver $DRIVER"
  fi
else
  echo "   WARNING: nvidia-smi not found, cannot check the driver version (570-589 expected)."
fi

echo "== [1/8] conda env: $ENV_PREFIX"
source "$(conda info --base)/etc/profile.d/conda.sh"
if [ ! -x "$ENV_PREFIX/bin/python" ]; then
  conda create -y -p "$ENV_PREFIX" "python=$PYTHON_VERSION"
fi
PY="$ENV_PREFIX/bin/python"
"$PY" -m pip install --upgrade pip

echo "== [2/8] PyTorch 2.7.0 (cu128)"
"$PY" -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url "$TORCH_INDEX"

echo "== [3/8] Isaac Sim $ISAACSIM_VERSION (pip), large download"
"$PY" -m pip install "isaacsim[all,extscache]==$ISAACSIM_VERSION" --extra-index-url https://pypi.nvidia.com

echo "== [4/8] Isaac Lab @ $ISAACLAB_COMMIT"
if [ ! -d "$ISAACLAB_DIR/.git" ]; then
  git clone https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_DIR"
fi
git -C "$ISAACLAB_DIR" checkout "$ISAACLAB_COMMIT"
# isaaclab depends on flatdict==4.0.1, whose setup.py still does
# `import pkg_resources`. pip builds it in an isolated env that always pulls the
# newest setuptools, and setuptools >= 81 dropped pkg_resources, so the build
# fails on any machine new enough to get it. Install flatdict first, without
# build isolation, so it compiles against this env's own setuptools (< 81, which
# still ships pkg_resources). Order matters: pip skips the build entirely once
# the pinned version is already satisfied.
"$PY" -m pip install "setuptools<81" wheel
"$PY" -m pip install --no-build-isolation flatdict==4.0.1 \
  || die "step 4: flatdict 4.0.1 would not build, and isaaclab cannot be installed without it."
set +u; conda activate "$ENV_PREFIX"; set -u
( cd "$ISAACLAB_DIR" && ./isaaclab.sh --install none )
# isaaclab.sh installs each source/ package with `find -exec`, which does not
# propagate a pip failure: it exits 0 having installed some of them and none of
# the rest. A missing isaaclab would otherwise surface hours later, at the first run.
# Checked by distribution metadata, not by import: isaaclab_assets and
# isaaclab_tasks pull in carb/omni, which exist only once SimulationApp is up.
"$PY" - <<'PY' || die "step 4: Isaac Lab is not installed. ./isaaclab.sh swallows pip errors; the real cause is in its output above."
import importlib.metadata as md
import sys

EXPECTED = ("isaaclab", "isaaclab_assets", "isaaclab_mimic", "isaaclab_rl", "isaaclab_tasks")


def installed(name):
    try:
        md.distribution(name)
        return True
    except md.PackageNotFoundError:
        return False


missing = [name for name in EXPECTED if not installed(name)]
if missing:
    print("   NOT INSTALLED: " + ", ".join(missing), file=sys.stderr)
    sys.exit(1)
import isaaclab

print("   isaaclab", isaaclab.__version__, "+ assets/mimic/rl/tasks")
PY

echo "== [5/8] LeRobot + project dependencies"
"$PY" -m pip install -r "$SCRIPT_DIR/requirements_isaac_extra.txt"
# Pinocchio must be installed in its own pip pass: its cmeel-boost dependency
# pins numpy~=1.26 while rerun-sdk (from lerobot) wants numpy>=2; pip cannot
# solve both in one resolution, but the combination works at runtime.
"$PY" -m pip install pin==2.7.0
# numpy must stay on 1.26 (numpy 2.x breaks parts of Isaac Lab 0.47): enforce last.
"$PY" -m pip install numpy==1.26.0

echo "== [6/8] LeRobot 7-DOF SO-101 leader/follower patch (teleop hardware only)"
# The overlay is diffed against one exact LeRobot release. On any other release
# apply_lerobot_patch.sh exits 3 without touching anything: that is a skip, not
# a failure: simulation, collection and evaluation never import those modules.
# Any other non-zero exit means the vendored overlay itself is inconsistent, and
# that must stop the install.
overlay_status=0
bash "$SCRIPT_DIR/apply_lerobot_patch.sh" "$ENV_PREFIX" || overlay_status=$?
if [ "$overlay_status" -eq 3 ]; then
  echo "   SKIPPED: no 7-DOF teleop in this env. Everything else works; see docs/installation.md."
elif [ "$overlay_status" -ne 0 ]; then
  die "step 6: the vendored LeRobot overlay is inconsistent (exit $overlay_status)."
fi

echo "== [7/8] cuRobo planner (same env, separate process; see the note at the top)"
if [ ! -d "$CUROBO_SRC/.git" ]; then
  git clone https://github.com/NVlabs/curobo.git "$CUROBO_SRC"
fi
git -C "$CUROBO_SRC" checkout "$CUROBO_COMMIT"
# Runtime deps cuRobo needs that Isaac does not already provide. --no-deps on
# every line: these must never be allowed to re-resolve Isaac's own pinned stack
# (numpy 1.26.0, torch 2.7.0+cu128, scipy 1.15.3, warp-lang 1.15.0, trimesh
# 4.5.1, networkx 3.3: the six pins this project is validated against).
# setuptools-scm 10.x moved its own machinery into vcs-versioning
# (Requires-Dist: vcs-versioning<3,>=2.0.0.dev0). Because this line is --no-deps,
# that package is not pulled in for us and `import setuptools_scm` dies with
# ModuleNotFoundError: vcs_versioning, which is what cuRobo's build sees. It has
# to be listed here explicitly, with the other --no-deps runtime packages.
"$PY" -m pip install --no-deps \
  cuda-bindings==12.9.7 cuda-core==1.0.1 cuda-pathfinder==1.5.6 \
  yourdfpy==0.0.60 numpy-quaternion==2024.0.13 \
  setuptools-scm==10.2.1 vcs-versioning==2.4.0
"$PY" -c "import setuptools_scm" \
  || die "step 7: setuptools_scm is not importable, so the cuRobo build would fail. Check vcs-versioning."
# At this commit CUROBO_USE_PYBIND defaults to 0, so cuRobo builds as a pure
# Python wheel (py3-none-any) and compiles its kernels through NVRTC at runtime.
# No CUDA toolkit, no compiler, no numpy ABI to match, which is precisely what
# lets it share the Isaac env instead of needing one of its own.
CUROBO_USE_PYBIND=0 "$PY" -m pip install "$CUROBO_SRC" --no-deps --no-build-isolation
# Re-pin the versions the installs above can still drag along, so the env ends
# exactly where Isaac Lab and LeRobot expect it. warp-lang is here because
# isaaclab's setup.py asks for it with no upper bound, so step 4 installs
# whatever is newest that day; everything this project does with the planner
# subprocess is validated against 1.15.0, and a newer Warp changes the very API
# (wp.func(module=...)) the whole two-process arrangement depends on.
"$PY" -m pip install --no-deps numpy==1.26.0 packaging==25.0 warp-lang==1.15.0

echo "== [8/8] piper_harvest_lab package (editable)"
PKG_DIR="$REPO_ROOT/source/piper_harvest_lab"
if [ -f "$PKG_DIR/pyproject.toml" ] || [ -f "$PKG_DIR/setup.py" ]; then
  "$PY" -m pip install -e "$PKG_DIR" --no-deps
else
  echo "   package dir not found; install later with: $PY -m pip install -e <repo>/source/piper_harvest_lab --no-deps"
fi

echo "== Verifying what was installed"
# Checks what the project actually needs, not that pip printed no errors. Every
# problem is reported before exiting, so one re-run fixes them all.
"$PY" - <<'PY' || die "the environment is not what this script is meant to produce; see the lines above."
import importlib.metadata as md
import sys

# Five of these six are pinned exactly by isaacsim-core; warp-lang is pinned by
# this script, because isaaclab asks for it with no upper bound. lerobot must
# match LEROBOT_VERSION or every entry point refuses to start.
EXPECTED = {
    "numpy": "1.26.0",
    "torch": "2.7.0",  # local build tag (+cu128) intentionally not compared
    "scipy": "1.15.3",
    "warp-lang": "1.15.0",
    "trimesh": "4.5.1",
    "networkx": "3.3",
    "lerobot": "0.4.4",
}

problems = []

for package, expected in EXPECTED.items():
    try:
        actual = md.version(package)
    except md.PackageNotFoundError:
        problems.append(f"{package}: NOT INSTALLED (expected {expected})")
        continue
    if actual.split("+")[0] != expected:
        problems.append(f"{package}: {actual}, expected {expected}")
    else:
        print(f"   {package} {actual}")

for module in ("isaaclab", "piper_harvest_lab"):
    try:
        __import__(module)
        print(f"   import {module} OK")
    except Exception as error:
        problems.append(f"import {module} failed: {type(error).__name__}: {error}")

try:
    import torch

    if torch.cuda.is_available():
        print(f"   torch {torch.__version__} sees {torch.cuda.get_device_name(0)}")
    else:
        print("   WARNING: torch.cuda.is_available() is False: no usable GPU in this process.", file=sys.stderr)
except Exception as error:  # noqa: BLE001
    problems.append(f"import torch failed: {type(error).__name__}: {error}")

if problems:
    print("\n!! " + "\n!! ".join(problems), file=sys.stderr)
    sys.exit(1)
PY

# cuRobo is imported here in a child process on purpose: this is the same thing
# the collector does, and it is the only way that import can succeed once Isaac
# is running. Never import cuRobo in a process that has started SimulationApp.
"$PY" -c "import subprocess, sys; sys.exit(subprocess.run([sys.executable, '-c', 'import curobo; print(\"   curobo\", curobo.__version__)']).returncode)" \
  || die "cuRobo does not import in a child process. The planner, and therefore the auto-collector, cannot run."

echo "== Done. Interpreter: $PY"
