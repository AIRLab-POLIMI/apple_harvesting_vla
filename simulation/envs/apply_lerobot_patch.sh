#!/usr/bin/env bash
# Install the versioned 7-DOF hardware overlay into the lerobot 0.4.0 wheel.
#
# lerobot==0.4.0 does not ship these modules; teleop recording (record_dataset.py,
# dagger_collect.py) imports lerobot.teleoperators.so101_leader_7dof,
# lerobot.robots.so101_follower_7dof, and lerobot.robots.piper_7dof, which live
# in vendor_patch/lerobot_site/. That tree also carries the small edits made to
# a handful of stock lerobot files (robots/utils.py, teleoperators/utils.py,
# rl/eval_policy.py, and four scripts/lerobot_*.py entry points) that wire the
# new so101_leader_7dof / so101_follower_7dof types into lerobot's device
# factories and CLIs. Every source, upstream base, and installed target hash is
# checked against vendor_patch/lerobot-0.4.0-overlay.tsv before anything is
# overwritten. Reapplying an already verified overlay is supported.
#
# Usage: bash envs/apply_lerobot_patch.sh <CONDA_ENV_PREFIX>
#
# Exit codes (the caller must tell these two apart):
#   0  overlay installed and verified
#   3  NOT APPLICABLE: this env has no lerobot, or not the release the overlay
#      targets. Nothing was touched. Simulation, collection and evaluation never
#      import these modules, so an installer may skip the step and carry on.
#   1  BROKEN: the overlay itself, or the installed tree, is not what it claims.
#      Never skip this one: the vendored files and the manifest disagree.
set -euo pipefail

# The exact LeRobot release this overlay was diffed against. Other releases move
# the device modules around (0.4.4 renamed so101_follower -> so_follower, among
# others), so the overlay cannot be applied to them.
OVERLAY_LEROBOT_VERSION="0.4.0"
EXIT_NOT_APPLICABLE=3

ENV_PREFIX="${1:?usage: apply_lerobot_patch.sh <conda env prefix>}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
PY="$ENV_PREFIX/bin/python"
OVERLAY_ROOT="$REPO_ROOT/vendor_patch/lerobot_site"
MANIFEST="$REPO_ROOT/vendor_patch/lerobot-0.4.0-overlay.tsv"

if [ ! -x "$PY" ]; then
  echo "ERROR: target interpreter not found: $PY" >&2
  exit 1
fi
if [ ! -f "$MANIFEST" ]; then
  echo "ERROR: overlay manifest not found: $MANIFEST" >&2
  exit 1
fi

# Three lines out: status, version, package root. The status decides whether a
# non-zero exit means "skip me" or "something is wrong".
mapfile -t RUNTIME_INFO < <("$PY" - "$OVERLAY_LEROBOT_VERSION" <<'PY'
import sys
from importlib import metadata
from pathlib import Path


def report(status, version="", root=""):
    print(status)
    print(version)
    print(root)
    raise SystemExit(0)


wanted = sys.argv[1]
try:
    dist = metadata.distribution("lerobot")
except metadata.PackageNotFoundError:
    report("absent")
if dist.version != wanted:
    report("other-version", dist.version)
expected = Path(dist.locate_file("lerobot")).resolve()
import lerobot

package_file = getattr(lerobot, "__file__", None)
if not package_file:
    report("mixed-tree", dist.version, "loaded lerobot has no __file__")
actual = Path(package_file).resolve().parent
package_paths = [Path(path).resolve() for path in getattr(lerobot, "__path__", ())]
if actual != expected or package_paths != [expected]:
    report("mixed-tree", dist.version, f"{actual} / {package_paths} != {expected}")
report("ok", dist.version, str(expected))
PY
) || { echo "ERROR: could not run $PY to probe the installed lerobot" >&2; exit 1; }

STATUS="${RUNTIME_INFO[0]:-}"
VERSION="${RUNTIME_INFO[1]:-}"
SITE="${RUNTIME_INFO[2]:-}"
case "$STATUS" in
  ok) ;;
  absent)
    echo "NOT APPLICABLE: no lerobot installed in $ENV_PREFIX; the 7-DOF overlay is teleop-hardware only." >&2
    exit "$EXIT_NOT_APPLICABLE"
    ;;
  other-version)
    echo "NOT APPLICABLE: the 7-DOF overlay targets lerobot==$OVERLAY_LEROBOT_VERSION, this env has $VERSION." >&2
    echo "  Nothing was changed. The overlay only matters for teleop with --leader_type 7dof." >&2
    exit "$EXIT_NOT_APPLICABLE"
    ;;
  mixed-tree)
    echo "ERROR: the installed lerobot tree is not a single clean package root: $SITE" >&2
    exit 1
    ;;
  *)
    echo "ERROR: could not resolve the installed lerobot package (status: ${STATUS:-<empty>})" >&2
    exit 1
    ;;
esac
if [ -z "$SITE" ]; then
  echo "ERROR: could not resolve the installed lerobot package root" >&2
  exit 1
fi
echo "Verifying lerobot $VERSION hardware overlay at: $SITE"

while IFS=$'\t' read -r kind upstream_sha overlay_sha relative_path; do
  [ -z "$kind" ] && continue
  [[ "$kind" == \#* ]] && continue
  if [ "$kind" != "new" ] && [ "$kind" != "modified" ]; then
    echo "ERROR: invalid overlay kind '$kind' for $relative_path" >&2
    exit 1
  fi
  if [[ "$relative_path" = /* ]] || [[ "/$relative_path/" == *"/../"* ]]; then
    echo "ERROR: unsafe overlay path: $relative_path" >&2
    exit 1
  fi

  source_file="$OVERLAY_ROOT/$relative_path"
  target_file="$SITE/$relative_path"
  if [ ! -f "$source_file" ]; then
    echo "ERROR: overlay source missing: $source_file" >&2
    exit 1
  fi
  actual_overlay_sha=$(sha256sum "$source_file" | cut -d' ' -f1)
  if [ "$actual_overlay_sha" != "$overlay_sha" ]; then
    echo "ERROR: overlay source hash mismatch for $relative_path" >&2
    echo "  expected: $overlay_sha" >&2
    echo "  actual:   $actual_overlay_sha" >&2
    exit 1
  fi

  if [ -f "$target_file" ]; then
    actual_target_sha=$(sha256sum "$target_file" | cut -d' ' -f1)
    if [ "$actual_target_sha" != "$overlay_sha" ] && \
       { [ "$kind" != "modified" ] || [ "$actual_target_sha" != "$upstream_sha" ]; }; then
      echo "ERROR: installed target is neither pristine 0.4.0 nor this overlay: $relative_path" >&2
      echo "  pristine: $upstream_sha" >&2
      echo "  overlay:  $overlay_sha" >&2
      echo "  actual:   $actual_target_sha" >&2
      exit 1
    fi
  elif [ "$kind" = "modified" ]; then
    echo "ERROR: stock lerobot 0.4.0 target is missing: $target_file" >&2
    exit 1
  fi
done < "$MANIFEST"

while IFS=$'\t' read -r kind upstream_sha overlay_sha relative_path; do
  [ -z "$kind" ] && continue
  [[ "$kind" == \#* ]] && continue
  install -D -m 0644 "$OVERLAY_ROOT/$relative_path" "$SITE/$relative_path"
done < "$MANIFEST"

while IFS=$'\t' read -r kind upstream_sha overlay_sha relative_path; do
  [ -z "$kind" ] && continue
  [[ "$kind" == \#* ]] && continue
  actual_target_sha=$(sha256sum "$SITE/$relative_path" | cut -d' ' -f1)
  if [ "$actual_target_sha" != "$overlay_sha" ]; then
    echo "ERROR: installed overlay verification failed for $relative_path" >&2
    exit 1
  fi
done < "$MANIFEST"

"$PY" -c "
from importlib import metadata
from pathlib import Path
import sys
from lerobot.teleoperators.so101_leader_7dof import SO101Leader7dof
from lerobot.robots.so101_follower_7dof import SO101Follower7dof
from lerobot.robots.piper_7dof import Piper_7dof
root = Path(metadata.distribution('lerobot').locate_file('lerobot')).resolve()
bad = []
for name, module in sorted(sys.modules.items()):
    if name != 'lerobot' and not name.startswith('lerobot.'):
        continue
    module_file = getattr(module, '__file__', None)
    if not module_file:
        namespace_paths = [Path(path).resolve() for path in getattr(module, '__path__', ())]
        try:
            for path in namespace_paths:
                path.relative_to(root)
        except ValueError:
            bad.append(f'{name}=<no __file__; paths={namespace_paths}>')
            continue
        if namespace_paths:
            continue
        bad.append(f'{name}=<no __file__; paths=[]>')
        continue
    try:
        Path(module_file).resolve().relative_to(root)
    except ValueError:
        bad.append(f'{name}={module_file}')
if bad:
    raise RuntimeError('mixed lerobot module roots: ' + ', '.join(bad))
" \
  && echo "lerobot 0.4.0 7-DOF overlay applied and verified OK" \
  || { echo "ERROR: patch verification failed"; exit 1; }
