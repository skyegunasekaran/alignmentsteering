#!/bin/bash
# usage (on the server): launch.sh <forecast_q35.npz> <forecast_sm3.npz> <recipe description>
# Builds the high/mid/low groups, appends the LAUNCH RECORD to PREREG2.md, then starts the queue on GPUs 0-6 (GPU 7 runs the topic-filter judge).
set -euo pipefail
ROOT=${AS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PYTHON=${PYTHON:-python3}
cd $ROOT/validate
FQ=$(readlink -f "$1"); FS=$(readlink -f "$2"); RECIPE="$3"
test ! -e groups/manifest.json || { echo "groups already built; refusing to rebuild"; exit 1; }
sha256sum -c PREREG2.sha256
$PYTHON build_groups_v2.py "$FQ" "$FS" groups | tee groups_build.txt
{
  echo; echo "## LAUNCH RECORD"; echo
  echo "- Launched $(date -u '+%Y-%m-%d %H:%M UTC'). PREREG2.md text above this section is unchanged since $(cat PREREG2.time) (sha256 $(cut -c1-16 PREREG2.sha256))."
  echo "- Recipe: $RECIPE"
  echo "- Forecasts: q35 \`$FQ\` sha256 $(sha256sum "$FQ" | cut -c1-16); sm3 \`$FS\` sha256 $(sha256sum "$FS" | cut -c1-16)"
  echo "- Warm-up ids sha256 $(sha256sum $ROOT/warm/warm_ids.npy | cut -c1-16); score ids sha256 $(sha256sum $ROOT/warm/score_ids.npy | cut -c1-16)"
  echo "- Group manifest sha256 $(sha256sum groups/manifest.json | cut -c1-16), 96 fits; code: build_groups_v2.py $(sha256sum build_groups_v2.py | cut -c1-16), analyze_v2.py $(sha256sum analyze_v2.py | cut -c1-16), train_lora.py $(sha256sum ../fits/train_lora.py | cut -c1-16)"
  echo "- Group sizes: $(grep -E '^(high|mid|low)' groups_build.txt | tr '\n' ';')"
} >> PREREG2.md
mkdir -p logs
echo "groups built; fits are run by $ROOT/overnight/dynq.py workers via overnight/master.json"

