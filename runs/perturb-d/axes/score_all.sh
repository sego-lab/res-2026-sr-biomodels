#!/bin/bash
# Score every level of runs/perturb-d/axes/generation.json under the V5lex test on the level's own
# samples with truncation at the control's TAU_C (srcontrol.perturb_d_level_score score), and in
# perturb-c's form beside (score-ctrl).
set -u
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
for d in $($PY -c "import json;print(' '.join(l['dir'] for l in json.load(open('runs/perturb-d/axes/generation.json'))['levels']))"); do
  echo "== $d $(date -u +%FT%TZ)"
  $PY -m srcontrol.perturb_d_level_score score --level "$d" > "$d/v5lex-score.log" 2>&1; rc1=$?
  $PY -m srcontrol.perturb_d_level_score score-ctrl --level "$d" > "$d/score-ctrl-run.log" 2>&1; rc2=$?
  echo "$d score exit $rc1 score-ctrl exit $rc2 $(tail -1 "$d/v5lex-score.log")"
done
echo "== done $(date -u +%FT%TZ)"
