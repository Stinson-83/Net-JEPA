#!/bin/bash
# Stage 0b round 2: every number, on the full VLC record, at one commit. Writes docs/stage0/round2/*.txt
set -e
cd "$(dirname "$0")/../.."
H=$(git rev-parse --short HEAD); O=docs/stage0/round2; mkdir -p $O
export PYTHONPATH=src:scripts/stage0:docs/h2_validation/scripts
PY=.venv/bin/python
RUN=s0r2_vlc_$H
run(){ { echo "# commit $H"; echo "# command: $2"; } > $O/$1.txt; bash -c "$2" >> $O/$1.txt 2>&1; echo "$1 done"; }
# Steps 1-5 on all 58 VLC files with the draft labels (no timestamp quantum: probes choose it)
run pipeline "$PY -m netjepa_prep.v2.cli run --steps 1-5 --set paths.raw=data/raw --set sources.vlc.root=vlc --set run_id=$RUN --set workers=4 --set step5.domains=src/netjepa_prep/configs/domains.draft.yaml 2>&1 | grep -E 'step[0-9]:|ERROR'"
R=data/processed_v2/$RUN
run 0b_doubling "$PY scripts/stage0/vlc_doubling.py $R"
run 0b_probes "$PY scripts/stage0/probe_round2.py $R"
run 0c_recount "$PY scripts/stage0/recount.py"
run 0d_discovery "$PY scripts/stage0/discover_by_app.py $R 12"
run 0d_rule_counts "$PY scripts/stage0/draft_rule_counts.py $R"
run 0d_label_outcomes "$PY scripts/stage0/label_outcomes.py $R"
run guards "$PY -m pytest tests/guards -q -p no:cacheprovider -rA 2>&1 | grep -E '^(PASSED|FAILED|ERROR)|passed|failed'"
