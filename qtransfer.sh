#!/usr/bin/env bash

set -euo pipefail
DEST="/Users/julietnwagwuume-ezeoke/_UILCode/gqe-phd/deliverables/p2an"
ARTIFACTS="/home/groups/risheej/jnwagwu/artifacts/nvml"
FIG_LOC="$ARTIFACTS/figures/slides"
RESULTS_LOC="$ARTIFACTS/results"

FIGURES=(
  models/quality_odds_explicit
  models/best_perf_intake
  models/best_perf_theta
  plans/progression_0_low_intake
  plans/progression_1_high_uniformity
  plans/progression_2_high_interzonal
  plans/progression_3_gold_standard
  qoi_valid/amb_dist/Day
  qoi_valid/amb_dist/Night
  qoi_valid/amb_scatter/intake/wind_direction
  qoi_valid/amb_scatter/intake/wind_speed
  qoi_valid/amb_scatter/intake/t_out
)

TABLES=(
  progression_performance.typ
)

echo "figures -> $DEST/figures/"
for fig in "${FIGURES[@]}"; do
  kitten transfer "$FIG_LOC/$fig.svg" "$DEST/figures/$fig.svg"
done

echo "tables -> $DEST/tables/"
for tbl in "${TABLES[@]}"; do
  kitten transfer "$RESULTS_LOC/$tbl" "$DEST/tables/$tbl"
done
