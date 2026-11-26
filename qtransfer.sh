#!/usr/bin/env bash

set -euo pipefail
DEST="/Users/julietnwagwuume-ezeoke/_UILCode/gqe-phd/deliverables/p2an"
ARTIFACTS="/home/groups/risheej/jnwagwu/artifacts/nvml"
FIG_LOC="$ARTIFACTS/figures/slides"

echo "1/3  result figures -> $DEST/figures/"
kitten transfer "$P2AN/figures/slides/{}.svg" "$DEST/figures/"
