pt *args="":
  uv run ptpython {{args}}

slides *args="":
    FIGURE_PROFILE=slides uv run pytask {{args}}

journal *args="":
    FIGURE_PROFILE=journal uv run pytask {{args}}


nd *args:
    uv run python -m public.shared {{args}}

transfer-all:
    bash /home/groups/risheej/jnwagwu/artifacts/p2an/transfer_results.sh

transfer-custom:
  bash qtransfer.sh

view:
    bash /home/groups/risheej/jnwagwu/artifacts/p2an/view_figs.sh

regen:
    bash /home/groups/risheej/jnwagwu/artifacts/p2an/regen_figs.sh
