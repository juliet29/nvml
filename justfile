pt *args="":
  uv run ptpython {{args}}


#### ----- CLI - (n)vml (p)ublic ---
np *args:
    uv run python -m p2._root {{args}}

np-tree *args:
    PYTHONPATH=. uv run cyclopts tree p2/_root.py:app {{args}}

np-update-complete:
  np --install-completion
