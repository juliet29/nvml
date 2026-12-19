pt *args="":
  uv run ptpython {{args}}


#### ----- CLI - (n)vml (p)ublic ---
np *args:
    uv run python -m p2._root {{args}}

np-tree *args:
    PYTHONPATH=. uv run cyclopts tree p2/_root.py:app {{args}}

np-update-complete:
  np --install-completion

trial-all-pca-reg:
    np rrun trial-pca-reg --kid.kernel sm --kid.scheme normal_area_ratio
    np rrun trial-pca-reg --kid.kernel wl --kid.scheme normal_area_ratio
    np rrun trial-pca-reg --kid.kernel wl --kid.scheme int_ext
    np rrun trial-pca-reg --kid.kernel sm --kid.scheme int_ext

make-best-model-coeffs:
  np rrun make-best-model-coeffs --wind-drn N
  np rrun make-best-model-coeffs --wind-drn E
  np rrun make-best-model-coeffs --wind-drn W
  np rrun make-best-model-coeffs --wind-drn S
  
