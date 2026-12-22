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

# matched-len 2x2 (max_len from config): filtering then combined pca+fexp for every kernel x scheme
make-pca-2x2:
    uv run python -m p2._root rrun do-pca-filter-reg --kid.kernel sm --kid.scheme normal_area_ratio
    uv run python -m p2._root rrun do-pca-filter-reg --kid.kernel wl --kid.scheme normal_area_ratio
    uv run python -m p2._root rrun do-pca-filter-reg --kid.kernel sm --kid.scheme int_ext
    uv run python -m p2._root rrun do-pca-filter-reg --kid.kernel wl --kid.scheme int_ext
    uv run python -m p2._root rrun do-pca-fexp-reg --kid.kernel sm --kid.scheme normal_area_ratio --no-test
    uv run python -m p2._root rrun do-pca-fexp-reg --kid.kernel wl --kid.scheme normal_area_ratio --no-test
    uv run python -m p2._root rrun do-pca-fexp-reg --kid.kernel sm --kid.scheme int_ext --no-test
    uv run python -m p2._root rrun do-pca-fexp-reg --kid.kernel wl --kid.scheme int_ext --no-test

make-best-model-coeffs version drn:
  eplus_version=v{{version}} orientation={{drn}} np rrun make-best-model-coeffs

make-ev3-cases drn:
  # flow graphs
  eplus_version=v3 orientation={{drn}} np case make-flow-graphs --true-run --save --njobs 24
make-ev3-data drn:
  # qois
  eplus_version=v3 orientation={{drn}} np qoi make-u-crit --true-run  --njobs 24
  eplus_version=v3 orientation={{drn}} np qoi make-dataset --true-run --save --njobs 24
  # explicit features
  eplus_version=v3 orientation={{drn}} np fexp make-dataset --true-run --save --njobs 24

make-ev3-reg-data drn:
  eplus_version=v3 orientation={{drn}} np rrun trial-fexp-reg  
  eplus_version=v3 orientation={{drn}} np rrun trial-fexp-parsimony-reg  
  
select-ev3-best-model-south:
  # usesing south as baiss of comparison. North has the most data here
  eplus_version=v3 orientation=SOUTH np qoi make-best-model --wind-drn N 


# then make the coeffs -> make-best-model-coeffs
# TODO: for pub -> all just commands to create all data and figs.

  
