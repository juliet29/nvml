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
    np rrun do-pca-filter-reg --kid.kernel sm --kid.scheme normal_area_ratio
    np rrun do-pca-filter-reg --kid.kernel wl --kid.scheme normal_area_ratio
    np rrun do-pca-filter-reg --kid.kernel sm --kid.scheme int_ext
    np rrun do-pca-filter-reg --kid.kernel wl --kid.scheme int_ext
    np rrun do-pca-fexp-reg --kid.kernel sm --kid.scheme normal_area_ratio --no-test
    np rrun do-pca-fexp-reg --kid.kernel wl --kid.scheme normal_area_ratio --no-test
    np rrun do-pca-fexp-reg --kid.kernel sm --kid.scheme int_ext --no-test
    np rrun do-pca-fexp-reg --kid.kernel wl --kid.scheme int_ext --no-test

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

# wipe the figure dirs then regenerate every wired figure set (clean slate)
make-all-figs:
    # np study clean-figs
    # np qoi make-figs
    np fexp make-figs
    np rrun make-figs

set dotenv-load

# Download figures for a given profile and preset
download-figs preset="u_crit_filter" profile="slides":
    mkdir -p "$LOCAL_DEST"
    rsync -avz "$REMOTE_HOST:$ARTIFACTS/figures/{{profile}}__{{preset}}/" "$LOCAL_DEST/{{profile}}__{{preset}}/"


# then make the coeffs -> make-best-model-coeffs
# TODO: for pub -> all just commands to create all data and figs.

  
