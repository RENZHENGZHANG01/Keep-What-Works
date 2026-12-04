# Environment of every run (source this file; edit the data root). See kww/paths.py for the layout below KWW_DATA_ROOT.
export KWW_DATA_ROOT=${KWW_DATA_ROOT:-$PWD/kww_data}
export KWW_FRAGSET=${KWW_FRAGSET:-40}        # 40 (main line) or 19 (small-library ablation)
export KWW_SETTING=${KWW_SETTING:-main}      # main | sixprop | fused
export KWW_PYTHON=${KWW_PYTHON:-python}      # interpreter of the SLURM array jobs
