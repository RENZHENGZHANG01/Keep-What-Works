"""All file-system locations and run-time switches of the project (single source of truth).

Environment variables
  KWW_DATA_ROOT  root of all data, checkpoints and run outputs (default ./kww_data)
  KWW_FRAGSET    fragment library: 40 (main line, default) or 19 (small-library ablation)
  KWW_SETTING    main (default) | sixprop (six properties) | fused (fused-ring parents, zero-shot)
  KWW_REQSET     request sets sampled for goals: train (default) | heldout | all | orig  (six-property setting)
  KWW_RUN_DIR    override of the run directory of the selected library (used for the fused-ring data domain)
  KWW_POLYBERT_WEIGHTS, KWW_QWEN_DIR   local copies of the polyBERT and Qwen3-1.7B weights (default under <root>/shared/models)

Layout below KWW_DATA_ROOT
  raw/polyone/                polyOne parquet shards (input)
  shared/oracle/              TF-A and TF-B oracles            shared/polybert/   fingerprints, heads, PB3 oracle
  shared/models/              polyBERT and Qwen3-1.7B weights  shared/tasks/     frozen 4,000-task test set
  lib19/  lib40/  fused/      run directories: data/ (rows, parents, trees, states, values_*), ckpt/, deep/, live/, ...
"""
import os

DATA_ROOT = os.path.abspath(os.environ.get("KWW_DATA_ROOT", "kww_data"))
LIB = os.environ.get("KWW_FRAGSET", "40")
SETTING = os.environ.get("KWW_SETTING", "main")
assert LIB in ("19", "40"), LIB
assert SETTING in ("main", "sixprop", "fused"), SETTING

RAW_DIR = f"{DATA_ROOT}/raw/polyone"
SHARED = f"{DATA_ROOT}/shared"
ORACLE_DIR = f"{SHARED}/oracle"
POLYBERT_DIR = f"{SHARED}/polybert"
POLYBERT_WEIGHTS = os.environ.get("KWW_POLYBERT_WEIGHTS", f"{SHARED}/models/polyBERT")
QWEN_DIR = os.environ.get("KWW_QWEN_DIR", f"{SHARED}/models/Qwen3-1.7B")
ORACLE_TFA = f"{ORACLE_DIR}/orc_tf_conv_e80.pt"       # partner oracle of reinforcement learning
ORACLE_TFB = f"{ORACLE_DIR}/orc_tf_conv2_rep.pt"      # held-out audit oracle
ORACLE_PB = f"{POLYBERT_DIR}/pb_oracle_3.pt"          # main oracle (frozen polyBERT + 3 MLP heads)

RUN = os.environ.get("KWW_RUN_DIR") or f"{DATA_ROOT}/lib{LIB}"
DATA = f"{RUN}/data"
FUSED_DIR = f"{DATA_ROOT}/fused"
DEEP = f"{RUN}/deep"
CKPT = f"{RUN}/ckpt" + ("_6p" if SETTING == "sixprop" else "")
LIVE = f"{RUN}/" + {"main": "live", "sixprop": "live_6p", "fused": "live_fused"}[SETTING]
LT_FROZEN = {"main": f"{SHARED}/tasks/lt_s4000.pkl", "sixprop": f"{RUN}/live_6p/lt_6p.pkl", "fused": f"{RUN}/live_fused/lt_fused4000.pkl"}[SETTING]

MAIN_PROPS = "Tg,Egc,Eea,Td,rho,CED" if SETTING == "sixprop" else "Tg,Egc,Eea"
RING_POLICY = "protect_system" if SETTING == "fused" else "strict"
REQSET = os.environ.get("KWW_REQSET", "train")


def families():
    """Checkpoints of every editor family, one entry per seed."""
    f = {}
    for fam in ("graph", "qwen"):
        for stage in ("sft", "rl"):
            f[f"{fam}_{stage}"] = [f"{CKPT}/{fam}_{stage}_s{s}.pt" for s in range(3)]
        f[f"{fam}_dsft"] = [f"{DEEP}/ei/{fam}_s{s}_r3.pt" for s in range(3)]
        f[f"{fam}_drl"] = [f"{DEEP}/rl/{fam}_s{s}.pt" for s in range(3)]
        f[f"{fam}_c2"] = [f"{DEEP}/c2/{fam}_s{s}_r3.pt" for s in range(3)]
        f[f"{fam}_dsft_r1"] = [f"{DEEP}/ei/{fam}_s0_r1.pt"]
        f[f"{fam}_dsft_r2"] = [f"{DEEP}/ei/{fam}_s0_r2.pt"]
    return f


def qwen_weights(path_in_checkpoint: str) -> str:
    """Local Qwen3-1.7B weights: KWW_QWEN_DIR when set, else the path stored in the checkpoint if it exists, else <root>/shared/models/Qwen3-1.7B."""
    return os.environ.get("KWW_QWEN_DIR") or (path_in_checkpoint if os.path.isdir(path_in_checkpoint) else QWEN_DIR)
