"""Locates the data root (KWW_DATA_ROOT) for the scripts that read raw run traces; the experiment code is this repository (KWW_CODE overrides)."""
import os, sys, types

CODE = os.environ.get("KWW_CODE") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.environ.get("KWW_DATA_ROOT")
if not CODE or not os.path.isfile(os.path.join(CODE, "kww", "paths.py")):
    sys.exit("KWW_CODE must be the experiment code repository (the folder that contains kww/ and eval/)")
if not ROOT or not os.path.isdir(ROOT):
    sys.exit("set KWW_DATA_ROOT to the data root of the experiment repository (see its README: lib19/, lib40/, shared/, ext/)")
for p in (CODE, os.path.join(CODE, "eval")):
    if p not in sys.path:
        sys.path.insert(0, p)
import kww.tasks  # noqa: E402

# the frozen tasks and traces of the runs store goals as instances of the class `kww2.tasks.Goal`; resolve that name to kww.tasks
_m = types.ModuleType("kww2"); _m.__path__ = []; _m.tasks = kww.tasks
sys.modules.setdefault("kww2", _m); sys.modules.setdefault("kww2.tasks", kww.tasks)
