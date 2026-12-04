"""Locates the result summaries (results.json, extra.json, sixprop40_summary.json, fused40_summary.json, worked_example.json): the repository's results/json, or $KWW_RESULTS_JSON when set."""
import os
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_JSON = os.environ.get("KWW_RESULTS_JSON") or os.path.join(os.path.dirname(HERE), "results", "json")
def jpath(name):
    return os.path.join(RESULTS_JSON, name)
