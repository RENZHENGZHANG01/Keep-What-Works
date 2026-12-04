"""Claude Sonnet with feedback plays the same game as the live editors on 300 of the 4,000 tasks. Each turn it proposes ONE new structure: it ADDS an edit [site, fragment] to an
already queried structure (id 0 = parent); every new structure costs 1 query and returns the predicted values (PB3) of the requested properties; the task ends at the first main
success or when the budget / turn cap (3x budget) is used. K = max edits per structure (n = number of sites). 10 tasks per `claude -p` call (lockstep rounds), 6 calls in parallel,
resumable (actions are logged and replayed), cost per call logged. Requires the Claude Code CLI (`claude`) with access to Claude Sonnet.
usage: claude_baseline.py K(2|n) [--B 40] [--out DIR] [--resume_from DIR]
main line: stage 1 `--B 20`, stage 2 `--B 40 --out <dir2> --resume_from <dir1>/claude/claude_Kn` (replays the stage-1 actions, then continues with the budget stated in the prompt raised to 40);
six-property and fused-ring settings: a single run with `--B 40` (KWW_SETTING=sixprop | fused)."""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, sys, json, re, time, subprocess, pickle
import numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from live_common import OUT_ROOT, load_lt, task_success, success_curve, BUD

ap = argparse.ArgumentParser()
ap.add_argument("K"); ap.add_argument("--per_call", type=int, default=10); ap.add_argument("--B", type=int, default=40)
ap.add_argument("--workers", type=int, default=6); ap.add_argument("--out", default=OUT_ROOT); ap.add_argument("--max_rounds", type=int, default=140); ap.add_argument("--resume_from", default="")
args = ap.parse_args()
K = None if args.K == "n" else int(args.K)
tag = f"claude_K{args.K}"
D = f"{args.out}/claude/{tag}"; os.makedirs(D, exist_ok=True)
ACT_LOG = f"{D}/actions.jsonl"; COST_LOG = f"{D}/cost.jsonl"
if args.resume_from and not os.path.exists(ACT_LOG):
    import shutil
    shutil.copy(f"{args.resume_from}/actions.jsonl", ACT_LOG)
SYS = "You are a careful polymer chemist. Follow the output format exactly."

from kww.editor import FRAGMENTS
from kww.live import LiveEnv, OracleCPU
from kww.qwenpolicy import tagged_smiles
from kww.tasks import MAIN

FRAG_NAMES = list(FRAGMENTS)
FRAG_SMILES = dict(FRAGMENTS)
UNITS = {"Tg": "K", "Egc": "eV", "Eea": "eV", "Td": "K", "rho": "g/cm3", "CED": "cal/cm3"}
LONG = {"Tg": "glass transition temperature Tg", "Egc": "chain band gap Egc", "Eea": "electron affinity Eea", "Td": "thermal decomposition temperature Td",
        "rho": "density rho", "CED": "cohesive energy density CED"}

trees, scales, lt_all, aud = load_lt(0)
sub = {j for j, _, _ in lt_all}
pool = sorted(sub)
sel = sorted(int(x) for x in np.random.default_rng(7).choice(pool, 300, replace=False))   # S300: 300 of the 4,000 tasks
by_j = {j: (i, g) for j, i, g in lt_all}
print(tag, len(sel), "tasks, B", args.B, flush=True)
orc = OracleCPU("cpu")

INSTR = ("You are an agent that edits the repeat unit of polymers to reach target property ranges. A property predictor (polyBERT-based; its numbers are model predictions) "
         "evaluates the structures you ask for.\nRules of the game:\n"
         "- '*' marks the chain ends. The editable side chains are tagged in the parent SMILES by atom-map numbers :1, :2, ... One edit replaces the whole side chain at one tagged site "
         "by one fragment. A site can be edited at most once in a structure.\n"
         "- Allowed fragments: " + ", ".join(f"{n} ({FRAG_SMILES[n]})" for n in FRAG_NAMES) + ".\n"
         "- A structure is the parent with a set of edits. Every NEW structure you ask for costs 1 query (the budget is stated in each task); the parent is free. Asking again for a structure "
         "you already queried costs nothing but is useless.\n"
         "- Each turn you propose ONE new structure: choose a structure id from that task's history (0 = the parent) and add ONE edit [site, fragment] at a site that is not yet edited in "
         "that structure. The maximum number of edits per structure is stated in each task.\n"
         "- You see the predicted values of every structure queried so far. Goal: all requested properties inside their target ranges (properties marked 'keep' must stay inside their "
         "range, properties marked 'change' must move into their range). A task ends as soon as a structure satisfies all targets, or when its budget is used.\n"
         "- An illegal action (unknown site or fragment, site already edited in that structure, structure id that does not exist or cannot be extended, edit without effect) charges no query "
         "but uses up one of the task's turns (turn cap: 3x the budget).\n"
         "Use chemical knowledge and the observed values (e.g. bulky/rigid or polar groups tend to raise Tg, flexible alkyl/alkoxy groups tend to lower Tg, conjugating/electron-withdrawing "
         "groups change band gap and electron affinity) and learn from the history of each task.\n"
         "Reply with ONLY a single JSON object, no code fences, no commentary: {\"<task_id>\": {\"from\": <structure id>, \"site\": <site number>, \"fragment\": \"<fragment name>\"}, ...} "
         "with exactly one entry for every task listed below.\n")


class T:
    def __init__(self, j):
        self.j = j; self.i, self.g = by_j[j]; self.tr = trees[self.i]
        self.env = LiveEnv(self.tr.t, K); self.env.f0 = self.tr.f0
        self.hist = [self.env.root_node]            # structure ids -> nodes
        self.turns = 0; self.illegal = 0; self.noans = 0; self.done = False; self.last = "(first turn)"; self.success = False

    def vals(self, node):
        return self.tr.f0 if node.psmiles == self.env.root else self.env.vals[node.psmiles][0]

    def block(self):
        env, g = self.env, self.g
        lines = [f"### Task {self.j}", "Targets (property, unit; parent value; target range; role):"]
        for jj in g.req:
            p = MAIN[jj]
            lines.append(f"- {LONG[p]} ({UNITS[p]}): parent {self.tr.f0[jj]:.2f}; target {g.lo[jj]:.2f} to {g.hi[jj]:.2f}; {'keep inside range' if jj in g.keep else 'change into range'}")
        lines.append(f"Parent SMILES: {tagged_smiles(self.tr.t['root_mapped'], env.site_ids, ())}")
        lines.append(f"Editable sites: {env.n_sites}; max edits per structure: {env.K}; queries used {env.n_queries} of {args.B}; turns used {self.turns} of {3 * args.B}.")
        lines.append("History (id | edits as site:fragment | predicted values [ok/violated] | SMILES):")
        for k, n in enumerate(self.hist):
            v = self.vals(n)
            ed = "parent" if not n.edits else ", ".join(f"{s + 1}:{FRAG_NAMES[f]}" for s, f in n.edits)
            vs = " | ".join(f"{MAIN[jj]} {v[jj]:.2f} [{'ok' if g.lo[jj] <= v[jj] <= g.hi[jj] else 'violated'}]" for jj in g.req)
            ext = "" if (k == 0 or env.can_extend(n)) else " (cannot be extended)"
            if k == 0 and env.K < 1: ext = " (cannot be extended)"
            lines.append(f"{k} | {ed} | {vs} | {n.psmiles}{ext}")
        lines.append(f"Result of your last action: {self.last}")
        return "\n".join(lines)

    def act(self, a):
        """apply one action dict; updates history / queries; sets done."""
        self.turns += 1
        env = self.env
        try:
            fid = int(a["from"]); site = int(a["site"]); frag = str(a["fragment"]).strip()
        except Exception:
            self.illegal += 1; self.last = "illegal: could not read your action (need integers from/site and a fragment name)"; return "illegal"
        if not (0 <= fid < len(self.hist)):
            self.illegal += 1; self.last = f"illegal: structure id {fid} does not exist"; return "illegal"
        node = self.hist[fid]
        if frag not in FRAG_NAMES:
            self.illegal += 1; self.last = f"illegal: unknown fragment '{frag}'"; return "illegal"
        if not (1 <= site <= env.n_sites):
            self.illegal += 1; self.last = f"illegal: site {site} does not exist (this task has sites 1..{env.n_sites})"; return "illegal"
        if fid > 0 and not env.can_extend(node):
            self.illegal += 1; self.last = f"illegal: structure {fid} cannot be extended (edit cap {env.K} or terminal)"; return "illegal"
        if fid == 0 and env.K < 1:
            self.illegal += 1; self.last = "illegal: no edits allowed"; return "illegal"
        if env.site_ids[site - 1] in node.used:
            self.illegal += 1; self.last = f"illegal: site {site} is already edited in structure {fid}"; return "illegal"
        new = env.apply(node, site - 1, FRAG_NAMES.index(frag))
        if new is None:
            self.illegal += 1; self.last = "illegal: this edit is not allowed here (chemically invalid or no effect)"; return "illegal"
        if new.psmiles in env.vals:
            k = next(k for k, n in enumerate(self.hist) if n.psmiles == new.psmiles) if any(n.psmiles == new.psmiles for n in self.hist) else None
            self.last = f"this structure was already queried" + (f" (id {k})" if k is not None else "") + "; no query charged"; return "dup"
        pb, tb = orc.score([new.psmiles])[0]
        env.record(new, pb, tb); self.hist.append(new)
        ok = bool(self.g.ok(pb))
        self.last = f"ok: new structure id {len(self.hist) - 1} queried"
        if ok:
            self.success = True; self.done = True
        return "ok"


def parse(txt):
    txt = re.sub(r"^```(?:json)?|```$", "", txt.strip(), flags=re.M).strip()
    i, j = txt.find("{"), txt.rfind("}")
    return json.loads(txt[i:j + 1])


def call(tasks):
    prompt = INSTR + "\n" + "\n\n".join(t.block() for t in tasks) + "\n"
    err = ""
    for att in range(5):
        try:
            r = subprocess.run(["claude", "-p", "--model", "sonnet", "--tools", "", "--output-format", "json", "--system-prompt", SYS], input=prompt,
                               capture_output=True, text=True, timeout=900)
            d = json.loads(next(l for l in reversed(r.stdout.splitlines()) if l.lstrip().startswith("{")))
            if d.get("is_error"): raise RuntimeError(str(d.get("result"))[:200])
            a = parse(d["result"])
            with open(COST_LOG, "a") as f:
                f.write(json.dumps(dict(n_tasks=len(tasks), cost=d.get("total_cost_usd"), usage={k: v for k, v in (d.get("usage") or {}).items() if "tokens" in k and not isinstance(v, dict)},
                                        models=sorted(d.get("modelUsage") or {}))) + "\n")
            return a
        except Exception as e:
            err = repr(e)[:200]; time.sleep(5 + 10 * att)
    print("call failed:", err, flush=True)
    return {}


runs = {j: T(j) for j in sel}
# replay logged actions (resume)
if os.path.exists(ACT_LOG):
    for l in open(ACT_LOG):
        e = json.loads(l)
        t = runs.get(e["j"])
        if t is None or t.done: continue
        if e["a"] is None: t.turns += 1; t.noans += 1; t.last = "no answer was received for this task"
        else: t.act(e["a"])
        if t.env.n_queries >= args.B or t.turns >= 3 * args.B: t.done = True
print("replayed; active", sum(not t.done for t in runs.values()), flush=True)
t0 = time.time()
for rnd in range(args.max_rounds):
    act = [t for t in runs.values() if not t.done and t.env.n_queries < args.B and t.turns < 3 * args.B]
    for t in runs.values():
        if t not in act: t.done = True
    if not act: break
    groups = [act[k:k + args.per_call] for k in range(0, len(act), args.per_call)]
    with ThreadPoolExecutor(args.workers) as ex:
        outs = list(ex.map(call, groups))
    with open(ACT_LOG, "a") as f:
        for grp, a in zip(groups, outs):
            for t in grp:
                x = a.get(str(t.j))
                if not isinstance(x, dict):
                    t.turns += 1; t.noans += 1; t.last = "no answer was received for this task"; f.write(json.dumps(dict(j=t.j, a=None)) + "\n")
                else:
                    t.act(x); f.write(json.dumps(dict(j=t.j, a=x)) + "\n")
                if t.env.n_queries >= args.B or t.turns >= 3 * args.B: t.done = True
    cost = sum((json.loads(l).get("cost") or 0) for l in open(COST_LOG)) if os.path.exists(COST_LOG) else 0
    n_succ = sum(t.success for t in runs.values())
    print(f"round {rnd + 1}: active {len(act)} -> {sum(not t.done for t in runs.values())}; successes {n_succ}/{len(runs)}; cost so far ${cost:.2f}; {time.time() - t0:.0f}s", flush=True)
res = []
for j, t in runs.items():
    res.append(dict(j=j, i=t.i, n_sites=t.env.n_sites, nq=t.env.n_queries, turns=t.turns, illegal=t.illegal, noans=t.noans, success_main=t.success,
                    trace=[dict(edits=q["edits"], pb=q["pb"], tfb=q["tfb"], node=q["node"]) for q in t.env.trace]))
nm = np.array([task_success(r["trace"], by_j[r["j"]][1], trees[r["i"]].f0, aud[r["i"]])[0] for r in res])
nr = np.array([task_success(r["trace"], by_j[r["j"]][1], trees[r["i"]].f0, aud[r["i"]])[1] for r in res])
cost = sum((json.loads(l).get("cost") or 0) for l in open(COST_LOG)) if os.path.exists(COST_LOG) else 0
print("main success@", dict(zip(BUD[:6], np.round(success_curve(nm, BUD[:6]), 3))), "robust", dict(zip(BUD[:6], np.round(success_curve(nr, BUD[:6]), 3))),
      f"| illegal/turn {np.sum([r['illegal'] for r in res]) / max(1, np.sum([r['turns'] for r in res])):.3f} | total cost ${cost:.2f} for {len(res)} tasks")
pickle.dump(dict(tag=tag, args=vars(args), results=res, cost=cost), open(f"{D}/result.pkl", "wb"))
