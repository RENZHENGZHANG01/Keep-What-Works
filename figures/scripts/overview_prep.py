"""Worked example of Fig. 1: one real task from the live traces of the 40-fragment long-chain RL editor (Qwen3-1.7B, seed 0).
Chosen automatically: successful chain of 3 nested edits found within <= 8 queries, parent <= 28 heavy atoms, two requested properties; ties broken by smallest parent, then fewest queries.
Writes results/json/worked_example.json and data/overview_imgs/*.png (RDKit renderings, transparent background, 3x oversampled).
Run: KWW_DATA_ROOT=<data root> KWW_FRAGSET=40 python figures/scripts/overview_prep.py"""
import os, sys, json, pickle, io
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kwwenv
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from kww.editor import FRAGMENTS, _inspect_cached
from kww.live import LiveEnv
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = kwwenv.ROOT
FR = list(FRAGMENTS)
P = ["Tg", "Egc", "Eea"]
lt = pickle.load(open(f"{R}/shared/tasks/lt_s4000.pkl", "rb"))
by_j = {j: (i, g) for j, i, g in lt["tasks"]}
res = pickle.load(open(f"{R}/lib40/live/editors/qwen_drl_s0_Kn_latest.pkl", "rb"))["results"]
cands = []
for r in res:
    i, g = by_j[r["j"]]; par = lt["parents"][i]; tr = r["trace"]
    k = next((k for k, q in enumerate(tr) if g.ok(np.asarray(q["pb"]))), None)
    if k is None or k + 1 > 8 or len(tr[k]["edits"]) != 3: continue
    succ = set(tr[k]["edits"])
    chain = sorted([q for q in tr[:k + 1] if set(q["edits"]) <= succ], key=lambda q: len(q["edits"]))
    if [len(q["edits"]) for q in chain] != [1, 2, 3] or len(g.req) != 2: continue
    nh = Chem.MolFromSmiles(par["t"]["parent"]).GetNumHeavyAtoms()
    if nh > 28: continue
    # prefer a chain in which an intermediate structure overshoots a fix window (shows why the editor must see the values and keep editing)
    f0 = par["f0"]
    over = any((g.lo[x] > f0[x] and float(chain[1]["pb"][x]) > g.hi[x]) or (g.hi[x] < f0[x] and float(chain[1]["pb"][x]) < g.lo[x]) for x in g.fix)
    cands.append((not over, nh, k + 1, r["j"], i))
cands.sort()
_, nh, nq, j, i = cands[0]
print("chosen task", j, "parent", i, "heavy atoms", nh, "queries", nq, "of", len(cands), "candidates")
g = by_j[j][1]; par = lt["parents"][i]; t = par["t"]
r = next(x for x in res if x["j"] == j)
k = next(k for k, q in enumerate(r["trace"]) if g.ok(np.asarray(q["pb"])))
chain = sorted([q for q in r["trace"][:k + 1] if set(q["edits"]) <= set(r["trace"][k]["edits"])], key=lambda q: len(q["edits"]))
env = LiveEnv(t, None); node = env.root_node
_, sites = _inspect_cached(t["root_mapped"], 128)
slot_of = {s.site_id: t["site_ids"].index(s.site_id) for s in sites}
comp = {s.site_id: [int(x) for x in s.component_maps] for s in sites}; anchor = {s.site_id: int(s.anchor_map) for s in sites}
nodes = [dict(mapped=node.mapped, edit=None)]
prev_edits = set()
for q in chain:
    new = sorted(set(q["edits"]) - prev_edits); assert len(new) == 1
    si, fi = new[0]; prev_edits |= {new[0]}
    node = env.apply(node, si, fi)
    pm0 = Chem.MolFromSmiles(t["root_mapped"]); a0 = next(a for a in pm0.GetAtoms() if a.GetAtomMapNum() == comp[t["site_ids"][si]][0])
    nodes.append(dict(mapped=node.mapped, edit=dict(site=int(si), slot=int(si) + 1, fragment=FR[fi], frag_smiles=FRAGMENTS[FR[fi]], site_id=t["site_ids"][si],
                                                  replaced=a0.GetSymbol() + ("H3" if a0.GetTotalNumHs() == 3 else ""))))
for q, nd in zip([None] + chain, nodes):
    nd["pb"] = [float(x) for x in (par["f0"] if q is None else q["pb"])]
    nd["psmiles"] = None if q is None else q["node"]
# ---- rendering
def maps(m):
    return {a.GetAtomMapNum(): a.GetIdx() for a in m.GetAtoms() if a.GetAtomMapNum()}
def render(mapped, strong, light, notes, path, ref=None, w=900, h=560):
    m = Chem.MolFromSmiles(mapped); mp = maps(m)
    if ref is None:
        rdDepictor.SetPreferCoordGen(True); rdDepictor.Compute2DCoords(m)
    else:
        rm, rmap = ref; common = [(rmap[x], mp[x]) for x in mp if x in rmap]
        rdDepictor.GenerateDepictionMatching2DStructure(m, rm, atomMap=common)
    hs = {mp[x]: (0.16, 0.47, 0.84) for x in light if x in mp}; hs.update({mp[x]: (0.91, 0.38, 0.17) for x in strong if x in mp})
    for x, lab in notes.items():
        if x in mp: m.GetAtomWithIdx(mp[x]).SetProp("atomNote", lab)
    for a in m.GetAtoms(): a.SetAtomMapNum(0)
    d = rdMolDraw2D.MolDraw2DCairo(w, h); o = d.drawOptions()
    o.clearBackground = False; o.bondLineWidth = 3; o.baseFontSize = 0.95; o.annotationFontScale = 1.0; o.padding = 0.04
    o.highlightRadius = 0.26; o.setHighlightColour((0.91, 0.38, 0.17)); o.legendFontSize = 20
    d.DrawMolecule(m, highlightAtoms=list(hs), highlightAtomColors=hs, highlightBonds=[])
    d.FinishDrawing(); open(path, "wb").write(d.GetDrawingText())
    return m
os.makedirs(f"{HERE}/data/overview_imgs", exist_ok=True)
pm = Chem.MolFromSmiles(nodes[0]["mapped"]); rdDepictor.SetPreferCoordGen(True); rdDepictor.Compute2DCoords(pm)
ref = (pm, maps(pm))
site_notes = {anchor_map: str(slot_of[sid] + 1) for sid, anchor_map in anchor.items()}
site_notes = {comp[sid][0]: str(slot_of[sid] + 1) for sid in comp}
render(nodes[0]["mapped"], set(comp[s][0] for s in comp), set(), site_notes, f"{HERE}/data/overview_imgs/n0.png")
# parent rendered again with the SAME coordinates for the children (reference depiction)
base_maps = set(maps(pm))
cum = []
for n in range(1, 4):
    e = nodes[n]["edit"]; before = set(maps(Chem.MolFromSmiles(nodes[n - 1]["mapped"])))
    cm = Chem.MolFromSmiles(nodes[n]["mapped"]); now = set(maps(cm))
    frag = (now - before) | set(comp[e["site_id"]])
    cum.append(frag); strong = frag; light = set().union(*cum[:-1]) if len(cum) > 1 else set()
    render(nodes[n]["mapped"], strong, light, {}, f"{HERE}/data/overview_imgs/n{n}.png", ref=ref)
ex = dict(task=int(j), parent_index=int(i), n_heavy=int(nh), n_sites=len(t["site_ids"]), queries=int(nq), props=P,
          req=[int(x) for x in g.req], fix=[int(x) for x in g.fix], keep=[int(x) for x in g.keep],
          lo={P[x]: float(g.lo[x]) for x in g.req}, hi={P[x]: float(g.hi[x]) for x in g.req}, parent_values=[float(x) for x in par["f0"]],
          parent_smiles=t["parent"], nodes=nodes, site_notes={str(k): v for k, v in site_notes.items()})
from kwwjson import jpath
json.dump(ex, open(jpath("worked_example.json"), "w"), indent=1)
for n in nodes: print(n["edit"], np.round(n["pb"], 2))
print({P[x]: (round(float(g.lo[x]), 1), round(float(g.hi[x]), 1)) for x in g.req}, "fix", g.fix, "keep", g.keep)
