"""Row canonicalisation, family keys and editor wrappers for polyOne rows."""
from __future__ import annotations

from rdkit import Chem, RDLogger

from .editor import FRAGMENTS, MAX_EDITS, EditResult, IllegalEditError, InvalidPSmilesError, _inspect_cached, _perform, validate_psmiles

RDLogger.DisableLog("rdApp.*")

PROPS = ["Tg", "Egc", "Eea", "Ei", "Td", "Tm", "rho", "CED", "Cp", "Egb"]
SHARDS = [f"polyOne_a{c}" for c in "abcdefgh"] + ["polyOne_hc", "polyOne_hx"]


def star(smiles: str) -> str:
    return smiles.replace("[*]", "*")


def core_keys(v) -> tuple[str, str]:
    """(exact protected-core SMILES, element/bond-erased generic core key)."""
    mol = v.mol
    prot = set(v.protected_atom_maps)
    keep = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum() in prot or a.GetAtomicNum() == 0]
    plain = Chem.Mol(mol)
    for a in plain.GetAtoms():
        a.SetAtomMapNum(0)
    exact = Chem.MolFragmentToSmiles(plain, atomsToUse=keep, canonical=True)
    rw = Chem.RWMol(plain)
    for idx in sorted((a.GetIdx() for a in plain.GetAtoms() if a.GetIdx() not in set(keep)), reverse=True):
        rw.RemoveAtom(idx)
    for a in rw.GetAtoms():
        a.SetAtomicNum(9 if a.GetAtomicNum() == 0 else 6)
        a.SetIsAromatic(False)
        a.SetFormalCharge(0)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(0)
        a.SetIsotope(0)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    m = rw.GetMol()
    m.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(m)
    generic = Chem.MolToSmiles(m, canonical=True)
    return exact, generic


def canon_row(raw_smiles: str):
    """Return dict(canon, valid, code, n_sites, core, gcore, nheavy) for a polyOne smiles."""
    s = star(raw_smiles)
    try:
        v = validate_psmiles(s)
    except InvalidPSmilesError as e:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return dict(canon="", valid=False, code="unparsable", n_sites=0, core="", gcore="", nheavy=0)
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        return dict(canon=Chem.MolToSmiles(m), valid=False, code=e.code, n_sites=0, core="", gcore="",
                    nheavy=m.GetNumHeavyAtoms())
    exact, generic = core_keys(v)
    return dict(canon=v.psmiles, valid=True, code="ok", n_sites=len(v.site_ids), core=exact, gcore=generic,
                nheavy=v.mol.GetNumHeavyAtoms())


# ---------------------------------------------------------------- single-pass expansion
def expand(state):
    """All (EditResult) children of `state` (ValidatedPSmiles or EditResult): every legal (site, fragment) edit, found in one pass."""
    if isinstance(state, EditResult):
        used, visited = state.used_site_ids, state.visited_keys
    else:
        used, visited = (), ()
    if len(used) >= MAX_EDITS:
        return []
    base, sites = _inspect_cached(state.mapped_psmiles, state.max_heavy_atoms)
    out = []
    for site in sites:
        if site.site_id in used:
            continue
        for frag in FRAGMENTS:
            try:
                out.append(_perform(base, site, frag, used, visited))
            except IllegalEditError:
                continue
    return out
