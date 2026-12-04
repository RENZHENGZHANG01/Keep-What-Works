"""Conservative, mapped graph edits for two-terminal polymer repeat units.

This module checks *graph* validity, not polymerizability or synthetic feasibility.
The two polymerization dummies are terminal ``*`` atoms.  An edit replaces one
complete, singly attached side-chain component; it never rewrites the protected
shortest backbone path or any ring that intersects that path.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType

from rdkit import Chem
from rdkit.Chem.rdchem import BondStereo, BondType, ChiralType

from .paths import LIB, RING_POLICY


DEFAULT_MAX_HEAVY_ATOMS = 128
MAX_EDITS = 2
# Exactly one dummy and one single attachment bond in each template.  The dummy
# is replaced by the protected parent atom; it is never copied into the product.
FRAGMENTS = MappingProxyType(
    {
        "methyl": "*C",
        "ethyl": "*CC",
        "propyl": "*CCC",
        "isopropyl": "*C(C)C",
        "fluoro": "*F",
        "chloro": "*Cl",
        "bromo": "*Br",
        "hydroxy": "*O",
        "methoxy": "*OC",
        "ethoxy": "*OCC",
        "amino": "*N",
        "dimethylamino": "*N(C)C",
        "cyano": "*C#N",
        "carboxyl": "*C(=O)O",
        "methyl_ester": "*C(=O)OC",
        "acetyl": "*C(C)=O",
        "phenyl": "*c1ccccc1",
        "trifluoromethyl": "*C(F)(F)F",
        "vinyl": "*C=C",
    }
)
if LIB == "40":   # 21 more fragments appended, so the first 19 keep their indices
    FRAGMENTS = MappingProxyType({**FRAGMENTS, **{
        "nitro": "*[N+](=O)[O-]", "thiol": "*S", "methylthio": "*SC", "methylsulfonyl": "*S(C)(=O)=O", "amide": "*C(N)=O",
        "n_methylamide": "*C(=O)NC", "formyl": "*C=O", "ethynyl": "*C#C", "allyl": "*CC=C", "tert_butyl": "*C(C)(C)C",
        "cyclopropyl": "*C1CC1", "cyclohexyl": "*C1CCCCC1", "benzyl": "*Cc1ccccc1", "tolyl": "*c1ccc(C)cc1",
        "fluorophenyl": "*c1ccc(F)cc1", "hydroxymethyl": "*CO", "trifluoromethoxy": "*OC(F)(F)F", "phenoxy": "*Oc1ccccc1",
        "acetoxy": "*OC(C)=O", "acetamido": "*NC(C)=O", "methylamino": "*NC"}})


class PSmilesEditError(ValueError):
    """An explicitly classified source or action failure, with a stable ``code``."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


class InvalidPSmilesError(PSmilesEditError):
    """The supplied pSMILES is not a valid two-terminal repeat-unit graph."""


class IllegalEditError(PSmilesEditError):
    """The proposed action is not a legal, actual one-step graph edit."""


@dataclass(frozen=True, slots=True)
class EditAction:
    site_id: str
    fragment_id: str

    @property
    def id(self) -> str:
        return f"{self.site_id}|{self.fragment_id}"


@dataclass(frozen=True, slots=True)
class ValidatedPSmiles:
    # ``psmiles`` deliberately has no atom maps, for model input / display.
    psmiles: str
    # ``mapped_psmiles`` is a lossless atom-mapped graph for subsequent edits.
    mapped_psmiles: str
    # Conservative polymer-equivalence key; see grammar_spec.md for its scope.
    canonical_key: str
    protected_atom_maps: tuple[int, ...]
    backbone_atom_maps: tuple[int, ...]
    site_ids: tuple[str, ...]
    max_heavy_atoms: int

    @property
    def mol(self) -> Chem.Mol:
        """Return an independent RDKit copy of the mapped, sanitized graph."""
        mol = Chem.MolFromSmiles(self.mapped_psmiles)
        if mol is None:  # Unreachable for a validated instance.
            raise RuntimeError("validated mapped pSMILES could not be reparsed")
        return mol


@dataclass(frozen=True, slots=True)
class EditResult(ValidatedPSmiles):
    action: EditAction
    used_site_ids: tuple[str, ...]
    visited_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Site:
    site_id: str
    anchor_map: int
    root_map: int
    component_maps: tuple[int, ...]


def _canonical_unmapped(mol: Chem.Mol) -> str:
    clean = Chem.Mol(mol)
    for atom in clean.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(clean, canonical=True, isomericSmiles=True)


def _assign_maps(mol: Chem.Mol) -> None:
    existing: set[int] = set()
    for atom in mol.GetAtoms():
        map_num = atom.GetAtomMapNum()
        if map_num and map_num in existing:
            raise InvalidPSmilesError("duplicate_atom_map", f"map number {map_num} occurs more than once")
        if map_num:
            existing.add(map_num)
    next_map = 1
    for atom in mol.GetAtoms():
        if atom.GetAtomMapNum():
            continue
        while next_map in existing:
            next_map += 1
        atom.SetAtomMapNum(next_map)
        existing.add(next_map)
        next_map += 1


def _linear_single_tokens(mol: Chem.Mol, backbone: tuple[int, ...]) -> tuple[tuple[int, ...], ...] | None:
    """Return fully specified single-path atom tokens only for a narrow, safe class."""
    if mol.GetNumAtoms() != len(backbone) + 2:
        return None
    if any(bond.GetBondType() != BondType.SINGLE for bond in mol.GetBonds()):
        return None
    if any(atom.IsInRing() or atom.GetChiralTag() != ChiralType.CHI_UNSPECIFIED for atom in mol.GetAtoms()):
        return None
    if any(bond.GetStereo() != BondStereo.STEREONONE for bond in mol.GetBonds()):
        return None
    tokens = tuple(
        (
            mol.GetAtomWithIdx(idx).GetAtomicNum(),
            mol.GetAtomWithIdx(idx).GetIsotope(),
            mol.GetAtomWithIdx(idx).GetFormalCharge(),
            mol.GetAtomWithIdx(idx).GetTotalNumHs(),
            mol.GetAtomWithIdx(idx).GetNumRadicalElectrons(),
        )
        for idx in backbone
    )
    return tokens or None


def _minimal_linear_tokens(tokens: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
    """Choose a fixed primitive, rotation- and direction-independent repeat."""
    period = next(
        size for size in range(1, len(tokens) + 1)
        if len(tokens) % size == 0
        and all(tokens[pos] == tokens[pos % size] for pos in range(len(tokens)))
    )
    unit = tokens[:period]
    rotations = [
        orientation[offset:] + orientation[:offset]
        for orientation in (unit, unit[::-1])
        for offset in range(period)
    ]
    return min(rotations)


def _linear_single_bond_key(mol: Chem.Mol, backbone: tuple[int, ...]) -> str | None:
    """Reduce only unbranched, nonstereo, all-single-bond periodic windows.

    Ordinary RDKit canonical SMILES does not equate ``*C*`` with ``*CC*``.
    Branched/ring/multiple-bond repeat windows need a separate vetted polymer
    canonicalizer; pretending that they are solved would hide false duplicates.
    """
    tokens = _linear_single_tokens(mol, backbone)
    return f"linear_single:{_minimal_linear_tokens(tokens)!r}" if tokens else None


# "strict": reject fused/bridged ring systems touching the backbone; "protect_system": protect the whole system


def _protected_indices(mol: Chem.Mol, ends: tuple[int, int]) -> tuple[tuple[int, ...], frozenset[int]]:
    # RDKit GetShortestPath(i, i) asserts internally, but *C* is a valid
    # repeat unit whose two polymerization dummies share one internal atom.
    backbone = (ends[0],) if ends[0] == ends[1] else tuple(Chem.GetShortestPath(mol, ends[0], ends[1]))
    if not backbone:
        raise InvalidPSmilesError("disconnected", "terminal attachment atoms have no connecting path")
    path_atoms = set(backbone)
    rings = tuple(frozenset(ring) for ring in mol.GetRingInfo().AtomRings())
    touched = [i for i, ring in enumerate(rings) if ring & path_atoms]
    if RING_POLICY == "protect_system" and touched:
        # union of every ring connected (through shared atoms) to a ring that touches the backbone path
        system = set(touched)
        grew = True
        while grew:
            grew = False
            covered = set().union(*(rings[i] for i in system))
            for j, ring in enumerate(rings):
                if j not in system and ring & covered:
                    system.add(j); grew = True
        touched = sorted(system)
    for i in (touched if RING_POLICY == "strict" else ()):
        if any(i != j and rings[i] & ring for j, ring in enumerate(rings)):
            raise InvalidPSmilesError(
                "ambiguous_ring_system",
                "a fused, spiro, or bridged ring intersects the backbone; its boundary is excluded",
            )
    protected = frozenset(path_atoms.union(*(rings[i] for i in touched)))
    return backbone, protected


def _side_sites(mol: Chem.Mol, protected: frozenset[int]) -> tuple[_Site, ...]:
    outside = {
        atom.GetIdx() for atom in mol.GetAtoms()
        if atom.GetIdx() not in protected and atom.GetAtomicNum() != 0
    }
    visited: set[int] = set()
    sites: list[_Site] = []
    for start in sorted(outside):
        if start in visited:
            continue
        component = {start}
        pending = [start]
        visited.add(start)
        while pending:
            atom = mol.GetAtomWithIdx(pending.pop())
            for neighbor in atom.GetNeighbors():
                idx = neighbor.GetIdx()
                if idx in outside and idx not in visited:
                    visited.add(idx)
                    component.add(idx)
                    pending.append(idx)
        boundary: list[tuple[int, int, Chem.Bond]] = []
        for idx in component:
            for bond in mol.GetAtomWithIdx(idx).GetBonds():
                other = bond.GetOtherAtomIdx(idx)
                if other in protected:
                    boundary.append((other, idx, bond))
        # A side chain must be removable through exactly one *single* bond.
        # Multiple boundaries would splice/reconfigure the protected backbone.
        if len(boundary) != 1:
            continue
        anchor_idx, root_idx, bond = boundary[0]
        anchor = mol.GetAtomWithIdx(anchor_idx)
        if bond.GetBondType() != BondType.SINGLE or bond.GetIsAromatic() or bond.IsInRing():
            continue
        # Changing a substituent at a stereo center/alkene can silently invert
        # stereochemical meaning under RDKit's neighbor-order conventions.
        if anchor.GetChiralTag() != ChiralType.CHI_UNSPECIFIED:
            continue
        if any(b.GetStereo() != BondStereo.STEREONONE for b in anchor.GetBonds()):
            continue
        anchor_map = anchor.GetAtomMapNum()
        root_map = mol.GetAtomWithIdx(root_idx).GetAtomMapNum()
        sites.append(
            _Site(
                site_id=f"site_{anchor_map}_{root_map}",
                anchor_map=anchor_map,
                root_map=root_map,
                component_maps=tuple(sorted(mol.GetAtomWithIdx(idx).GetAtomMapNum() for idx in component)),
            )
        )
    return tuple(sorted(sites, key=lambda site: (site.anchor_map, site.root_map)))


@lru_cache(maxsize=8192)
def _inspect_cached(psmiles: str, max_heavy_atoms: int) -> tuple[ValidatedPSmiles, tuple[_Site, ...]]:
    mol = Chem.MolFromSmiles(psmiles, sanitize=False)
    if mol is None:
        raise InvalidPSmilesError("parse_error", "RDKit cannot parse the pSMILES")
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        raise InvalidPSmilesError("sanitization", f"RDKit rejected the graph: {exc}") from exc
    if len(Chem.GetMolFrags(mol)) != 1:
        raise InvalidPSmilesError("disconnected", "pSMILES must have exactly one connected component")
    dummies = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0]
    if len(dummies) != 2:
        raise InvalidPSmilesError("terminal_dummies", f"expected exactly two * atoms, found {len(dummies)}")
    if mol.GetNumAtoms() <= 2:
        raise InvalidPSmilesError("missing_internal_atom", "two bare dummies do not form a repeat unit")
    ends: list[int] = []
    for atom in dummies:
        if atom.GetDegree() != 1:
            raise InvalidPSmilesError("dummy_degree", "each polymerization dummy must be terminal")
        if atom.GetIsotope() or atom.GetFormalCharge() or atom.GetNumRadicalElectrons():
            raise InvalidPSmilesError("dummy_label", "terminal dummies must be uncharged, unlabeled * atoms")
        bond = atom.GetBonds()[0]
        if bond.GetBondType() != BondType.SINGLE:
            raise InvalidPSmilesError("dummy_bond", "each dummy must have one single bond")
        neighbor = atom.GetNeighbors()[0]
        if neighbor.GetAtomicNum() == 0:
            raise InvalidPSmilesError("missing_internal_atom", "terminal dummies need non-dummy neighbors")
        ends.append(neighbor.GetIdx())
    num_heavy = sum(atom.GetAtomicNum() > 1 for atom in mol.GetAtoms())
    if num_heavy > max_heavy_atoms:
        raise InvalidPSmilesError("too_large", f"{num_heavy} heavy atoms exceed limit {max_heavy_atoms}")
    _assign_maps(mol)
    backbone, protected = _protected_indices(mol, (ends[0], ends[1]))
    sites = _side_sites(mol, protected)
    unmapped = _canonical_unmapped(mol)
    # Keep the historical W1 editor key unchanged.  A separate safe scoring
    # input can normalize a narrowly proved aromatic repeat without silently
    # changing old DFT train splits, dedup counts, or edit-history semantics.
    key = _linear_single_bond_key(mol, backbone) or f"graph:{unmapped}"
    result = ValidatedPSmiles(
        psmiles=unmapped,
        mapped_psmiles=Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
        canonical_key=key,
        protected_atom_maps=tuple(sorted(mol.GetAtomWithIdx(i).GetAtomMapNum() for i in protected)),
        backbone_atom_maps=tuple(mol.GetAtomWithIdx(i).GetAtomMapNum() for i in backbone),
        site_ids=tuple(site.site_id for site in sites),
        max_heavy_atoms=max_heavy_atoms,
    )
    return result, sites


def validate_psmiles(psmiles: str, *, max_heavy_atoms: int = DEFAULT_MAX_HEAVY_ATOMS) -> ValidatedPSmiles:
    """Validate a connected pSMILES and assign persistent, unique atom maps.

    ``*C*`` is valid (both terminal dummies share a single internal atom).
    Sources with zero permitted side chains are valid and have no legal edits.
    Raises ``InvalidPSmilesError`` with a stable ``.code`` on rejection.
    """
    if not isinstance(psmiles, str) or not psmiles.strip():
        raise InvalidPSmilesError("parse_error", "pSMILES must be a nonempty string")
    if isinstance(max_heavy_atoms, bool) or not isinstance(max_heavy_atoms, int) or max_heavy_atoms < 1:
        raise ValueError("max_heavy_atoms must be a positive integer")
    return _inspect_cached(psmiles.strip(), max_heavy_atoms)[0]


@lru_cache(maxsize=64)
def _fragment_template(fragment_id: str) -> tuple[Chem.Mol, int, int]:
    frag = Chem.MolFromSmiles(FRAGMENTS[fragment_id])
    if frag is None:
        raise RuntimeError(f"invalid predefined fragment {fragment_id!r}")
    dummies = [atom for atom in frag.GetAtoms() if atom.GetAtomicNum() == 0]
    if len(dummies) != 1 or dummies[0].GetDegree() != 1:
        raise RuntimeError(f"fragment {fragment_id!r} has no unique attachment point")
    dummy = dummies[0]
    if dummy.GetBonds()[0].GetBondType() != BondType.SINGLE:
        raise RuntimeError(f"fragment {fragment_id!r} does not use a single attachment bond")
    return frag, dummy.GetIdx(), dummy.GetNeighbors()[0].GetIdx()


def _graft(mol: Chem.Mol, site: _Site, fragment_id: str) -> Chem.Mol:
    frag, dummy_idx, root_idx = _fragment_template(fragment_id)
    old_map_ids = {atom.GetAtomMapNum() for atom in mol.GetAtoms()}
    remove_indices = sorted(
        (atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomMapNum() in site.component_maps),
        reverse=True,
    )
    rw = Chem.RWMol(mol)
    for idx in remove_indices:
        rw.RemoveAtom(idx)
    anchor_idx = next(
        atom.GetIdx() for atom in rw.GetAtoms() if atom.GetAtomMapNum() == site.anchor_map
    )
    new_indices: dict[int, int] = {}
    next_map = 1
    for atom in frag.GetAtoms():
        if atom.GetIdx() == dummy_idx:
            continue
        copied = Chem.Atom(atom)
        if atom.GetIdx() == root_idx:
            # This stable attachment-root map makes a site ID survive one edit.
            copied.SetAtomMapNum(site.root_map)
        else:
            while next_map in old_map_ids:
                next_map += 1
            copied.SetAtomMapNum(next_map)
            old_map_ids.add(next_map)
            next_map += 1
        new_indices[atom.GetIdx()] = rw.AddAtom(copied)
    for bond in frag.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if dummy_idx not in (a, b):
            rw.AddBond(new_indices[a], new_indices[b], bond.GetBondType())
    rw.AddBond(anchor_idx, new_indices[root_idx], BondType.SINGLE)
    candidate = rw.GetMol()
    try:
        Chem.SanitizeMol(candidate)
    except Exception as exc:
        raise IllegalEditError("valence", f"RDKit cannot sanitize this fragment graft: {exc}") from exc
    return candidate


def _protected_signature(mol: Chem.Mol, protected_maps: tuple[int, ...]) -> tuple[tuple, tuple, tuple]:
    maps = set(protected_maps)
    atom_signatures = tuple(
        sorted(
            (
                atom.GetAtomMapNum(),
                atom.GetAtomicNum(),
                atom.GetFormalCharge(),
                atom.GetIsotope(),
                atom.GetIsAromatic(),
                atom.GetNumExplicitHs(),
                atom.GetNumImplicitHs(),
                int(atom.GetChiralTag()),
            )
            for atom in mol.GetAtoms() if atom.GetAtomMapNum() in maps
        )
    )
    bond_signatures = tuple(
        sorted(
            (
                min(bond.GetBeginAtom().GetAtomMapNum(), bond.GetEndAtom().GetAtomMapNum()),
                max(bond.GetBeginAtom().GetAtomMapNum(), bond.GetEndAtom().GetAtomMapNum()),
                str(bond.GetBondType()),
                bond.GetIsAromatic(),
                str(bond.GetStereo()),
            )
            for bond in mol.GetBonds()
            if bond.GetBeginAtom().GetAtomMapNum() in maps
            and bond.GetEndAtom().GetAtomMapNum() in maps
        )
    )
    end_signatures = tuple(
        sorted(
            (atom.GetAtomMapNum(), atom.GetNeighbors()[0].GetAtomMapNum())
            for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0
        )
    )
    return atom_signatures, bond_signatures, end_signatures


def _perform(
    base: ValidatedPSmiles,
    site: _Site,
    fragment_id: str,
    used_sites: tuple[str, ...],
    visited: tuple[str, ...],
) -> EditResult:
    candidate = _graft(base.mol, site, fragment_id)
    try:
        validated = validate_psmiles(
            Chem.MolToSmiles(candidate, canonical=True, isomericSmiles=True),
            max_heavy_atoms=base.max_heavy_atoms,
        )
    except InvalidPSmilesError as exc:
        raise IllegalEditError(exc.code, f"edited graph failed validation: {exc}") from exc
    if validated.protected_atom_maps != base.protected_atom_maps:
        raise IllegalEditError("protected_backbone", "protected path or complete ring atom maps changed")
    if validated.backbone_atom_maps not in (base.backbone_atom_maps, base.backbone_atom_maps[::-1]):
        raise IllegalEditError("protected_backbone", "mapped shortest backbone path changed")
    if _protected_signature(base.mol, base.protected_atom_maps) != _protected_signature(
        validated.mol, base.protected_atom_maps
    ):
        raise IllegalEditError("protected_backbone", "backbone atom/bond identity or terminal connections changed")
    if validated.canonical_key == base.canonical_key:
        raise IllegalEditError("unchanged", "edit has no polymer-graph effect")
    if validated.canonical_key in visited:
        raise IllegalEditError("repeat_state", "edit returns to an already visited repeat unit")
    action = EditAction(site.site_id, fragment_id)
    return EditResult(
        psmiles=validated.psmiles,
        mapped_psmiles=validated.mapped_psmiles,
        canonical_key=validated.canonical_key,
        protected_atom_maps=validated.protected_atom_maps,
        backbone_atom_maps=validated.backbone_atom_maps,
        site_ids=validated.site_ids,
        max_heavy_atoms=validated.max_heavy_atoms,
        action=action,
        used_site_ids=(*used_sites, site.site_id),
        visited_keys=(*visited, base.canonical_key, validated.canonical_key)
        if not visited else (*visited, validated.canonical_key),
    )
