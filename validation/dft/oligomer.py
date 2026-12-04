"""pSMILES repeat unit -> capped n-mer (head-to-tail, both chain ends capped with H) and the ORCA input of the vertical gap / electron-affinity calculation."""
import os
from rdkit import Chem

XTB = os.environ.get("KWW_XTB", "xtb")      # GFN2-xTB executable


def nmer(psmiles: str, n: int) -> Chem.Mol:
    """Chain n copies of the repeat unit head-to-tail through the two [*] atoms; cap both ends with H."""
    m = Chem.MolFromSmiles(psmiles)
    dums = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
    assert len(dums) == 2, psmiles
    nat = m.GetNumAtoms()
    combo = m
    for _ in range(n - 1):
        combo = Chem.CombineMols(combo, m)
    rw = Chem.RWMol(combo)
    info = []
    for c in range(n):
        d0, d1 = (d + c * nat for d in dums)
        nb0 = [x.GetIdx() for x in rw.GetAtomWithIdx(d0).GetNeighbors()][0]
        nb1 = [x.GetIdx() for x in rw.GetAtomWithIdx(d1).GetNeighbors()][0]
        bt0 = rw.GetBondBetweenAtoms(d0, nb0).GetBondType()
        bt1 = rw.GetBondBetweenAtoms(d1, nb1).GetBondType()
        info.append((d0, nb0, bt0, d1, nb1, bt1))
    for c in range(n - 1):  # tail (d1) of unit c joins head (d0) of unit c+1
        _, _, _, _, nb1, bt1 = info[c]
        _, nb0n, bt0n, _, _, _ = info[c + 1]
        rw.AddBond(nb1, nb0n, bt1)
    kill = sorted([x for t in info for x in (t[0], t[3])], reverse=True)
    # keep the two outermost dummies as H caps: convert them to H, drop the inner ones
    head_dummy, tail_dummy = info[0][0], info[-1][3]
    for idx in kill:
        if idx in (head_dummy, tail_dummy):
            a = rw.GetAtomWithIdx(idx); a.SetAtomicNum(1); a.SetNoImplicit(True)
            b = rw.GetBondBetweenAtoms(idx, [x.GetIdx() for x in a.GetNeighbors()][0]); b.SetBondType(Chem.BondType.SINGLE)
    for idx in kill:
        if idx not in (head_dummy, tail_dummy):
            rw.RemoveAtom(idx)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    return Chem.AddHs(mol)


def bad_stereo(mol: Chem.Mol) -> bool:
    """True if a double bond keeps a stereo label but lost its reference atoms (happens in nmer() when a junction dummy was a stereo atom)."""
    return any(b.GetStereo() != Chem.BondStereo.STEREONONE and len(b.GetStereoAtoms()) != 2 for b in mol.GetBonds())


def nmer_zip(psmiles: str, n: int) -> Chem.Mol:
    """Same capped n-mer as nmer(), but the junctions are made with Chem.molzip, which keeps double-bond stereo at the junction
    (e.g. trans backbone C=C of ring-opening-metathesis polymers, '*/C=C/...'). Used only when nmer() gives bad_stereo()."""
    frags = []
    for c in range(n):
        m = Chem.MolFromSmiles(psmiles); d = [a for a in m.GetAtoms() if a.GetAtomicNum() == 0]
        assert len(d) == 2, psmiles
        d[0].SetAtomMapNum(c if c > 0 else 900); d[1].SetAtomMapNum(c + 1 if c < n - 1 else 901)   # head of unit c joins tail of unit c-1
        frags.append(m)
    combo = frags[0]
    for f in frags[1:]:
        combo = Chem.CombineMols(combo, f)
    rw = Chem.RWMol(combo)
    for a in rw.GetAtoms():                 # the two chain-end dummies become H caps
        if a.GetAtomMapNum() in (900, 901): a.SetAtomicNum(1); a.SetAtomMapNum(0); a.SetNoImplicit(True)
    z = Chem.molzip(rw.GetMol())
    Chem.SanitizeMol(z)
    return Chem.AddHs(z)


def orca_input(xyz: str, nprocs: int = 8, maxcore: int = 4000, method: str = "PBE0", basis: str = "def2-SVPD") -> str:
    """Two ORCA jobs in one input: neutral singlet (HOMO/LUMO + E) then anion doublet at the same geometry (vertical EA)."""
    hdr = f"! {method} {basis} D3BJ RIJCOSX def2/J TightSCF NoUseSym\n%pal nprocs {nprocs} end\n%maxcore {maxcore}\n%scf MaxIter 300 end\n"
    j1 = hdr + "%output Print[P_OrbEn] 2 end\n" + f"* xyz 0 1\n{xyz}\n*\n"
    j2 = hdr.replace("! ", "! UKS ", 1) + f"* xyz -1 2\n{xyz}\n*\n"
    return j1 + "\n$new_job\n" + j2
