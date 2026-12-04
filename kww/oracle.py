"""Frozen property oracles trained on polyOne labels: SMILES transformer (TF-A, TF-B) and polyBERT fingerprint heads (PB3)."""
from __future__ import annotations

import re

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

_TOK = re.compile(r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])")
PAD, UNK, CLS = 0, 1, 2


def tokenize(s: str) -> list[str]:
    return _TOK.findall(s)


class Vocab:
    def __init__(self, tokens: list[str]):
        self.itos = ["<pad>", "<unk>", "<cls>"] + tokens
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def encode(self, s: str, max_len: int) -> list[int]:
        ids = [CLS] + [self.stoi.get(t, UNK) for t in tokenize(s)]
        return ids[:max_len]


def random_smiles(canon: str) -> str:
    m = Chem.MolFromSmiles(canon)
    if m is None:
        return canon
    return Chem.MolToSmiles(m, canonical=False, doRandom=True)


# ---------------------------------------------------------------- graph featurisation
ELEMS = [0, 1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53]  # 0 = '*'
_EL = {z: i + 1 for i, z in enumerate(ELEMS)}
HYB = {Chem.HybridizationType.SP: 1, Chem.HybridizationType.SP2: 2, Chem.HybridizationType.SP3: 3}
BT = {Chem.BondType.SINGLE: 0, Chem.BondType.DOUBLE: 1, Chem.BondType.TRIPLE: 2, Chem.BondType.AROMATIC: 3}
N_ATOM_FEATS = 6
N_ELEM, N_DEG, N_CHG, N_HS, N_HYB = len(ELEMS) + 2, 8, 5, 6, 5


def graph_arrays_mol(m):
    n = m.GetNumAtoms()
    x = np.zeros((n, N_ATOM_FEATS), dtype=np.int16)
    dummies = []
    for a in m.GetAtoms():
        i = a.GetIdx()
        z = a.GetAtomicNum()
        x[i] = (_EL.get(z, len(ELEMS) + 1), min(a.GetDegree(), 7), a.GetFormalCharge() + 2,
                min(a.GetTotalNumHs(), 5), HYB.get(a.GetHybridization(), 0),
                int(a.GetIsAromatic()) + 2 * int(a.IsInRing()))
        if z == 0:
            dummies.append(i)
    src, dst, et = [], [], []
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        t = BT.get(b.GetBondType(), 0) + 4 * int(b.IsInRing())
        src += [i, j]; dst += [j, i]; et += [t, t]
    if len(dummies) == 2:  # periodic closure of the repeat unit
        src += dummies; dst += dummies[::-1]; et += [8, 8]
    return x, np.array([src, dst], dtype=np.int64).reshape(2, -1), np.array(et, dtype=np.int16)


# ---------------------------------------------------------------- models
class TfOracle(nn.Module):
    def __init__(self, vocab_size, n_out, d=384, layers=8, heads=6, max_len=256, drop=0.0):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, n_out))

    def forward(self, ids):
        pad = ids == PAD
        h = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        h = self.norm(self.enc(h, src_key_padding_mask=pad))
        keep = (~pad).unsqueeze(-1).to(h.dtype)
        mean = (h * keep).sum(1) / keep.sum(1).clamp(min=1)
        return self.head(torch.cat([h[:, 0], mean], -1))


# ---------------------------------------------------------------- inference wrapper
class Oracle:
    """Transformer oracle checkpoint; predict(list[str]) -> (N, n_props) numpy in raw units. Counts queries."""

    def __init__(self, path: str, device="cuda", batch=1024):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert ck["arch"] == "tf"
        self.arch, self.props = ck["arch"], ck["props"]
        self.mean, self.std = np.array(ck["mean"], np.float32), np.array(ck["std"], np.float32)
        self.device, self.batch = device, batch
        self.vocab = Vocab(ck["vocab"][3:])
        self.max_len = ck["cfg"]["max_len"]
        self.net = TfOracle(len(ck["vocab"]), len(self.props), **ck["cfg"])
        self.net.load_state_dict(ck["state"])
        self.net.to(device).eval()
        self.queries = 0

    @torch.no_grad()
    def predict(self, smiles: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(smiles), self.batch):
            seqs = [self.vocab.encode(s, self.max_len) for s in smiles[i:i + self.batch]]
            L = max(map(len, seqs))
            ids = torch.zeros(len(seqs), L, dtype=torch.long)
            for k, q in enumerate(seqs):
                ids[k, :len(q)] = torch.tensor(q)
            out.append(self.net(ids.to(self.device)).float().cpu().numpy())
        self.queries += len(smiles)
        return np.concatenate(out) * self.std + self.mean


# ---------------------------------------------------------------- polyBERT-fingerprint oracle (frozen encoder + MLP head ensemble)
class PbHead(nn.Module):
    def __init__(self, n_out, hidden=2048, layers=3):
        super().__init__()
        mods, d = [], 600
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.GELU()]; d = hidden
        self.net = nn.Sequential(*mods, nn.Linear(d, n_out))

    def forward(self, x):
        return self.net(x)


class PbOracle:
    """Same interface as Oracle (predict(list[str]) -> (N, n_props) raw units, counts queries)."""
    arch = "pb"

    def __init__(self, ck, device="cuda", batch=1024):
        from .pbcommon import load_pb
        self.props = ck["props"]; self.device, self.batch = device, batch
        self.mean, self.std = np.array(ck["mean"], np.float32), np.array(ck["std"], np.float32)
        self.mu, self.sd = ck["mu"].to(device), ck["sd"].to(device)
        self.heads = []
        for st in ck["heads"]:
            h = PbHead(len(self.props), ck["hidden"], ck["layers"]); h.load_state_dict(st); self.heads.append(h.to(device).eval())
        self.tok, self.enc = load_pb(device)
        self.queries = 0

    @torch.no_grad()
    def embed(self, smiles):
        from .pbcommon import embed_batch
        order = np.argsort([len(s) for s in smiles], kind="stable"); out = torch.empty(len(smiles), 600, device=self.device)
        for i in range(0, len(order), self.batch):
            idx = order[i:i + self.batch]
            out[torch.from_numpy(idx).to(self.device)] = embed_batch([smiles[j] for j in idx], self.tok, self.enc, self.device)
        return out

    @torch.no_grad()
    def predict_emb(self, e):
        x = (e.float() - self.mu) / self.sd
        y = torch.stack([h(x) for h in self.heads]).mean(0)
        return y.float().cpu().numpy() * self.std + self.mean

    @torch.no_grad()
    def predict(self, smiles: list[str]) -> np.ndarray:
        self.queries += len(smiles)
        return np.concatenate([self.predict_emb(self.embed(smiles[i:i + 8192])) for i in range(0, len(smiles), 8192)])


def load_oracle(path: str, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return PbOracle(ck, device) if ck.get("arch") == "pb" else Oracle(path, device=device)
