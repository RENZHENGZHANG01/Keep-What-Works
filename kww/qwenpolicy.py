"""Pretrained-LLM (Qwen3-1.7B) + LoRA policy over the same legal (site, fragment) action set.
Text prompt -> hidden state at the last token -> factorised logits a_s + b_{s,f} (+STOP), exactly the form of the graph policy,
so SFT/RL/eval code paths and the exact query accounting are shared."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem

from .editor import _inspect_cached
from .paths import qwen_weights
from .policy import G_DEPTH, G_SEEN, MAX_SITES, N_FRAG
from .tasks import MAIN as PROPS, NP


def tagged_smiles(mapped: str, site_ids: list[str], used_ids: tuple[str, ...]) -> str:
    """Canonical SMILES; the root atom of every still-editable site carries its slot as atom-map number (1..8)."""
    _, sites = _inspect_cached(mapped, 128)
    mol = Chem.MolFromSmiles(mapped)
    want = {}
    for site in sites:
        if site.site_id in used_ids:
            continue
        want[site.root_map] = site_ids.index(site.site_id) + 1
    for a in mol.GetAtoms():
        a.SetAtomMapNum(want.get(a.GetAtomMapNum(), 0))
    return Chem.MolToSmiles(mol, canonical=True)


class TextStates:
    """states[i]['x0'] / states[i]['d1'][k] -> site-tagged SMILES of the parent / of its k-th one-edit child of tree i, computed lazily."""

    class _Children:
        def __init__(self, t):
            self.t, self.cache = t, {}

        def __getitem__(self, k):
            if k not in self.cache:
                t = self.t
                self.cache[k] = tagged_smiles(t["d1_mapped"][k], t["site_ids"], (t["site_ids"][int(t["t1_site"][k])],))
            return self.cache[k]

    class _State:
        def __init__(self, t):
            self.t, self.root, self.d1 = t, None, TextStates._Children(t)

        def __getitem__(self, key):
            if key == "d1":
                return self.d1
            if self.root is None:
                self.root = tagged_smiles(self.t["root_mapped"], self.t["site_ids"], ())
            return self.root

    def __init__(self, trees):
        self.items = [self._State(tr.t) for tr in trees]

    def __getitem__(self, i):
        return self.items[i]

    def __len__(self):
        return len(self.items)


def _num(x: float) -> str:
    return f"{max(-30.0, min(30.0, float(x))):+.1f}"


def build_text(tagged_smiles: str, gf: np.ndarray, step: int) -> str:
    seen = gf[G_SEEN] > 0.5
    if gf[G_DEPTH] > 0:                                   # deep editors, depth >= 2 (goal_feats depth feature)
        lines = [f"Polymer repeat unit edit, step {int(round(gf[G_DEPTH] * 6)) + 2} of an open-ended chain. Editable side chains are tagged with atom-map numbers."]
    else:
        lines = [f"Polymer repeat unit edit, step {step + 1} of at most 2. Editable side chains are tagged with atom-map numbers."]
    for j in range(NP):
        o = 7 * j
        if gf[o] < 0.5:
            continue
        lo, hi = gf[o + 4] * 3, gf[o + 5] * 3
        s = f"{PROPS[j]}: target {_num(lo)} to {_num(hi)}"
        s += f", now {_num(lo - gf[o + 1])} ({'ok' if gf[o + 3] > 0.5 else 'violated'})" if seen else ", now unknown"
        lines.append(s + f", parent level {_num(gf[o + 6])}")
    lines.append("SMILES: " + tagged_smiles)
    lines.append("Action:")
    return "\n".join(lines)


class QwenPolicy(nn.Module):
    is_text = True

    def __init__(self, path: str, lora_r: int = 32, lora_alpha: int = 64, dev: str = "cuda", grad_ckpt: bool = True):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model
        path = qwen_weights(path)
        self.path, self.lora_r, self.lora_alpha = path, lora_r, lora_alpha
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "right"
        base = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
        cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        self.peft = get_peft_model(base, cfg)
        if grad_ckpt:
            self.peft.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.peft.enable_input_require_grads()
        self.backbone = self.peft.get_base_model().model
        d = base.config.hidden_size
        self.site_head = nn.Linear(d, MAX_SITES + 1)          # a_s (+ STOP)
        self.site_emb = nn.Embedding(MAX_SITES, d)
        self.frag_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, N_FRAG))
        for m in (self.site_head, self.site_emb, self.frag_head):
            m.float()
        self.to(dev)
        self.dev = dev

    def trainable_state(self) -> dict:
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if "lora_" in k or k.startswith(("site_head", "site_emb", "frag_head"))}

    def load_trainable(self, sd: dict) -> None:
        missing = self.load_state_dict(sd, strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys

    def hidden_last(self, texts: list[str]) -> torch.Tensor:
        enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=640)
        ids, am = enc.input_ids.to(self.dev), enc.attention_mask.to(self.dev)
        h = self.backbone(input_ids=ids, attention_mask=am).last_hidden_state
        return h[torch.arange(len(h), device=h.device), am.sum(1) - 1].float()

    def raw_logits(self, texts: list[str]) -> torch.Tensor:
        """(B, 8*N_FRAG+1): site*N_FRAG+frag, then STOP.  logit(s,f) = a_s + b_{s,f}; masked softmax outside."""
        h = self.hidden_last(texts)
        a = self.site_head(h)                                                    # (B,9)
        e = self.site_emb.weight[None].expand(len(h), -1, -1)                    # (B,8,d)
        b = self.frag_head(torch.cat([h[:, None].expand(-1, MAX_SITES, -1), e], -1))   # (B,8,N_FRAG)
        lg = a[:, :MAX_SITES, None] + b
        return torch.cat([lg.reshape(len(h), -1), a[:, MAX_SITES:]], -1)
