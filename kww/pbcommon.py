"""Frozen polyBERT (local weights) -> mean-pooled 600-d fingerprints; canonical strings are fed as polyOne-style '[*]' strings."""
import os
import torch

from .paths import POLYBERT_WEIGHTS

os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def to_pb(s: str) -> str:
    return s.replace("*", "[*]")


def load_pb(device="cuda"):
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(POLYBERT_WEIGHTS)
    model = AutoModel.from_pretrained(POLYBERT_WEIGHTS, use_safetensors=True, dtype=torch.float32).to(device).eval()
    return tok, model


@torch.no_grad()
def embed_batch(strings, tok, model, device="cuda", max_len=512):
    enc = tok([to_pb(s) for s in strings], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
    h = model(**enc).last_hidden_state.float()
    m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
