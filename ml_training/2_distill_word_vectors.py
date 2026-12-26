"""Step 2 - turn a small sentence model (all-MiniLM-L6-v2, Apache-2.0) into plain word vectors.

The sentence model needs PyTorch (hundreds of MB), which is far too big to ship. So every word piece in its vocabulary is
passed through the model once, the outputs are compressed with PCA and stored as int8. At run time only numpy is needed and
a sentence is embedded in well under a millisecond, offline. (Same idea as the "Model2Vec" technique.)

Needs torch + transformers, and the model in the local Hugging Face cache:
    python ml_training/2_distill_word_vectors.py
"""
from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

DIM = 256
OUT = Path(__file__).resolve().parent.parent / "signalstack" / "ml" / "models"
NAME = "sentence-transformers/all-MiniLM-L6-v2"


@torch.inference_mode()
def main():
    t0 = time.time()
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    tok, model = AutoTokenizer.from_pretrained(NAME), AutoModel.from_pretrained(NAME).eval()
    vocab = [w for w, _ in sorted(tok.get_vocab().items(), key=lambda kv: kv[1])]
    ids = torch.arange(len(vocab))
    cls, sep = tok.cls_token_id, tok.sep_token_id
    out = []
    for b in range(0, len(ids), 1024):
        chunk = ids[b:b + 1024]
        x = torch.stack([torch.full_like(chunk, cls), chunk, torch.full_like(chunk, sep)], 1)
        out.append(model(input_ids=x, attention_mask=torch.ones_like(x)).last_hidden_state.mean(1))
    V = torch.cat(out).numpy().astype(np.float64)
    V[[i for i, w in enumerate(vocab) if w.startswith("[") and w.endswith("]")]] = 0
    V -= V.mean(0)
    _, s, vt = np.linalg.svd(V, full_matrices=False)
    P = V @ vt[:DIM].T
    kept = float((s[:DIM] ** 2).sum() / (s ** 2).sum())
    scale = np.abs(P).max(0) / 127.0
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "word_vectors.npz", vectors=np.round(P / scale).astype(np.int8), scale=scale.astype(np.float32))
    (OUT / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    print(f"{len(vocab)} word pieces x {DIM} dims, {kept:.1%} of the variance kept, "
          f"{(OUT / 'word_vectors.npz').stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
