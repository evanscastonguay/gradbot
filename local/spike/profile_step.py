"""Split per-step cost into Mimi encode vs LM step, for a given quantization / Mimi backend.

    uv run python profile_step.py [--bits 8|4] [--mimi rust|mlx]
"""

import argparse
import time

import mlx.core as mx
import numpy as np
from moshi_mlx import models, utils

from stt_kyutai import load

ap = argparse.ArgumentParser()
ap.add_argument("--bits", type=int, default=0)
ap.add_argument("--mimi", default="rust")
args = ap.parse_args()

model, cfg, text_tok, audio_tok, _ = load(args.bits, args.mimi)
gen = models.LmGen(model=model, max_steps=200, text_sampler=utils.Sampler(temp=0),
                   audio_sampler=utils.Sampler(temp=0.8), check=False)
rng = np.random.default_rng(0)
enc, lm = [], []
for i in range(100):
    f = (rng.standard_normal(1920) * 0.05).astype(np.float32)
    t0 = time.perf_counter()
    toks = audio_tok(f)[:, :, : cfg.other_codebooks]
    mx.eval(toks)
    t1 = time.perf_counter()
    tt, heads = gen.step_with_extra_heads(toks[0])
    tt[0].item(); [h[0, 0, 0].item() for h in heads]
    t2 = time.perf_counter()
    if i >= 10:
        enc.append(t1 - t0); lm.append(t2 - t1)
print(f"bits={args.bits or 16} mimi={args.mimi}: encode p50 {np.median(enc)*1e3:.1f} ms, LM step p50 "
      f"{np.median(lm)*1e3:.1f} ms, total p50 {(np.median(enc)+np.median(lm))*1e3:.1f} ms; "
      f"peak MLX {mx.get_peak_memory()/2**30:.2f} GiB")
