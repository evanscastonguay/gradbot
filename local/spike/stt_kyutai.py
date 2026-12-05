"""Spike (ticket 01): stream a WAV through Kyutai stt-1b-en_fr on MLX in 80 ms frames,
printing words with start times, per-step semantic-VAD inactivity probabilities, RTF and memory.

    uv run python stt_kyutai.py [WAV] [--extra-silence 1.0] [--vad-table]

Uses the `-candle` repo (PyTorch-layout weights) because the `-mlx` repo ships without the
4 extra VAD heads. Loaded via `Lm.load_pytorch_weights`, as in Kyutai's stt_from_mic_mlx.py --vad.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import rustymimi
import sentencepiece
from huggingface_hub import hf_hub_download
from moshi_mlx import models, utils

from spike_lib import SAMPLE_RATE, STEP_S, frames, read_wav, vad_verdict

HF_REPO = "kyutai/stt-1b-en_fr-candle"
# Horizon labels follow Gradium's `vad[i].horizon_s` shape; Kyutai doesn't document the exact
# values. gradbot/unmute both read head index 2.
HORIZONS_S = [0.5, 1.0, 2.0, 3.0]
DEFAULT_WAV = Path(__file__).resolve().parents[1] / "gradium_local/tests/fixtures/weather_question.wav"


class MlxMimiEncoder:
    """Streaming Mimi encoder on MLX: float32 frame (1920,) -> codes (1, 1, n_codebooks)."""

    def __init__(self, weights: str, n_cb: int):
        self.m = models.mimi.Mimi(models.mimi_202407(n_cb))
        self.m.load_pytorch_weights(weights, strict=True)
        self.m.warmup()
        self.m.reset_all()

    def __call__(self, frame: np.ndarray) -> mx.array:
        return self.m.encode_step(mx.array(frame)[None, None]).transpose(0, 2, 1)


def load(bits: int = 0, mimi_backend: str = "rust"):
    """Load Kyutai STT. bits=8/4 quantizes the LM (VAD heads stay bf16); mimi_backend="mlx"
    runs the Mimi audio encoder on the GPU instead of rustymimi on the CPU."""
    cfg_path = hf_hub_download(HF_REPO, "config.json")
    raw = json.loads(Path(cfg_path).read_text())
    weights = hf_hub_download(HF_REPO, raw.get("moshi_name", "model.safetensors"))
    mimi = hf_hub_download(HF_REPO, raw["mimi_name"])
    tok = hf_hub_download(HF_REPO, raw["tokenizer_name"])
    cfg = models.LmConfig.from_config_dict(raw)
    model = models.Lm(cfg)
    model.set_dtype(mx.bfloat16)
    model.load_pytorch_weights(weights, cfg, strict=True)
    text_tok = sentencepiece.SentencePieceProcessor(tok)
    n_cb = max(cfg.generated_codebooks, cfg.other_codebooks)
    if bits:
        nn.quantize(model, bits=bits, group_size=64 if bits == 8 else 32,
                    class_predicate=lambda p, m: (isinstance(m, nn.Linear) and not p.startswith("extra_heads"))
                    or isinstance(m, nn.Embedding))
    if mimi_backend == "mlx":
        audio_tok = MlxMimiEncoder(mimi, n_cb)
    else:
        rm = rustymimi.Tokenizer(mimi, num_codebooks=n_cb)
        audio_tok = lambda frame: mx.array(rm.encode_step(frame[None, None, :])).transpose(0, 2, 1)
    model.warmup()
    delay_s = raw["stt_config"]["audio_delay_seconds"]
    return model, cfg, text_tok, audio_tok, delay_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", nargs="?", default=str(DEFAULT_WAV))
    ap.add_argument("--extra-silence", type=float, default=1.0, help="zeros appended (like gradbot's flush)")
    ap.add_argument("--vad-table", action="store_true", help="print every step's 4 head probabilities")
    ap.add_argument("--bits", type=int, default=0, choices=[0, 8, 4], help="LM quantization (0 = bf16)")
    ap.add_argument("--mimi", default="rust", choices=["rust", "mlx"], help="Mimi encoder backend")
    ap.add_argument("--pipeline", action="store_true", help="overlap CPU Mimi encode with GPU LM step (rust only)")
    ap.add_argument("--json-out", help="write per-step probabilities + summary here")
    args = ap.parse_args()

    t0 = time.perf_counter()
    model, cfg, text_tok, audio_tok, delay_s = load(args.bits, args.mimi)
    load_s = time.perf_counter() - t0

    pcm = read_wav(args.wav)
    meta_path = Path(args.wav).with_suffix(".json")
    speech_end_s = json.loads(meta_path.read_text())["speech_end_s"] if meta_path.exists() else None
    pcm = np.concatenate([pcm, np.zeros(int(args.extra_silence * SAMPLE_RATE), np.int16)])
    audio_s = len(pcm) / SAMPLE_RATE

    gen = models.LmGen(
        model=model,
        max_steps=len(pcm) // 1920 + 8,
        text_sampler=utils.Sampler(top_k=25, temp=0),
        audio_sampler=utils.Sampler(top_k=250, temp=0.8),
        check=False,
    )

    probs: list[list[float]] = []
    step_times: list[float] = []
    words: list[tuple[float, str]] = []
    print(f"bits={args.bits or 16} mimi={args.mimi}{' pipelined' if args.pipeline else ''} load {load_s:.1f}s; streaming {audio_s:.2f}s of audio in 80 ms frames")
    # --pipeline: encode frame i+1 on a CPU thread (rustymimi) while the GPU runs LM step i.
    pool = ThreadPoolExecutor(1) if args.pipeline else None
    all_frames = list(frames(pcm))
    nxt = pool.submit(audio_tok, all_frames[0]) if pool else None
    for i, frame in enumerate(all_frames):
        ts = time.perf_counter()
        if pool:
            toks = nxt.result()
            if i + 1 < len(all_frames):
                nxt = pool.submit(audio_tok, all_frames[i + 1])
        else:
            toks = audio_tok(frame)
        toks = toks[:, :, : cfg.other_codebooks]
        text_token, heads = gen.step_with_extra_heads(toks[0])
        tt = text_token[0].item()
        p = [h[0, 0, 0].item() for h in heads]
        step_times.append(time.perf_counter() - ts)
        probs.append(p)
        if tt not in (0, 3):
            piece = text_tok.id_to_piece(tt)
            if piece.startswith("▁"):
                start = max(0.0, i * STEP_S - delay_s)
                words.append((start, piece[1:]))
                print(f"  [{start:5.2f}s] {piece[1:]}   (emitted at stream t={(i + 1) * STEP_S:.2f}s)", flush=True)
            elif words:
                words[-1] = (words[-1][0], words[-1][1] + piece)
                print(f"           +{piece}", flush=True)
        if args.vad_table:
            print(f"    step {i:3d} t={(i + 1) * STEP_S:5.2f}s  " + "  ".join(f"{h:.2f}" for h in p))

    compute = sum(step_times)
    rtf = compute / audio_s
    st = np.array(step_times[5:]) * 1000
    print("\ntranscript:", " ".join(w for _, w in words))
    print(f"RTF {rtf:.3f}  (compute {compute:.2f}s / audio {audio_s:.2f}s); "
          f"step ms p50 {np.percentile(st, 50):.1f} p95 {np.percentile(st, 95):.1f} max {st.max():.1f} (budget 80)")
    peak_mx = mx.get_peak_memory() / 2**30 if hasattr(mx, "get_peak_memory") else mx.metal.get_peak_memory() / 2**30
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS
    print(f"STT peak: MLX {peak_mx:.2f} GiB, process max RSS {rss:.2f} GiB")

    summary = {"rtf": rtf, "step_ms_p50": float(np.percentile(st, 50)), "step_ms_p95": float(np.percentile(st, 95)),
               "peak_mlx_gib": peak_mx, "max_rss_gib": rss, "transcript": " ".join(w for _, w in words)}
    if speech_end_s is not None:
        # The model lags the audio by delay_s; judge each head against when the audio actually stopped.
        for h, hs in enumerate(HORIZONS_S):
            v = vad_verdict([p[h] for p in probs], speech_end_s=speech_end_s, warmup_steps=12)
            print(f"VAD head {h} (~{hs}s): max during speech {v.max_in_speech:.2f}, "
                  f"> 0.8 after {v.rise_s if v.rise_s is None else round(v.rise_s, 2)}s of silence -> "
                  f"{'PASS' if v.passed else 'fail'}")
            summary[f"vad{h}"] = {"max_in_speech": v.max_in_speech, "rise_s": v.rise_s, "passed": v.passed}
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"summary": summary, "probs": probs}, indent=1))


if __name__ == "__main__":
    main()
