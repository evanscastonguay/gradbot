"""Kyutai STT Speech Backend: `kyutai/stt-1b-en_fr-candle` on MLX.

Decided by the ticket-01 spike (ADR 0001 addendum): the `-candle` repo is
used because it ships the 4 extra semantic-VAD heads (the `-mlx` repo does
not). The LM is quantized (4 bits by default; VAD heads stay bf16) and the
Mimi audio encoder runs on MLX.

Config (env, read once at construction):
- `GRADIUM_LOCAL_STT_BITS`: 4 (default), 8, or 0 (bf16).
- `GRADIUM_LOCAL_STT_ALLOW_DOWNLOAD=1`: allow fetching weights from the
  Hugging Face hub (setup only). Otherwise weights are read from the local
  cache only, as with `HF_HUB_OFFLINE=1`.

Weights load once; every websocket gets a fresh `LmGen` and its own
transformer KV cache. Mimi's streaming state lives in the shared encoder,
so the newest stream owns the model: an older stream that is still open
(gradbot drops its old stream when it restarts STT) gets inert steps.
MLX is not thread-safe; the server already serializes every call behind
the shared inference lock.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np

from .base import BackendLoadError
from .base import SttBackend
from .base import SttStep
from .base import SttStream
from .base import SttWord
from .base import VadPrediction

log = logging.getLogger(__name__)

HF_REPO = "kyutai/stt-1b-en_fr-candle"
# Horizon labels for the 4 VAD heads; gradbot reads entry 2 (head 2).
HORIZONS_S = (0.5, 1.0, 2.0, 3.0)
# Heads read 0.0 for the first steps of a stream and need ~6 steps to rise
# even on silence; report "inactive" until the model has settled so a new
# stream opened while the bot speaks is not taken for a barge-in.
MASKED_STEPS = 8
PADDING_TOKENS = (0, 3)
# LmGen preallocates (1, 33, max_steps) int32; 22_500 steps = 30 min.
MAX_STEPS = 22_500

_MASKED = [VadPrediction(h, 1.0) for h in HORIZONS_S]


def _download(filename: str, allow_download: bool) -> str:
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(HF_REPO, filename, local_files_only=not allow_download)
    except Exception as e:  # LocalEntryNotFoundError, network errors...
        raise BackendLoadError(
            f"Kyutai STT weights not available: {HF_REPO}/{filename} is not in "
            f"the Hugging Face cache ({type(e).__name__}). Download them once "
            f"with network access (~2.2 GB):\n"
            f"    uv run huggingface-cli download {HF_REPO}\n"
            f"or start the server once with GRADIUM_LOCAL_STT_ALLOW_DOWNLOAD=1."
        ) from e


def _weight_files(raw: dict) -> list[str]:
    return [
        raw.get("moshi_name", "model.safetensors"),
        raw["mimi_name"],
        raw["tokenizer_name"],
    ]


class KyutaiSttBackend(SttBackend):
    name = "kyutai"
    sample_rate = 24_000

    @classmethod
    def missing_offline(cls) -> list[str]:
        try:
            raw = json.loads(Path(_download("config.json", False)).read_text())
            for filename in _weight_files(raw):
                _download(filename, False)
        except BackendLoadError as e:
            return [str(e).splitlines()[0]]
        return []

    frame_size = 1920

    def __init__(self) -> None:
        bits = int(os.environ.get("GRADIUM_LOCAL_STT_BITS", "4"))
        if bits not in (0, 4, 8):
            raise BackendLoadError(f"GRADIUM_LOCAL_STT_BITS must be 0, 4 or 8: {bits}")
        allow = os.environ.get("GRADIUM_LOCAL_STT_ALLOW_DOWNLOAD") == "1"
        if os.environ.get("HF_HUB_OFFLINE", "") not in ("", "0"):
            allow = False

        t0 = time.monotonic()
        raw = json.loads(Path(_download("config.json", allow)).read_text())
        weights, mimi_weights, tokenizer = (
            _download(f, allow) for f in _weight_files(raw)
        )

        import mlx.core as mx
        import mlx.nn as nn
        import sentencepiece
        from moshi_mlx import models

        cfg = models.LmConfig.from_config_dict(raw)
        model = models.Lm(cfg)
        model.set_dtype(mx.bfloat16)
        model.load_pytorch_weights(weights, cfg, strict=True)
        if bits:
            nn.quantize(
                model,
                bits=bits,
                group_size=64 if bits == 8 else 32,
                class_predicate=lambda p, m: (
                    (isinstance(m, nn.Linear) and not p.startswith("extra_heads"))
                    or isinstance(m, nn.Embedding)
                ),
            )
        mimi = models.mimi.Mimi(
            models.mimi_202407(max(cfg.generated_codebooks, cfg.other_codebooks))
        )
        mimi.load_pytorch_weights(mimi_weights, strict=True)

        self._mx = mx
        self._models = models
        self.cfg = cfg
        self.model = model
        self.mimi = mimi
        self.text_tok = sentencepiece.SentencePieceProcessor(tokenizer)
        self.audio_delay_s = float(raw["stt_config"]["audio_delay_seconds"])
        self.delay_in_frames = self.audio_delay_s * self.sample_rate / self.frame_size
        self._owner: KyutaiSttStream | None = None
        log.info(
            "Kyutai STT loaded (%s, bits=%s) in %.1fs",
            HF_REPO,
            bits or 16,
            time.monotonic() - t0,
        )

    def warmup(self) -> None:
        self.mimi.warmup()
        self.model.warmup()
        stream = self.new_stream("en")
        for _ in range(MASKED_STEPS + 2):
            stream.step(np.zeros(self.frame_size, np.float32))
        stream.close()

    def new_stream(self, language: str) -> KyutaiSttStream:
        return KyutaiSttStream(self)

    def _activate(self, stream: KyutaiSttStream) -> None:
        self.mimi.reset_all()
        self.model.transformer_cache = stream.cache
        self._owner = stream


class KyutaiSttStream(SttStream):
    def __init__(self, backend: KyutaiSttBackend) -> None:
        from moshi_mlx import utils

        self.b = backend
        self.cache = backend.model.transformer.make_rot_cache()
        self.gen = backend._models.LmGen(
            model=backend.model,
            max_steps=MAX_STEPS,
            text_sampler=utils.Sampler(top_k=25, temp=0),
            audio_sampler=utils.Sampler(top_k=250, temp=0.8),
            check=False,
        )
        self.step_idx = 0
        self.pending: SttWord | None = None  # word still receiving pieces
        backend._activate(self)

    def step(self, frame: np.ndarray) -> SttStep:
        b, mx = self.b, self.b._mx
        idx = self.step_idx
        self.step_idx += 1
        if b._owner is not self or self.gen.step_idx >= MAX_STEPS:
            # Superseded by a newer stream (or out of preallocated steps):
            # keep the step cadence, report nothing.
            return SttStep(vad=list(_MASKED))
        codes = b.mimi.encode_step(mx.array(frame, dtype=mx.float32)[None, None])
        codes = codes.transpose(0, 2, 1)[:, :, : b.cfg.other_codebooks]
        text_token, heads = self.gen.step_with_extra_heads(codes[0])
        token = text_token[0].item()
        probs = [h[0, 0, 0].item() for h in heads]

        words: list[SttWord] = []
        if token not in PADDING_TOKENS:
            piece = b.text_tok.id_to_piece(token)
            if piece.startswith("▁"):
                if self.pending is not None:
                    words.append(self.pending)
                start = max(0.0, idx * (b.frame_size / b.sample_rate) - b.audio_delay_s)
                self.pending = SttWord(piece[1:], round(start, 3))
            elif self.pending is not None:
                self.pending = SttWord(self.pending.text + piece, self.pending.start_s)
        elif self.pending is not None:
            # A padding token ends the current word.
            words.append(self.pending)
            self.pending = None

        if idx < MASKED_STEPS:
            vad = list(_MASKED)
        else:
            vad = [VadPrediction(h, float(p)) for h, p in zip(HORIZONS_S, probs)]
        return SttStep(vad=vad, words=words)

    def close(self) -> None:
        if self.b._owner is self:
            self.b._owner = None
