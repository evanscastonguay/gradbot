"""Kyutai TTS Speech Backend (opt-in): `kyutai/tts-1.6b-en_fr` on MLX.

`KyutaiTtsBackend` owns the Gradium-facing behaviour: Voice Mapping, text
buffering (shared with Kokoro, see `chunking.py`), word timings and 48 kHz
output. The model sits behind a small synthesizer interface
(`synthesize(words, voice) -> Iterator[Frame]`): one 80 ms frame of 24 kHz
audio per model step, plus the words that start in it. The real one,
`KyutaiSynthesizer`, is the only place mlx/moshi_mlx are imported.

Streaming: text is spoken per chunk (first chunk after 3 words, then whole
sentences/clauses), but each chunk's audio is streamed frame by frame as
the model generates it; the server pulls one frame at a time under the
shared inference lock, so STT steps interleave. True word-level streaming
(one generation fed as words arrive) needs a custom loop that idles the
model while text is late; not done (see ADR 0001 addendum).

Word timings come from the model's own text stream: a word starts at the
step where the state machine consumes it (audio frame k plays step k, the
1.28 s acoustic delay is already removed from the emitted frames).

Config (env, read once at construction):
- `GRADIUM_LOCAL_KYUTAI_TTS_BITS`: 8 (default), 4, or 0 (bf16): quantizes
  the depformer and the main transformer's self-attention and gating, as
  upstream `tts_mlx.py --quantize` does. Measured on an M1: 4 bits is a
  little faster but garbles the speech; bf16 is ~4x slower than 8 bits.
- `GRADIUM_LOCAL_KYUTAI_TTS_ALLOW_DOWNLOAD=1`: allow fetching weights and
  voices from the Hugging Face hub (setup only; ignored when
  `HF_HUB_OFFLINE` is set). Otherwise the local cache only.
- `GRADIUM_LOCAL_KYUTAI_TTS_FIRST_WORDS` (default 3),
  `GRADIUM_LOCAL_KYUTAI_TTS_IDLE_S` (default 0.4): as for Kokoro.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Protocol

import numpy as np

from ..voices import DEFAULT_KYUTAI_VOICE
from ..voices import kyutai_voice
from ..voices import kyutai_voices_in_use
from .base import BackendLoadError
from .base import TtsBackend
from .base import TtsChunk
from .base import TtsStream
from .base import TtsWord
from .chunking import FIRST_CHUNK_WORDS
from .chunking import ChunkedTtsStream

log = logging.getLogger("gradium_local.kyutai_tts")

TTS_REPO = "kyutai/tts-1.6b-en_fr"
# Pinned so a cached snapshot is found offline and never silently changes.
TTS_REVISION = "f65439609986c392cb12df63938abcc550c3fb15"
VOICE_REPO = "kyutai/tts-voices"
VOICE_REVISION = "323332d33f997de8394f24a193e1a76df720e01a"
MODEL_RATE = 24_000
OUT_RATE = 48_000
STEP_S = 0.08  # Mimi frame: 1920 samples at 24 kHz, 12.5 Hz
DEFAULT_IDLE_S = 0.4
WARMUP_TEXT = "Hello there, warming up."
# Generation settings from upstream delayed-streams-modeling tts_mlx.py.
TEMP = 0.6
CFG_CONDITIONING = 1.0
INITIAL_PADDING = 2
FINAL_PADDING = 2
# The upstream stop rule (final_padding steps after the text) clipped the
# last word ("2347" spoken as "2340"): keep generating past it until a
# frame is quiet, at most MAX_TAIL_STEPS more.
TAIL_QUIET_RMS = 0.01
MAX_TAIL_STEPS = 25
MAX_PADDING = 8


@dataclass(frozen=True)
class Frame:
    """One model step: 80 ms of 24 kHz float32 audio, and the words (index
    into the synthesized word list, start in seconds from the start of this
    synthesis) that start no later than the end of this frame."""

    pcm: np.ndarray
    starts: list[tuple[int, float]] = field(default_factory=list)


class Synthesizer(Protocol):
    def warmup(self) -> None: ...

    def synthesize(self, words: list[str], voice: str) -> Iterator[Frame]: ...


class Upsampler:
    """24 -> 48 kHz linear interpolation that is continuous across frames
    (each output frame starts with the midpoint from the previous frame's
    last sample), so 80 ms frames join without a click."""

    def __init__(self) -> None:
        self._last = 0.0

    def __call__(self, pcm: np.ndarray) -> np.ndarray:
        pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if not len(pcm):
            return pcm
        prev = np.concatenate([[self._last], pcm[:-1]]).astype(np.float32)
        out = np.empty(2 * len(pcm), dtype=np.float32)
        out[0::2] = (prev + pcm) / 2
        out[1::2] = pcm
        self._last = float(pcm[-1])
        return out


class KyutaiTtsStream(ChunkedTtsStream):
    def __init__(
        self,
        synth: Synthesizer,
        voice: str,
        idle_flush_s: float | None,
        first_words: int = FIRST_CHUNK_WORDS,
    ):
        # No "starving" cut: every chunk costs ~1.4 s of fixed model steps
        # (acoustic delay + padding), so fewer, longer chunks are faster.
        super().__init__(idle_flush_s, first_words, starving_cut=False)
        self._synth = synth
        self._voice = voice
        self._upsample = Upsampler()

    def _speak(self, text: str) -> Iterator[TtsChunk]:
        words = text.split()
        if not words:
            return
        frames = self._synth.synthesize(words, self._voice)
        reported: set[int] = set()
        offset = 0.0  # seconds of this chunk's audio already yielded
        # Hold one frame back so words the model never timed can ride on
        # the last frame of the chunk.
        held = next(frames, None)
        if held is None:  # nothing generated: still release the words
            held = Frame(np.zeros(int(STEP_S * MODEL_RATE), np.float32))
        while held is not None:
            following = next(frames, None)
            pcm = self._upsample(held.pcm)
            dur = len(pcm) / OUT_RATE
            timed = []
            for i, start in held.starts:
                if i not in reported and 0 <= i < len(words):
                    reported.add(i)
                    timed.append((i, max(0.0, start - offset)))
            if following is None:
                timed += [(i, dur) for i in range(len(words)) if i not in reported]
                timed.sort()
            self._produced(dur)
            offset += dur
            yield TtsChunk(
                pcm=pcm,
                sample_rate=OUT_RATE,
                words=[TtsWord(words[i], s, dur) for i, s in timed],
            )
            held = following


def _allow_download() -> bool:
    if os.environ.get("HF_HUB_OFFLINE", "") not in ("", "0"):
        return False
    return os.environ.get("GRADIUM_LOCAL_KYUTAI_TTS_ALLOW_DOWNLOAD") == "1"


def _hint() -> str:
    return (
        "Download them once with network access (~4.1 GB): "
        "LOCAL_TTS=kyutai local/bin/setup, or start the server once with "
        "GRADIUM_LOCAL_KYUTAI_TTS_ALLOW_DOWNLOAD=1."
    )


def _fetch(repo: str, revision: str, filename: str, allow: bool) -> str:
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(
            repo, filename, revision=revision, local_files_only=not allow
        )
    except Exception as e:  # LocalEntryNotFoundError, network errors...
        raise BackendLoadError(
            f"Kyutai TTS files not available: {repo}/{filename} is not in the "
            f"Hugging Face cache ({type(e).__name__}). {_hint()}"
        ) from e


def _voice_file(voice: str, raw: dict) -> str:
    model_id = raw["model_id"]
    return f"{voice}.{model_id['sig']}@{model_id['epoch']}.safetensors"


class KyutaiSynthesizer:
    """The real model. Load once; `synthesize` is a generator that runs one
    model step per frame pulled. A newer synthesis supersedes an older one
    still being pulled (the model's caches are shared): the old generator
    just stops."""

    def __init__(self, voices: set[str], bits: int, allow_download: bool):
        t0 = time.monotonic()
        raw = json.loads(
            Path(
                _fetch(TTS_REPO, TTS_REVISION, "config.json", allow_download)
            ).read_text()
        )
        weights, mimi_weights, tokenizer = (
            _fetch(TTS_REPO, TTS_REVISION, f, allow_download)
            for f in (raw["moshi_name"], raw["mimi_name"], raw["tokenizer_name"])
        )
        voice_paths = {
            v: _fetch(VOICE_REPO, VOICE_REVISION, _voice_file(v, raw), allow_download)
            for v in sorted(voices)
        }

        import mlx.core as mx
        import mlx.nn as nn
        import sentencepiece
        from moshi_mlx import models
        from moshi_mlx.models.tts import TTSModel

        cfg = models.LmConfig.from_config_dict(raw)
        # Upstream workaround for the ring KV-cache bug in moshi_mlx <= 0.3.0.
        cfg.transformer.max_seq_len = cfg.transformer.context
        model = models.Lm(cfg)
        model.set_dtype(mx.bfloat16)
        model.load_pytorch_weights(weights, cfg, strict=True)
        if bits:
            nn.quantize(model.depformer, bits=bits)
            for layer in model.transformer.layers:
                nn.quantize(layer.self_attn, bits=bits)
                nn.quantize(layer.gating, bits=bits)
        mimi = models.mimi.Mimi(models.mimi_202407(cfg.generated_codebooks))
        mimi.load_pytorch_weights(mimi_weights, strict=True)
        tts = TTSModel(
            model,
            mimi,
            sentencepiece.SentencePieceProcessor(tokenizer),
            temp=TEMP,
            cfg_coef=1.0,
            max_padding=MAX_PADDING,
            initial_padding=INITIAL_PADDING,
            final_padding=FINAL_PADDING,
            voice_repo=VOICE_REPO,
            raw_config=raw,
        )
        cfg_conditioning = CFG_CONDITIONING if tts.valid_cfg_conditionings else None
        self._attrs = {
            v: tts.make_condition_attributes([Path(p)], cfg_conditioning)
            for v, p in voice_paths.items()
        }
        mx.eval(model.parameters())
        self._mx = mx
        self.tts = tts
        self.max_steps = cfg.transformer.context
        self._generation = 0
        log.info(
            "Kyutai TTS loaded (%s, bits=%s, %d voices) in %.1fs",
            TTS_REPO,
            bits or 16,
            len(voice_paths),
            time.monotonic() - t0,
        )

    def warmup(self) -> None:
        for voice in sorted(self._attrs):
            for _ in self.synthesize(WARMUP_TEXT.split(), voice):
                pass

    def _entries(self, words: list[str]):
        """One or more `Entry` per client word (cleaned like upstream
        `script_to_entries`), and the client word index of each entry."""
        from moshi_mlx.models.tts import Entry

        tts = self.tts
        entries, owners = [], []
        for i, word in enumerate(words):
            clean = word.replace("’", "'")
            for ch in ":()":
                clean = clean.replace(ch, " " if ch == ":" else "")
            for sub in clean.split():
                tokens = tts.tokenizer.encode(sub)
                if not entries and tts.multi_speaker:
                    tokens.insert(0, tts.machine.token_ids.main)
                entries.append(Entry(tokens=tokens, text=sub))
                owners.append(i)
        return entries, owners

    def synthesize(self, words: list[str], voice: str) -> Iterator[Frame]:
        from moshi_mlx.models import LmGen
        from moshi_mlx.modules.conditioner import ConditionTensor
        from moshi_mlx.utils.sampling import Sampler

        mx, tts = self._mx, self.tts
        lm = tts.lm
        if voice not in self._attrs:
            voice = DEFAULT_KYUTAI_VOICE
        self._generation += 1
        me = self._generation
        entries, owners = self._entries(words)
        if not entries:
            return

        for c in lm.transformer_cache:
            c.reset()
        for c in lm.depformer_cache:
            c.reset()
        tts.mimi.reset_all()

        attrs = self._attrs[voice]
        ct = None
        for key, value in attrs.text.items():
            tensor = lm.condition_provider.condition_tensor(key, value).tensor.squeeze(
                0
            )
            ct = tensor if ct is None else ct + tensor
        ct = ConditionTensor(mx.stack([ct], axis=0))
        ((key, value),) = attrs.tensor.items()
        cross_src = lm.condition_provider.conditioners[key].condition(value)

        machine = tts.machine
        state = machine.new_state(entries)
        zero = machine.token_ids.zero
        step = 0

        def on_text(text_tokens):
            out, _ = machine.process(step, state, text_tokens.tolist()[0][0])
            text_tokens[:] = mx.array([out], dtype=mx.int64)[:, None]

        def on_audio(audio_tokens):
            for q in range(audio_tokens.shape[1]):
                if step < lm.delays[q] + tts.delay_steps:
                    audio_tokens[:, q] = zero

        gen = LmGen(
            lm,
            max_steps=self.max_steps,
            text_sampler=Sampler(temp=tts.temp),
            audio_sampler=Sampler(temp=tts.temp),
            batch_size=1,
            cfg_coef=1.0,
            on_text_hook=on_text,
            on_audio_hook=on_audio,
        )
        missing = lm.n_q - lm.dep_q
        input_tokens = mx.ones((1, missing), dtype=mx.int64) * zero
        word_start: dict[int, int] = {}  # client word -> consumption step
        emitted = 0
        last_rms = 1.0
        for step in range(self.max_steps):
            if self._generation != me:
                return  # superseded by a newer synthesis
            if state.end_step is not None:
                # Text done: audio lags by the acoustic delay. The model
                # can still be speaking then (long words such as numbers),
                # so run on until a quiet frame, within a bound.
                tail = step - (state.end_step + tts.delay_steps + tts.final_padding)
                if tail >= 0 and (last_rms < TAIL_QUIET_RMS or tail >= MAX_TAIL_STEPS):
                    return
            gen.step(input_tokens, ct=ct, cross_attention_src=cross_src)
            for k, consumed in enumerate(state.consumption_times):
                word_start.setdefault(owners[k], consumed)
            frame = gen.last_audio_tokens()
            if frame is None or not (frame != zero).all():
                continue
            pcm = tts.mimi.decode_step(frame[:, :, None])
            pcm = np.array(mx.clip(pcm[0, 0], -1, 1), dtype=np.float32)
            # Frame k plays text step k: report the words started by now
            # (the stream reports each word once).
            last_rms = float(np.sqrt(np.mean(pcm**2)))
            emitted += 1
            starts = [
                (i, s * STEP_S) for i, s in sorted(word_start.items()) if s < emitted
            ]
            yield Frame(pcm=pcm, starts=starts)


class KyutaiTtsBackend(TtsBackend):
    name = "kyutai"

    @classmethod
    def missing_offline(cls) -> list[str]:
        try:
            raw = json.loads(
                Path(_fetch(TTS_REPO, TTS_REVISION, "config.json", False)).read_text()
            )
            for f in (raw["moshi_name"], raw["mimi_name"], raw["tokenizer_name"]):
                _fetch(TTS_REPO, TTS_REVISION, f, False)
            for v in sorted(kyutai_voices_in_use()):
                _fetch(VOICE_REPO, VOICE_REVISION, _voice_file(v, raw), False)
        except BackendLoadError as e:
            return [str(e).split(" (")[0]]
        return []

    def __init__(
        self,
        synthesizer: Synthesizer | None = None,
        idle_flush_s: float | None = None,
        first_words: int | None = None,
    ):
        if synthesizer is None:
            bits = int(os.environ.get("GRADIUM_LOCAL_KYUTAI_TTS_BITS", "8"))
            if bits not in (0, 4, 8):
                raise BackendLoadError(
                    f"GRADIUM_LOCAL_KYUTAI_TTS_BITS must be 0, 4 or 8: {bits}"
                )
            synthesizer = KyutaiSynthesizer(
                kyutai_voices_in_use(), bits, _allow_download()
            )
        if idle_flush_s is None:
            idle_flush_s = float(
                os.environ.get("GRADIUM_LOCAL_KYUTAI_TTS_IDLE_S", DEFAULT_IDLE_S)
            )
        if first_words is None:
            first_words = int(
                os.environ.get(
                    "GRADIUM_LOCAL_KYUTAI_TTS_FIRST_WORDS", FIRST_CHUNK_WORDS
                )
            )
        if first_words < 1:
            raise BackendLoadError(
                f"GRADIUM_LOCAL_KYUTAI_TTS_FIRST_WORDS must be >= 1: {first_words}"
            )
        self._synth = synthesizer
        self.idle_flush_s = idle_flush_s or None
        self.first_words = first_words

    def warmup(self) -> None:
        self._synth.warmup()

    def new_stream(self, voice_id: str | None) -> TtsStream:
        voice = kyutai_voice(voice_id)
        log.info("TTS stream: voice_id %s -> Kyutai %s", voice_id, voice)
        return KyutaiTtsStream(self._synth, voice, self.idle_flush_s, self.first_words)
