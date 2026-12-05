# ADR 0001: Local-only demo via a Fake Gradium Server

Date: 2026-12-05
Status: Accepted

## Context

We want a gradbot demo that runs fully offline on a 16 GB Apple M1. gradbot's LLM is already pluggable (any OpenAI-compatible endpoint, so Ollama works), but STT and TTS are hard-wired to the `gradium` Rust client in `gradbot_lib` (`speech_to_text.rs`, `text_to_speech.rs`), which talks to Gradium's cloud over websockets.

The Gradium client's base URL is configurable everywhere (`GRADIUM_BASE_URL`), and a non-https base URL yields plain `ws://`. gradbot uses only a small subset of the protocol, but relies on precise semantics: STT `step` messages every ~80 ms including silence, a `vad[2].inactivity_prob` that drives turn-taking/barge-in thresholds (0.8 / 0.4 / 0.5), and TTS 48 kHz PCM with cumulative audio and per-word timings.

## Decision

1. **Impersonate Gradium rather than abstract it.** Build a local Fake Gradium Server (Python) that implements the subset of Gradium's STT/TTS websocket protocol gradbot uses, and point gradbot at it via configuration. No Rust changes.
   - Rejected: a pluggable STT/TTS backend inside `gradbot_lib`. It would mean threading traits through `multiplex.rs`, `lib.rs`, both server binaries and the pyo3 bindings (est. 2–4 days vs 1–2), complicate the Python wheel build if models run in-process, diverge from upstream, and would not simplify the turn-taking contract — the local backend must produce the same inactivity probabilities and timed audio either way.
2. **STT: Kyutai `stt-1b-en_fr` on MLX**, because it streams words and has semantic VAD heads that map almost directly onto `vad[...].inactivity_prob` (Gradium's protocol mirrors Kyutai's delayed-streams STT). Fallback if a time-boxed spike fails: Silero VAD + `mlx-whisper`.
3. **TTS: Kokoro by default, Kyutai TTS 1.6B opt-in.** Memory, not quality, decided this: 7B LLM + STT 1B + Kyutai TTS 1.6B approaches 16 GB with a browser open, risking swap and blowing the ~2 s turn latency target. Kokoro is tiny, fast and has English word timestamps; the cost is sentence-level buffering (~200–400 ms extra to first audio).

## Consequences

- Zero diff in gradbot's Rust and Python packages; rebasing on upstream is cheap. Only the demo launcher gains an optional allowlist.
- An extra local process and websocket hop; gradbot still requires a (dummy) `GRADIUM_API_KEY`.
- The Fake Gradium Server is coupled to an undocumented protocol; protocol tests plus one end-to-end test against the real gradbot engine guard against drift in future `gradium` crate versions.
- VAD calibration is the main quality risk and is checked first in the spike.
- Revisit option (1) only if the extra process/hop becomes a real problem.

## Addendum 2026-12-05: STT spike result (ticket 01): GO for Kyutai

Measured with `local/spike/stt_kyutai.py` on the 16 GB M1. The input was `local/gradium_local/tests/fixtures/weather_question.wav` (3.1 s of speech, 1.5 s of silence, plus 1.0 s of zeros added like a flush). `qwen2.5:7b` was resident in Ollama (4.8 GB, 100% GPU). Numbers are from a quiet machine, two runs each.

| Variant (LM weights / Mimi encoder) | RTF, LLM idle | step p95 | RTF while LLM is decoding | STT peak (MLX) |
|---|---|---|---|---|
| bf16 / rustymimi (CPU), stock | 0.85–0.87 | 79–82 ms | n/a (> 1) | 1.9 GiB |
| bf16 / MLX Mimi | 0.68–0.69 | 59–64 ms | 1.6 | 2.4 GiB |
| q8 / MLX Mimi | 0.48 | 43 ms | 0.93 | 2.2 GiB |
| q8 / rustymimi pipelined on a thread | 0.41–0.42 | 36–39 ms | 2.0 (CPU contention) | 1.8 GiB |
| **q4 / MLX Mimi (chosen)** | **0.41** | 36 ms | **0.77** | 1.8–1.9 GiB |

- The VAD heads exist only in `kyutai/stt-1b-en_fr-candle`. The `-mlx` repo has no `extra_heads`. Load the candle repo with `Lm.load_pytorch_weights`. Quantization leaves the 4 VAD heads in bf16.
- Every variant gave the same transcript: "Hi there, can you tell me what the weather will be like in Paris tomorrow?" That is one fixture, so it is not a WER study.
- **VAD (head 2 = gradbot `vad[2]`):** the maximum during speech was 0.15–0.18, below 0.4 (pass). It rose above 0.8 0.46 s after the audio went silent (pass, target ≤ 1 s), then hovered at 0.82–0.93 until about 1.7 s of silence and reached 1.0 after that. Heads 0 and 1 also pass. Head 3 is too slow (1.3–1.7 s). The exploration notes saw about 1.2–1.5 s on another clip, so expect 0.5–1.5 s depending on how "finished" the sentence sounds.
- **Start of every stream:** the first 4 steps (0.32 s) are 0.0 on all heads, which gradbot reads as speech and could treat as barge-in. On pure silence, head 2 only reaches 0.8 at step 6. The real backend must force `inactivity_prob = 1.0` for the first 8 steps (0.64 s) of each stream.
- **Memory:** STT peaks at about 1.9 GiB with q4 (process RSS 1.5 GiB). Ollama `qwen2.5:7b` is 4.8 GB. The total is about 6.7 GB. Swap did not grow during the idle-LLM runs.
- **Risk:** STT and the LLM share the GPU. While Ollama decodes, STT runs at about 0.8× real time and Ollama slows from 12.3 to 11 tok/s. Replies are short, so STT falls only a fraction of a second behind and catches up at RTF 0.4 afterwards. Barge-in detection during a long LLM generation may lag by up to about 0.5 s. Re-measure once TTS (Kokoro) is in the loop.
- The Silero + `mlx-whisper` fallback was not measured, because Kyutai passed the bar.

Decision: the STT Speech Backend is Kyutai `stt-1b-en_fr-candle`, quantized to 4 bits, with the MLX Mimi encoder. Keep `bits=8` as a config option if accuracy problems appear.

## Addendum 2026-12-05: process exit crash with Kyutai STT + Kokoro (ticket 05)

A process that has loaded both `sentencepiece` (Kyutai STT tokenizer) and spaCy (Kokoro's misaki G2P) dies with SIGBUS at interpreter exit: sentencepiece's static `absl::Flag` destructors write into a read-only page of its own `__DATA_CONST` segment. Minimal repro: `import sentencepiece, spacy; spacy.blank("en")` then exit (exit 138 and a macOS crash report). `sentencepiece` 0.2.1 crashes the same way; 0.1.99 has no Python 3.12 wheel and a source build failed, so 0.2.0 stays pinned.

Decision: the Fake Gradium Server's CLI flushes its output and leaves with `os._exit` after a clean shutdown (including after uvicorn re-raises SIGINT/SIGTERM), so C++ static destructors never run. The same applies to `gradium-local --download` (setup) and to the test session when both libraries are loaded. Slow tests check exit code 0 and that no new crash report appears. Revisit when a fixed sentencepiece wheel ships.

## Addendum 2026-12-05: read-only voice catalog (ticket 06)

Offline, gradbot's `load_catalog` gets an error from `GET {GRADIUM_BASE_URL}/voices/` and returns `[]`; `simple_chat`'s frontend then refuses to start a session ("Select a voice first"). The original decision (catalog not emulated, empty picker is fine) was wrong for `simple_chat`.

Decision: the Fake Gradium Server serves `GET .../voices/` (list) and `.../voices/{uid}` in the shape the Python `gradium` client returns (`uid`, `name`, `language`, `description`, `tags` with `region`/`gender`), generated from the Voice Mapping table, `simple_chat`'s default voice first. Names are Gradium's; region/gender tags describe the local Kokoro voice. Write endpoints (design, clone, upload) stay out of scope. gradbot caches the catalog per launcher process, so the launcher must start after the server (as `run` does); a launcher started against a server without this endpoint keeps an empty picker until restarted.

## Addendum 2026-12-05: LLM shim between gradbot and Ollama (ticket 06)

gradbot forwards LLM text to TTS only when its buffer ends with a space or punctuation (`multiplex.rs`, `llm_to_tts`). Ollama streams tokens with a leading space (`" often"`), so the buffer only ends at punctuation, and the reply reaches TTS one clause or sentence at a time. Measured with `session_probe` (simple_chat, 6 runs each, a second stack running on the same machine): first LLM word to first TTS audio median 1.48 s direct versus 0.96 s through a re-chunking proxy; end of speech to first reply audio median 3.01 s versus 2.54 s. Buffering the first chunk early in Kokoro alone cannot help, because the text has not arrived yet.

Decision: `run` starts `localmode.llm_shim` (stdlib, port 11435, `LOCAL_LLM_SHIM_PORT`), a pass-through proxy to Ollama that holds each streamed chunk's trailing partial word until the next chunk, so every chunk ends at a word boundary. `LLM_BASE_URL` points at the shim. Tool calls, finish events and non-streaming requests pass through, with held text flushed first. This adds one stdlib process and no gradbot change. The cost is one token of delay per word.

## Addendum 2026-12-05: latency first (smaller LLM, shorter first TTS chunk)

Measured on the real stack (16 GB M1, nothing else running): `local/localmode/src/localmode/session_probe.py` speaks five `say` questions plus one with a 0.7 s mid-sentence pause into simple_chat in real time, twice per variant. Each probe reports when gradbot flushes, ends the turn, gets the first LLM word and the first TTS audio, timed from the end of speech. Medians cover the 8 single-turn runs per variant.

| Variant | First audio (median / p90) | End of turn | → first LLM word | → first TTS audio |
|---|---|---|---|---|
| baseline: `qwen2.5:7b`, 5-word first Kokoro chunk | 2.61 / 3.14 s | 0.61 | 0.98 | 1.02 |
| separate STT and TTS inference locks | 2.95 / 3.51 s | 0.62 | 1.00 | 1.39 |
| VAD head 1 (1 s horizon) reported as `vad[2]` | 2.77 / 3.34 s | 0.59 | 0.97 | 1.29 |
| VAD head 0 (0.5 s horizon) reported as `vad[2]` | 2.96 / 3.27 s | 0.59 | 1.00 | 1.33 |
| `qwen2.5:3b` | 1.97 / 2.15 s | 0.59 | 0.48 | 0.85 |
| **`qwen2.5:3b`, 3-word first chunk** | **1.62 / 1.65 s** | 0.59 | 0.44 | 0.58 |
| `qwen2.5:3b`, 2-word first chunk | 1.57 / 1.66 s | 0.63 | 0.46 | 0.48 |

Micro-benchmarks:
- **LLM, Ollama direct, simple_chat prompt, warm.** Time to first token, time to 5 words, and tokens per second:
  - `qwen2.5:7b`: 0.41 s, 1.03 s, 11.5 tok/s.
  - `qwen2.5:3b`: 0.25 s, 0.46 s, 24 tok/s.
  - `llama3.2:1b`: 0.17 s, 0.35 s, 37 tok/s. Its facts were wrong ("Toronto was the capital").
- **Kokoro on CPU, synthesis per chunk:**

  | Words | Synthesis |
  |---|---|
  | 1 | 313 ms |
  | 2 | 340 ms |
  | 3 | 364 ms |
  | 5 | 448 ms |
  | 10 | 814 ms |
  | 20 | 1285 ms |

- **Moonshine streaming STT (`moonshine-voice` 0.1.6, tiny/small/medium, CPU)**, same WAVs:
  - Compute is about 2 ms per 80 ms update, and all transcripts were correct.
  - Its VAD completes an utterance 0.36–0.79 s after speech ends (median about 0.75 s), slower than Kyutai's end of turn (0.59 s including gradbot's 0.5 s flush).
  - It also splits at the 0.7 s pause.
  - It has no inactivity probability, so it would need an added VAD to drive gradbot's turn-taking.

Findings:
- End of turn is about 0.6 s in every variant: VAD crossing 0.8 takes about 0.2–0.4 s, and the flush about 0.26 s. STT is about a quarter of the latency, and no STT change measured here reduced it. Every variant also splits the turn at a 0.7 s pause.
- The time goes to the LLM and to Kokoro waiting for, then synthesizing, its first chunk. The 3B halves both: it reaches 5 words in 0.46 s instead of 1.03 s. A 3-word first chunk saves another 0.35 s.

Decision:
- The default LLM becomes `qwen2.5:3b`, and the Kokoro first chunk is cut at 3 words (`GRADIUM_LOCAL_KOKORO_FIRST_WORDS`, default 3).
- `LLM_MODEL=qwen2.5:7b` stays available for smarter replies at about 1 s more per turn.
- Kyutai STT, VAD head 2 and the single inference lock are kept. The trial knobs for those were removed.
- Licence cost: `qwen2.5:3b` is under the Qwen Research License (non-commercial research use), not Apache 2.0.
- fantasy_shop tool-call reliability with the 3B is not measured yet (the 7B made 0/5 purchases).
- Not reproduced here: the 2.5–4 s end-of-turn delays seen live with a real microphone while talking over the bot. Re-measure at the rehearsal.
