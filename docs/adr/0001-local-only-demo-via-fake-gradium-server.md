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

## Addendum 2026-12-05: Kyutai TTS backend, standalone measurements (ticket 08)

Built: `GRADIUM_LOCAL_TTS=kyutai` (or `LOCAL_TTS=kyutai` for `setup`/`run`) selects `kyutai/tts-1.6b-en_fr` on MLX (`moshi-mlx` 0.3.0), pinned revisions, cache-only unless `GRADIUM_LOCAL_KYUTAI_TTS_ALLOW_DOWNLOAD=1` (`gradium-local --download` sets it). Text buffering is Kokoro's, now shared in `backends/chunking.py`: a 3-word first chunk, then sentences or clauses. The "starving" cut is off for Kyutai, because each chunk costs about 18 fixed model steps. Within a chunk, audio streams frame by frame: one 80 ms model step per frame, pulled one at a time under the shared inference lock, so STT steps interleave. Audio is upsampled from 24 to 48 kHz continuously across frames. Word timings come from the model's state machine: a word consumed at step k plays in audio frame k. The upstream stop rule (2 steps after the text plus the acoustic delay) clipped long last words ("2347" was heard as "2340"), so generation runs on until a quiet frame, at most 25 more steps. True word-level streaming (one generation fed while the LLM streams) was not attempted: MLX has no streaming-text API, and it would need a custom loop that idles the model while text is late.

Voices come from `kyutai/tts-voices`:
- Skyler → `unmute-prod-website/default_voice` (CC0).
- Grumbold → `vctk/p237_023`, a deep Scottish male (CC-BY 4.0).
- Princess → `vctk/p225_023`, a southern English female (CC-BY 4.0).

The `expresso/` and `ears/` voices are non-commercial, so they are not used. Kokoro stays the default.

Measured standalone (no server) on the 16 GB M1, **with the live demo resident** (gradium-local, launcher, Ollama `qwen2.5:3b`, Chrome) and the machine already swapping. Swap used grew from 3.8 GB to about 14 GB at its peak during these runs, and was 9.5 GB at the end, so all numbers are pessimistic for a quiet machine. Each figure is the median of 3 runs after warm-up (bf16: 1 run). "First audio" is the first 80 ms frame out of the synthesizer; "full" is the whole chunk. Kokoro synthesizes a chunk in one go, so its first audio equals its full time.

| Engine | Load (warm page cache) | Memory: MLX active / peak, process RSS | 3 words, first / full | 5 words | 10 words | 20 words (2 sentences), full and RTF |
|---|---|---|---|---|---|---|
| Kokoro (CPU), from the latency addendum | ~6 s cold | ~1 GB RSS | 364 ms | 448 ms | 814 ms | 1285 ms, ~0.2 |
| **Kyutai 8-bit (default)** | 0.9–1.4 s, plus 17–19 s warm-up (3 voices) | 3.4 GB after load; 3.9 / 4.7 GB after runs; RSS 2.6 GB | 2460–2670 / 5241–5919 ms | 2466–2664 / 6979–7804 ms | 2468–2677 / 8068–8762 ms | 13.3–13.9 s for 6.4–6.6 s of audio, RTF 2.0–2.2 |
| Kyutai 4-bit (garbled, rejected) | 1.4 s, plus 13.7 s warm-up | 2.2 GB after load; 2.8 / 3.6 GB after runs | 2006 / 4498 ms | 2015 / 5554 ms | 2006 / 6547 ms | 10.9 s for 7.0 s, RTF 1.55 |
| Kyutai bf16 | 1.5 s, plus 62 s warm-up | 3.7 GB after load; 4.2 / 5.3 GB after runs; RSS 4.0 GB | 9428 / 21005 ms | 9450 / 25434 ms | 9415 / 28965 ms | 47.5 s for 6.2 s, RTF 7.7 |

(8-bit: two runs at different swap levels, given as ranges.)

Per model step (80 ms of audio):
- 8-bit: ~138–148 ms.
- 4-bit: ~110 ms.
- bf16: ~500 ms. float16 gave the same ~510 ms unquantized, so M1's lack of native bf16 is not the cause.

Quantization uses the upstream scope: depformer, main self-attention and gating. The cross-attention cannot be quantized with `nn.quantize` in moshi-mlx 0.3.0, because it slices its raw weight.

**4-bit garbles the speech.** It is loud, speech-shaped noise: Kyutai STT transcribes nothing or unrelated words. A slow test now checks intelligibility with Kyutai STT (`test_speech_is_intelligible`). 8-bit transcribes essentially exactly.

Findings:
- **Not real time on this M1 at any usable precision.** Each 80 ms frame takes ≥ 138 ms at 8 bits (RTF ≈ 1.7 per step, 2.0–3.0 per chunk including the fixed steps). Playback would underrun inside every reply longer than a few words, and that is before STT and the LLM share the GPU.
- **First audio is ≥ 2.5 s per reply by construction.** Before the first frame, the model generates its 1.28 s acoustic delay (16 steps) plus 2 padding steps, so first audio ≈ 18 × step time. That is about 2.5 s at 8 bits, against Kokoro's 0.36 s for a 3-word chunk. Through the server, with words fed at 25/s, first audio was 2.96 s (Kokoro: 0.47 s). With ~1 s of end of turn and LLM on top, the end-to-end median would be ≥ 3.5 s, above the spec's 2.0 s bar.
- A dangling 3-word first chunk lets Kyutai improvise. "Hello there, how" became "how are you doing" before the next chunk's "can I help you today?". Kokoro does not do this.
- Kyutai TTS therefore fails the decision rule's latency and real-time conditions on this machine, even before the end-to-end A/B. The listening set (`kokoro_*.wav` and `kyutai_*.wav` at 8 bits, 48 kHz) is rendered for the presenter's preference. The end-to-end session_probe A/B on the real stack was not run: with first audio of 2.5–2.7 s from the TTS alone (above the 2.0 s end-to-end budget) and an RTF of about 2, Kyutai TTS could not pass, so the A/B was moot.

Decision: Kokoro stays the default. Kyutai TTS is an env opt-in: 8-bit by default, with `GRADIUM_LOCAL_KYUTAI_TTS_BITS=0` for bf16 and `4` available but garbled.

## Addendum 2026-12-05: LLM shim adapts requests and tool calls (ticket 06b)

fantasy_shop made 0 sword purchases with every local model (ticket 06). Traces of the exact requests and responses through the shim (`LOCAL_LLM_SHIM_TRACE=<file>`, kept as a diagnostic) showed four causes, none in the demo or gradbot:

- `qwen3:8b` was never running with thinking off. Ollama's OpenAI-compatible `/v1` endpoint ignores its native `"think": false` (Ollama 0.13.3): the reply streams as `delta.reasoning`, `content` stays empty, and gradbot speaks nothing. `/v1` honours `reasoning_effort: "none"`.
- gradbot sends no temperature, so Ollama uses the model's own (0.7 for qwen2.5). In a text-only replay of the same requests, the 3B attendant called `call_manager` in 1 of 2 runs at 0.7 and in 5 of 5 at 0.2; otherwise it only acts it out ("Fine, fine, I'll get the boss").
- Models sometimes write the call into the reply (`Call manager:{"reason": "customer insists"}`, `Call_manager{…}`). Ollama only parses Qwen's `<tool_call>` format, so gradbot spoke the JSON and no tool ran.
- The scripted customer (`shop_script`) never asked for the discount and stopped when the manager did not grant it unprompted, which a human player would not do.

Ruled out: context truncation. The fantasy_shop system prompt plus tools is ~3,000 tokens; the longest failing run reached ~3,600 of Ollama's default 4,096 (`/v1` cannot set `num_ctx`). Prompt-cache prefixes were stable across turns within a persona.

Decision:
- The shim rewrites `/chat/completions` requests: `think: false` → `reasoning_effort: "none"`, and `temperature` defaults to 0.2 (`--temperature`) when the request sets none. `local_env` now sets `LLM__EXTRA_CONFIG={"reasoning_effort": "none"}` for `qwen3*`.
- The shim turns tool calls written as text into `tool_calls` deltas. Text that could start one (a requested tool's name at a word start, in `snake_case`, spaced or joined; `<tool_call>`; `{"name"`) is held back; if a complete call to a requested tool follows, it is sent as a tool call, otherwise the text is released unchanged at the end of the reply. Normal replies are delayed by at most a partial word, which the re-chunker holds anyway.
- The scripted customer asks for the hero discount after its story, offers the ruby anyway after three story lines, then offers to buy for at most the gold it has. The judge ignores gradbot's own `reset_asr` tool.
- `qwen2.5:3b` stays the default: 5/5 purchases on the real stack. `qwen3:8b` with thinking really off makes the right tool calls (3/3 in the text-only replay) but is not usable for fantasy_shop on a 16 GB M1: 0/2 on the real stack (stopped early), because each persona switch costs ~37 s of prompt evaluation.

Consequence: fantasy_shop replies are slower than simple_chat (turn median 5.45 s in the 3B runs, measured with another VM running and 5.6–8.7 GB of swap): its prompt is about ten times longer, tool turns need two LLM round trips, and the persona switch makes Ollama re-read the whole prompt once. simple_chat stays at ~1.7 s (median 1.70 s, n=10, same session).
