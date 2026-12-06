# Spec: Fully offline local demo

Status: ready-for-agent
Related: ADR 0001 (local-only demo via a Fake Gradium Server), glossary in `CONTEXT.md`, operator runbook in `DEMO-LOCAL.md`

## Problem Statement

I want to show gradbot to someone as a live voice conversation running on my laptop, with **nothing leaving the machine**. Today that is impossible: even with a local LLM (gradbot already accepts any OpenAI-compatible endpoint), speech-to-text and text-to-speech go to Gradium's cloud, so the demo needs an API key, a network connection, and sends audio off the machine. Setting up a local stack by hand would mean understanding gradbot's Rust internals, picking models that fit a 16 GB M1 alongside an LLM, and getting turn-taking and barge-in to still feel natural. I want a demo I can start with one command, that works with Wi-Fi off, and that convincingly shows gradbot's strengths: fast turns, interruption, and tool calling.

## Solution

A **Local Mode** for the existing demos, delivered on a `local-demo` branch without changing gradbot's Rust code:

- A **Fake Gradium Server** runs on `127.0.0.1`, speaking the same websocket protocol gradbot's Gradium client already uses for streaming STT and TTS. gradbot is pointed at it purely through configuration (`GRADIUM_BASE_URL` plus a dummy API key).
- Behind it, local **Speech Backends** do the work: Kyutai `stt-1b-en_fr` on MLX for streaming STT (its semantic VAD heads drive turn-taking), and Kokoro for TTS. Kyutai TTS 1.6B is built as a second TTS backend and was evaluated against Kokoro: Kokoro is the default and Kyutai TTS an env opt-in (`LOCAL_TTS=kyutai`). Kyutai TTS was rejected on its standalone numbers on the 16 GB M1 (first audio 2.5–2.7 s, above the 2.0 s end-to-end budget; real-time factor ~2), so the end-to-end A/B was moot and not run (ADR 0001 Kyutai TTS addendum).
- The LLM is `qwen2.5:3b` (chosen for latency over `qwen2.5:7b`; ADR 0001 latency addendum) served by native Ollama through its OpenAI-compatible endpoint.
- A `setup` command downloads everything once while online; a `run` command starts and **warms up** every process, then prints the demo URL. After setup, `run` works with Wi-Fi off.
- The demos shown are `simple_chat` (basic conversation, barge-in) and `fantasy_shop` (multi-character, tool calls). Web-dependent demos are not mounted.
- An operator runbook (`DEMO-LOCAL.md`) explains setup, the demo script, and the Wi-Fi-off checklist.

## User Stories

### Presenter: setup

1. As a presenter, I want a single `setup` command, so that I don't have to know which models, packages, and binaries the demo needs.
2. As a presenter, I want `setup` to download all model weights (LLM, STT with its VAD heads, TTS; no separate VAD model, since the Kyutai STT spike passed) in one go, so that nothing is fetched later during the demo.
3. As a presenter, I want `setup` to be safe to re-run, so that a partial or interrupted setup can be completed without starting from scratch.
4. As a presenter, I want `setup` to verify prerequisites (Apple Silicon, ≥16 GB RAM, Ollama, uv, Rust toolchain, free disk) and stop with a clear message if one is missing, so that I don't discover problems mid-install.
5. As a presenter, I want `setup` to build the gradbot Python package from this checkout, so that the demo runs the exact code on the branch.
6. As a presenter, I want `setup` to report the total disk space it used, so that I know what I installed.

### Presenter: running the demo

7. As a presenter, I want a single `run` command, so that I can start the demo in seconds before an audience.
8. As a presenter, I want `run` to refuse to start if any model or dependency is not already cached locally, so that I find out before going offline rather than during the demo.
9. As a presenter, I want `run` to work with Wi-Fi turned off, so that I can prove the demo is fully local.
10. As a presenter, I want `run` to start Ollama only if it is not already running, so that it doesn't conflict with my existing Ollama setup.
11. As a presenter, I want `run` to warm up the LLM, STT, and TTS before printing the URL, so that the first spoken turn is not a multi-second cold start.
12. As a presenter, I want the LLM kept resident in memory for the session, so that later turns don't pay a reload penalty.
13. As a presenter, I want `run` to print exactly which URLs to open (one per demo), so that I don't have to remember paths.
14. As a presenter, I want every service bound to `127.0.0.1` only, so that nothing on the local network can reach the demo.
15. As a presenter, I want Ctrl-C to stop everything `run` started, and nothing it didn't start, so that cleanup is clean and my own Ollama keeps running.
16. As a presenter, I want logs from each process written to a local logs folder, so that I can diagnose a failed rehearsal afterwards.
17. As a presenter, I want session recording disabled by default, so that nothing a demo participant says is persisted to disk.
18. As a presenter, I want a clear error if a port is already taken, so that I can fix it rather than see a confusing failure.
19. As a presenter, I want to choose the LLM model through an environment variable, so that I can switch to the fallback model without editing code.
20. As a presenter, I want to switch the TTS engine from Kokoro to Kyutai TTS through an environment variable, so that I can try the higher-quality voice when memory allows.
20a. As a presenter, I want a measured, side-by-side comparison of Kyutai TTS and Kokoro (latency, memory, audio continuity, and how the voices sound to me), so that the demo uses whichever is actually better on this machine.

### Demo audience / conversation experience (`simple_chat`)

21. As a demo participant, I want the assistant to speak first, so that the conversation starts naturally.
22. As a demo participant, I want my speech transcribed while I'm still talking, so that the assistant can respond quickly once I stop.
23. As a demo participant, I want the assistant to answer within about two seconds of me finishing a sentence, so that it feels like a conversation.
24. As a demo participant, I want the assistant to notice when I've finished my turn without me pressing anything, so that the interaction is hands-free.
25. As a demo participant, I want to interrupt the assistant by speaking, and have it stop promptly, so that barge-in is visibly demonstrated.
26. As a demo participant, I want the assistant to remember only the words it actually spoke before I interrupted, so that its follow-up makes sense.
27. As a demo participant, I want the assistant to gently re-engage if I go quiet, so that there's no dead air.
28. As a demo participant, I want a pleasant, natural-sounding default voice, so that the demo is impressive.
29. As a demo participant, I want the live transcript shown on screen, so that the audience can follow what was heard and said.
30. As a presenter, I want the voice picker to list the voices that work offline, so that the UI doesn't show errors and `simple_chat` can start a session (it refuses to start without a selected voice).

### Demo audience / tool calling (`fantasy_shop`)

31. As a demo participant, I want to haggle for a sword with the shop attendant, so that the demo shows a tool-using agent with game state.
32. As a demo participant, I want the attendant and the manager to have clearly different voices, so that the multi-character switch is obvious.
33. As a demo participant, I want the game state on screen to update when the assistant calls a tool, so that tool calling is visible.
34. As a presenter, I want the local LLM to complete the sword purchase correctly at least 4 times out of 5, so that the tool-calling moment is reliable on stage.
35. As a presenter, I want to fall back to a stronger local model if the default one fails that bar, so that reliability doesn't depend on luck.

### Developer: Fake Gradium Server

36. As a developer, I want the Fake Gradium Server to implement the subset of the Gradium STT and TTS websocket protocol that gradbot actually uses, so that no Rust changes are needed.
37. As a developer, I want the server to accept the base URL with or without a trailing slash (including a doubled slash in the path), so that both Python and Rust configuration styles work.
38. As a developer, I want the server to accept any API key, so that a dummy `GRADIUM_API_KEY` satisfies gradbot's startup check.
39. As a developer, I want the STT endpoint to emit a `step` message roughly every 80 ms of received audio, including during silence, so that gradbot's flush and silence timers keep advancing.
40. As a developer, I want each STT `step` to carry a monotonically increasing `total_duration_s` derived from audio consumed, so that gradbot's flush logic terminates.
41. As a developer, I want each STT `step` to carry at least three VAD horizons whose third entry is a calibrated "inactivity" probability (high during silence, below 0.4 during speech), so that gradbot's end-of-turn, barge-in, and filler thresholds behave as designed.
42. As a developer, I want STT `text` messages with word start times emitted incrementally while the user speaks, so that turn-taking and interruption detection work.
43. As a developer, I want the TTS endpoint to start producing audio from partial text, so that first-audio latency stays low.
44. As a developer, I want TTS audio delivered as 48 kHz mono PCM chunks with cumulative start/stop times, so that gradbot's playback pacing and turn-end detection work without resampling on its side.
45. As a developer, I want per-word TTS `text` messages with start/stop times aligned to the audio, so that gradbot knows which words were actually spoken when interrupted.
46. As a developer, I want the TTS stream to end with `end_of_stream` after the client's `end_of_stream`, so that turns always complete.
47. As a developer, I want the server to send `ready` as its first message on every stream, so that the Gradium client's handshake succeeds.
48. As a developer, I want protocol errors returned as Gradium `error` messages, so that gradbot surfaces them instead of hanging.
49. As a developer, I want models loaded once at server start and shared across connections, so that per-turn TTS streams and STT reconnects are cheap.
50. As a developer, I want inference serialized behind a lock while multiple sockets stay open, so that overlapping streams don't corrupt model state on a single-user demo.
51. As a developer, I want the server to tolerate STT reconnects and reset per-stream time on each new stream, so that gradbot's reconnect logic works.
52. As a developer, I want Gradium `voice_id`s mapped to local voices through one mapping table, with unknown IDs falling back to a default voice, so that demos work unchanged and voices are easy to retune.
53. As a developer, I want the STT backend and TTS backend selectable independently behind a small backend interface, so that the Silero+Whisper fallback and Kyutai TTS upgrade can be swapped in without touching protocol code.
54. As a developer, I want a health endpoint on the Fake Gradium Server, so that `run` can wait until it is ready.
55. As a developer, I want a warm-up routine per backend, so that `run` can pre-load and pre-compile models.

### Developer: demos and launcher

56. As a developer, I want the combined demo launcher to accept an allowlist of demos to mount, so that web-dependent demos are not loaded in Local Mode.
57. As a developer, I want the launcher's default behavior (mount everything) unchanged when no allowlist is set, so that the change is upstream-friendly.
58. As a developer, I want no changes to gradbot's Rust code or to the demos' Python logic, so that rebasing on upstream stays painless.

### Maintainer: verification and docs

59. As a maintainer, I want automated protocol tests against the Fake Gradium Server, so that protocol regressions are caught quickly.
60. As a maintainer, I want one end-to-end test that drives the real gradbot engine against the Fake Gradium Server with a stub LLM, so that I know the fake really satisfies gradbot's Rust client.
61. As a maintainer, I want a manual Wi-Fi-off checklist in the runbook, so that a rehearsal verifies the real acceptance bar.
62. As a maintainer, I want an ADR recording why a Fake Gradium Server was chosen over a pluggable Rust backend, and why Kokoro is the default TTS, so that future contributors understand the trade-offs.
63. As a maintainer, I want a glossary of the Local Mode vocabulary, so that docs, code, and conversations use the same terms.
64. As a maintainer, I want model licences and attributions documented, so that the demo can be shown publicly in good conscience.
65. As a presenter, I want the runbook to recommend headphones and Chrome, and to document speaker/Safari behavior, so that I avoid known pitfalls on stage.

## Implementation Decisions

**Architecture**
- Local Mode replaces Gradium cloud by impersonation, not by abstraction: a Fake Gradium Server speaks Gradium's websocket protocol; gradbot is redirected to it purely by configuration (`GRADIUM_BASE_URL=http://127.0.0.1:8765/api`, dummy `GRADIUM_API_KEY`). The Gradium client switches to `ws://` for non-https base URLs, so no TLS is needed. No changes to gradbot's Rust crates or Python bindings.
- The Fake Gradium Server is a standalone Python project (own uv environment, pinned dependencies, Python 3.12) living in a new top-level local-mode folder, separate from the demos' environment so MLX/torch dependencies don't leak into gradbot.
- Processes: native Ollama (`:11434`), Fake Gradium Server (`:8765`), combined demo launcher (`:8000`). All bound to `127.0.0.1`.

**Fake Gradium Server — protocol contract (the subset gradbot uses)**
- Transport: one websocket per stream; endpoints `speech/asr` and `speech/tts` under the base path; JSON text frames only (binary frames are a hard error in the client); audio base64-encoded inside JSON; auth headers accepted and ignored; tolerate a doubled slash in the path.
- STT stream:
  - Client → server: `setup` (model name, `input_format: "pcm"`, `json_config` with `language`), `audio` (base64 s16le mono **24 kHz**), `end_of_stream`. `flush` is accepted but gradbot does not use it.
  - Server → client: `ready` first; then `step` every ~80 ms of audio consumed — including silence — with monotonic `total_duration_s` and a `vad` array of ≥3 `{horizon_s, inactivity_prob}` entries; `text` with `text` and `start_s` as words are recognized; `end_text` optional; `end_of_stream` on close; `error` on failure.
  - Calibration targets for `vad[2].inactivity_prob` (gradbot's thresholds): > 0.8 means end of turn and allows tool-wait fillers; < 0.4 while the bot speaks means barge-in; ≤ 0.5 can trigger STT restart. Kyutai's semantic VAD heads feed this directly; other horizons come from the other heads or duplicate entry 2.
  - Per-stream time starts at 0 and resets on every new connection; no session cap.
- TTS stream:
  - Client → server: `setup` (model name, `voice_id` possibly null, `json_config` with `padding_bonus`/`rewrite_rules` — accepted and ignored), `text` chunks of roughly one word, `end_of_stream`.
  - Server → client: `ready` first; `audio` chunks (base64 s16le mono **48 kHz**) with cumulative `start_s`/`stop_s`; per-word `text` with `start_s`/`stop_s` aligned to audio; `end_of_stream` after the client's end of stream.
  - Text buffering: the default TTS synthesizes at sentence/clause boundaries (punctuation) or after a short idle; the Kyutai TTS upgrade streams word by word.
  - Word timings: from the TTS engine's timestamps when available, otherwise distributed evenly across the chunk's audio duration.
  - Resampling: Kokoro's 24 kHz output is resampled to 48 kHz before sending.
- Health endpoint for readiness; warm-up hooks per backend.

**Speech Backends**
- Internal interface with two roles: a streaming STT backend (feed 24 kHz frames → yields word events and per-step inactivity probabilities) and a streaming TTS backend (feed text → yields 24/48 kHz audio chunks with word timings). Protocol handling never touches model code directly.
- STT default: Kyutai `stt-1b-en_fr` on MLX, using its semantic VAD heads. Fallback (chosen only if the spike fails): Silero VAD for inactivity probability plus `mlx-whisper` on chunks for text.
- TTS default: Kokoro (82M). Candidate: Kyutai TTS 1.6B (`kyutai/tts-1.6b-en_fr` on MLX, `moshi-mlx`, voices from `kyutai/tts-voices`), selected by environment variable, with its own Voice Mapping column (Gradium voice → Kyutai voice embedding).
- **Kyutai TTS evaluation (decision rule):** measured with the same harness as the latency experiments (session_probe on the real stack: end of speech → first reply audio, per-stage breakdown, 16 runs), plus peak memory and swap growth with the full stack and Chrome, the TTS real-time factor while STT and the LLM run, and audio gaps (underruns) during replies, plus a blind listening check by the presenter (same sentences, both engines, both demos' characters). Kyutai TTS becomes the default only if the presenter prefers its voices **and** median first-audio latency stays ≤ 2.0 s **and** it generates faster than real time with no audible gaps **and** swap does not grow during a 10-minute session. Otherwise Kokoro stays default and Kyutai TTS remains an env opt-in, with the numbers recorded.
- Models load once at startup; inference is serialized by a lock; multiple concurrent sockets are allowed.

**Voice Mapping**
- One table mapping Gradium `voice_id`s to local voices. Defaults: `simple_chat` default voice → `af_heart`; `fantasy_shop` attendant (Grumbold, gruff male) → `bm_george`; manager (secretly a princess) → `af_bella`; any unknown or null `voice_id` → `af_heart`. Voice IDs are taken from the demos' existing configuration, not changed in the demos.
- Kyutai TTS (opt-in) voices from `kyutai/tts-voices`: `simple_chat` default → `unmute-prod-website/default_voice` (CC0); attendant → `vctk/p237_023` (deep male, CC-BY 4.0); manager → `vctk/p225_023` (female, CC-BY 4.0); unknown or null → the `simple_chat` default.
- The voice catalog is emulated read-only from the Voice Mapping table: `GET .../voices/[uid]` (what the Python `gradium` client's `voice_get(include_catalog=True)` calls) returns the mapped voices with their Gradium names, `simple_chat`'s default (Skyler) first. Revised in ticket 06: an empty catalog left `simple_chat`'s frontend unable to start ("Select a voice first"). gradbot caches the catalog per process, so the launcher must start after the Fake Gradium Server (as `run` does).

**LLM**
- Native Ollama via its OpenAI-compatible endpoint, reached through the LLM shim (`LLM_BASE_URL=http://127.0.0.1:11435/v1` → Ollama 11434, dummy key; the shim re-chunks streamed text at word ends so gradbot streams words, not clauses, to TTS; it also defaults the temperature to 0.2, maps `think: false` to `/v1`'s `reasoning_effort: "none"`, and turns tool calls written as text into real tool calls — ADR 0001 addenda). Default `qwen2.5:3b` (latency first: twice the tokens/s of the 7B; `LLM_MODEL=qwen2.5:7b` for smarter, slower replies); it meets the tool-call reliability bar (5/5 scripted sword purchases, ticket 06b). `qwen3:8b` with thinking disabled stays an optional fallback but is too slow for fantasy_shop on a 16 GB M1. Kept resident (`keep_alive` indefinite) during `run`.

**Demo launcher**
- The combined demo launcher gains an optional environment allowlist of demo names to mount (e.g. `simple_chat,fantasy_shop`). Unset means the current behavior (mount everything). This is the only change to existing upstream files besides docs.

**Operator commands**
- `setup`: prerequisite checks (Apple Silicon, ≥16 GB RAM, Ollama, uv, Rust, disk), pull LLMs, download STT/TTS/VAD weights into local caches, build gradbot from this checkout into the demos environment, create the Fake Gradium Server environment. Idempotent.
- `run`: offline preflight (every model cached, ports free), set Local Mode environment (Gradium base URL/key, LLM base URL/model, offline flags for model hubs), start Ollama if needed, start the Fake Gradium Server and wait for health, start the launcher with the allowlist, warm up all three models, then print the demo URLs. Ctrl-C stops only the processes it started. Logs to a local logs folder; gradbot session logging off.

**Delivery order (each milestone demoable)**
1. Spike: Kyutai STT on MLX with VAD heads on this M1 with the 7B LLM loaded — time-boxed to ~half a day; pass = comfortably faster than real time and usable end-of-turn probabilities; otherwise adopt the fallback.
2. `simple_chat` end to end, offline.
3. `fantasy_shop`, including voice mapping and LLM reliability check.
4. Tests, ADR, glossary, runbook.
5. Kyutai TTS backend and head-to-head evaluation against Kokoro (decision rule above).

## Testing Decisions

**What makes a good test here:** tests exercise external behavior only — the websocket protocol the Fake Gradium Server exposes, and what gradbot observes through it. They must not assert on model internals, buffering strategy, or lock behavior. Model outputs are non-deterministic, so assertions are on shape and invariants (message order, monotonic times, sample rate/length consistency, presence of expected words with tolerant matching), not exact strings or timings.

**Seams (agreed; no new seams in gradbot itself):**
1. **Gradium wire protocol** — the highest seam. Python tests act as a websocket client against the Fake Gradium Server.
   - STT: `ready` arrives first; feeding a WAV fixture of a short English utterance followed by silence yields `step` messages at ~80 ms cadence with monotonic `total_duration_s` and ≥3 VAD entries; `vad[2].inactivity_prob` is low during speech and rises above 0.8 in trailing silence; `text` messages contain the expected words; steps keep coming during pure silence; reconnects reset time.
   - TTS: `ready` first; sending word-sized text chunks then `end_of_stream` yields audio whose decoded length matches `stop_s` at 48 kHz, cumulative non-overlapping audio times, word `text` timings within the audio span and in order, then `end_of_stream`; unknown/null `voice_id` still works; malformed messages produce `error`.
   - Path handling: doubled slash and arbitrary API key accepted.
   - For fast red-green cycles, the protocol tests can run against stub Speech Backends (deterministic fake audio/words) as well as the real ones; the real-backend variants are marked slow.
2. **Real gradbot engine end to end** — one test drives the real gradbot Python API against the Fake Gradium Server with a stub OpenAI-compatible LLM (a tiny local HTTP server returning canned completions, including one tool call): feed the WAV fixture as user audio, assert a transcript event, a tool-call event, and received assistant audio. This proves the fake satisfies gradbot's Rust Gradium client.
3. **Launcher allowlist** — a unit test that only allowlisted demos are mounted and that unset means all.
4. **Manual acceptance** (runbook checklist): Wi-Fi off; `run`; in Chrome with headphones, `simple_chat` responds in ~2 s, barge-in stops the bot promptly, silence prompts re-engagement; `fantasy_shop` sword purchase succeeds with visible state change and distinct voices; repeat the purchase 5 times for the reliability bar.

**Prior art:** gradbot's Python package has pytest + pytest-asyncio tests (config, routes, schemas, voices, websocket) using FastAPI's test client and plain fixtures; follow the same style. The Rust crate has mock STT/TTS/LLM clients used in unit tests — conceptually similar to the stub Speech Backends, but those are Rust-internal and not reused.

## Out of Scope

- Any change to gradbot's Rust crates, Python bindings, or the demos' agent logic and prompts.
- A pluggable in-process STT/TTS backend inside gradbot (revisit only if the extra process/hop becomes a problem — see ADR 0001).
- Languages other than English (Kyutai STT supports French, but French TTS/voices are not set up or tested).
- Web-dependent demos (`hotel`, `paris_rental_agent`, `web_voice_search`) and the remaining demos (`business_bank`, `restaurant_ordering`, `npc_3d_game`, `interview_questions`, `lego_voice_assist`, `voice_design`).
- Emulating Gradium's voice design/cloning/upload endpoints (the read-only voice catalog *is* served, from the Voice Mapping table).
- The remote `gradbot_server`, the OpenAI-realtime server binary, and Twilio telephony.
- Multi-user or concurrent-session performance; a single presenter session is the target.
- Docker packaging (no Metal GPU access in containers on macOS).
- Non-Apple-Silicon machines; other Apple Silicon Macs with ≥16 GB are "should work", untested.
- Offline web fonts (simple_chat falls back to system fonts).

## Further Notes

- **Memory budget (16 GB M1):** `qwen2.5:3b` Q4 (~1.9 GB; the 7B is ~4.7 GB) + Kyutai STT 1B (~2 GB) + Kokoro (<0.5 GB) leaves headroom for Chrome and the OS. Kyutai TTS 1.6B adds ~3–4 GB (bf16; ~2.5 GB at 8-bit). With the 3B LLM this fits better than with the 7B, but swap must be measured in the evaluation.
- **Latency budget (target ~2 s from end of speech to first audio):** gradbot's silence flush (~0.5 s) + LLM time-to-first-token (~0.3–0.6 s warm) + TTS first chunk (~0.2–0.4 s for Kokoro at sentence granularity).
- **Latency experiments (2026-12-05, ADR 0001 latency addendum):** on the real stack with scripted speech, median end of speech → first reply audio went from 2.61 s (`qwen2.5:7b`, 5-word first Kokoro chunk) to **1.62 s** (`qwen2.5:3b`, 3-word first chunk; p90 1.65 s). End of turn is ~0.6 s in every variant (VAD ~0.2–0.4 s + flush); using a shorter-horizon VAD head, separate STT/TTS locks, or Moonshine STT did not reduce it. Both winning changes are now the defaults. The 3B is under the Qwen Research License (non-commercial), unlike the 7B's Apache 2.0.
- **Main risk:** the VAD calibration. If the inactivity probability is miscalibrated, turn-taking either cuts users off or feels sluggish, and barge-in may misfire. The spike must check this first.
- **Echo:** browser echo cancellation is on by default in both demos, but laptop speakers can still trigger false barge-ins; headphones are the official setup.
- **Git:** work lives on the `local-demo` branch. `origin` is upstream `gradium-ai/gradbot` and must not be pushed to; pushes go to the presenter's fork once it exists (remote `fork`).
- **Licences:** Kyutai STT/TTS weights CC-BY 4.0, Kokoro Apache 2.0; LLMs: `qwen2.5:3b` (default) Qwen Research License (non-commercial research use), `qwen2.5:7b` and `qwen3:8b` Apache 2.0 — attribute per model actually used, in the runbook.
- Rebasing on new upstream gradbot releases should only ever conflict in the launcher allowlist; the Gradium protocol could drift in a future `gradium` crate version, which the protocol tests will catch (unknown message types are tolerated by the client).
- **Tool-call reliability (ticket 06, 2026-12-05):** five scripted sword purchases with `qwen2.5:7b` (`local/localmode/src/localmode/shop_probe.py`: macOS `say` speech through gradbot and the Fake Gradium Server, with fantasy_shop's own config, tools and handler) succeeded **0/5**. The model acts out calling the manager ("Fine, fine, I'll get the boss…") but calls `call_manager` in only 1 of 5 runs, so the purchase never gets past the attendant. The bar is not met, so the `qwen3:8b` fallback (thinking off via `LLM__EXTRA_CONFIG={"think": false}`, set by `local_env` for `qwen3*`) is prepared but not yet run: it was deferred so as not to disrupt a live demo on the same machine (swap was full). The result and the chosen default are pending the qwen3 pass. Measured under a second running stack: STT transcripts were accurate, and the attendant (`af_bella`) → manager (`bm_george`) switch changed the TTS voice in the one run that called the manager (the mapping was then swapped to attendant `bm_george`, manager `af_bella`, as in Voice Mapping above). Latency per turn was 3.5–5 s under that load, so it is not representative.
- **Tool-call reliability, fixed (ticket 06b, 2026-12-05): `qwen2.5:3b` 5/5, default kept.** Diagnosed from the exact requests and responses through the LLM shim (`LOCAL_LLM_SHIM_TRACE`) plus a text-only replay of the same requests. Root causes, all outside the demo code: (1) `qwen3:8b` never had thinking disabled: Ollama's `/v1` endpoint ignores `"think": false`, so the reply streamed as `reasoning` and gradbot got empty content (the "empty reply, then stall"); `/v1` honours `reasoning_effort: "none"`. (2) gradbot sends no temperature, so Ollama used qwen2.5's 0.7; at that temperature the attendant often only acted out fetching the manager (replayed: 1 of 2 runs called `call_manager`; at 0.2, 5 of 5). (3) Models sometimes wrote the call as text (`Call manager:{"reason": …}`, `Call_manager{…}`) which Ollama does not parse, so gradbot spoke it and no tool ran. (4) The scripted customer was unfair: it never asked for the discount and, if the manager did not grant it unprompted, never offered the ruby or to buy, so a run could not succeed. Fixes: the shim maps `think: false` → `reasoning_effort: "none"` (and `local_env` now sets the latter), defaults the temperature to 0.2, and turns text tool calls into real ones; the customer now asks for the hero discount after its story, offers the ruby anyway after three story lines, then offers to buy for at most the gold it has; gradbot's own `reset_asr` tool is no longer judged an unknown tool. Context truncation was checked and ruled out: the fantasy_shop prompt plus tools is ~3,000 tokens and the longest failing run reached ~3,600, inside Ollama's 4,096 (`/v1` cannot change `num_ctx`). **Real stack, 5 scripted runs each: `qwen2.5:3b` 5/5** (all via `call_manager` → `apply_discount` → [`accept_ruby_gift`] → `sell_sword`; turn latency median 5.45 s, p90 7.4 s, n=34 turns, swap 5.6–8.7 GB with another VM running); `qwen3:8b` (thinking now really off) 0/2, stopped early: it called `call_manager` both times, but each prompt switch costs ~37 s of prompt evaluation on this machine (Ollama log), so the manager never answered within the probe's 60 s turn budget. Text-only replay through the fixed shim (5 runs each): `qwen2.5:3b` 2–3/5, `qwen2.5:7b` 2/5 (it mostly acts out the manager call without calling it), `qwen3:8b` 3/3. fantasy_shop turns are slower than simple_chat because its prompt is ~10× longer, and a tool turn needs two LLM round trips (the persona switch also invalidates Ollama's prompt cache once). simple_chat with the fixed shim on the same machine: median 1.70 s (n=10, first TTS audio stage 1.71 s; the pre-fix shim measured 2.2–2.6 s warm a few minutes earlier, under heavier load, so the shim adds no measurable delay), and the ~2 s claim holds.
- **"Noise on my end" replies (ticket 06):** these are LLM behaviour, not a pipeline fault. Replaying the exact captured request (exact transcript, clean history) against `qwen2.5:7b` gives the system prompt's example excuse ("Sorry, there's some noise on my end…") in 30–40 % of samples for the out-of-character weather question, with or without a trailing "—". Live, it occurred in 0–2 of 6 probes per batch. No Fake Gradium Server change can fix it; it depends on the model (and on gradbot's prompt, which is out of scope).

## Cerence Mode (ticket 07)

**Goal:** the first, simple demo of gradbot with the speech services Cerence uses in XUI (`oci/xui-audio-server`, `oci/xui-platform/tools/xui-cli`), with the same user interruption and interaction. Least work, most result; comparisons and tuning come later.

**Decisions (2026-12-05):**
- A new mode, **Cerence Mode** (CONTEXT.md), not part of Local Mode: audio and text leave the machine. **Speech Backend** now covers remote engines; STT and TTS are chosen independently (`LOCAL_STT`, `LOCAL_TTS`, preset `LOCAL_SPEECH=cerence`).
- Call Cerence's internal services directly (`asr.prod.na.oc.cerence.net` StreamingRecognize v1alpha5, `tts.prod.na.oc.cerence.net` Speak v1alpha1), configured as the audio server does. Being a client of the XUI audio server was rejected: it brings its own dialog/LLM and barge-in logic, so interaction would be XUI's, not gradbot's.
- Reuse the audio server's eng-USA configuration IDs and `cerence-cli-configuration-id: xuigen2` (no token; network-gated). English only. One voice, `jenna_genai_polyglot`, for every voice id.
- gradbot's turn-taking is untouched: the Cerence ASR backend runs local Kyutai STT for the inactivity probability (Cerence has no per-frame equivalent, only a 250 ms utterance end) and Cerence for the words.
- Fail loudly at warm-up when Cerence is unreachable; no fallback.
- `cerence-apis` comes from Cerence's Artifactory as the optional `cerence` extra; credentials via `UV_INDEX_CERENCE_USERNAME/PASSWORD`, never committed.

**What the live services showed, and the resulting design:**
- Cerence flags every partial word unstable and revises them ("sword and a shield" streamed as "stored on the Shield"; finals re-time and insert words). Forwarding partial words put wrong and duplicated words in the turn. Now only the first word of each utterance comes from a partial (it triggers barge-in), and the rest from the final, skipping the words already sent.
- Partials trail the audio by ~0.7–1 s and the final arrives ~1 s after speech ends, so Kyutai could end the turn first. The inactivity probability is capped at 0.5 while speech heard (Kyutai words, partial words) lies beyond the audio Cerence has finalized, measured in stream time, for at most 2 s. A wall-clock version was re-armed by Kyutai's lagging words and delayed end of turn to ~2.5 s.
- TTS markers give a word's text position and first 16 kHz sample, but only for some words: never the request's last word, and a sentence's last word is sometimes placed at the next sentence's start. Unmarked words share the interval between markers evenly; the earlier of two markers at the same position is dropped. The last audio batch is held back so the final chunk always has audio for the trailing words.
- Cerence TTS synthesis is a network wait, so it runs outside the shared inference lock (`TtsBackend.uses_inference_lock = False`) and never stalls STT.

**Results (real gradbot engine, scripted 3.5 s utterance, 2026-12-05):** `tests/test_e2e_gradbot.py` passes with `E2E_STT=cerence E2E_TTS=cerence` (heard "weather", tool call, spoken answer). Barge-in during a long reply: audio stopped 0.49 s after the user started; the assistant history kept only the words played ("Welcome to the shop, traveler! Today I have"); the next turn's transcript was exact ("hello there i would like to buy a sword and a shield please"); end of turn 0.86 s after the user stopped, next reply's first audio 0.64 s after that. Websocket-level: first Cerence word ~0.9 s after speech start; TTS first audio 0.65–0.75 s.

**First live use failed: dropped connections (2026-12-06).** The stack sat idle ~1.5 h, then a simple_chat session got no greeting and no transcript. Logs: the first TTS `Speak` hung until its deadline (`DEADLINE_EXCEEDED`), later ones failed fast (`UNAVAILABLE … Handshake read failed`, VPN address); the ASR stream (no deadline) hung silently. The VPN had dropped the idle gRPC connections, and the channels were reused forever. Fixes: a fresh channel after 30 s idle (the XUI audio server uses one channel per session; keepalive pings were avoided because servers may answer frequent pings with `too_many_pings`); a TTS call that fails before any audio is retried once on a new channel (deadline 8 s); an ASR call silent for 4 s while Kyutai hears at least 2 words of audio Cerence has not finalized is cancelled and reopened on a new channel (counting finalized audio's late Kyutai words made it misfire after every utterance). Proof: `local/localmode/src/localmode/browser_probe.py` (simple_chat's own websocket, Ogg/Opus input like the page) PASS 4/4 on the running stack, including after 45 s and 90 s idle, exact transcript, no recovery warnings.

**Deferred:** A/B against Kyutai + Kokoro on the Rehearsal checklist, Silero instead of Kyutai for the probability, our own CIDs, other languages, a live-microphone rehearsal with fantasy_shop.
