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
