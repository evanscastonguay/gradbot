# Glossary

Shared vocabulary for gradbot and its Local Mode. Use these terms in code, docs and conversation.

- **Multiplexer** — gradbot's Rust core loop that coordinates STT, LLM and TTS streams concurrently and runs the Listening → Flushing → Processing state machine.
- **Turn** — one party's continuous contribution to the conversation. A user turn ends when the inactivity probability crosses the end-of-turn threshold after a flush.
- **Flush** — gradbot pushing silence into the STT stream so trailing words are transcribed before the LLM is called.
- **Inactivity probability** — the per-step STT value (`vad[2].inactivity_prob`) estimating that the user has stopped speaking. Drives end of turn (> 0.8), barge-in (< 0.4 while the bot speaks) and fillers.
- **Barge-in** — the user interrupting the assistant mid-speech; gradbot fades out audio and keeps only the words actually spoken.
- **Speech Backend** — an engine, local or remote, behind the Fake Gradium Server that performs STT (streaming text + inactivity probability) or TTS (timed audio + word timings). STT and TTS backends are chosen independently.
- **Fake Gradium Server** — the local process that speaks Gradium's STT/TTS websocket protocol on `127.0.0.1` so gradbot can run without Gradium cloud. See ADR 0001.
- **Voice Mapping** — the table translating Gradium `voice_id`s into local TTS voices, with a default for unknown IDs. Also served as the offline voice catalog (the voice picker lists exactly the mapped voices).
- **Local Mode** — running a demo with the Fake Gradium Server, local Speech Backends and a local LLM (Ollama), so no audio or text leaves the machine.
- **Cerence Mode** — running a demo with the Fake Gradium Server fronting Cerence's cloud ASR and/or TTS as Speech Backends, with gradbot's turn-taking and barge-in unchanged. Unlike Local Mode, user audio and assistant text leave the machine.
- **Warm-up** — pre-loading and exercising every model before the demo URL is shown, so the first turn has no cold-start delay.
- **Demo allowlist** — the optional list of demo names the combined launcher mounts; unset means all demos.
- **LLM shim** — the local pass-through proxy between gradbot and Ollama (`localmode.llm_shim`, port 11435) that re-chunks streamed LLM text at word ends so gradbot forwards words, not clauses, to TTS. See ADR 0001 addendum.
- **Rehearsal** — a full run of the Wi-Fi-off acceptance checklist in `DEMO-LOCAL.md`, with results recorded in its Rehearsal results section.
