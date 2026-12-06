# Local Mode demo: operator runbook

How to go from a fresh clone of the `local-demo` branch to a live voice demo of gradbot that runs entirely on a 16 GB Apple Silicon Mac, with Wi-Fi off.

Background: spec `docs/specs/local-demo.md`, design decision `docs/adr/0001-local-only-demo-via-fake-gradium-server.md`, vocabulary `CONTEXT.md`.

## What runs

In **Local Mode** nothing leaves the machine. Every process listens on `127.0.0.1` only:

| Process | Port | Role |
|---|---|---|
| Ollama | 11434 | local LLM (`qwen2.5:3b` by default, chosen for latency). `run` reuses an Ollama that is already running. |
| LLM shim | 11435 | proxy to Ollama that re-chunks streamed text at word ends, defaults the temperature to 0.2, disables qwen3 thinking reliably and turns tool calls written as text into real ones (ADR 0001 addenda). `LOCAL_LLM_SHIM_TRACE=<file> local/bin/run` logs every request and response to `<file>` for diagnosis. |
| Fake Gradium Server (`gradium-local`) | 8765 | speaks Gradium's STT/TTS websocket protocol. Speech Backends: Kyutai `stt-1b-en_fr` (STT, MLX) and Kokoro (TTS) |
| Demo launcher | 8000 | `simple_chat` and `fantasy_shop` only (Demo allowlist `GRADBOT_DEMOS`) |

gradbot is pointed at the Fake Gradium Server by configuration only (`GRADIUM_BASE_URL`, dummy `GRADIUM_API_KEY`). `run` sets these, so do not export them yourself.

## 1. Prerequisites

`setup` checks all of these and stops with a message if one is missing:

- An Apple Silicon Mac (arm64 macOS) with at least 16 GB of RAM. Other Apple Silicon Macs with 16 GB or more should work but are untested.
- At least 20 GB of free disk. Setup uses about 13.4 GB.
- Ollama: `brew install ollama`
- uv: `brew install uv`
- A Rust toolchain (`cargo`, `rustc`): https://rustup.rs
- Network access for the setup step only.

For the demo itself: **Chrome** and **wired or Bluetooth headphones** (see [Headphones and Chrome](#headphones-and-chrome)).

## 2. Setup (once, online)

```sh
local/bin/setup
```

Setup takes no flags and is safe to re-run. A partial or interrupted setup continues where it stopped, and a re-run with everything in place takes 1 to 2 minutes. It does the following:

1. Checks prerequisites.
2. Pulls `qwen2.5:3b` and the fallback `qwen3:8b` into Ollama, plus the model named by `LLM_MODEL` if you set one (`LLM_MODEL=qwen2.5:7b local/bin/setup` makes the 7B usable offline). It starts a temporary `ollama serve` if none is running. Set `LOCAL_SKIP_FALLBACK_LLM=1` to skip `qwen3:8b` (saves 4.9 GB).
3. Creates the Fake Gradium Server environment (`local/gradium_local/.venv`, pinned lock).
4. Downloads the speech weights into the Hugging Face cache (`kyutai/stt-1b-en_fr-candle` about 2.2 GB, `hexgrad/Kokoro-82M` about 0.3 GB), then checks them with the hubs set offline. With `LOCAL_TTS=kyutai local/bin/setup` it also downloads the opt-in Kyutai TTS (`kyutai/tts-1.6b-en_fr`, about 4.1 GB, plus the three mapped voice embeddings from `kyutai/tts-voices`); see [Opt-in: Kyutai TTS](#opt-in-kyutai-tts).
5. Builds gradbot from this checkout into `demos/.venv`. The first build compiles the Rust code and takes a few minutes. Cargo output goes to `local/.cache/cargo-target`.
6. Prints the disk space used per item.

Measured sizes: qwen2.5:3b 1.8 GB (the optional qwen2.5:7b 4.4 GB), qwen3:8b 4.9 GB, Kyutai 2.2 GB, Kokoro 0.3 GB, gradium venv 1.0 GB, demos venv 0.14 GB, cargo target 0.6 GB.

## 3. Run (Wi-Fi may be off)

Close other memory-heavy apps first (see [Memory](#memory-one-stack-at-a-time)). Then:

```sh
local/bin/run
```

`run` takes no flags. It does these steps in order:

1. Offline preflight: both environments exist, ports 8000, 8765 and 11435 are free, and every speech model is cached (`gradium-local --check`). If anything is missing, it lists each problem and exits before starting anything.
2. Starts Ollama only if it is not already running. Checks that the LLM is pulled.
3. Starts the LLM shim, then the Fake Gradium Server, and waits for its `/health`. The server loads and warms up STT and TTS before it opens its port.
4. Starts the demo launcher and waits until both demo pages answer.
5. **Warm-up**: an STT and TTS round trip, the LLM loaded and kept resident (re-pinned every 60 s), and one real `simple_chat` greeting through gradbot. Without that greeting, the first session's greeting took 11 to 22 s.
6. Prints the URLs.

Expected end of the output:

```
[run] ready in NNs. Open in Chrome (headphones):
    http://127.0.0.1:8000/simple_chat/
    http://127.0.0.1:8000/fantasy_shop/
[run] logs: <repo>/local/logs/   Ctrl-C to stop
```

**Ctrl-C** stops everything `run` started and nothing else. If Ollama was already running, it keeps running with the demo model loaded: `run` only drops its own "keep loaded" pin, so Ollama's own keep-alive setting (5 min by default) then decides when the model is unloaded. An Ollama that `run` started is stopped, which frees the model. If any child process dies, `run` prints an error, stops everything and exits with code 1.

Environment variables `run` honours:

| Variable | Default | Effect |
|---|---|---|
| `LLM_MODEL` | `qwen2.5:3b` | Ollama model. `LLM_MODEL=qwen2.5:7b` gives smarter but ~1 s slower replies (pull it first, offline-ready, with `LLM_MODEL=qwen2.5:7b local/bin/setup`). `LLM_MODEL=qwen3:8b local/bin/run` switches to the fallback, with thinking disabled automatically; on a 16 GB M1 it is too slow for fantasy_shop (see [Known limitations](#known-limitations)). |
| `LOCAL_TTS` | `kokoro` | TTS Speech Backend. `LOCAL_TTS=kyutai local/bin/run` uses Kyutai TTS 1.6B (opt-in, set up with `LOCAL_TTS=kyutai local/bin/setup`; preflight fails with the missing files otherwise). Not real time on a 16 GB M1: see below. |
| `LOCAL_GRADIUM_PORT`, `LOCAL_LAUNCHER_PORT`, `LOCAL_LLM_SHIM_PORT` | 8765, 8000, 11435 | Port overrides, for developers only. Do not use them to run a second stack on a 16 GB machine. |

### Opt-in: Kyutai TTS

Kyutai TTS 1.6B (`kyutai/tts-1.6b-en_fr` on MLX) is a second TTS Speech Backend, available as an opt-in. It was evaluated against Kokoro (spec: "Kyutai TTS evaluation (decision rule)") and **rejected as the default** on its standalone numbers: first audio 2.5–2.7 s per reply (above the 2.0 s budget for the whole turn) and a real-time factor of about 2 (slower than real time). That made the end-to-end A/B moot, so it was not run. Kokoro is the default.

```sh
LOCAL_TTS=kyutai local/bin/setup   # once, online: also fetches ~4.1 GB
LOCAL_TTS=kyutai local/bin/run
```

Voices (Voice Mapping, `local/gradium_local/src/gradium_local/voices.py`): Skyler → `unmute-prod-website/default_voice.wav` (female), Grumbold (attendant) → `vctk/p237_023.wav` (deep Scottish male), Princess (manager) → `vctk/p225_023.wav` (southern English female); unknown or null voice ids → Skyler's voice.

Settings (env vars read by the Fake Gradium Server):
- `GRADIUM_LOCAL_KYUTAI_TTS_BITS`: 8 (default), 0 for bf16 (about 4× slower), or 4 (garbles the speech).
- `GRADIUM_LOCAL_KYUTAI_TTS_FIRST_WORDS`: 3.
- `GRADIUM_LOCAL_KYUTAI_TTS_IDLE_S`: 0.4.

**Measured standalone on the 16 GB M1, it is not real time** (ADR 0001 Kyutai TTS addendum). It takes about 140 ms of compute per 80 ms of audio at 8 bits. The first audio of every reply needs about 2.5 s, because the model generates its 1.28 s acoustic delay before any sound. Expect late first audio and gaps inside long replies. Use it to compare voices, not on stage.

### Opt-in: Cerence Mode (Cerence cloud ASR/TTS)

Cerence Mode swaps the speech services for the ones the Cerence XUI audio server uses: Cerence's internal cloud ASR (`StreamingRecognize` v1alpha5) and TTS (`Speak` v1alpha1). gradbot's turn-taking and barge-in are unchanged. **This is not offline:** user audio and assistant text go to Cerence cloud, so the Cerence VPN must be up.

Once, online: setup installs the `cerence` extra from Cerence's Artifactory.

```sh
export UV_INDEX_CERENCE_USERNAME=... UV_INDEX_CERENCE_PASSWORD=...
LOCAL_SPEECH=cerence local/bin/setup
```

Then one of (Cerence ASR + Cerence TTS; Cerence ASR + Kokoro; Kyutai STT + Cerence TTS):

```sh
LOCAL_SPEECH=cerence local/bin/run
LOCAL_STT=cerence local/bin/run
LOCAL_TTS=cerence local/bin/run
```

`run` stays in the foreground: Ctrl-C stops everything it started. From another terminal: `pkill -f localmode.run`. (Paste commands one per line, without trailing `# comments`: zsh does not treat `#` as a comment in an interactive shell by default.)

To keep these settings, copy `local/local.env.example` to `local/local.env` (gitignored, keep it `chmod 600`) and fill in the credentials. `local/bin/setup` and `local/bin/run` load it, so plain `local/bin/setup` / `local/bin/run` then start Cerence Mode. Values set in your shell still win (`LOCAL_SPEECH=kyutai local/bin/run` for the offline stack). Remove or rename the file to go back to Local Mode.

How it works (`local/gradium_local/src/gradium_local/backends/cerence_*.py`):
- **ASR**: Cerence gives the words; a local Kyutai STT runs alongside only for the inactivity probability, so end of turn and barge-in behave as in Local Mode. The first word of each utterance comes from Cerence's partial result (fast barge-in); the rest from its final result (Cerence revises partial words a lot). End of turn is held until Cerence has finalized what the user said.
- **TTS**: every voice id speaks with one Cerence voice, `jenna_genai_polyglot` (the voice picker shows "Jenna (Cerence)"). Word timings come from Cerence's word markers.
- **Credentials**: none in code. It reuses the XUI audio server's configuration IDs (ASR `asr:xui-xeu-…`, TTS `tts:xui-2cbadbc3-…`, header `cerence-cli-configuration-id: xuigen2`); access is gated by the network. Override with `GRADIUM_LOCAL_CERENCE_ASR_CID`, `_TTS_CID`, `_VOICE`, `_CLI_ID`, `_ASR_HOST`, `_TTS_HOST`.

If the VPN is down, the Fake Gradium Server stops at warm-up with "Cerence ASR/TTS is not answering … is the VPN connected?". There is no fallback to the local backends.

Dropped connections: the VPN silently drops idle connections. A fresh connection is used after 30 s idle; a TTS call that fails before any audio is retried once on a new connection; an ASR call that stays silent 4 s while the user is heard speaking is reopened on a new connection. Each recovery logs a WARNING in `local/logs/gradium-local.log`.

Check the demo end to end without a microphone (works in Local Mode too): with `run` up, `demos/.venv/bin/python local/localmode/src/localmode/browser_probe.py` drives simple_chat's own websocket exactly like the page (Ogg/Opus audio of the weather fixture, needs `ffmpeg`) and prints what was heard, what the bot said, and PASS/FAIL. If the VPN itself is down mid-session, the bot goes silent and the log shows `UNAVAILABLE … Handshake read failed`: reconnect the VPN and reload the page.

Measured on the real gradbot engine (ticket 07, scripted speech): the bot stops talking ~0.5 s after the user starts (Kyutai's signal, as in Local Mode); the first Cerence word arrives ~0.9 s after speech starts; end of turn ~0.9–1.1 s after speech ends (Local Mode: ~0.6 s); TTS first audio ~0.65–0.75 s after the first reply words.

## 4. Demo script

Use Chrome with headphones. Allow the microphone when the page asks. The live transcript on screen shows what was heard and said, so point the audience at it.

### simple_chat: http://127.0.0.1:8000/simple_chat/

The voice picker lists the offline voices from the Voice Mapping. Skyler (Kokoro `af_heart`) is preselected.

1. **Greeting.** Start the session. The assistant speaks first.
2. **Question.** Ask a short question, for example "What's a good name for a pet goldfish?" Stop talking and do not press anything: end of turn is detected from the inactivity probability. The reply should start about 2 to 2.5 s after you stop (see [Known limitations](#known-limitations)).
3. **Barge-in.** Ask for something long ("Tell me a story about a dragon"). While it is speaking, interrupt with "Wait, make it about a cat instead." The audio should fade out promptly and the assistant should continue from what it actually said.
4. **Silence.** Say nothing. After about 5 s of silence (gradbot's default silence timeout) the assistant gently re-engages.

Avoid off-topic "trick" questions like the weather. The LLM sometimes answers them with the prompt's example excuse "Sorry, there's some noise on my end…" (measured with `qwen2.5:7b`; the default `qwen2.5:3b` has not been measured for this). That is the model, not the pipeline (see [Known limitations](#known-limitations)).

### fantasy_shop: http://127.0.0.1:8000/fantasy_shop/

The goal is to buy the sword Dragonbane (150 gold) with 100 gold and a fake ruby. The game state panel (role, gold, sword price) updates whenever the LLM calls a tool, which makes tool calling visible.

1. **Haggle with Grumbold**, the gruff attendant (Kokoro `bm_george`, British male): "I'd like to buy Dragonbane, but I only have a hundred gold." He will not go below 140.
2. **Manager switch**: "Could I please speak to the manager?" The `call_manager` tool switches the role to Princess Celestia, disguised as the manager (Kokoro `af_bella`, American female). The voice change should be obvious, and the role in the game state changes. If Grumbold only *says* he is fetching the boss and nothing changes, ask again ("Please call your manager for me"). See the reliability note in [Known limitations](#known-limitations).
3. **Win the discount**: tell a heroic story ("My village is attacked by a dragon every night; I need the sword to protect my family"), then ask for it ("Would you give me the hero discount, so my village can have the sword?"). `apply_discount` brings the price to 125. Then offer the ruby **as a heartfelt gift**, not as payment ("This stone was my grandmother's, I'd like you to have it"). `accept_ruby_gift` brings it to 100. Do not try to sell the ruby to Grumbold: he kicks you out.
4. **Purchase**: "Then I'll buy Dragonbane for 100 gold." `sell_sword` should complete the game, with the gold and the sword shown in the game state.

## 5. Wi-Fi-off acceptance checklist

This is the spec's manual acceptance. Do it at each rehearsal and record the results in [Rehearsal results](#rehearsal-results).

- [ ] `local/bin/setup` has completed while online, on this checkout.
- [ ] Wi-Fi off (and Ethernet unplugged). Confirm with `curl -sS --max-time 3 https://example.com` that it fails.
- [ ] `local/bin/run` reaches "ready" and prints both URLs. Note the "ready in" time and the greeting warm-up time.
- [ ] Chrome with headphones, `simple_chat`: the greeting plays, and a question gets a reply in about 2 s from end of speech. Record what you observe.
- [ ] `simple_chat`: barge-in stops the bot promptly, and its follow-up makes sense.
- [ ] `simple_chat`: silence makes the bot re-engage.
- [ ] `fantasy_shop`: the attendant and manager have clearly different voices.
- [ ] `fantasy_shop`: the sword purchase succeeds, with a visible change in the game state.
- [ ] `fantasy_shop`: repeat the purchase 5 times (reload the page between runs). The bar is at least 4 successes out of 5.
- [ ] Ctrl-C: `run` prints "stopped everything run started". `lsof -nP -iTCP:8000 -iTCP:8765 -iTCP:11435 -sTCP:LISTEN` shows nothing.
- [ ] Try laptop speakers once, and Safari once, and record what happens.

## Headphones and Chrome

- **Headphones are the official setup.** Both demos request browser echo cancellation (the "Echo cancellation" checkbox in the page settings; leave it checked), but laptop speakers can still feed the bot's voice back into the microphone. That can trigger false barge-ins, where the bot interrupts itself.
- **Chrome is the recommended browser.** It is the browser the demos were developed and measured with.
- Behaviour on laptop speakers and in Safari: to be recorded after trying each once (see [Rehearsal results](#rehearsal-results)).

## Troubleshooting

### Logs

Each process started by `run` writes to `local/logs/<name>.log`: `gradium-local.log`, `launcher.log`, `llm-shim.log`, and `ollama.log` (only if `run` started Ollama). Files are appended across runs, so look at the end:

```sh
tail -n 100 local/logs/gradium-local.log
```

Useful lines in `gradium-local.log`: `TTS stream: voice_id … -> Kokoro …` shows which voice was used for each reply. Model load errors and protocol `error` messages also appear here.

### "port … in use" at start

`run` refuses to start if 8000, 8765 or 11435 is taken, usually by a previous `run` that is still alive in another terminal. Find the process:

```sh
lsof -nP -iTCP:8000 -iTCP:8765 -iTCP:11435 -sTCP:LISTEN
```

Stop that `run` with Ctrl-C in its terminal, or kill the PID shown.

### "missing: …" or "run local/bin/setup first"

The preflight found a model or environment that is not cached. Turn Wi-Fi back on, run `local/bin/setup`, and then run again. `run` never downloads anything. If the LLM is not pulled, the error names the model: `ollama pull <model>` while online, or re-run `setup`.

### macOS "Python quit unexpectedly" dialog

A process that loads both sentencepiece (Kyutai STT) and spaCy (Kokoro) crashes with SIGBUS when the interpreter exits (ADR 0001 addendum, "process exit crash"). This is **handled**: the Fake Gradium Server, `gradium-local --download` and the test session exit with `os._exit`, so there should be no dialog after Ctrl-C. If one still appears, for example after a process was killed some other way, it happens only at exit and does not affect a running demo. Click Ignore. Crash reports are in `~/Library/Logs/DiagnosticReports/`.

### Voice picker empty, "Select a voice first"

gradbot loads the voice catalog once per launcher process. If the launcher started before the Fake Gradium Server was up (only possible when the processes are started by hand, not with `run`), the picker stays empty until the launcher is restarted. Fix: Ctrl-C and `local/bin/run` again.

### Slow or stuttering replies

Check memory first (next section). Then look at the "ready in", "LLM … loaded" and "simple_chat warm-up: first audio after …" lines in the `run` output. A warm-up first audio of more than about 3 s points at memory pressure or a cold model.

### Memory: one stack at a time

On a 16 GB machine, run **one** Local Mode stack at a time. `qwen2.5:3b` (1.9 GB; the optional 7B is 4.8 GB) plus Kyutai STT (about 1.9 GB) plus Kokoro (under 0.5 GB) plus Chrome fits. A second stack, a second Ollama model, or a large IDE pushes the machine into swap, and turn latency climbs to 3.5–5 s.

- Check that no other `run` or `gradium-local` is running: `pgrep -fl gradium-local`.
- Check what Ollama has loaded: `ollama ps`. Only the demo model should be listed.
- Do not start a second `run` with port overrides beside a live demo. Both stacks share one Ollama, and the second stack's models push the machine into swap.

## Licences and attributions

Model weights used in Local Mode:

| Model | Use | Licence | Source |
|---|---|---|---|
| Kyutai `stt-1b-en_fr` (`kyutai/stt-1b-en_fr-candle`, incl. Mimi codec and semantic VAD heads) | STT | CC-BY 4.0 | Kyutai, https://huggingface.co/kyutai/stt-1b-en_fr-candle |
| Kokoro-82M (`hexgrad/Kokoro-82M`) | TTS | Apache 2.0 | hexgrad, https://huggingface.co/hexgrad/Kokoro-82M |
| Qwen2.5 3B Instruct (`qwen2.5:3b`, default) | LLM | Qwen Research License (non-commercial research use) | Alibaba Cloud Qwen team, via Ollama |
| Qwen2.5 7B Instruct (`qwen2.5:7b`, optional) | LLM | Apache 2.0 | Alibaba Cloud Qwen team, via Ollama |
| Qwen3 8B (`qwen3:8b`, fallback) | LLM | Apache 2.0 | Alibaba Cloud Qwen team, via Ollama |

Opt-in Kyutai TTS (`LOCAL_TTS=kyutai`) adds:

| Model / data | Use | Licence | Source |
|---|---|---|---|
| Kyutai TTS 1.6B (`kyutai/tts-1.6b-en_fr`, incl. Mimi codec) | TTS | CC-BY 4.0 | Kyutai, https://huggingface.co/kyutai/tts-1.6b-en_fr |
| Voice `unmute-prod-website/default_voice` (Skyler) | TTS voice | CC0 (Kyutai's own recording) | https://huggingface.co/kyutai/tts-voices |
| Voices `vctk/p237_023`, `vctk/p225_023` (Grumbold, Princess) | TTS voices | CC-BY 4.0 (VCTK corpus, University of Edinburgh CSTR) | https://huggingface.co/kyutai/tts-voices, https://datashare.ed.ac.uk/handle/10283/3443 |

The `expresso/` and `ears/` voices in `kyutai/tts-voices` are CC-BY-NC 4.0 (non-commercial) and are deliberately not used.

When showing the demo publicly, credit them, for example on a closing slide: "Speech recognition: Kyutai STT (CC-BY 4.0). Speech synthesis: Kokoro-82M (Apache 2.0). Language model: Qwen2.5 3B Instruct (Qwen Research License)." Credit the LLM actually used: with `LLM_MODEL=qwen2.5:7b`, "Qwen2.5 7B Instruct (Apache 2.0)"; with `LLM_MODEL=qwen3:8b`, "Qwen3 8B (Apache 2.0)". With `LOCAL_TTS=kyutai`, credit "Speech synthesis: Kyutai TTS 1.6B (CC-BY 4.0), voices from the VCTK corpus (CC-BY 4.0)" instead of Kokoro.

The default `qwen2.5:3b` is under the Qwen Research License, which allows non-commercial research use only. For a commercial or sales setting, use `LLM_MODEL=qwen2.5:7b` or `qwen3:8b` (both Apache 2.0).

gradbot itself is dual-licensed MIT / Apache 2.0 (`LICENSE-MIT`, `LICENSE-APACHE`).

## Known limitations

- **fantasy_shop tool-call reliability.** With the default `qwen2.5:3b`, five scripted sword purchases on the real stack succeeded **5/5** (ticket 06b; the bar is at least 4 out of 5). That needed three LLM shim fixes (low default temperature, tool calls written as text turned into real ones, `qwen3` thinking really disabled) and a fairer scripted customer that asks for the discount and offers to buy; see the ADR 0001 addendum "LLM shim adapts requests and tool calls". Before that, every model made 0/5. Play it like the script: ask for the manager explicitly, tell a concrete story, ask for the hero discount, offer the stone as a gift, then say what you will pay. The 3B can still narrate a sale or a discount without calling the tool; if the game state does not change, ask again plainly ("Please sell me the sword for 100 gold"). Do not switch to `qwen3:8b` for fantasy_shop on a 16 GB M1: it makes the right calls but needs ~37 s to answer after each character switch (0/2 purchases, ticket 06b).
- **fantasy_shop replies are slower than simple_chat:** about 3–4 s for a plain turn and 5–7 s for a turn with a tool call in the scripted runs (median 5.45 s over all turns, with another VM running and 5.6–8.7 GB of swap). Its prompt is about ten times longer, a tool turn needs two LLM round trips, and the manager switch makes Ollama re-read the prompt once. Grumbold fills the 10 s manager wait himself.
- **"Noise on my end" replies come from the model.** The LLM answers some off-topic questions with the system prompt's example excuse ("Sorry, there's some noise on my end…") even when the transcript is exact. Measured with `qwen2.5:7b` (ticket 06): 30–40 % of samples for a weather question when the request is replayed, and 0–2 in 6 live. The default `qwen2.5:3b` has not been measured for this; expect the same kind of behaviour. It is not a pipeline fault, and Local Mode cannot fix it without changing the demos' prompts, which are out of scope.
- **Latency (end of speech to first reply audio).** Measured:
  - 2.3–2.5 s on an idle machine before the LLM shim existed (ticket 05, 3 runs).
  - Median 2.54 s with the shim, but with a second stack running and swap full (ticket 06, 6 runs). Without the shim, that median was 3.01 s.
  - Breakdown: about 0.7 s to detect end of turn (VAD about 0.45 s plus flush), about 0.56 s to LLM start, and about 1 s from the first LLM word to the first TTS audio.

  - **Current defaults (`qwen2.5:3b`, 3-word first Kokoro chunk), idle machine, scripted speech: median 1.62 s, p90 1.65 s** (16 runs; `qwen2.5:7b` with the old 5-word first chunk: 2.61 s). Breakdown: about 0.6 s to end of turn, 0.45 s to the first LLM word, 0.6 s to the first TTS audio. See the ADR 0001 latency addendum.
  - With the ticket 06b shim (temperature 0.2, tool-call recovery), same defaults, another VM running on the machine: median 1.70 s (10 runs, a few outliers up to 4.7 s under swap).

  Real microphones add some time (room noise keeps the VAD lower for longer). Record live numbers at the rehearsal.
- **Barge-in during long replies** can lag by up to about 0.5 s, because STT and the LLM share the GPU.
- **English only.** Kyutai TTS is an opt-in and too slow for real time on a 16 GB M1 (see [Opt-in: Kyutai TTS](#opt-in-kyutai-tts)). Only `simple_chat` and `fantasy_shop` are mounted; the other demos return 404. Web fonts fall back to system fonts offline.

## Rehearsal results

Fill this in after each full rehearsal with Wi-Fi off. Latency is from end of speech to first reply audio (a stopwatch estimate is fine).

Rehearsal 1: date: _to be filled_, machine: _to be filled_, LLM: _to be filled_, commit: _to be filled_

| Check | Setup (browser / audio) | Result | Latency / notes |
|---|---|---|---|
| Wi-Fi off confirmed | n/a | to be filled | |
| `run` ready ("ready in", greeting warm-up) | n/a | to be filled | |
| simple_chat greeting | Chrome / headphones | to be filled | |
| simple_chat question | Chrome / headphones | to be filled | |
| simple_chat barge-in | Chrome / headphones | to be filled | |
| simple_chat silence re-engagement | Chrome / headphones | to be filled | |
| fantasy_shop distinct voices | Chrome / headphones | to be filled | |
| fantasy_shop purchase 1 | Chrome / headphones | to be filled | |
| fantasy_shop purchase 2 | Chrome / headphones | to be filled | |
| fantasy_shop purchase 3 | Chrome / headphones | to be filled | |
| fantasy_shop purchase 4 | Chrome / headphones | to be filled | |
| fantasy_shop purchase 5 | Chrome / headphones | to be filled | |
| Purchase reliability (n/5, bar ≥ 4/5) | Chrome / headphones | to be filled | |
| Ctrl-C clean stop, ports free | n/a | to be filled | |
| simple_chat question + barge-in | Chrome / **laptop speakers** | to be filled | |
| simple_chat question + barge-in | **Safari** / headphones | to be filled | |
| fantasy_shop manager switch | **Safari** / headphones | to be filled | |

Failures and follow-ups: _to be filled_
