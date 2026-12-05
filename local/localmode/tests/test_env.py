"""Local Mode environment handed to every process `run` starts."""

from localmode.config import local_env


def test_points_gradbot_at_local_services():
    env = local_env({"PATH": "/usr/bin"})
    assert env["GRADIUM_BASE_URL"] == "http://127.0.0.1:8765/api"
    assert env["GRADIUM_API_KEY"] == "local-dummy"
    # gradbot talks to Ollama through the LLM shim (word-sized chunks).
    assert env["LLM_BASE_URL"] == "http://127.0.0.1:11435/v1"
    assert env["LLM_API_KEY"] == "ollama"
    assert env["LLM_MODEL"] == "qwen2.5:3b"
    assert env["GRADBOT_DEMOS"] == "simple_chat,fantasy_shop"
    assert env["PATH"] == "/usr/bin"


def test_model_hubs_are_offline():
    env = local_env({})
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"


def test_llm_model_can_be_overridden():
    assert local_env({"LLM_MODEL": "qwen3:8b"})["LLM_MODEL"] == "qwen3:8b"


def test_qwen3_runs_with_thinking_disabled():
    import json

    # gradbot's config merges LLM__EXTRA_CONFIG into every chat request.
    # Ollama's /v1 endpoint ignores its native "think" flag; it honours
    # reasoning_effort "none" (measured, Ollama 0.13.3).
    env = local_env({"LLM_MODEL": "qwen3:8b"})
    assert json.loads(env["LLM__EXTRA_CONFIG"]) == {"reasoning_effort": "none"}
    assert "LLM__EXTRA_CONFIG" not in local_env({"LLM_MODEL": "qwen2.5:7b"})


def test_real_gradium_settings_are_replaced():
    env = local_env(
        {
            "GRADIUM_API_KEY": "real-key",
            "GRADIUM_BASE_URL": "https://api.gradium.ai/api",
            "LLM_BASE_URL": "https://openrouter.ai/api/v1",
            "GRADBOT_URL": "wss://remote",
            "GRADBOT_API_KEY": "x",
        }
    )
    assert env["GRADIUM_API_KEY"] == "local-dummy"
    assert env["GRADIUM_BASE_URL"].startswith("http://127.0.0.1")
    assert env["LLM_BASE_URL"].startswith("http://127.0.0.1")
    # Remote gradbot_server mode would bypass the local stack.
    assert "GRADBOT_URL" not in env and "GRADBOT_API_KEY" not in env


def test_does_not_mutate_input():
    src = {"LLM_MODEL": "x"}
    local_env(src)
    assert src == {"LLM_MODEL": "x"}


def test_ports_can_be_moved_so_a_second_stack_can_run():
    import subprocess
    import sys

    code = (
        "from localmode import config as c; "
        "e = c.local_env({}); "
        "print(c.GRADIUM_PORT, c.LAUNCHER_PORT, "
        "e['GRADIUM_BASE_URL'], e['LLM_BASE_URL'])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        env={
            "LOCAL_GRADIUM_PORT": "18765",
            "LOCAL_LAUNCHER_PORT": "18000",
            "LOCAL_LLM_SHIM_PORT": "11436",
        },
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert out == [
        "18765",
        "18000",
        "http://127.0.0.1:18765/api",
        "http://127.0.0.1:11436/v1",
    ]


def test_kokoro_is_the_default_tts():
    assert local_env({})["GRADIUM_LOCAL_TTS"] == "kokoro"


def test_kyutai_tts_is_an_opt_in():
    assert local_env({"LOCAL_TTS": "kyutai"})["GRADIUM_LOCAL_TTS"] == "kyutai"


def test_setup_fetches_kyutai_tts_only_when_opted_in():
    from localmode.config import tts_backends

    assert tts_backends({}) == ["kokoro"]
    assert tts_backends({"LOCAL_TTS": "kokoro"}) == ["kokoro"]
    # Kokoro stays installed as the default even when Kyutai is selected.
    assert tts_backends({"LOCAL_TTS": "kyutai"}) == ["kokoro", "kyutai"]


def test_cerence_mode_selects_cerence_for_both():
    env = local_env({"LOCAL_SPEECH": "cerence"})
    assert env["GRADIUM_LOCAL_STT"] == "cerence"
    assert env["GRADIUM_LOCAL_TTS"] == "cerence"


def test_cerence_mode_can_be_mixed_with_a_local_backend():
    env = local_env({"LOCAL_SPEECH": "cerence", "LOCAL_TTS": "kokoro"})
    assert (env["GRADIUM_LOCAL_STT"], env["GRADIUM_LOCAL_TTS"]) == ("cerence", "kokoro")
    assert local_env({"LOCAL_STT": "cerence"})["GRADIUM_LOCAL_TTS"] == "kokoro"


def test_local_mode_speech_defaults_are_unchanged():
    from localmode.config import uses_cerence

    env = local_env({})
    assert (env["GRADIUM_LOCAL_STT"], env["GRADIUM_LOCAL_TTS"]) == ("kyutai", "kokoro")
    assert not uses_cerence(env)


def test_setup_fetches_no_weights_for_cerence_tts():
    from localmode.config import tts_backends
    from localmode.config import uses_cerence

    assert tts_backends({"LOCAL_SPEECH": "cerence"}) == ["kokoro"]
    assert uses_cerence({"LOCAL_TTS": "cerence"})


def test_setup_pulls_the_default_llm_and_fallback():
    from localmode.config import llm_models

    assert llm_models({}) == ["qwen2.5:3b", "qwen3:8b"]
    assert llm_models({"LOCAL_SKIP_FALLBACK_LLM": "1"}) == ["qwen2.5:3b"]


def test_setup_also_pulls_an_overridden_llm():
    # `LLM_MODEL=qwen2.5:7b local/bin/setup` makes the 7B usable offline.
    from localmode.config import llm_models

    assert llm_models({"LLM_MODEL": "qwen2.5:7b"}) == [
        "qwen2.5:3b",
        "qwen3:8b",
        "qwen2.5:7b",
    ]
    assert llm_models({"LLM_MODEL": "qwen3:8b"}) == ["qwen2.5:3b", "qwen3:8b"]
    assert llm_models(
        {"LLM_MODEL": "qwen2.5:7b", "LOCAL_SKIP_FALLBACK_LLM": "1"}
    ) == ["qwen2.5:3b", "qwen2.5:7b"]
