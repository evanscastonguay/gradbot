"""Voice catalog REST endpoint, as the Python `gradium` client calls it.

`GradiumClient.voice_get(include_catalog=True)` (gradium 0.5.x) sends
`GET {base_url}/voices/?limit=0&include_catalog=1` with `x-api-key` and
expects a JSON list of voices (`uid`, `name`, `language`, `description`,
`tags`). gradbot's `load_catalog` feeds it to the demos' voice picker;
simple_chat refuses to start a session without a voice selected.
"""

import httpx

SIMPLE_CHAT_DEFAULT = "cLONiZ4hQ8VpQ4Sz"
FANTASY_SHOP = {"dME3IWyZBvmh1n1q", "uem82D50GRv2Dwma"}


def get(server, path: str, **params) -> httpx.Response:
    return httpx.get(
        f"http://127.0.0.1:{server.port}{path}",
        params=params,
        headers={"x-api-key": "local-dummy"},
    )


def test_catalog_lists_mapped_voices_with_simple_chat_default_first(server):
    r = get(server, "/api/voices/", limit=0, include_catalog=1)
    assert r.status_code == 200
    voices = r.json()
    assert voices[0]["uid"] == SIMPLE_CHAT_DEFAULT
    assert voices[0]["name"] == "Skyler"
    assert FANTASY_SHOP <= {v["uid"] for v in voices}
    for v in voices:
        assert v["name"] and v["language"] == "en"
        assert isinstance(v["description"], str)
        assert {t["category"] for t in v["tags"]} >= {"region", "gender"}


def test_catalog_works_with_a_doubled_slash_base_url(server):
    r = get(server, "/api//voices/", limit=0, include_catalog=1)
    assert r.status_code == 200 and r.json()


def test_single_voice_by_uid(server):
    r = get(server, f"/api/voices/{SIMPLE_CHAT_DEFAULT}")
    assert r.status_code == 200
    assert r.json()["name"] == "Skyler"
    assert get(server, "/api/voices/no-such-voice").status_code == 404
