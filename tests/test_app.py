import base64
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from hamava import app as studio
from hamava import backends, benchmark, config, hardware, pokka
from tools import add_benchmark

PCM = b"\x01\x00" * 4410
CLIP = base64.b64encode(b"clip").decode()


def sse(*events):
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


@pytest.fixture
def client(tmp_path, monkeypatch):
    for name in ("SETTINGS", "LEXICON", "OUTPUTS", "DATA"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    monkeypatch.setattr(config, "_dotenv", lambda: {"HAMAVA_AUTO_DOWNLOAD": "off", "HAMAVA_BACKEND": "space"})
    for variable in config._ENV.values():
        monkeypatch.delenv(variable, raising=False)
    with TestClient(studio.app, base_url="http://localhost") as test:
        yield test


def serve(monkeypatch, handler):
    seen = []

    def handle(request):
        seen.append(request)
        return handler(request)

    studio.app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return seen


def test_space_speech(client, monkeypatch):
    audio = {"choices": [{"delta": {"audio": {"data": base64.b64encode(PCM).decode()}}}]}
    end = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
    seen = serve(monkeypatch, lambda r: httpx.Response(200, text=": waiting\n\n" + sse(audio, audio, end)))
    client.post("/api/settings", json={"hf_token": "hf_test"})
    answer = client.post(
        "/api/speech", json={"text": "۵ کتاب", "level": "normalize", "clips": [{"data": CLIP}], "tag_cfg": 2, "seed": 3}
    )
    assert answer.status_code == 200, answer.text
    assert answer.json()["text"] == "پنج کتاب"
    body = json.loads(seen[0].content)
    options = body["stage_params"]["preprocessing"]
    assert options["task"] == "tts" and options["tag_cfg"] == 2 and options["references"][0]["data"] == CLIP
    assert body["seed"] == 3 and "reference_cfg" not in options
    assert seen[0].headers["authorization"] == "Bearer hf_test"
    saved = client.get(answer.json()["url"])
    assert saved.content[:4] == b"RIFF" and len(saved.content) == 44 + 2 * len(PCM)


def test_errors_reach_the_user(client, monkeypatch):
    serve(monkeypatch, lambda r: httpx.Response(429, json={"error": {"message": "quota"}}))
    answer = client.post("/api/speech", json={"text": "hi"})
    assert answer.status_code == 502 and answer.json() == {"error": "quota"}
    serve(monkeypatch, lambda r: httpx.Response(200, text=sse({"choices": [{"delta": {"content": "x"}}]})))
    assert "cut off" in client.post("/api/chat", json={"messages": []}).json()["error"]


def test_server_backend(client, monkeypatch):
    def handler(request):
        if request.url.path.endswith("transcriptions"):
            return httpx.Response(200, json={"text": "سلام دنیا"})
        return httpx.Response(200, content=backends.wav(PCM))

    seen = serve(monkeypatch, handler)
    client.post("/api/settings", json={"backend": "server", "server_url": "http://gpu:8000/v1"})
    clips = [{"data": CLIP, "speaker": 1}, {"data": CLIP, "speaker": 2, "text": "b"}]
    assert client.post("/api/speech", json={"text": "[speaker:1] hi", "clips": clips}).status_code == 200
    body = json.loads(seen[0].content)
    assert str(seen[0].url) == "http://gpu:8000/v1/audio/speech"
    assert body["references"] == [{"audio": CLIP}, {"audio": CLIP, "text": "b"}] and body["stream"] is False
    heard = client.post("/api/transcribe", json={"audio": CLIP, "expected": "سلام دنیا"}).json()
    assert heard == {"text": "سلام دنیا", "similarity": 1}
    assert client.post("/api/sound", json={"prompt": "rain"}).status_code == 200


def test_sound_needs_a_server(client):
    assert client.post("/api/sound", json={"prompt": "rain"}).status_code == 400


def test_secrets_and_other_sites(client):
    client.post("/api/settings", json={"hf_token": "hf_secret"})
    assert "hf_secret" not in client.get("/api/state").text
    assert client.get("/api/state", headers={"origin": "http://evil.test"}).status_code == 403
    assert client.get("/api/state", headers={"host": "evil.test"}).status_code == 403
    assert client.get("/outputs/..%2Fsettings").status_code == 404


def test_token_is_checked_before_it_is_saved(client, monkeypatch):
    def handler(request):
        good = request.headers["authorization"] == "Bearer hf_good"
        return httpx.Response(200, json={"name": "ali"}) if good else httpx.Response(401, json={"error": "Invalid"})

    seen = serve(monkeypatch, handler)
    assert client.post("/api/token", json={"token": "hf_bad"}).json() == {"check": "refused"}
    assert client.post("/api/token", json={"token": "توکن"}).json() == {"check": "refused"} and len(seen) == 1
    assert not client.get("/api/state").json()["has_hf_token"]
    answer = client.post("/api/token", json={"token": " hf_good "})
    assert answer.json()["account"] == "ali" and answer.json()["state"]["has_hf_token"] and "hf_good" not in answer.text
    assert str(seen[-1].url) == studio.WHOAMI and config.settings()["hf_token"] == "hf_good"
    assert not client.post("/api/token", json={"token": ""}).json()["state"]["has_hf_token"]


def test_token_is_kept_without_a_connection(client, monkeypatch):
    def handler(request):
        raise httpx.ConnectError("offline")

    serve(monkeypatch, handler)
    assert client.post("/api/token", json={"token": "hf_x"}).json()["check"] == "unchecked"
    assert config.settings()["hf_token"] == "hf_x"


def test_quota(client, monkeypatch):
    assert client.get("/api/quota").json() == {"reason": "noToken"}
    client.post("/api/settings", json={"hf_token": "hf_x"})
    runs = {"used": 9, "limit": 10, "remaining": 1, "resetsAt": "2026-12-24T12:30:00Z"}
    full = {"base": 300, "current": -2.5, "resetsAt": None, "runs": runs}
    seen = serve(monkeypatch, lambda r: httpx.Response(200, json=full))
    assert client.get("/api/quota").json() == {
        "seconds": {"left": 0, "total": 300, "resets": None},
        "runs": {"left": 1, "total": 10, "resets": "2026-12-24T12:30:00Z"},
    }
    assert str(seen[0].url) == studio.QUOTA and seen[0].headers["authorization"] == "Bearer hf_x"
    for status, reason in ((403, "forbidden"), (500, "unknown")):
        serve(monkeypatch, lambda r, status=status: httpx.Response(status, json={}))
        assert client.get("/api/quota").json() == {"reason": reason}


def test_token_goes_only_to_the_space():
    assert backends.Space("hf_x", "https://example.com").headers == {}


def machine(**changes):
    return {"os": "Windows 11", "cpu": "Test CPU", "threads": 16, "ram_gb": 31.7, "gpus": []} | changes


def test_plan():
    h100 = {"name": "NVIDIA H100", "vram_gb": 79.6, "compute": "9.0"}
    assert hardware.plan(machine(), 100)["mode"] == "local"
    assert hardware.plan(machine(), 20)["reason"] == "planDisk"
    assert hardware.plan(machine(), 20, already_gb=30)["mode"] == "local"
    assert hardware.plan(machine(ram_gb=7.8), 100)["reason"] == "planRam"
    linux = hardware.plan(machine(os="Linux 6", gpus=[h100]), 100)
    assert linux["mode"] == "server" and "--precision q8" in linux["command"]


def report(**changes):
    result = {"speech_s": 60, "audio_s": 4, "rtf": 15, "transcribe_s": 30, "match": 0.97}
    return {
        "hamava": "0.1.0", "date": "2026-12-23", "backend": "local", "hardware": machine(gpus=[{"name": "T600", "vram_gb": 4, "compute": "7.5"}]),
        "results": {"fa": result, "en": result},
    } | changes  # fmt: skip


def test_shared_benchmark():
    from urllib.parse import parse_qs, urlsplit

    url = benchmark.issue_url(report(), "someone/hamava")
    body = parse_qs(urlsplit(url).query)["body"][0]
    entry = add_benchmark.parse(body)
    assert entry["hardware"]["cpu"] == "Test CPU"
    row = add_benchmark.table([entry | {"user": "someone"}]).splitlines()[-1]
    assert "T600 (4 GB)" in row and "15 / 15" in row and "97% / 97%" in row


def test_hostile_benchmark():
    bad = report(hardware=machine(cpu="x | <img src=x> [a](http://evil)"))
    cpu = add_benchmark.parse(f"```json\n{json.dumps(bad)}\n```")["hardware"]["cpu"]
    assert not set("|<>[]:`") & set(cpu)
    for changes in ({"backend": "space"}, {"date": "x"}, {"results": {"fa": {}, "en": {}}}):
        with pytest.raises((ValueError, KeyError)):
            add_benchmark.parse(f"```json\n{json.dumps(report(**changes))}\n```")


class FakePokka:
    """Says every sentence at a natural pace, but the takes with a seed in ``slow`` drag on and those in ``hissing`` end in hiss."""

    slow: tuple = ()
    hissing: tuple = ()
    said: list = []

    def generate(self, text, lang, **options):
        self.said.append((text, lang, options))
        seconds = sum(c.isalnum() for c in text) / 12 * (5 if options["seed"] in self.slow else 1)
        time = pokka.np.arange(int(seconds * 24000)) / 24000
        sound = (0.1 + 0.09 * pokka.np.sin(2 * pokka.np.pi * 4 * time)).astype("f4")  # four syllables a second
        if options["seed"] in self.hissing:
            sound[len(sound) // 2 :] = 0.03
        return sound, {"elapsed_s": 0.5}


@pytest.fixture
def fake_pokka(monkeypatch):
    model = type("Model", (FakePokka,), {"said": []})
    monkeypatch.setattr(pokka, "ready", lambda: True)
    monkeypatch.setattr(pokka, "_load", model)
    monkeypatch.setattr(pokka, "_voice", lambda _, clip: base64.b64decode(clip).decode())
    return model


def test_pokka_must_be_installed(client, monkeypatch):
    monkeypatch.setattr(pokka, "ready", lambda: False)
    assert client.post("/api/pokka/speech", json={"text": "سلام"}).status_code == 502


def test_pokka_reads_the_marked_text_without_tags(client, fake_pokka):
    body = {"text": "[happy] این گُل ۲ تاست. [pause:0.5] Hello!", "level": "normalize"}
    answer = client.post("/api/pokka/speech", json=body)
    assert answer.status_code == 200, answer.text
    assert [(text, lang, o["temp"], o["pause_seconds"]) for text, lang, o in fake_pokka.said] == [
        ("این گُل دو تاست.", "fa", 0.2, 0.11),
        ("Hello!", "en", 0.2, 0.11),
    ]
    assert answer.json()["seconds"] > 1.5  # both sentences and the pause


def test_pokka_makes_a_dragging_sentence_again(fake_pokka):
    fake_pokka.slow = (1, 2)
    pokka.speak("یک جملهٔ معمولی.", seed=1)
    assert [o["seed"] for _, _, o in fake_pokka.said] == [1, 2, 3]


def test_pokka_makes_a_sentence_that_ends_in_hiss_again(fake_pokka):
    fake_pokka.hissing = (1,)
    pokka.speak("یک جملهٔ معمولی که کمی بلندتر است.", seed=1)
    assert [o["seed"] for _, _, o in fake_pokka.said] == [1, 2]


def test_each_character_of_a_story_keeps_its_voice(client, fake_pokka):
    text = "[speaker:1] سلام بچه‌ها. [speaker:2] من گرگم! [speaker:1] و گرگ رفت."
    clips = [{"data": base64.b64encode(name).decode(), "speaker": n} for n, name in ((1, b"narrator"), (2, b"wolf"))]
    answer = client.post("/api/pokka/speech", json={"text": text, "level": "off", "clips": clips})
    assert answer.status_code == 200, answer.text
    assert [(text, o["voice"]) for text, _, o in fake_pokka.said] == [
        ("سلام بچه‌ها.", "narrator"),
        ("من گرگم!", "wolf"),
        ("و گرگ رفت.", "narrator"),
    ]


def test_the_characters_of_a_scene_share_a_room_and_the_narrator_stays_out():
    noise = pokka.np.random.default_rng(0).standard_normal(48000).astype("f4") * 0.1
    dull = pokka.np.convolve(noise, pokka.np.ones(6, "f4") / 6, "same")
    silence = pokka.np.zeros(12000, "f4")
    joined = pokka.one_room([(1, noise), (2, noise), (2, silence), (3, dull), (3, silence)])
    narrator, bright, after, muffled = joined[:48000], joined[48000:96000], joined[96000:108000], joined[108000:156000]
    assert pokka.np.allclose(narrator, noise, atol=1e-6)
    assert abs(after).max() < 1e-6  # no echo is added
    before = abs(pokka._tone(noise) - pokka._tone(dull)).max()
    assert abs(pokka._tone(bright) - pokka._tone(muffled)).max() < before / 2


def test_a_container_uses_only_the_processors_it_may(monkeypatch):
    files = {"cpu.max": None, "cpu.cfs_quota_us": "1530000\n", "cpu.cfs_period_us": "100000\n"}

    def read(path):
        if files.get(path.name) is None:
            raise OSError
        return files[path.name]

    monkeypatch.setattr(hardware.os, "cpu_count", lambda: 144)
    monkeypatch.setattr(hardware.Path, "read_text", read)
    assert hardware.cores() == 15
    files["cpu.max"] = "max 100000"
    assert hardware.cores() == 144


def test_pronunciation_tags_go_to_the_model_and_not_to_the_page(client, monkeypatch):
    end = {"choices": [{"delta": {"audio": {"data": base64.b64encode(PCM).decode()}}, "finish_reason": "stop"}]}
    seen = serve(monkeypatch, lambda r: httpx.Response(200, text=sse(end)))
    answer = client.post("/api/speech", json={"text": "این گُله", "level": "normalize"}).json()
    assert answer["text"] == "این گُله"
    assert json.loads(seen[0].content)["messages"][0]["content"] == "این گُله [گُله pronounced gole]"


def test_ezafe_needs_a_tokenizers_version_it_knows(monkeypatch):
    from hamava import download

    for version, fits in (("0.23.3", True), ("1.0.1", False)):
        monkeypatch.setattr(download.importlib.metadata, "version", lambda name, version=version: version)
        assert download.tokenizers_fit() is fits
