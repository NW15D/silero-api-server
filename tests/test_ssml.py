import re

import pytest

import silero_api_server.tts as tts_module
import silero_api_server.server as server


# --------------------------------------------------------------------------
# A1.1 detection / preparation unit table
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw, expected_mode, expected_text",
    [
        ("<speak>Привет</speak>", "ssml", "<speak>Привет</speak>"),
        ("  <speak>Привет</speak>", "ssml", "<speak>Привет</speak>"),
        ('<break time="1s"/>Привет', "ssml", '<speak><break time="1s"/>Привет</speak>'),
        ("Привет <break time=\"500ms\"/> мир", "ssml",
         '<speak>Привет <break time="500ms"/> мир</speak>'),
        ('<prosody rate="slow">Привет</prosody>', "ssml",
         '<speak><prosody rate="slow">Привет</prosody></speak>'),
        ("<p>привет</p>", "plain", "привет"),
        ("<s>раз</s> два", "plain", "раз два"),
        ("<b>жирный</b> текст", "plain", "жирный текст"),
        ("просто текст", "plain", "просто текст"),
        ("", "plain", ""),
    ],
)
def test_a1_1_detect(raw, expected_mode, expected_text):
    mode, prepared = server.prepare_text(raw)
    assert mode == expected_mode
    assert prepared == expected_text


# --------------------------------------------------------------------------
# A1.2 <speak> + <break> -> 200, ssml path selected
# --------------------------------------------------------------------------

def test_a1_2_speak_with_break_uses_ssml_path(client, model):
    payload = {
        "input": '<speak>Привет<break time="500ms"/>мир</speak>',
        "voice": "baya",
        "response_format": "wav",
    }
    resp = client.post("/v1/audio/speech", json=payload)
    assert resp.status_code == 200, resp.text
    assert resp.content
    assert len(model.save_wav_calls) == 1
    call = model.save_wav_calls[0]
    assert call["ssml_text"] == payload["input"]
    assert call["text"] is None
    assert call["speaker"] == "baya"


# --------------------------------------------------------------------------
# A1.3 prosody rate/pitch -> 200, apply_tts called with ssml_text/sample_rate
# --------------------------------------------------------------------------

def test_a1_3_prosody_rate_pitch(client, model):
    ssml = ('<speak><prosody rate="slow" pitch="high">Привет, мир</prosody>'
            ' <break time="300ms"/> Готово.</speak>')
    resp = client.post("/v1/audio/speech", json={
        "input": ssml, "voice": "xenia", "response_format": "wav",
    })
    assert resp.status_code == 200, resp.text
    assert len(model.apply_tts_calls) == 1
    call = model.apply_tts_calls[0]
    assert call["ssml_text"] == ssml
    assert call["sample_rate"] == 48000


# --------------------------------------------------------------------------
# A1.4 unknown tag in <speak> -> 400 with tag name, model not called
# --------------------------------------------------------------------------

def test_a1_4_unknown_tag_rejected(client, model):
    resp = client.post("/v1/audio/speech", json={
        "input": "<speak><emphasis>Привет</emphasis></speak>",
        "voice": "baya",
        "response_format": "wav",
    })
    assert resp.status_code == 400
    assert "emphasis" in resp.json()["detail"]
    assert model.save_wav_calls == []
    assert model.apply_tts_calls == []


# --------------------------------------------------------------------------
# A1.5 markup without root -> auto-wrapped into <speak>
# --------------------------------------------------------------------------

def test_a1_5_unrooted_break_autowrapped(client, model):
    resp = client.post("/v1/audio/speech", json={
        "input": '<break time="1s"/>Привет',
        "voice": "baya",
        "response_format": "wav",
    })
    assert resp.status_code == 200, resp.text
    assert len(model.save_wav_calls) == 1
    assert model.save_wav_calls[0]["ssml_text"] == '<speak><break time="1s"/>Привет</speak>'


def test_a1_5_unrooted_prosody_autowrapped(client, model):
    resp = client.post("/v1/audio/speech", json={
        "input": '<prosody rate="x-slow">Тише</prosody>',
        "voice": "xenia",
        "response_format": "wav",
    })
    assert resp.status_code == 200, resp.text
    assert model.save_wav_calls[0]["ssml_text"] == (
        '<speak><prosody rate="x-slow">Тише</prosody></speak>'
    )


# --------------------------------------------------------------------------
# A1.6 morphology: skipped on ssml path, applied on plain path
# --------------------------------------------------------------------------

def test_a1_6_morphology_ssml_vs_plain(client, model, monkeypatch):
    calls = []

    def fake_morph(text, lang_code="ru"):
        calls.append((text, lang_code))
        return text

    monkeypatch.setattr(tts_module, "apply_morphology", fake_morph)

    r1 = client.post("/v1/audio/speech", json={
        "input": "<speak>Привет</speak>", "voice": "baya",
        "response_format": "wav",
    })
    assert r1.status_code == 200, r1.text
    assert calls == []
    assert len(model.save_wav_calls) == 1

    r2 = client.post("/v1/audio/speech", json={
        "input": "Привет", "voice": "baya", "response_format": "wav",
    })
    assert r2.status_code == 200, r2.text
    assert len(calls) == 1
    assert calls[0][0] == "Привет"


# --------------------------------------------------------------------------
# A1.7 chunking on closed </s>/</p>, balanced <speak>; no boundaries -> 400
# --------------------------------------------------------------------------

def test_a1_7_long_ssml_chunked_by_sentences(client, model):
    s1 = "Первое предложение " + "а" * 330 + "."
    s2 = "Второе предложение " + "б" * 330 + "."
    s3 = "Третье предложение " + "в" * 330 + "."
    ssml = f"<speak><s>{s1}</s><s>{s2}</s><s>{s3}</s></speak>"
    assert len(ssml) > 600

    resp = client.post("/v1/audio/speech", json={
        "input": ssml, "voice": "baya", "response_format": "wav",
    })
    assert resp.status_code == 200, resp.text
    assert len(model.save_wav_calls) == 3
    for call in model.save_wav_calls:
        chunk = call["ssml_text"]
        assert chunk.startswith("<speak>") and chunk.endswith("</speak>")
        assert chunk.count("<speak>") == chunk.count("</speak>") == 1
        assert chunk.count("<s>") == chunk.count("</s>") == 1
        assert call["text"] is None
        assert call["audio_path"]
    assert model.save_wav_calls[0]["ssml_text"].count(s1) == 1
    assert model.save_wav_calls[2]["ssml_text"].count(s3) == 1


def test_a1_7_long_ssml_without_boundaries_400(client, model):
    ssml = "<speak><prosody rate='slow'>" + "а" * 700 + "</prosody></speak>"
    resp = client.post("/v1/audio/speech", json={
        "input": ssml, "voice": "baya", "response_format": "wav",
    })
    assert resp.status_code == 400
    assert "use <s> sentences" in resp.json()["detail"]
    assert model.save_wav_calls == []


def test_a1_7_long_ssml_chunked_by_paragraphs(client, model):
    p1 = "Первый абзац " + "а" * 340 + "."
    p2 = "Второй абзац " + "б" * 340 + "."
    ssml = f"<speak><p>{p1}</p><p>{p2}</p></speak>"
    assert len(ssml) > 600
    resp = client.post("/v1/audio/speech", json={
        "input": ssml, "voice": "baya", "response_format": "wav",
    })
    assert resp.status_code == 200, resp.text
    assert len(model.save_wav_calls) == 2
    for call in model.save_wav_calls:
        chunk = call["ssml_text"]
        assert chunk.startswith("<speak>") and chunk.endswith("</speak>")


# --------------------------------------------------------------------------
# A1.8 4096 limit counted on bare text (tags excluded)
# --------------------------------------------------------------------------

def test_a1_8_long_ssml_over_bare_limit_400(client, model):
    ssml = "<speak><prosody>" + "а" * 5000 + "</prosody></speak>"
    resp = client.post("/v1/audio/speech", json={
        "input": ssml, "voice": "baya", "response_format": "wav",
    })
    assert resp.status_code == 400
    assert model.save_wav_calls == []


def test_a1_8_long_plain_over_limit_400(client, model):
    resp = client.post("/v1/audio/speech", json={
        "input": "а" * 5000, "voice": "baya", "response_format": "wav",
    })
    assert resp.status_code == 400
    assert "4096" in resp.json()["detail"]
    assert model.save_wav_calls == []


def test_a1_8_ssml_exactly_at_bare_limit_ok(client, model):
    # 4096 chars of bare text, split into <s> sentences so chunking applies
    sentence = "а" * 60
    body = "".join(f"<s>{sentence}</s>" for _ in range(4096 // 60))
    body += "б" * (4096 - (4096 // 60) * 60)
    ssml = f"<speak>{body}</speak>"
    assert len(re.sub(r"<[^>]+>", "", ssml)) == 4096
    resp = client.post("/v1/audio/speech", json={
        "input": ssml, "voice": "baya", "response_format": "wav",
    })
    assert resp.status_code == 200, resp.text
    assert len(model.save_wav_calls) >= 1


def test_a1_8_ssml_tags_do_not_count_toward_limit(client, model):
    # 3000 chars of text + a lot of tag markup: bare text <= 4096
    ssml = "<speak>" + "".join(
        f'<s>текст{"а" * 50}</s><break time="100ms"/>' for _ in range(50)
    ) + "</speak>"
    assert len(ssml) > 4096
    assert len(re.sub(r"<[^>]+>", "", ssml)) <= 4096
    resp = client.post("/v1/audio/speech", json={
        "input": ssml, "voice": "baya", "response_format": "wav",
    })
    assert resp.status_code == 200, resp.text


# --------------------------------------------------------------------------
# SSML limits: break total <= 5s
# --------------------------------------------------------------------------

def test_break_total_over_5s_400(client, model):
    ssml = "<speak>" + '<break time="1s"/>' * 6 + "Привет</speak>"
    resp = client.post("/v1/audio/speech", json={
        "input": ssml, "voice": "baya", "response_format": "wav",
    })
    assert resp.status_code == 400
    assert model.save_wav_calls == []


def test_break_total_in_ms_at_limit_ok(client, model):
    ssml = "<speak>" + '<break time="500ms"/>' * 10 + "Привет</speak>"
    resp = client.post("/v1/audio/speech", json={
        "input": ssml, "voice": "baya", "response_format": "wav",
    })
    assert resp.status_code == 200, resp.text


# --------------------------------------------------------------------------
# plain regression: HTML-like tags stripped, formats still work
# --------------------------------------------------------------------------

def test_plain_html_tags_stripped_no_500(client, model):
    resp = client.post("/v1/audio/speech", json={
        "input": "<b>Привет</b> <i>мир</i>", "voice": "baya",
        "response_format": "wav",
    })
    assert resp.status_code == 200, resp.text
    assert model.save_wav_calls[0]["text"] == "Привет мир"
    assert model.save_wav_calls[0]["ssml_text"] is None


def test_plain_mp3_format_still_works(client, model):
    resp = client.post("/v1/audio/speech", json={
        "input": "Привет", "voice": "baya", "response_format": "mp3",
    })
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"] == "audio/mpeg"
    assert resp.content
