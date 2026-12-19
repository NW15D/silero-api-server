"""Tests for configurable sample_rate (issue #5, п.4).

Covers:
- service default 48000 and validation of {8000, 24000, 48000};
- propagation to model.save_wav() for all generation paths;
- CLI --sample-rate choices (argparse) and default;
- Wyoming path stays 22050 regardless of service sample_rate.
"""
import argparse
import asyncio
import json
from pathlib import Path

import pytest

from silero_api_server.tts import SileroTtsService

ALLOWED_RATES = (8000, 24000, 48000)


def _make_service(tmp_path, monkeypatch, **kwargs):
    """Construct SileroTtsService offline (langs cache + stubbed importer)."""
    from silero_api_server import tts as tts_mod

    monkeypatch.chdir(tmp_path)
    (tmp_path / "langs.json").write_text(
        json.dumps({"v5_ru.pt": "https://example.invalid/models/tts/v5_ru.pt"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        tts_mod, "apply_morphology", lambda text, lang_code="ru": text
    )
    from conftest import FakeModel

    model = FakeModel()

    class _Importer:
        def __init__(self, model_file):
            self.model_file = str(model_file)

        def load_pickle(self, package_name, resource_name):
            return model

    monkeypatch.setattr(tts_mod.torch.package, "PackageImporter", _Importer)
    svc = SileroTtsService(str(tmp_path / "samples"), **kwargs)
    svc.fake_model = model
    return svc, model


# ------------------------------------------------------------------ service
def test_default_sample_rate_is_48000(service):
    assert service.sample_rate == 48000


@pytest.mark.parametrize("rate", ALLOWED_RATES)
def test_allowed_sample_rates_are_accepted(tmp_path, monkeypatch, rate):
    svc, _ = _make_service(tmp_path, monkeypatch, sample_rate=rate)
    assert svc.sample_rate == rate


@pytest.mark.parametrize("rate", [16000, 22050, 44100, 0, -48000, "48000", None])
def test_invalid_sample_rate_in_constructor_raises_value_error(
    tmp_path, monkeypatch, rate
):
    from silero_api_server import tts as tts_mod

    monkeypatch.chdir(tmp_path)
    (tmp_path / "langs.json").write_text(
        json.dumps({"v5_ru.pt": "https://example.invalid/models/tts/v5_ru.pt"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        tts_mod, "apply_morphology", lambda text, lang_code="ru": text
    )
    with pytest.raises(ValueError, match="sample_rate must be one of"):
        SileroTtsService(str(tmp_path / "samples"), sample_rate=rate)


@pytest.mark.parametrize("rate", [16000, 22050, 44100, 0])
def test_invalid_sample_rate_setter_raises_and_keeps_value(service, rate):
    with pytest.raises(ValueError, match="sample_rate must be one of"):
        service.sample_rate = rate
    assert service.sample_rate == 48000


def test_valid_sample_rate_setter_applies(service):
    service.sample_rate = 24000
    assert service.sample_rate == 24000


# --------------------------------------------------------------- generation
@pytest.mark.parametrize("rate", ALLOWED_RATES)
def test_generate_passes_sample_rate_to_save_wav(tmp_path, monkeypatch, rate):
    from pydub import AudioSegment

    svc, model = _make_service(tmp_path, monkeypatch, sample_rate=rate)
    out = svc.generate("baya", "Привет")

    assert model.calls[-1]["sample_rate"] == rate
    assert AudioSegment.from_wav(str(out)).frame_rate == rate


def test_long_text_generate_uses_configured_sample_rate(tmp_path, monkeypatch):
    svc, model = _make_service(tmp_path, monkeypatch, sample_rate=24000)
    svc.max_char_length = 20
    text = " ".join(["слово"] * 12)
    svc.generate("baya", text)

    assert len(svc.split_text(text)) > 1
    assert len(model.calls) > 1
    assert {c["sample_rate"] for c in model.calls} == {24000}


def test_generate_samples_uses_configured_sample_rate(tmp_path, monkeypatch):
    svc, model = _make_service(tmp_path, monkeypatch, sample_rate=8000)
    svc.generate_samples()

    assert model.calls, "generate_samples() must call model.save_wav"
    assert {c["sample_rate"] for c in model.calls} == {8000}


# ---------------------------------------------------------------------- CLI
def _load_main_module():
    import importlib

    return importlib.import_module("silero_api_server.__main__")


def test_cli_parser_default_sample_rate_is_48000():
    main_mod = _load_main_module()
    args = main_mod.build_parser().parse_args([])
    assert args.sample_rate == 48000


@pytest.mark.parametrize("rate", ALLOWED_RATES)
def test_cli_parser_accepts_allowed_sample_rates(rate):
    main_mod = _load_main_module()
    args = main_mod.build_parser().parse_args(["--sample-rate", str(rate)])
    assert args.sample_rate == rate


@pytest.mark.parametrize("rate", ["16000", "22050", "44100", "0", "abc"])
def test_cli_parser_rejects_invalid_sample_rate(rate, capsys):
    main_mod = _load_main_module()
    with pytest.raises(SystemExit) as exc:
        main_mod.build_parser().parse_args(["--sample-rate", rate])
    assert exc.value.code == 2, "argparse must refuse to start (exit 2)"
    err = capsys.readouterr().err
    assert ("invalid choice" in err) or ("invalid int value" in err)


def test_cli_parser_is_exposed_at_module_level():
    main_mod = _load_main_module()
    assert isinstance(main_mod.parser, argparse.ArgumentParser)


# ------------------------------------------------------------------ Wyoming
class _StereoTtsStub:
    """Stub service synthesizing at 48000 Hz to prove Wyoming resamples to 22050."""

    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.calls = []
        self.cleanups = []

    def generate(self, speaker, text, session=""):
        from pydub import AudioSegment

        self.calls.append((speaker, text))
        out_dir = self.tmp_path / f"stub_{len(self.calls)}"
        out_dir.mkdir()
        out_path = out_dir / "output.wav"
        AudioSegment.silent(duration=100, frame_rate=48000).export(
            str(out_path), format="wav"
        )
        return out_path

    def cleanup(self, audio_path):
        import shutil

        self.cleanups.append(Path(audio_path))
        shutil.rmtree(Path(audio_path).parent, ignore_errors=True)


def test_wyoming_audio_start_rate_stays_22050(tmp_path):
    from wyoming.audio import AudioStart
    from wyoming.tts import Synthesize, SynthesizeVoice
    from silero_api_server.wyoming_server import SileroWyomingHandler

    stub = _StereoTtsStub(tmp_path)
    handler = SileroWyomingHandler(stub, None, None)
    written = []

    async def fake_write_event(event):
        written.append(event)

    handler.write_event = fake_write_event

    event = Synthesize(text="x", voice=SynthesizeVoice(name="baya")).event()
    asyncio.run(handler.handle_event(event))

    starts = [e for e in written if AudioStart.is_type(e.type)]
    assert len(starts) == 1
    start = AudioStart.from_event(starts[0])
    assert start.rate == 22050, "Wyoming protocol path must stay 22050"
    assert start.width == 2 and start.channels == 1
