"""The application runs what tib-summ-v2 benchmarks: same delivery module, same LED decode profile."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from ai_workers.core.config import worker_settings
from ai_workers.modules.summarization import led_summarizer as led
from ai_workers.modules.summarization import summary_delivery

APP_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = APP_ROOT.parent / "benchmark"
PROTOCOL = BENCHMARK / "experiments/registry/protocols/tib-summ-v2/protocol.json"
# Pinned here too, so this repository catches drift without the benchmark checkout.
EXPECTED_DELIVERY_SHA256 = "ac8dd4dd279493968253bd94dd8fd72dd0acd7332688012bed338b3f7249ca03"

UTTERANCES = [{"start": 0.0, "end": 5.0, "text": "Gradient descent updates weights step by step."}]
CHAPTERS = [{"title": "Intro", "startTime": 0.0, "endTime": 5.0}]


def normalized_sha256(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_delivery_copy_matches_pinned_hash():
    assert normalized_sha256(summary_delivery.__file__) == EXPECTED_DELIVERY_SHA256


@pytest.mark.skipif(not PROTOCOL.exists(), reason="benchmark repository not checked out beside the application")
def test_pinned_hash_and_led_profile_match_the_protocol():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert protocol["delivery"]["sha256"] == EXPECTED_DELIVERY_SHA256
    profile = protocol["profiles"]["led"]
    assert led.DECODE == profile["decode"]
    assert profile["encoder_cap"] == led.ENCODER_CAP
    assert profile["map_reduce_tokens"] == {"map": led.MAP_TOKENS, "reduce": led.REDUCE_TOKENS,
                                            "final": led.FINAL_TOKENS}
    assert (profile["checkpoint"], profile["revision"]) == (worker_settings.LED_MODEL,
                                                           worker_settings.LED_MODEL_REVISION)


class _RecordingLed:
    def __init__(self, text):
        self.text, self.calls, self.closed = text, [], False

    def encode(self, text):
        return text.split()

    def generate(self, ids, budget, min_new_tokens=0):
        self.calls.append((len(ids), budget, min_new_tokens))
        return self.text

    def close(self):
        self.closed = True


def _build(fake, utterances=UTTERANCES):
    with patch("torch.cuda.is_available", return_value=True), patch.object(led, "LedModel", return_value=fake):
        return led.build_led_result(utterances, [], CHAPTERS, job_id="j", output_language="en", length_key="medium")


@pytest.fixture
def led_on(monkeypatch):
    monkeypatch.setattr(worker_settings, "SUMMARIZER_ENGLISH_BACKEND", "led")
    monkeypatch.setattr(worker_settings, "LED_INCLUDE_OCR", False)


def test_delivery_v2_uses_shared_module(led_on, monkeypatch):
    monkeypatch.setattr(worker_settings, "SUMMARY_DELIVERY_V2", True)
    tail = " ".join(["run", "on"] * 30)  # unterminated tail: dropped by deliver, not filled
    result = _build(_RecordingLed(f"First full sentence here. {tail}"))
    assert result["summary"] == "First full sentence here."


def test_legacy_delivery_still_default(led_on, monkeypatch):
    monkeypatch.setattr(worker_settings, "SUMMARY_DELIVERY_V2", False)
    raw = "First full sentence here. Second one too."
    assert _build(_RecordingLed(raw))["summary"] == led.sentence_prefix(raw, led.WORD_CAPS["medium"])


def test_min_new_tokens_applies_to_the_final_note_only(led_on, monkeypatch):
    monkeypatch.setattr(worker_settings, "LED_MIN_NEW_TOKENS", 256)
    long_text = " ".join(["word"] * (led.PAYLOAD_CAP + 50))  # two map windows -> one reduce -> final note
    fake = _RecordingLed(" ".join(["note"] * 100) + ".")
    _build(fake, utterances=[{"start": 0.0, "end": 5.0, "text": long_text}])
    assert [(b, m) for _, b, m in fake.calls] == [
        (led.MAP_TOKENS, 0), (led.MAP_TOKENS, 0), (led.REDUCE_TOKENS, 0), (led.FINAL_TOKENS, 256)]


def test_default_min_new_tokens_keeps_benchmarked_calls(led_on, monkeypatch):
    monkeypatch.setattr(worker_settings, "LED_MIN_NEW_TOKENS", 0)
    fake = _RecordingLed("Short summary.")
    _build(fake)
    assert fake.calls == [(len(UTTERANCES[0]["text"].split()), led.FINAL_TOKENS, 0)]
