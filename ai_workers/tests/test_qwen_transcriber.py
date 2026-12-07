from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from ai_workers.modules.audio_v2 import factory
from ai_workers.modules.audio_v2.qwen_transcriber import (
    CHUNK_SECONDS,
    SAMPLE_RATE,
    QwenEnglishTranscriber,
    build_segments,
    join_split_decimals,
    punctuate_words,
    split_audio_chunks,
)
from ai_workers.modules.audio_v2.transcriber import AudioTranscriber


def _w(word, start, end):
    return {"word": word, "start": start, "end": end}


def test_short_audio_is_single_chunk():
    audio = np.zeros(SAMPLE_RATE * 10, dtype=np.float32)
    assert split_audio_chunks(audio) == [(0.0, audio)] or len(split_audio_chunks(audio)) == 1


def test_long_audio_chunks_cover_everything_and_cut_in_silence():
    total = int(CHUNK_SECONDS * 2.5 * SAMPLE_RATE)
    audio = np.random.default_rng(0).uniform(-0.5, 0.5, total).astype(np.float32)
    quiet_at = int((CHUNK_SECONDS - 4) * SAMPLE_RATE)
    audio[quiet_at:quiet_at + SAMPLE_RATE] = 0.0

    chunks = split_audio_chunks(audio)

    assert sum(len(c) for _, c in chunks) == total
    assert all(len(c) <= CHUNK_SECONDS * SAMPLE_RATE for _, c in chunks)
    first_cut = len(chunks[0][1])
    assert quiet_at <= first_cut <= quiet_at + SAMPLE_RATE
    assert chunks[1][0] == pytest.approx(first_cut / SAMPLE_RATE)


def test_build_segments_cuts_on_punctuation_after_five_seconds():
    words = [_w("hello", 0.0, 1.0), _w("there", 1.0, 4.0), _w("friend.", 4.0, 6.0), _w("next", 6.5, 7.0)]
    segs = build_segments(words)
    assert [s["text"] for s in segs] == ["hello there friend.", "next"]
    assert segs[0]["start"] == 0.0 and segs[0]["end"] == 6.0
    assert len(segs[0]["words"]) == 3


def test_build_segments_hard_cut_after_twenty_seconds():
    words = [_w(f"w{i}", i * 2.0, i * 2.0 + 2.0) for i in range(12)]
    segs = build_segments(words)
    assert len(segs) >= 2
    assert all(s["end"] - s["start"] <= 22.0 for s in segs)


def test_build_segments_empty():
    assert build_segments([]) == []


def test_punctuate_words_restores_text_punctuation_and_casing():
    text = "Hello, I'm Josh. Today we're going to talk about regression."
    aligned = ["hello", "i'm", "josh", "today", "we're", "going", "to", "talk", "about", "regression"]
    assert punctuate_words(text, aligned) == [
        "Hello,", "I'm", "Josh.", "Today", "we're", "going", "to", "talk", "about", "regression.",
    ]


def test_punctuate_words_keeps_words_it_cannot_find_and_stays_in_order():
    text = "It costs twenty three dollars. Fine."
    # The aligner spelled the number differently and the text has a token it skipped.
    assert punctuate_words(text, ["it", "costs", "23", "dollars", "fine"]) == [
        "It", "costs", "23", "dollars.", "Fine.",
    ]
    assert punctuate_words("", ["a", "b"]) == ["a", "b"]


def test_split_decimal_is_joined_so_the_segment_does_not_end_on_it():
    # Real aligner output (DeToX talk): "a 9." | "9% hit rate", the halves 0 s apart.
    words = [_w("from", 0.0, 3.0), _w("4.", 3.0, 5.5), _w("5", 5.5, 5.8), _w("milliseconds.", 5.8, 6.5)]
    assert join_split_decimals(words, "") == 1
    assert words[1] == _w("4.5", 3.0, 5.8)
    assert [s["text"] for s in build_segments(words)] == ["from 4.5 milliseconds."]

    bare = [_w("a", 0.0, 0.2), _w("9", 0.2, 0.4), _w("9%", 0.4, 0.6)]
    assert join_split_decimals(bare, "gets a 9.9% hit rate") == 1
    assert bare[1]["word"] == "9.9%"


def test_numbers_that_are_not_one_decimal_stay_apart():
    pause = [_w("chapter", 0.0, 0.5), _w("4.", 0.5, 1.0), _w("5", 2.0, 2.3)]
    assert join_split_decimals(pause, "") == 0
    no_dot = [_w("25", 0.0, 0.3), _w("25", 0.3, 0.6)]  # "twenty five ... twenty five", no "25.25" in text
    assert join_split_decimals(no_dot, "25 percent on 25 percent") == 0
    assert len(pause) == 3 and len(no_dot) == 2


def test_transcribe_cuts_segments_on_sentences_from_the_asr_text():
    # The real aligner returns bare words; the periods come only from the ASR text.
    words = "one two three four five six seven eight".split()
    fake_result = SimpleNamespace(
        text="One two three four. Five six seven eight.",
        time_stamps=[SimpleNamespace(text=w, start_time=i * 2.0, end_time=i * 2.0 + 1.5) for i, w in enumerate(words)],
    )
    fake_model = SimpleNamespace(transcribe=lambda **kw: [fake_result])
    audio = np.zeros(SAMPLE_RATE * 20, dtype=np.float32)

    with patch.object(AudioTranscriber, "__init__", lambda self, config=None: setattr(self, "device", "cpu")), \
         patch.object(QwenEnglishTranscriber, "load_samples", return_value=audio), \
         patch.object(QwenEnglishTranscriber, "denoise_samples", side_effect=lambda s: s), \
         patch.object(QwenEnglishTranscriber, "_load_model", return_value=fake_model):
        out = QwenEnglishTranscriber().transcribe("x.wav", "en")

    assert [s["text"] for s in out["segments"]] == ["One two three four.", "Five six seven eight."]


def test_transcribe_offsets_chunk_timestamps():
    fake_result = SimpleNamespace(
        text="hi there.",
        time_stamps=[
            SimpleNamespace(text="hi", start_time=0.5, end_time=0.9),
            SimpleNamespace(text="there.", start_time=1.0, end_time=1.5),
        ],
    )
    fake_model = SimpleNamespace(transcribe=lambda **kw: [fake_result])
    audio = np.zeros(int(CHUNK_SECONDS * 1.5 * SAMPLE_RATE), dtype=np.float32)

    with patch.object(AudioTranscriber, "__init__", lambda self, config=None: setattr(self, "device", "cpu")), \
         patch.object(QwenEnglishTranscriber, "load_samples", return_value=audio), \
         patch.object(QwenEnglishTranscriber, "denoise_samples", side_effect=lambda s: s), \
         patch.object(QwenEnglishTranscriber, "_load_model", return_value=fake_model):
        out = QwenEnglishTranscriber().transcribe("x.wav", "en")

    starts = [w["start"] for s in out["segments"] for w in s["words"]]
    assert starts[0] == 0.5
    assert starts[2] > CHUNK_SECONDS * 0.9  # second chunk shifted by its offset
    assert out["language"] == "en"


def test_qwen_failure_falls_back_to_whisper():
    whisper_result = {"text": "ok", "segments": [], "language": "en", "asr_model": "small"}
    with patch.object(AudioTranscriber, "__init__", lambda self, config=None: setattr(self, "device", "cpu")), \
         patch.object(QwenEnglishTranscriber, "_load_model", side_effect=ImportError("qwen_asr missing")), \
         patch.object(QwenEnglishTranscriber, "load_samples", return_value=np.zeros(10, dtype=np.float32)), \
         patch.object(QwenEnglishTranscriber, "denoise_samples", side_effect=lambda s: s), \
         patch.object(AudioTranscriber, "transcribe", return_value=whisper_result) as whisper:
        out = QwenEnglishTranscriber().transcribe("x.wav", "en")
    assert out == whisper_result
    whisper.assert_called_once_with("x.wav", source_language="en")


def test_validate_words_rejects_implausible_output():
    from ai_workers.modules.audio_v2.qwen_transcriber import validate_words

    validate_words([_w("a", 0, 1), _w("b", 1, 2)], "a b", duration=10)
    validate_words([], "", duration=10)
    with pytest.raises(ValueError):
        validate_words([], "text without words", duration=10)
    with pytest.raises(ValueError):  # milliseconds mistaken for seconds
        validate_words([_w("a", 500, 900)], "a", duration=10)


def test_repair_word_order_moves_words_placed_before_the_previous_one():
    from ai_workers.modules.audio_v2.qwen_transcriber import repair_word_order

    words = [_w("a", 1.0, 1.4), _w("b", 2.0, 2.3), _w("c", 1.8, 1.9), _w("d", 2.5, 2.8)]
    assert repair_word_order(words) == (1, pytest.approx(0.2))
    assert [w["start"] for w in words] == [1.0, 2.0, 2.0, 2.5]
    assert words[2]["end"] == 2.0  # end never before start
    assert repair_word_order(words) == (0, 0.0)


def test_misordered_aligner_words_keep_the_qwen_transcript():
    result = SimpleNamespace(
        text="one two three.",
        time_stamps=[
            SimpleNamespace(text="one", start_time=1.0, end_time=1.5),
            SimpleNamespace(text="two", start_time=2.0, end_time=2.5),
            SimpleNamespace(text="three.", start_time=1.9, end_time=3.0),
        ],
    )
    fake_model = SimpleNamespace(transcribe=lambda **kw: [result])
    with patch.object(AudioTranscriber, "__init__", lambda self, config=None: setattr(self, "device", "cpu")), \
         patch.object(QwenEnglishTranscriber, "load_samples", return_value=np.zeros(SAMPLE_RATE * 5, dtype=np.float32)), \
         patch.object(QwenEnglishTranscriber, "denoise_samples", side_effect=lambda s: s), \
         patch.object(QwenEnglishTranscriber, "_load_model", return_value=fake_model), \
         patch.object(AudioTranscriber, "transcribe") as whisper:
        out = QwenEnglishTranscriber().transcribe("x.wav", "en")
    whisper.assert_not_called()
    starts = [w["start"] for s in out["segments"] for w in s["words"]]
    assert starts == [1.0, 2.0, 2.0]


def test_implausible_timestamps_trigger_whisper_fallback():
    bad = SimpleNamespace(text="hi", time_stamps=[SimpleNamespace(text="hi", start_time=500, end_time=900)])
    fake_model = SimpleNamespace(transcribe=lambda **kw: [bad])
    whisper_result = {"text": "hi", "segments": [], "language": "en", "asr_model": "small"}
    with patch.object(AudioTranscriber, "__init__", lambda self, config=None: setattr(self, "device", "cpu")), \
         patch.object(QwenEnglishTranscriber, "load_samples", return_value=np.zeros(SAMPLE_RATE * 5, dtype=np.float32)), \
         patch.object(QwenEnglishTranscriber, "denoise_samples", side_effect=lambda s: s), \
         patch.object(QwenEnglishTranscriber, "_load_model", return_value=fake_model), \
         patch.object(AudioTranscriber, "transcribe", return_value=whisper_result):
        assert QwenEnglishTranscriber().transcribe("x.wav", "en") == whisper_result


def test_whisper_fallback_drops_the_kept_qwen_model():
    from ai_workers.modules.audio_v2 import qwen_transcriber as qt

    bad = SimpleNamespace(text="hi", time_stamps=[SimpleNamespace(text="hi", start_time=500, end_time=900)])
    qt._resident_model = SimpleNamespace(transcribe=lambda **kw: [bad])
    try:
        with patch.object(AudioTranscriber, "__init__", lambda self, config=None: setattr(self, "device", "cpu")), \
             patch.object(qt, "resident_enabled", return_value=True), \
             patch.object(QwenEnglishTranscriber, "_acquire_model", side_effect=lambda: qt._resident_model), \
             patch.object(QwenEnglishTranscriber, "load_samples", return_value=np.zeros(SAMPLE_RATE * 5, dtype=np.float32)), \
             patch.object(QwenEnglishTranscriber, "denoise_samples", side_effect=lambda s: s), \
             patch.object(AudioTranscriber, "transcribe", return_value={"text": "hi"}):
            QwenEnglishTranscriber().transcribe("x.wav", "en")
        assert qt._resident_model is None
    finally:
        qt.reset_resident_model()


def test_asr_identifier_per_language_and_backend():
    whisper = factory.worker_settings.FASTER_WHISPER_MODEL
    with patch.object(factory.worker_settings, "ASR_ENGLISH_BACKEND", "qwen3"):
        en_qwen = factory.asr_identifier("en")
        assert "Qwen3-ASR" in en_qwen
        assert factory.asr_identifier("vi") == whisper
        auto_id = factory.asr_identifier("auto")
        assert whisper in auto_id and en_qwen in auto_id  # covers both possible engines
    with patch.object(factory.worker_settings, "ASR_ENGLISH_BACKEND", "whisper"):
        assert factory.asr_identifier("en") == whisper
        assert factory.asr_identifier("auto") == whisper


def _routing(detected, probability=0.95):
    from ai_workers.modules.audio_v2.routing_transcriber import LanguageRoutingTranscriber

    router = LanguageRoutingTranscriber.__new__(LanguageRoutingTranscriber)
    if isinstance(detected, Exception):
        router.detect_language = lambda path: (_ for _ in ()).throw(detected)
    else:
        router.detect_language = lambda path: (detected, probability)
    return router


@pytest.mark.parametrize(
    "detected,probability,expect_qwen",
    [("en", 0.95, True), ("en", 0.5, False), ("vi", 0.99, False), ("fr", 0.9, False)],
)
def test_auto_routes_by_detected_language(detected, probability, expect_qwen):
    whisper_result = {"text": "w", "segments": [], "language": detected, "asr_model": "small"}
    qwen_result = {"text": "q", "segments": [], "language": "en", "asr_model": "Qwen"}
    with patch.object(QwenEnglishTranscriber, "transcribe", return_value=qwen_result) as qwen, \
         patch.object(AudioTranscriber, "transcribe", return_value=whisper_result) as whisper:
        out = _routing(detected, probability).transcribe("x.wav", "auto")
    assert (out is qwen_result) is expect_qwen
    assert qwen.called is expect_qwen
    assert whisper.called is (not expect_qwen)


def test_auto_detection_failure_uses_whisper():
    whisper_result = {"text": "w", "segments": [], "language": "en", "asr_model": "small"}
    with patch.object(QwenEnglishTranscriber, "transcribe") as qwen, \
         patch.object(AudioTranscriber, "transcribe", return_value=whisper_result):
        out = _routing(RuntimeError("no audio")).transcribe("x.wav", "auto")
    assert out is whisper_result
    qwen.assert_not_called()


def test_factory_builds_router_for_auto_only():
    from ai_workers.modules.audio_v2.routing_transcriber import LanguageRoutingTranscriber

    with patch.object(factory.worker_settings, "ASR_ENGLISH_BACKEND", "qwen3"), \
         patch.object(AudioTranscriber, "__init__", lambda self, config=None: setattr(self, "device", "cpu")):
        assert isinstance(factory.build_transcriber("auto"), LanguageRoutingTranscriber)
        assert type(factory.build_transcriber("vi")) is AudioTranscriber
    with patch.object(factory.worker_settings, "ASR_ENGLISH_BACKEND", "whisper"), \
         patch.object(AudioTranscriber, "__init__", lambda self, config=None: setattr(self, "device", "cpu")):
        assert type(factory.build_transcriber("auto")) is AudioTranscriber


def test_default_backend_is_qwen_for_english_only():
    from ai_workers.core.config import WorkerSettings

    assert WorkerSettings().ASR_ENGLISH_BACKEND == "qwen3"


def test_transcribe_rejects_non_english():
    with patch.object(AudioTranscriber, "__init__", lambda self, config=None: setattr(self, "device", "cpu")):
        with pytest.raises(ValueError):
            QwenEnglishTranscriber().transcribe("x.wav", "vi")


@pytest.mark.parametrize(
    "backend,lang,expect_qwen",
    [("qwen3", "en", True), ("qwen3", "vi", False), ("qwen3", "auto", False), ("whisper", "en", False)],
)
def test_factory_selects_engine(backend, lang, expect_qwen):
    with patch.object(factory.worker_settings, "ASR_ENGLISH_BACKEND", backend), \
         patch.object(AudioTranscriber, "__init__", lambda self, config=None: setattr(self, "device", "cpu")):
        engine = factory.build_transcriber(lang)
    assert isinstance(engine, QwenEnglishTranscriber) is expect_qwen

def test_transcribe_batch_returns_one_result_per_chunk_in_order():
    from ai_workers.modules.audio_v2.qwen_transcriber import QwenEnglishTranscriber

    calls = []

    class Model:
        def transcribe(self, audio, language, return_time_stamps):
            calls.append((len(audio) if isinstance(audio, list) else 1, language))
            items = audio if isinstance(audio, list) else [audio]
            return [SimpleNamespace(text=f"c{int(a[0][0])}", time_stamps=[]) for a in items]

    batch = [(0.0, np.full(4, 0.0)), (240.0, np.full(4, 1.0))]
    results = QwenEnglishTranscriber._transcribe_batch(Model(), batch)

    assert [r.text for r in results] == ["c0", "c1"]
    assert calls == [(2, ["English", "English"])]


def test_transcribe_batch_falls_back_to_single_chunks_when_batching_fails():
    from ai_workers.modules.audio_v2.qwen_transcriber import QwenEnglishTranscriber

    class Model:
        def transcribe(self, audio, language, return_time_stamps):
            if isinstance(audio, list):
                raise TypeError("batching unsupported")
            return [SimpleNamespace(text=f"c{int(audio[0][0])}", time_stamps=[])]

    batch = [(0.0, np.full(4, 0.0)), (240.0, np.full(4, 1.0))]
    results = QwenEnglishTranscriber._transcribe_batch(Model(), batch)

    assert [r.text for r in results] == ["c0", "c1"]
