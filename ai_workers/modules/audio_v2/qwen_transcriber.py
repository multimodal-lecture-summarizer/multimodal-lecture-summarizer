"""English-only ASR with Qwen3-ASR plus Qwen3-ForcedAligner word timestamps.

Qwen3-ASR was benchmarked on English TED-LIUM only, and the forced aligner has no
Vietnamese support, so this engine is never used for `vi` or `auto` sources.
Output matches AudioTranscriber.transcribe() so Stage 5 timeline alignment is unchanged.
"""

from __future__ import annotations

import gc
import logging
import queue
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from ai_workers.core.config import flag_enabled, worker_settings
from ai_workers.core.model_load_lock import MODEL_LOAD_LOCK
from ai_workers.modules.audio_v2.transcriber import AudioTranscriber
from ai_workers.modules.visual_v2.florence_runtime import FLORENCE_INFERENCE_LOCK

logger = logging.getLogger("ai_workers.modules.audio_v2.qwen_transcriber")

SAMPLE_RATE = 16000
# The aligner accepts up to 5 minutes of speech per call; stay below with margin.
CHUNK_SECONDS = 240.0
# Cut at the quietest point inside this trailing window to avoid splitting words.
CUT_SEARCH_SECONDS = 10.0
CUT_FRAME_SECONDS = 0.2


def split_audio_chunks(audio: np.ndarray, sr: int = SAMPLE_RATE) -> list[tuple[float, np.ndarray]]:
    """Split audio into <= CHUNK_SECONDS pieces cut at low-energy points.

    Returns (offset_seconds, samples) pairs.
    """
    chunk_len = int(CHUNK_SECONDS * sr)
    if len(audio) <= chunk_len:
        return [(0.0, audio)]

    frame = int(CUT_FRAME_SECONDS * sr)
    search = int(CUT_SEARCH_SECONDS * sr)
    chunks: list[tuple[float, np.ndarray]] = []
    start = 0
    while start < len(audio):
        end = start + chunk_len
        if end >= len(audio):
            chunks.append((start / sr, audio[start:]))
            break
        window = audio[end - search:end]
        n_frames = len(window) // frame
        energy = np.abs(window[: n_frames * frame]).reshape(n_frames, frame).mean(axis=1)
        end = end - search + int(np.argmin(energy)) * frame + frame // 2
        chunks.append((start / sr, audio[start:end]))
        start = end
    return chunks


# The loaded model is kept between jobs when QWEN_KEEP_RESIDENT allows it. The lock makes loading
# single-flight, so a job that starts while the start-up preload is still running waits for it
# instead of loading a second copy.
_resident_lock = threading.Lock()
_resident_model: Any = None


def resident_enabled() -> bool:
    return flag_enabled(worker_settings.QWEN_KEEP_RESIDENT)


def reset_resident_model() -> None:
    """Forget the kept model (used after a failure, and by tests)."""
    global _resident_model
    with _resident_lock:
        _resident_model = None
    gc.collect()


def preload_qwen_model() -> None:
    """Load Qwen3-ASR onto the GPU ahead of the first job. No-op unless residency is enabled."""
    if not resident_enabled():
        return
    started = time.perf_counter()
    QwenEnglishTranscriber()._acquire_model()
    print(f"[Prefetch] Qwen3-ASR is resident on the GPU after {time.perf_counter() - started:.1f}s.", flush=True)


# Denoising that takes under this share of the audio length counts as fast. DeepFilterNet manages
# ~0.01-0.03x on an idle T4 and ~0.15-0.2x on the 2-vCPU CPU.
DENOISE_FAST_RATIO = 0.08


def pipeline_batch_size(chunk_count: int) -> int:
    """ASR batch size, capped so there are at least two batches.

    ASR on the first batch can then start while later chunks are still being denoised.
    """
    batch = max(1, worker_settings.QWEN_ASR_BATCH_SIZE)
    return max(1, min(batch, -(-chunk_count // 2)))


def _bare(token: str) -> str:
    return re.sub(r"[^\w]", "", token).lower()


# How far ahead in the text a word may be found; skips text tokens the aligner left out.
_PUNCTUATE_LOOKAHEAD = 6


def punctuate_words(text: str, words: list[str]) -> list[str]:
    """The aligner's words with the punctuation and casing of the same words in the ASR text.

    Qwen3-ForcedAligner returns bare words ("there"), while the ASR text has "there.". Without the
    periods, segments never end on a sentence and summaries quote cut-off 20-second windows. Words
    are matched in order; a word not found within a few text tokens is kept as the aligner gave it.
    """
    tokens = text.split()
    keys = [_bare(t) for t in tokens]
    out: list[str] = []
    position = 0
    for word in words:
        key = _bare(word)
        match = next(
            (i for i in range(position, min(position + _PUNCTUATE_LOOKAHEAD, len(tokens))) if key and keys[i] == key),
            None,
        )
        if match is None:
            out.append(word)
        else:
            out.append(tokens[match])
            position = match + 1
    return out


_DECIMAL_HEAD = re.compile(r"[$€£]?\d+\.?")
# The two halves of a split decimal are timed back to back (0 s apart on real output); a sentence that
# ends on a number and a next one that starts with a digit leave a pause between them.
_DECIMAL_MAX_GAP = 0.3


def join_split_decimals(words: list[dict[str, Any]], text: str) -> int:
    """Join numbers the aligner split at the decimal point, in place; return how many were joined.

    "4.5 milliseconds" comes back as "4." + "5" (or "4" + "5"). The period then ends the segment, so
    a key event or chapter starts at "5 milliseconds" and the number reads wrong everywhere.
    """
    joined = 0
    i = 0
    while i < len(words) - 1:
        head, tail = words[i], words[i + 1]
        h, t = head["word"], tail["word"]
        digits = re.match(r"\d+", t)
        if (
            digits
            and _DECIMAL_HEAD.fullmatch(h)
            and tail["start"] - head["end"] <= _DECIMAL_MAX_GAP
            and (h.endswith(".") or f"{h}.{digits.group()}" in text)
        ):
            head["word"] = h.rstrip(".") + "." + t
            head["end"] = tail["end"]
            del words[i + 1]
            joined += 1
        i += 1
    return joined


def build_segments(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group timed words into segments using the same cut rules as the Whisper path."""
    segments: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for w in words:
        if current is not None:
            gap = w["start"] - current["words"][-1]["end"]
            if current["end"] - current["start"] > 15.0 and gap > 1.0:
                segments.append(current)
                current = None
        if current is None:
            current = {"start": w["start"], "end": w["end"], "text": w["word"], "words": []}
        else:
            current["text"] += " " + w["word"]
        current["words"].append(w)
        current["end"] = w["end"]

        dur = current["end"] - current["start"]
        if (dur > 5.0 and w["word"].endswith((".", "?", "!"))) or dur > 20.0:
            segments.append(current)
            current = None
    if current is not None:
        segments.append(current)
    return segments


def repair_word_order(words: list[dict[str, Any]]) -> tuple[int, float]:
    """Make word starts non-decreasing in place; return (words moved, largest backward step in seconds).

    The forced aligner now and then places a word slightly before the one it follows. Throwing the
    whole transcript away for that sent some lectures to Whisper on every run, so such a word is
    moved to the previous word's start instead (and its end to at least its start).
    """
    moved, largest = 0, 0.0
    previous = None
    for w in words:
        if previous is not None and w["start"] < previous:
            largest = max(largest, previous - w["start"])
            moved += 1
            w["start"] = previous
        w["end"] = max(w["end"], w["start"])
        previous = w["start"]
    return moved, largest


def validate_words(words: list[dict[str, Any]], text: str, duration: float) -> None:
    """Raise if aligner output is implausible, so the caller falls back to Whisper.

    Guards against a wrong timestamp unit or a missing aligner result, which would
    otherwise silently corrupt Stage 5 timeline alignment. Word order is fixed beforehand
    by repair_word_order.
    """
    if text and not words:
        raise ValueError("Qwen3-ASR returned text but no word timestamps")
    if words and words[-1]["end"] > duration + 5.0:
        raise ValueError(
            f"Qwen3-ASR timestamps ({words[-1]['end']:.1f}) exceed audio duration ({duration:.1f}); unit mismatch?"
        )


class QwenEnglishTranscriber(AudioTranscriber):
    """Drop-in replacement for AudioTranscriber for English audio."""

    def _load_model(self) -> Any:
        started = time.perf_counter()
        import torch
        from qwen_asr import Qwen3ASRModel

        t_import = time.perf_counter() - started
        device_map = "cuda:0" if self.device == "cuda" else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        print(f"Loading Qwen3-ASR ({worker_settings.QWEN_ASR_MODEL}) on {device_map}...")
        # Serialized with the visual branch's CLIP/Florence loads (see model_load_lock).
        waiting = time.perf_counter()
        with MODEL_LOAD_LOCK:
            t_wait = time.perf_counter() - waiting
            loading = time.perf_counter()
            model = Qwen3ASRModel.from_pretrained(
                worker_settings.QWEN_ASR_MODEL,
                dtype=dtype,
                device_map=device_map,
                max_inference_batch_size=max(1, worker_settings.QWEN_ASR_BATCH_SIZE),
                max_new_tokens=worker_settings.QWEN_ASR_MAX_NEW_TOKENS,
                forced_aligner=worker_settings.QWEN_ALIGNER_MODEL,
                forced_aligner_kwargs=dict(dtype=dtype, device_map=device_map),
            )
        print(
            f"[ASR] Qwen3-ASR load: import {t_import:.1f}s, waited for load lock {t_wait:.1f}s, "
            f"from_pretrained (ASR + aligner) {time.perf_counter() - loading:.1f}s.",
            flush=True,
        )
        return model

    def _acquire_model(self) -> Any:
        """The kept GPU model when residency is on (loaded once per worker), else a fresh load."""
        global _resident_model
        if not resident_enabled() or self.device != "cuda":
            return self._load_model()
        with _resident_lock:
            if _resident_model is None:
                _resident_model = self._load_model()
            return _resident_model

    def _timed_load_model(self) -> tuple[Any, float]:
        started = time.perf_counter()
        model = self._acquire_model()
        return model, time.perf_counter() - started

    def transcribe(self, audio_path: str, source_language: str | None = None) -> dict[str, Any]:
        if source_language not in (None, "en"):
            raise ValueError(f"Qwen3-ASR engine is English-only, got source_language={source_language!r}")

        try:
            return self._transcribe_qwen(audio_path)
        except Exception:  # missing package, weights, OOM, implausible output
            logger.warning("Qwen3-ASR failed; falling back to Faster-Whisper", exc_info=True)
        # Fallback runs outside the except block so the failed model's frames can be freed first.
        # The kept Qwen model is dropped too, so Whisper does not load next to it on a GPU that the
        # visual branch is also using; the next English job loads Qwen again.
        reset_resident_model()
        if self.device == "cuda":
            import torch
            torch.cuda.empty_cache()
        fallback = AudioTranscriber({"model_name": worker_settings.FASTER_WHISPER_MODEL})
        return fallback.transcribe(audio_path, source_language="en")

    @classmethod
    def _transcribe_batch(cls, model: Any, batch: list[tuple[float, np.ndarray]]) -> list[Any]:
        # Florence-2 captioning switches on process-wide deterministic mode, under which the
        # aligner's CUDA cumsum raises. Inference therefore shares Florence's lock (the visual
        # branch only holds it while captioning, so this waits at most that long).
        with FLORENCE_INFERENCE_LOCK:
            return cls._run_batch(model, batch)

    @staticmethod
    def _run_batch(model: Any, batch: list[tuple[float, np.ndarray]]) -> list[Any]:
        """One forward pass for the batch; if batching is rejected, redo the chunks one by one."""
        if len(batch) > 1:
            try:
                results = model.transcribe(
                    audio=[(chunk, SAMPLE_RATE) for _offset, chunk in batch],
                    language=["English"] * len(batch),
                    return_time_stamps=True,
                )
                if len(results) == len(batch):
                    return list(results)
                logger.warning("Qwen3-ASR batch returned %d results for %d chunks", len(results), len(batch))
            except Exception:
                logger.warning("Qwen3-ASR batched call failed; retrying chunk by chunk", exc_info=True)
        return [
            model.transcribe(
                audio=(chunk, SAMPLE_RATE),
                language="English",
                return_time_stamps=True,
            )[0]
            for _offset, chunk in batch
        ]

    def _transcribe_qwen(self, audio_path: str) -> dict[str, Any]:
        started = time.perf_counter()
        raw = self.load_samples(audio_path)
        chunks = split_audio_chunks(raw)
        capped_batch = pipeline_batch_size(len(chunks))
        full_batch = max(1, worker_settings.QWEN_ASR_BATCH_SIZE)

        # Three things overlap: the model loads, a worker denoises chunk by chunk, and this thread
        # runs ASR on each batch as soon as its chunks are denoised (GPU).
        ready: queue.Queue = queue.Queue()
        stop = threading.Event()
        denoise_seconds = [0.0]
        denoise_rate = [None]  # denoise seconds per audio second, measured on the first chunk

        def batch_size() -> int:
            # Fast (GPU) denoising finishes long before ASR could use the time, so one big batch is
            # more efficient; slow (CPU) denoising keeps the capped batch so ASR can start early.
            rate = denoise_rate[0]
            return full_batch if rate is not None and rate < DENOISE_FAST_RATIO else capped_batch

        def denoise_chunks() -> None:
            began = time.perf_counter()
            parts: list[np.ndarray] = []
            try:
                for offset, chunk in chunks:
                    if stop.is_set():
                        return
                    chunk_started = time.perf_counter()
                    clean = self.denoise_samples(chunk)
                    if denoise_rate[0] is None:
                        denoise_rate[0] = (time.perf_counter() - chunk_started) / max(len(chunk) / SAMPLE_RATE, 1e-6)
                    parts.append(clean)
                    ready.put((offset, clean))
                denoise_seconds[0] = time.perf_counter() - began
                if parts:
                    try:
                        self.remember_denoised(audio_path, np.concatenate(parts))
                    except Exception:  # cache is only an optimisation
                        logger.debug("Could not cache denoised audio", exc_info=True)
                ready.put(None)
            except BaseException as exc:  # noqa: BLE001 - re-raised in the consuming thread
                ready.put(exc)

        words: list[dict[str, Any]] = []
        texts: list[str] = []
        done = 0
        asr_started = started
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="qwen-asr") as pool:
            load_future = pool.submit(self._timed_load_model)
            pool.submit(denoise_chunks)
            model = None
            try:
                model, t_load = load_future.result()
                asr_started = time.perf_counter()
                print(
                    f"[ASR] Model ready {asr_started - started:.1f}s after start "
                    f"(load {t_load:.1f}s); {len(chunks)} chunks, batch {capped_batch} (slow denoise) "
                    f"or {full_batch} (fast denoise).",
                    flush=True,
                )
                pending: list[tuple[float, np.ndarray]] = []
                while True:
                    item = ready.get()
                    if isinstance(item, BaseException):
                        raise item
                    if item is not None:
                        pending.append(item)
                        if len(pending) < batch_size():
                            continue
                    if pending:
                        batch, pending = pending, []
                        results = self._transcribe_batch(model, batch)
                        for (offset, _chunk), result in zip(batch, results):
                            if result.text.strip():
                                texts.append(result.text.strip())
                            stamps = [ts for ts in result.time_stamps or [] if ts.text.strip()]
                            spelled = punctuate_words(result.text or "", [ts.text.strip() for ts in stamps])
                            for ts, word in zip(stamps, spelled):
                                # Timestamps are assumed to be seconds (README does not say; verify on a real clip).
                                words.append({
                                    "word": word,
                                    "start": offset + float(ts.start_time),
                                    "end": offset + float(ts.end_time),
                                })
                        done += len(batch)
                        print(
                            f"[ASR] Chunks {done}/{len(chunks)} done at {time.perf_counter() - started:.1f}s.",
                            flush=True,
                        )
                    if item is None:
                        break
            except BaseException:
                stop.set()  # let the denoise worker end at its next chunk
                reset_resident_model()  # a failed run may leave the kept model unusable; reload next job
                raise
            finally:
                model = None
                gc.collect()
                if self.device == "cuda":
                    import torch
                    torch.cuda.empty_cache()

        print(
            f"[ASR] {len(raw) / SAMPLE_RATE:.0f}s of audio: denoise {denoise_seconds[0]:.1f}s, "
            f"ASR {time.perf_counter() - asr_started:.1f}s after model load, "
            f"all overlapped into {time.perf_counter() - started:.1f}s.",
            flush=True,
        )
        full_text = " ".join(texts)
        moved, largest = repair_word_order(words)
        if moved:
            print(
                f"[ASR] Aligner placed {moved} of {len(words)} words before the previous word "
                f"(largest step back {largest:.2f}s); moved them forward.",
                flush=True,
            )
        joined = join_split_decimals(words, full_text)
        if joined:
            print(f"[ASR] Joined {joined} numbers the aligner split at the decimal point.", flush=True)
        validate_words(words, full_text, len(raw) / SAMPLE_RATE)
        segments = build_segments(words)
        print(f"[OK] Completed Qwen3-ASR transcription. Text length: {len(full_text)} characters.")
        return {
            "text": full_text,
            "segments": segments,
            "language": "en",
            "source_language": "en",
            "asr_model": worker_settings.QWEN_ASR_MODEL,
        }
