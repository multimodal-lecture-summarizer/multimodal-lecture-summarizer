"""Process a list of videos one after another and record per-video timings in a CSV.

Runs `ai_workers.tasks.process_video` in this process, the same pipeline the Colab worker runs, but
without a broker, Redis or R2: the caller sets CELERY_BROKER_URL=memory:// and
CELERY_RESULT_BACKEND=cache+memory://. Models are loaded once up front (the worker does the same at
start-up) and stay resident, so the per-video times match what a warm worker spends.

    python -m ai_workers.batch_runner --sources sources.json --out-csv results.csv --log-dir logs

`sources.json` is a list of {"url": ..., "group": ...}. A source is a YouTube URL (downloaded here
and timed separately), another http(s) URL (downloaded inside the pipeline, so it counts towards the
processing time) or a path to a local/Drive file. One CSV row is appended per video as soon as it
finishes, so an interrupted run loses nothing and a rerun skips videos already done.

With --results-dir every video also gets a folder `<index>_<video_id>/` holding everything the
pipeline produced: result.json (the full process_video result), artifacts/ (keyframes and other
files from the job's output folder), pipeline.log, summary.md (summary, key events and chapter
summaries, readable), summary_check.json (problems found in each of those) and slide_elements.json
(how much slide OCR landed inside tables, charts, photos and illustrations, with every such text).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import re
import shutil
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Stage names as the pipeline logs them. audio and visual run in parallel, so their spans overlap:
# never add the stage columns up, use processing_sec for the whole job.
STAGES = (
    "preflight", "audio", "speaker", "visual", "object_tracking", "semantic",
    "timeline", "quality", "storage", "intermediate_ready", "summarizing",
)
ELEMENT_LABELS = ("table", "chart", "photo", "illustration")
# Exit code asking the caller to start the runner again (EX_TEMPFAIL): see --max-rss-growth-mb.
RESTART_EXIT_CODE = 75
# Where scene_detector saves keyframe images when R2 is not configured (as in batch runs).
KEYFRAME_STORE = Path("storage") / "mock_r2_bucket" / "keyframes"
# A video whose process was killed this many times is recorded as 'killed' and skipped; the first
# retry runs in a fresh process, which has the most free RAM.
MAX_KILLED_ATTEMPTS = 2

COLUMNS = (
    ["index", "group", "url", "video_id", "title", "status", "error", "started_at",
     "download_sec", "processing_sec", "wall_sec", "video_sec", "realtime_factor"]
    + [f"stage_{name}_sec" for name in STAGES]
    + ["n_scenes", "n_keyframes", "n_chapters"]
    + [f"n_{label}" for label in ELEMENT_LABELS]
    + ["summary_words", "summary_method", "asr_model", "detected_language", "fallback_used"]
)

_TIMING_RE = re.compile(
    r"\[TIMING\] total=([\d.]+)s, video=([\d.]+)s(?:, realtime_factor=([\d.]+)x)? \| stage spans: (.*)"
)
_SPAN_RE = re.compile(r"(\w+)=([\d.]+)s")
# Pipeline progress lines such as "[AUDIO +12.3s] ..."; only these are echoed to the console.
_PROGRESS_RE = re.compile(r"^\[(?:[A-Z_]+ \+[\d.]+s|TIMING)\]")
_YOUTUBE_ID_RE = re.compile(r"(?:v=|youtu\.be/|/embed/|/shorts/)([\w-]{11})")
_VIDEO_SUFFIXES = (".mp4", ".mkv", ".webm", ".mov", ".avi")


def parse_timing(text: str) -> Optional[Dict[str, Any]]:
    """The last `[TIMING]` line of a job log: totals plus per-stage spans, or None."""
    matches = _TIMING_RE.findall(text or "")
    if not matches:
        return None
    total, video, factor, spans = matches[-1]
    return {
        "total": float(total),
        "video": float(video),
        "realtime_factor": float(factor) if factor else None,
        "spans": {name: float(value) for name, value in _SPAN_RE.findall(spans)},
    }


def youtube_id(url: str) -> str:
    match = _YOUTUBE_ID_RE.search(url or "")
    return match.group(1) if match else ""


def is_youtube(url: str) -> bool:
    return "youtube.com" in url or "youtu.be" in url


def is_remote_url(url: str) -> bool:
    return url.startswith(("http://", "https://"))


def count_slide_elements(scenes: Optional[Iterable[Dict[str, Any]]]) -> Dict[str, int]:
    counts = {label: 0 for label in ELEMENT_LABELS}
    for scene in scenes or []:
        detected = scene.get("detected_objects") or {}
        for element in detected.get("slide_elements") or []:
            label = element.get("label")
            if label in counts:
                counts[label] += 1
    return counts


def _round(value: Optional[float], digits: int = 1) -> Optional[float]:
    return None if value is None else round(float(value), digits)


def build_row(
    entry: Dict[str, Any],
    index: int,
    *,
    status: str,
    error: str = "",
    started_at: str = "",
    download_sec: Optional[float] = None,
    wall_sec: Optional[float] = None,
    result: Optional[Dict[str, Any]] = None,
    timing: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """One CSV row. `result` is the process_video return value, `timing` the parsed [TIMING] line."""
    url = entry["url"]
    result = result or {}
    row: Dict[str, Any] = {column: "" for column in COLUMNS}
    row.update(
        index=index,
        group=entry.get("group", ""),
        url=url,
        video_id=youtube_id(url) or Path(url).stem,
        title=result.get("video_title", ""),
        status=status,
        error=error,
        started_at=started_at,
        download_sec=_round(download_sec),
        wall_sec=_round(wall_sec),
    )
    video_sec = (timing or {}).get("video") or result.get("duration")
    row["processing_sec"] = _round((timing or {}).get("total") or result.get("processing_time"))
    row["video_sec"] = _round(video_sec)
    factor = (timing or {}).get("realtime_factor")
    if factor is None and video_sec and row["processing_sec"]:
        factor = row["processing_sec"] / video_sec
    row["realtime_factor"] = _round(factor, 2)
    spans = (timing or {}).get("spans", {})
    for name in STAGES:
        if name in spans:
            row[f"stage_{name}_sec"] = _round(spans[name])
    if result:
        scenes = result.get("scenes") or []
        row["n_scenes"] = len(scenes)
        row["n_keyframes"] = len(result.get("keyframes") or [])
        row["n_chapters"] = len(result.get("chapters") or [])
        for label, count in count_slide_elements(scenes).items():
            row[f"n_{label}"] = count
        row["summary_words"] = result.get("word_count", "")
        row["summary_method"] = result.get("summary_method", "")
        row["asr_model"] = result.get("asr_model", "")
        row["detected_language"] = result.get("detected_language", "")
        row["fallback_used"] = result.get("fallback_used", "")
    return row


# Texts the extractive summarizer writes when a chapter has nothing to quote.
_PLACEHOLDER_PREFIXES = (
    "Summary of section", "Tóm tắt nội dung phần", "Main slide content:", "Nội dung slide chính:",
    "Segment description:", "Mô tả phân đoạn:",
)
_MIN_SECTION_WORDS = 6
# Under this a summary of an 8-16 minute lecture is a one-liner, not a summary (medium caps at 240).
_MIN_SUMMARY_WORDS = 60


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", (text or "").lower()).split())


def _text_problems(text: str, seen: set) -> List[str]:
    """Problems of one chapter summary or key event: empty, raw OCR, placeholder, too short, repeated."""
    text = (text or "").strip()
    if not text:
        return ["empty"]
    problems = []
    if " | " in text:
        problems.append("ocr_join")  # slide OCR blocks pasted together, not a sentence
    if text.startswith(_PLACEHOLDER_PREFIXES):
        problems.append("placeholder")
    if len(text.split()) < _MIN_SECTION_WORDS:
        problems.append("too_short")
    key = _normalize(text)
    if key in seen:
        problems.append("duplicate")
    seen.add(key)
    return problems


def _clock(seconds: Any) -> str:
    try:
        total = int(float(seconds))
    except (TypeError, ValueError):
        return "--:--"
    return f"{total // 60:02d}:{total % 60:02d}"


def check_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    """Check the summary, every key event and every chapter summary of a process_video result."""
    transcript = _normalize(" ".join(seg.get("text", "") for seg in result.get("transcript_segments") or []))
    summary = (result.get("summary") or "").strip()
    summary_problems = ["empty"] if not summary else (["ocr_join"] if " | " in summary else [])
    if summary and len(summary.split()) < _MIN_SUMMARY_WORDS:
        summary_problems.append("too_short")

    seen: set = set()
    chapters = []
    for chapter in result.get("chapters") or []:
        chapters.append({
            "title": chapter.get("title", ""),
            "start": chapter.get("startTime", chapter.get("start_time")),
            "end": chapter.get("endTime", chapter.get("end_time")),
            "summary": chapter.get("summary", ""),
            "problems": _text_problems(chapter.get("summary", ""), seen),
        })

    seen, seen_titles = set(), set()
    events = []
    for item in result.get("key_takeaways") or []:
        if isinstance(item, dict):
            description, title, start = item.get("description", ""), item.get("title", ""), item.get("timestamp")
        else:
            description, title, start = str(item), "", None
        problems = _text_problems(description, seen)
        if description and transcript and _normalize(description) not in transcript:
            problems.append("not_spoken")  # not a sentence of the transcript (slide text or caption)
        first_letter = next((ch for ch in description if ch.isalpha()), "")
        if first_letter.islower():
            problems.append("mid_sentence")  # starts inside a sentence: a cut ASR window, not a sentence
        if title and _normalize(title) in seen_titles:
            problems.append("title_repeat")
        seen_titles.add(_normalize(title))
        events.append({"time": start, "title": title, "description": description, "problems": problems})

    return {
        "summary_words": len(summary.split()),
        "summary_problems": summary_problems,
        "n_chapters": len(chapters),
        "n_chapters_flagged": sum(1 for c in chapters if c["problems"]),
        "n_key_events": len(events),
        "n_key_events_flagged": sum(1 for e in events if e["problems"]),
        "chapters": chapters,
        "key_events": events,
    }


def render_summary_markdown(result: Dict[str, Any], check: Dict[str, Any]) -> str:
    """The summary, key events and chapter summaries of one video, with the problems found in each."""
    def flags(problems: List[str]) -> str:
        return f"  **[{', '.join(problems)}]**" if problems else ""

    lines = [
        f"# {result.get('video_title') or 'Untitled'}",
        "",
        f"- Duration: {_clock(result.get('duration'))} | processing: {_round(result.get('processing_time'))}s"
        f" | ASR: {result.get('asr_model', '')} | summary: {result.get('summary_method', '')}"
        f" ({result.get('model_used', '')})",
        f"- Check: {check['n_key_events_flagged']}/{check['n_key_events']} key events and "
        f"{check['n_chapters_flagged']}/{check['n_chapters']} chapters flagged",
        "",
        f"## Summary ({check['summary_words']} words){flags(check['summary_problems'])}",
        "",
        (result.get("summary") or "").strip() or "_(empty)_",
        "",
        "## Key events",
        "",
    ]
    for event in check["key_events"]:
        lines.append(f"- [{_clock(event['time'])}] **{event['title']}**: {event['description']}{flags(event['problems'])}")
    lines += ["", "## Chapters", ""]
    for chapter in check["chapters"]:
        lines += [
            f"### {_clock(chapter['start'])}-{_clock(chapter['end'])} {chapter['title']}{flags(chapter['problems'])}",
            "",
            (chapter["summary"] or "").strip() or "_(empty)_",
            "",
        ]
    return "\n".join(lines)


def save_video_outputs(
    folder: Path, job_dir: Path, log_text: str, result: Optional[Dict[str, Any]],
    keyframe_dir: Optional[Path] = None,
) -> None:
    """Keep everything one video produced in its own folder (see the module docstring)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "pipeline.log").write_text(log_text, encoding="utf-8")
    if job_dir.is_dir():
        shutil.copytree(job_dir, folder / "artifacts", dirs_exist_ok=True)
    if keyframe_dir is not None and keyframe_dir.is_dir():
        shutil.copytree(keyframe_dir, folder / "artifacts" / "keyframes", dirs_exist_ok=True)
    if not isinstance(result, dict):
        return
    (folder / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )
    check = check_summary(result)
    (folder / "summary_check.json").write_text(json.dumps(check, ensure_ascii=False, indent=1), encoding="utf-8")
    (folder / "summary.md").write_text(render_summary_markdown(result, check), encoding="utf-8")
    from ai_workers.modules.visual_v2.element_text import element_text_stats

    elements = element_text_stats(result.get("scenes") or [])
    (folder / "slide_elements.json").write_text(json.dumps(elements, ensure_ascii=False, indent=1), encoding="utf-8")


def load_done_urls(csv_path: Path) -> set[str]:
    """URLs a rerun skips: finished ('done'), or killed by the OOM killer on every attempt ('killed').

    Delete a video's 'killed' row from the CSV to try it again.
    """
    if not csv_path.is_file():
        return set()
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        return {row["url"] for row in csv.DictReader(handle) if row.get("status") in ("done", "killed")}


def running_marker(csv_path: Path) -> Path:
    """File naming the video being processed; left behind when the process is killed mid-video."""
    return csv_path.with_name(csv_path.stem + ".running.json")


def read_marker(marker: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def append_row(csv_path: Path, row: Dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not csv_path.is_file() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


class _Tee(io.TextIOBase):
    """Collects everything written to it; progress lines are also echoed to the real console."""

    def __init__(self, echo, live_log: Optional[Path] = None) -> None:
        self._echo = echo
        self._lock = threading.Lock()
        self._chunks: List[str] = []
        self._partial = ""
        # Written as it comes, so the log of a video survives when the OOM killer ends the process.
        self._live = None
        if live_log is not None:
            live_log.parent.mkdir(parents=True, exist_ok=True)
            self._live = live_log.open("w", encoding="utf-8", buffering=1)

    def writable(self) -> bool:
        return True

    def close(self) -> None:
        with self._lock:
            if self._live is not None:
                self._live.close()
                self._live = None

    def write(self, text: str) -> int:
        with self._lock:
            self._chunks.append(text)
            if self._live is not None:
                self._live.write(text)
            # tqdm redraws with \r, so a progress line can precede the next log line without a \n.
            *lines, self._partial = re.split(r"[\r\n]", self._partial + text)
            self._partial = self._partial[-2000:]
            for line in lines:
                if _PROGRESS_RE.match(line):
                    self._echo.write(line + "\n")
                    self._echo.flush()
        return len(text)

    def flush(self) -> None:
        pass

    def getvalue(self) -> str:
        with self._lock:
            return "".join(self._chunks)


def _find_local_copy(video_dir: Optional[Path], video_id: str) -> Optional[Path]:
    """A pre-downloaded file `<video_id>.<ext>` in video_dir, for when YouTube refuses Colab."""
    if not video_dir or not video_id or not video_dir.is_dir():
        return None
    for suffix in _VIDEO_SUFFIXES:
        candidate = video_dir / f"{video_id}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def acquire(entry: Dict[str, Any], work_dir: Path, video_dir: Optional[Path], max_duration: int) -> Tuple[str, bool]:
    """Return (path or URL for process_video, whether it is a temporary local file to delete)."""
    url = entry["url"]
    if is_youtube(url):
        video_id = youtube_id(url)
        # A pre-downloaded copy wins over YouTube: it is the same file on every run (a Colab download
        # may pick another format) and it avoids the slow retries when YouTube blocks Colab.
        local = _find_local_copy(video_dir, video_id)
        if local is None:
            from ai_workers.core.youtube_ingest import download_youtube

            try:
                return download_youtube(url, str(work_dir / f"{video_id or uuid.uuid4().hex[:11]}.mp4"), max_duration), True
            except Exception as err:  # noqa: BLE001 - bot checks and blocked IPs surface as many types
                raise RuntimeError(f"{type(err).__name__}: {str(err)[:300]}") from err
        print(f"[BATCH] Using {local.name} from the video folder instead of downloading it.")
        source = local
    elif is_remote_url(url):
        return url, False  # process_video downloads it itself
    else:
        source = Path(url)
        if not source.is_file():
            raise FileNotFoundError(f"File not found: {url}")
    # A local source is copied next to the other temporary files: the pipeline writes its .wav beside
    # the video and removes it afterwards, which should not happen inside Drive.
    destination = work_dir / source.name
    shutil.copy2(source, destination)
    return str(destination), True


def process_one(entry: Dict[str, Any], index: int, args: argparse.Namespace, process_video) -> Dict[str, Any]:
    started_at = datetime.now().isoformat(timespec="seconds")
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    video_dir = Path(args.video_dir) if args.video_dir else None

    download_started = time.perf_counter()
    try:
        local, is_temp = acquire(entry, work_dir, video_dir, args.max_duration)
    except Exception as err:  # noqa: BLE001
        return build_row(entry, index, status="download_failed", error=str(err)[:500], started_at=started_at)
    download_sec = time.perf_counter() - download_started if is_temp else None

    job_id = str(uuid.uuid4())
    log_path = Path(args.log_dir) / f"{index:02d}_{youtube_id(entry['url']) or Path(entry['url']).stem}.log"
    tee = _Tee(sys.__stdout__, live_log=log_path)
    started = time.perf_counter()
    try:
        with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
            outcome = process_video.apply(
                args=[job_id, local],
                kwargs={
                    "output_language": args.output_language,
                    "source_language": args.source_language,
                    "summary_length": args.summary_length,
                },
                task_id=job_id,
                throw=False,
            )
        wall_sec = time.perf_counter() - started
    finally:
        tee.close()
        if is_temp and os.path.isfile(local):
            os.remove(local)

    job_dir = Path(f"./outputs/{job_id}")
    # Without R2 the scene detector writes keyframes to the local stand-in bucket, not the job folder.
    keyframe_dir = KEYFRAME_STORE / job_id
    text = tee.getvalue()
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(text, encoding="utf-8")
        if args.results_dir:
            try:
                result = outcome.result if outcome.successful() else None
                save_video_outputs(Path(args.results_dir) / log_path.stem, job_dir, text, result, keyframe_dir)
            except Exception as err:  # noqa: BLE001 - a Drive hiccup must not lose the CSV row
                print(f"[BATCH] Could not save the outputs of {entry['url']}: {err!r}", flush=True)
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)
        shutil.rmtree(keyframe_dir, ignore_errors=True)
    timing = parse_timing(text)

    if outcome.successful():
        result = outcome.result
        return build_row(
            entry, index,
            status=result.get("status", "done"),
            error=str(result.get("llm_error") or "")[:500],
            started_at=started_at, download_sec=download_sec, wall_sec=wall_sec,
            result=result, timing=timing,
        )
    last_line = (outcome.traceback or "").strip().splitlines()[-1:] or [repr(outcome.result)]
    return build_row(
        entry, index, status="error", error=last_line[0][:500],
        started_at=started_at, download_sec=download_sec, wall_sec=wall_sec, timing=timing,
    )


def process_rss_mb() -> Optional[int]:
    """Resident memory of this process in MB, or None where it cannot be read."""
    try:
        with open("/proc/self/status", encoding="utf-8") as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    try:
        import psutil

        return int(psutil.Process().memory_info().rss // (1024 * 1024))
    except Exception:  # noqa: BLE001 - memory reporting is best effort
        return None


def needs_restart(baseline_mb: Optional[int], current_mb: Optional[int], max_growth_mb: int) -> bool:
    """True when this process grew more than max_growth_mb since the models were loaded."""
    if max_growth_mb <= 0 or baseline_mb is None or current_mb is None:
        return False
    return current_mb - baseline_mb > max_growth_mb


def settle_killed_video(out_csv: Path, sources: List[Dict[str, Any]]) -> Dict[str, int]:
    """Handle a video the previous process was killed on (its marker is still there).

    Returns {url: attempts so far} when it gets another attempt; after MAX_KILLED_ATTEMPTS it gets a
    'killed' CSV row instead, so the batch moves on to the next video.
    """
    marker = running_marker(out_csv)
    killed = read_marker(marker)
    if not killed:
        return {}
    url, attempts = killed.get("url"), int(killed.get("attempts", 1))
    position = next((i for i, entry in enumerate(sources, start=1) if entry["url"] == url), None)
    if position is None:
        marker.unlink(missing_ok=True)
        return {}
    if attempts < MAX_KILLED_ATTEMPTS:
        print(f"[BATCH] The process was killed during {url} (out of RAM?); retrying it in this fresh process.",
              flush=True)
        return {url: attempts}
    error = f"process killed {attempts} times while processing this video (out of RAM?); see its log"
    append_row(out_csv, build_row(sources[position - 1], position, status="killed", error=error))
    marker.unlink(missing_ok=True)
    print(f"[BATCH] {position}/{len(sources)} killed {attempts} times, skipped: {url}", flush=True)
    return {}


def run(args: argparse.Namespace) -> int:
    sources = json.loads(Path(args.sources).read_text(encoding="utf-8"))
    if args.limit:
        sources = sources[: args.limit]
    out_csv = Path(args.out_csv)
    retries = settle_killed_video(out_csv, sources)
    done = load_done_urls(out_csv)
    marker = running_marker(out_csv)

    # Heavy imports stay here so the helpers above can be tested without the pipeline's dependencies.
    from ai_workers.core.model_prefetch import run_prefetch
    from ai_workers.tasks import process_video

    started = time.perf_counter()
    print(f"[BATCH] Loading models once for {len(sources)} videos ({len(done)} already done)...", flush=True)
    run_prefetch(log=lambda message: print(f"[BATCH] {message}", flush=True))
    print(f"[BATCH] Models ready in {time.perf_counter() - started:.0f}s.", flush=True)
    from ai_workers.core.resource_cleanup import get_available_memory_mb, release_worker_resources

    baseline_mb = process_rss_mb()
    print(f"[BATCH] RAM with models loaded: rss={baseline_mb} MB, available={get_available_memory_mb()} MB", flush=True)

    ok = failed = 0
    pending = [entry["url"] for entry in sources if entry["url"] not in done]
    for index, entry in enumerate(sources, start=1):
        if entry["url"] in done:
            print(f"[BATCH] {index}/{len(sources)} skip (done or killed before): {entry['url']}", flush=True)
            continue
        print(f"[BATCH] {index}/{len(sources)} start: {entry['url']}", flush=True)
        marker.write_text(
            json.dumps({"url": entry["url"], "attempts": retries.get(entry["url"], 0) + 1}), encoding="utf-8"
        )
        try:
            row = process_one(entry, index, args, process_video)
        except Exception as err:  # noqa: BLE001 - one bad video must not stop the batch
            traceback.print_exc()
            row = build_row(entry, index, status="error", error=f"{type(err).__name__}: {str(err)[:300]}")
        append_row(out_csv, row)
        marker.unlink(missing_ok=True)
        if row["status"] == "done":
            ok += 1
        else:
            failed += 1
        print(
            f"[BATCH] {index}/{len(sources)} {row['status']}: processing={row['processing_sec']}s "
            f"download={row['download_sec']}s video={row['video_sec']}s {row['error'][:120]}",
            flush=True,
        )
        pending.remove(entry["url"])

        # Memory the pipeline keeps after a video (PaddleOCR on CPU, allocator caches) adds up over
        # a batch until Colab kills the runtime mid-video. A fresh process starts from the
        # post-load baseline again; the caller relaunches it and done videos are skipped.
        release_worker_resources(f"batch video {index}")
        rss_mb = process_rss_mb()
        growth = rss_mb - baseline_mb if rss_mb is not None and baseline_mb is not None else None
        print(
            f"[BATCH] RAM after video {index}: rss={rss_mb} MB (+{growth} MB since models loaded), "
            f"available={get_available_memory_mb()} MB",
            flush=True,
        )
        if pending and needs_restart(baseline_mb, rss_mb, args.max_rss_growth_mb):
            print(
                f"[BATCH] Memory grew more than {args.max_rss_growth_mb} MB: stopping so a fresh process "
                f"continues with the {len(pending)} remaining videos (exit code {RESTART_EXIT_CODE}).",
                flush=True,
            )
            return RESTART_EXIT_CODE
    print(f"[BATCH] Finished: {ok} done, {failed} not done, {time.perf_counter() - started:.0f}s in total.", flush=True)
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", required=True, help="JSON list of {url, group}")
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--log-dir", required=True, help="one full pipeline log per video")
    parser.add_argument("--work-dir", default="./storage/batch_tmp")
    parser.add_argument("--results-dir", default="", help="keep every output of each video in <dir>/<index>_<id>/")
    parser.add_argument("--video-dir", default="", help="folder with pre-downloaded <video_id>.mp4 files")
    parser.add_argument("--max-duration", type=int, default=3600, help="reject YouTube videos longer than this (s)")
    parser.add_argument("--output-language", default="en")
    parser.add_argument("--source-language", default="en")
    parser.add_argument("--summary-length", default="medium")
    parser.add_argument("--limit", type=int, default=0, help="process only the first N sources (smoke test)")
    parser.add_argument(
        "--max-rss-growth-mb", type=int, default=2000,
        help=f"exit with code {RESTART_EXIT_CODE} once the process grew this much after loading the models, "
             "so the caller can relaunch it (0 disables)",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
