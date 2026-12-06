import csv
import io
import json

from ai_workers import batch_runner as br

TIMING_LINE = (
    "[TIMING] total=322.9s, video=830.6s, realtime_factor=0.39x | stage spans: preflight=0.0s, "
    "audio=213.2s, visual=95.8s, object_tracking=191.6s, speaker=0.2s, semantic=17.8s, timeline=0.3s, "
    "quality=0.1s, storage=2.2s, intermediate_ready=0.5s, summarizing=5.7s, completed=0.0s"
)


def test_parse_timing_reads_totals_and_stage_spans():
    timing = br.parse_timing("noise\n" + TIMING_LINE + "\nmore noise")
    assert timing["total"] == 322.9
    assert timing["video"] == 830.6
    assert timing["realtime_factor"] == 0.39
    assert timing["spans"]["audio"] == 213.2
    assert timing["spans"]["intermediate_ready"] == 0.5


def test_parse_timing_without_realtime_factor_and_without_line():
    line = "[TIMING] total=10.0s, video=0.0s | stage spans: audio=4.0s"
    assert br.parse_timing(line)["realtime_factor"] is None
    assert br.parse_timing("nothing here") is None


def test_youtube_id_handles_watch_short_and_share_links():
    assert br.youtube_id("https://www.youtube.com/watch?v=FLWvcdfGPxs") == "FLWvcdfGPxs"
    assert br.youtube_id("https://youtu.be/AuNfxVLdo0A?si=abc") == "AuNfxVLdo0A"
    assert br.youtube_id("/content/drive/video.mp4") == ""


def test_count_slide_elements_ignores_unknown_labels():
    scenes = [
        {"detected_objects": {"slide_elements": [{"label": "illustration"}, {"label": "table"}]}},
        {"detected_objects": {"slide_elements": [{"label": "illustration"}, {"label": "logo"}]}},
        {"detected_objects": {}},
        {},
    ]
    assert br.count_slide_elements(scenes) == {"table": 1, "chart": 0, "photo": 0, "illustration": 2}


def test_build_row_for_a_finished_job():
    result = {
        "video_title": "Talk",
        "duration": 830.6,
        "processing_time": 322.9,
        "scenes": [{"detected_objects": {"slide_elements": [{"label": "chart"}]}}, {}],
        "keyframes": [1, 2],
        "chapters": [1],
        "word_count": 93,
        "summary_method": "led",
        "asr_model": "Qwen/Qwen3-ASR-0.6B",
        "detected_language": "en",
        "fallback_used": False,
    }
    entry = {"url": "https://www.youtube.com/watch?v=FLWvcdfGPxs", "group": "baseline"}
    row = br.build_row(
        entry, 1, status="done", download_sec=12.34, wall_sec=330.0, result=result,
        timing=br.parse_timing(TIMING_LINE),
    )
    assert set(row) == set(br.COLUMNS)
    assert row["video_id"] == "FLWvcdfGPxs"
    assert row["processing_sec"] == 322.9
    assert row["realtime_factor"] == 0.39
    assert row["stage_audio_sec"] == 213.2
    assert row["stage_object_tracking_sec"] == 191.6
    assert (row["n_scenes"], row["n_keyframes"], row["n_chapters"], row["n_chart"]) == (2, 2, 1, 1)
    assert row["download_sec"] == 12.3


def test_build_row_for_a_failed_download_leaves_timings_empty():
    row = br.build_row({"url": "https://youtu.be/AuNfxVLdo0A"}, 5, status="download_failed", error="bot check")
    assert row["status"] == "download_failed"
    assert row["processing_sec"] is None and row["video_sec"] is None
    assert row["stage_audio_sec"] == ""


def test_csv_rows_append_and_only_done_urls_are_skipped(tmp_path):
    path = tmp_path / "nested" / "results.csv"
    done = br.build_row({"url": "https://youtu.be/AAAAAAAAAAA"}, 1, status="done")
    failed = br.build_row({"url": "https://youtu.be/BBBBBBBBBBB"}, 2, status="error", error="boom")
    br.append_row(path, done)
    br.append_row(path, failed)

    with path.open(newline="", encoding="utf-8-sig") as handle:
        assert len(list(csv.DictReader(handle))) == 2
    assert path.read_text(encoding="utf-8-sig").count("index,group,url") == 1  # one header only
    assert br.load_done_urls(path) == {"https://youtu.be/AAAAAAAAAAA"}
    assert br.load_done_urls(tmp_path / "missing.csv") == set()


def test_tee_keeps_everything_but_echoes_only_progress_lines():
    echo = io.StringIO()
    tee = br._Tee(echo)
    tee.write("Fetching 10 files: 50%\r")
    tee.write("[AUDIO +12.3s] Bắt đầu\nplain print\n[TIMING] total=1.0s, video=2.0s | stage spans: a=1.0s\n")
    assert "Fetching" in tee.getvalue() and "plain print" in tee.getvalue()
    assert echo.getvalue().splitlines() == [
        "[AUDIO +12.3s] Bắt đầu",
        "[TIMING] total=1.0s, video=2.0s | stage spans: a=1.0s",
    ]


def test_acquire_prefers_a_predownloaded_copy_and_falls_back_to_youtube(tmp_path, monkeypatch):
    import ai_workers.core.youtube_ingest as ingest

    asked = []

    def refuse(url, dest, max_duration=0):
        asked.append(url)
        raise RuntimeError("Sign in to confirm you're not a bot")

    monkeypatch.setattr(ingest, "download_youtube", refuse)
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "FLWvcdfGPxs.mp4").write_bytes(b"x")
    work = tmp_path / "work"
    work.mkdir()

    path, is_temp = br.acquire({"url": "https://www.youtube.com/watch?v=FLWvcdfGPxs"}, work, videos, 3600)
    assert is_temp and path == str(work / "FLWvcdfGPxs.mp4")
    assert (videos / "FLWvcdfGPxs.mp4").exists()  # the Drive copy stays untouched
    assert asked == []  # YouTube is not contacted when the file is there

    try:
        br.acquire({"url": "https://www.youtube.com/watch?v=ZZZZZZZZZZZ"}, work, videos, 3600)
    except RuntimeError as err:
        assert "bot" in str(err)
    else:
        raise AssertionError("expected the download error to propagate")
    assert len(asked) == 1


def _finished_result():
    return {
        "video_title": "Core Slicing",
        "duration": 877.0,
        "summary": "Core slicing isolates confidential virtual machines at the granularity of a core.",
        "transcript_segments": [
            {"start": 5.0, "end": 12.0, "text": "Today I will introduce core slicing."},
            {"start": 15.0, "end": 22.0, "text": "Bare metal cloud gives strong isolation but poor flexibility."},
        ],
        "key_takeaways": [
            {"timestamp": 5.0, "title": "Core Slicing", "description": "Today I will introduce core slicing"},
            {"timestamp": 15.0, "title": "Never-ending side channels",
             "description": "Never-ending side channels | SD|23 | Meltdown | Spectre | usenix"},
        ],
        "chapters": [
            {"title": "Intro", "startTime": 0.0, "endTime": 14.0,
             "summary": "Today I will introduce core slicing for confidential virtual machines."},
            {"title": "Cloud", "startTime": 14.0, "endTime": 30.0,
             "summary": "Summary of section Cloud (14s - 30s)."},
        ],
    }


def test_check_summary_flags_raw_ocr_placeholders_and_unspoken_events():
    check = br.check_summary(_finished_result())

    assert check["summary_problems"] == ["too_short"]  # 13 words for a 14-minute talk
    assert check["key_events"][0]["problems"] == []
    assert {"ocr_join", "not_spoken"} <= set(check["key_events"][1]["problems"])
    assert check["chapters"][0]["problems"] == []
    assert "placeholder" in check["chapters"][1]["problems"]
    assert (check["n_key_events_flagged"], check["n_chapters_flagged"]) == (1, 1)


def test_check_summary_flags_repeated_titles_and_events_cut_mid_sentence():
    result = _finished_result()
    result["summary"] = " ".join(["word"] * 80)
    result["transcript_segments"].append(
        {"start": 30.0, "end": 50.0, "text": "method We also talked about how to predict size"}
    )
    result["key_takeaways"] = [
        {"timestamp": 5.0, "title": "Core Slicing", "description": "Today I will introduce core slicing"},
        {"timestamp": 30.0, "title": "Core Slicing", "description": "method We also talked about how to predict size"},
    ]

    check = br.check_summary(result)

    assert check["summary_problems"] == []
    assert check["key_events"][0]["problems"] == []
    assert set(check["key_events"][1]["problems"]) == {"mid_sentence", "title_repeat"}


def test_save_video_outputs_keeps_result_artifacts_log_and_summary(tmp_path):
    job_dir = tmp_path / "outputs" / "job-1"
    (job_dir / "keyframes").mkdir(parents=True)
    (job_dir / "keyframes" / "scene_000.jpg").write_bytes(b"jpg")
    folder = tmp_path / "results" / "02_MfSp7WJuz-8"

    br.save_video_outputs(folder, job_dir, "[AUDIO +1.0s] start\n", _finished_result())

    assert (folder / "artifacts" / "keyframes" / "scene_000.jpg").read_bytes() == b"jpg"
    assert (folder / "pipeline.log").read_text(encoding="utf-8").startswith("[AUDIO")
    assert json.loads((folder / "result.json").read_text(encoding="utf-8"))["video_title"] == "Core Slicing"
    assert json.loads((folder / "summary_check.json").read_text(encoding="utf-8"))["n_chapters"] == 2
    assert json.loads((folder / "slide_elements.json").read_text(encoding="utf-8"))["elements"] == 0
    page = (folder / "summary.md").read_text(encoding="utf-8")
    assert "# Core Slicing" in page and "[ocr_join" in page and "### 00:14-00:30 Cloud" in page


def test_save_video_outputs_copies_keyframes_from_the_local_bucket(tmp_path):
    # The pipeline writes keyframes to storage/mock_r2_bucket/keyframes/<job_id>, outside outputs/<job_id>.
    keyframe_dir = tmp_path / br.KEYFRAME_STORE / "job-2"
    keyframe_dir.mkdir(parents=True)
    (keyframe_dir / "scene_001.jpg").write_bytes(b"jpg")
    folder = tmp_path / "results" / "01_yIYKR4sgzI8"

    br.save_video_outputs(folder, tmp_path / "outputs" / "job-2", "log", _finished_result(), keyframe_dir)

    assert (folder / "artifacts" / "keyframes" / "scene_001.jpg").read_bytes() == b"jpg"


def test_save_video_outputs_without_a_result_still_keeps_the_log(tmp_path):
    folder = tmp_path / "03_failed"
    br.save_video_outputs(folder, tmp_path / "missing", "Traceback ...", None)
    assert (folder / "pipeline.log").exists()
    assert not (folder / "result.json").exists()


def test_a_killed_video_is_retried_once_then_recorded_and_skipped(tmp_path):
    out_csv = tmp_path / "run.csv"
    sources = [{"url": "https://www.youtube.com/watch?v=FLWvcdfGPxs", "group": "A"},
               {"url": "https://www.youtube.com/watch?v=HVRRL9Ky6Eo", "group": "A"}]
    marker = br.running_marker(out_csv)

    assert br.settle_killed_video(out_csv, sources) == {}  # nothing was killed

    marker.write_text(json.dumps({"url": sources[1]["url"], "attempts": 1}), encoding="utf-8")
    assert br.settle_killed_video(out_csv, sources) == {sources[1]["url"]: 1}  # first kill: try again
    assert br.load_done_urls(out_csv) == set()

    marker.write_text(json.dumps({"url": sources[1]["url"], "attempts": 2}), encoding="utf-8")
    assert br.settle_killed_video(out_csv, sources) == {}
    assert not marker.exists()
    assert br.load_done_urls(out_csv) == {sources[1]["url"]}  # recorded 'killed', so skipped
    with out_csv.open(encoding="utf-8-sig") as handle:
        row = next(csv.DictReader(handle))
    assert (row["status"], row["index"], row["video_id"]) == ("killed", "2", "HVRRL9Ky6Eo")


def test_tee_writes_the_log_as_it_comes(tmp_path):
    log = tmp_path / "logs" / "04_HVRRL9Ky6Eo.log"
    tee = br._Tee(io.StringIO(), live_log=log)
    tee.write("[SEMANTIC +208.0s] OCR starts\n")
    # Readable before the video ends: a killed process leaves this behind.
    assert log.read_text(encoding="utf-8") == "[SEMANTIC +208.0s] OCR starts\n"
    tee.close()


def test_needs_restart_only_when_growth_exceeds_the_limit():
    assert br.needs_restart(5000, 7001, 2000)
    assert not br.needs_restart(5000, 7000, 2000)
    assert not br.needs_restart(5000, 9000, 0)  # disabled
    assert not br.needs_restart(None, 9000, 2000)  # memory unreadable: never restart
    assert not br.needs_restart(5000, None, 2000)


def test_max_rss_growth_defaults_and_can_be_disabled():
    base = ["--sources", "s.json", "--out-csv", "o.csv", "--log-dir", "logs"]
    assert br.parse_args(base).max_rss_growth_mb == 2000
    assert br.parse_args(base + ["--max-rss-growth-mb", "0"]).max_rss_growth_mb == 0
