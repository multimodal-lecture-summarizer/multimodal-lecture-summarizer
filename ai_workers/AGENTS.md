# AGENTS.md — ai_workers (Celery AI pipeline)

Worker xử lý video bài giảng: ASR, phân cảnh, OCR, caption, tracking, căn trục thời gian, tóm tắt LED và chỉ mục RAG. Xem thêm `../AGENTS.md` và `../docs/current-system-architecture.md`.

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `tasks.py` | Celery task: `prepare_youtube_video`, `process_video` (pipeline chính, hàm dài), `build_rag_index`, `reindex_video`, cùng `process_audio` / `process_visual` cũ |
| `core/config.py` | `WorkerSettings`: mọi cờ của pipeline (ASR, segmenter, tracking, slide element, LED, sprint stack, ngưỡng RAM) |
| `core/checkpoint.py` | `CheckpointManager`, `PIPELINE_VERSION`, `config_fingerprint`; checkpoint ở `storage/checkpoints/` |
| `core/resource_cleanup.py` | Kiểm tra RAM trước job, `release_worker_resources` sau mỗi stage |
| `core/parallel_branches.py` | Chạy song song nhánh audio và visual (`ENABLE_PARALLEL_BRANCHES`, mặc định tắt), lỗi tài nguyên thì lùi về tuần tự |
| `core/model_prefetch.py`, `core/resident_slot.py`, `core/model_load_lock.py` | Tải trước và giữ model thường trú trên GPU khi worker khởi động |
| `core/youtube_ingest.py` | yt-dlp (360p) và upload R2 |
| `modules/audio_v2/` | `factory.build_transcriber`: Qwen3-ASR + ForcedAligner cho `en`, Faster-Whisper cho `vi` hoặc khi Qwen lỗi; `speaker.py` (pyannote, chỉ khi có `HF_TOKEN`) |
| `modules/visual_v2/` | `scene_detector.py` + `slide_segmenter.py` (`SCENE_SEGMENTER`), `semantic.py` (CLIP, Florence-2, PaddleOCR), `object_tracker.py` + `rtdetr_detector.py` (RT-DETR + BoT-SORT, bật mặc định), `slide_element_detector.py` (YOLO11n LVVO, cần `SLIDE_ELEMENT_DETECTOR_WEIGHTS`), `florence2_vendor/` (mã Florence-2 vendored, không sửa) |
| `modules/fusion/` | `timeline.py` (căn chỉnh, chương), `quality_postprocess.py` (sprint S1, S3, S4v2), `summarizer.py` (wrapper tương thích, gọi sang `modules/summarization`) |
| `modules/summarization/` | `summarizer.py` (điều phối), `led_summarizer.py` (đường chính cho đầu ra tiếng Anh), `ocr_evidence.py`, `extractive_fallback.py`, `llm_client.py`, `errors.py`, `summary_delivery.py` (bật bằng `SUMMARY_DELIVERY_V2`) |
| `modules/audio/`, `modules/visual/` | Bản cũ, `tasks.py` không còn dùng. Sửa trong `*_v2/`. `modules/common/denoise.py` vẫn được dùng. |
| `colab_gpu_worker.ipynb` | Notebook chạy worker trên Colab, nghe queue `gpu`; cờ đọc từ Colab Secrets qua `setting(name, default)` |
| `colab_batch_30_videos.ipynb`, `batch_runner.py`, `batch_download_videos.py` | Đo thời gian xử lý hàng loạt trên Colab, ghi CSV/Excel |
| `tests/` | Pytest với model giả (fake detector, fake transcriber), chạy local được |
| `scratch/` | Script thử một lần, không import |
| `requirements.txt`, `requirements-tracking.txt` | Cài `requirements-tracking.txt` sau, với `--no-deps` (trackers đòi numpy 2, dự án ghim 1.26.4) |

## Chạy và kiểm thử

```powershell
# từ gốc repo (thư mục cha của ai_workers)
$env:PYTHONPATH="."
python -m pytest ai_workers/tests -q
python -m pytest ai_workers/tests/test_detector_resident.py -q   # một file
```

**Không chạy `process_video`, model ASR, OCR, LED hay detector thật trên máy người dùng.** Chạy thử pipeline thì dùng `colab_gpu_worker.ipynb`. Notebook clone nhánh `main`, nên đẩy code lên trước khi thử.

## Quy tắc khi sửa

- Thêm stage hoặc cờ mới: đặt cờ trong `config.py` kèm comment về mặc định và lý do; stage tùy chọn phải lỗi mềm (log rồi đi tiếp, không làm hỏng job). Gọi `check_revoked()` trước stage và `release_worker_resources(...)` sau stage.
- Đổi dữ liệu đầu ra của một stage thì đưa tham số vào `config_fingerprint` hoặc tăng `PIPELINE_VERSION`.
- Khóa trong dict kết quả của `process_video` là hợp đồng với `backend/app/api/v1/jobs.py::sync_job_status`. Đổi khóa thì sửa cả hai phía.
- Cờ dùng trên Colab: thêm vào `setting(...)` và bảng secret trong cả `colab_gpu_worker.ipynb` lẫn `colab_batch_30_videos.ipynb`. Hàm `setting` nhận giá trị mặc định dạng chuỗi.
- Tóm tắt tiếng Anh dùng LED (`SUMMARIZER_ENGLISH_BACKEND=led`). Không đổi sang LLM nếu người dùng không yêu cầu.
- Florence-2 chạy CPU/FP32/eager để tái lập được giữa Windows và Linux. Xem `../docs/florence-2-cpu-reproducibility.md` trước khi đổi.
- Lựa chọn model lấy theo `../../benchmark/docs/BENCHMARK.md`. Ghi rõ trong comment khi một ngưỡng chưa được benchmark.
