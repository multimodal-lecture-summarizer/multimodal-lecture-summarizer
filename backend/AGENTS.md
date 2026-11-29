# AGENTS.md — backend (FastAPI)

REST API `/api/v1`. Backend xác thực JWT, ghi SQLAlchemy, gửi job sang Celery và đồng bộ trạng thái job bằng polling. Xem thêm `../AGENTS.md`.

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `app/main.py` | Tạo app, lifespan, `poll_celery_jobs` (mỗi 10 giây gọi `sync_job_status`), mount `/api/v1` và router alias `/api/admin` |
| `app/api/router.py`, `app/api/deps.py` | Gộp router; `get_db`, `get_current_active_user`, `check_admin` |
| `app/api/v1/*.py` | Router theo domain: `auth`, `videos`, `jobs`, `summaries`, `qa`, `users`, `stats`, `evaluation` |
| `app/models/` | SQLAlchemy: `User`, `Video`, `VideoMetadata`, `VideoScene`, `VideoStandard`, `Summary`, `Job`, `QALog`, `EvaluationLog`, `SystemStat` |
| `app/schemas/` | Pydantic DTO; `base.py` có `BaseDTO` và `CamelModel` (alias camelCase) |
| `app/core/` | `config.py` (Settings, `DATABASE_URL`), `constants.py` (enum, `ErrorCodes`), `database.py`, `exceptions.py`, `celery_app.py` |
| `app/middleware/` | `case_converter.py` (snake ↔ camel), `exception_handler.py` |
| `app/services/` | `worker_routing.py` (chọn queue `gpu`/`celery`, `prepare_youtube_video` cho YouTube), `chromadb.py`, `r2.py`, `llm.py`, `groq.py`, `video_inspector.py` (ffprobe + `VideoStandard`), `evaluation_service.py` |
| `alembic/versions/` | Migration, đặt tên `YYYYMMDD_NNN_mo_ta.py` |
| `tests/` | `unittest` / pytest, mock Celery và DB |
| `services/` (ngoài `app/`) | Bản cũ của `video_inspector` và `evaluation_service`, không còn được import. Sửa trong `app/services/`. |
| `init_db.py`, `init_db.sql` | Khởi tạo DB và seed |
| `reset_r2_and_db.py` | **Xóa** dữ liệu video, job, summary trong DB, R2 và ChromaDB (giữ user). Không chạy nếu chưa được yêu cầu rõ. |
| `local.db` | SQLite cho dev khi không đặt `DATABASE_URL`. Không commit thay đổi. |

## Chạy và kiểm thử

```powershell
cd backend
$env:PYTHONPATH=".."          # để import được ai_workers khi cần
python -m uvicorn app.main:app --reload --port 8000
python -m pytest tests -q
alembic upgrade head
```

Một số endpoint import code worker ngay trong tiến trình backend, ví dụ `resummarize` import `ai_workers.modules.summarization.summarizer` và `CheckpointManager`. Vì vậy `PYTHONPATH` phải trỏ tới gốc repo.

## Quy tắc khi sửa

- Lỗi trả về qua `AppException` và các lớp con (`NotFoundException`, `ForbiddenException`, `ValidationException`, `ConflictException`...) cùng `ErrorCodes`. Không raise `HTTPException` trần.
- Response bọc trong `BaseDTO`. Thêm field DTO thì cập nhật `frontend/src/types/index.ts`.
- Đổi cột: sửa model, thêm migration và cập nhật chỗ ghi trong `api/v1/jobs.py::sync_job_status` nếu cột lấy từ kết quả worker.
- `POST /qa/video/{id}` trả 409 `RAG_NOT_READY` khi `rag_status` khác `ready`. Giữ hành vi này.
- Định tuyến queue: video là đường dẫn cục bộ (mock storage) luôn ở queue `celery`, vì worker từ xa không đọc được đĩa máy này.
