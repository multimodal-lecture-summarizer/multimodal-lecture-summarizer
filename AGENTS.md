# AGENTS.md — repo ứng dụng multimodal-lecture-summarizer

Ứng dụng tóm tắt và hỏi đáp video bài giảng tiếng Anh có slide. Có ba tầng: frontend React, backend FastAPI, AI worker Celery. Chúng giao tiếp qua Redis, PostgreSQL/SQLite, ChromaDB và Cloudflare R2. Phần nghiên cứu benchmark nằm ở repo anh em `../benchmark/`.

Đọc trước khi sửa: `README.md`, `docs/current-system-architecture.md` (luồng xử lý, checkpoint, các cờ cấu hình), `docs/colab-gpu-worker-guide.md` (worker GPU, định tuyến hàng đợi).

## Bản đồ thư mục

| Thư mục | Vai trò | AGENTS.md riêng |
|---|---|---|
| `backend/` | FastAPI `/api/v1`, SQLAlchemy, Alembic, gọi Celery, polling trạng thái job | có |
| `ai_workers/` | Celery task `process_video`, `prepare_youtube_video`, `build_rag_index`, các module ASR, visual, fusion, tóm tắt; notebook Colab | có |
| `frontend/` | React 19 + Vite + TypeScript + Tailwind, i18n vi/en | có |
| `docs/` | Kiến trúc, hướng dẫn cài đặt, tài liệu nghiên cứu (tiếng Việt). Nhiều file là tài liệu lịch sử; ưu tiên `current-system-architecture.md`. Mọi code và kết quả benchmark nằm ở repo `../benchmark/`; khung benchmark cũ trong app (`benchmarks/`, `experiments/`, `tests/`) đã được gỡ ngày 29/11/2026 và chỉ còn trong lịch sử git. | |
| `plans/`, `plans/reports/` | Kế hoạch và báo cáo của repo này | |
| `docker/`, `docker-compose*.yml` | Compose: `docker-compose.yml` (đầy đủ), `.gpu.yml`, `.worker.yml` (worker GPU), `.local-db.yml`, `.all-in-one.yml` | |
| `scratch/`, `probes/`, `reports/` | Script gỡ lỗi một lần, kết quả thăm dò cũ. Không import từ code chính. | |
| `storage/`, `outputs/`, `cache/`, `batch_videos/` | Dữ liệu chạy (bị gitignore): checkpoint, file tạm, video tải về. Không commit. | |
| `.agents/skills/` | Skill cho agent (hallmark) | |

## Chạy hệ thống

Cần Python 3.10/3.11 (Florence-2 không hỗ trợ 3.12), FFmpeg trong PATH, Redis cổng 6379, Node.js.

```powershell
.\run_win.ps1            # menu khởi chạy cả ba dịch vụ trên Windows
docker-compose up --build  # toàn bộ bằng Docker
```

Chạy thủ công: xem mục 5 của `HUONG_DAN_CHAY_DU_AN.md`. Backend chạy từ `backend/` với `PYTHONPATH=..`. Worker chạy từ gốc repo với `PYTHONPATH=.`: `celery -A ai_workers.core.celery_app worker --pool=solo --concurrency=1`. Frontend dùng `npm run dev` trong `frontend/`. Mục `cd backend_api` trong README là tên cũ, thư mục đúng là `backend/`.

Không chạy job xử lý video thật trên máy người dùng. Thử pipeline qua worker Colab (`ai_workers/colab_gpu_worker.ipynb`, queue `gpu`).

## Kiểm thử

```powershell
python -m pytest ai_workers/tests -q                              # từ gốc repo
cd backend; $env:PYTHONPATH=".."; python -m pytest tests -q        # backend
cd frontend; npm run build; npm run lint                          # tsc + vite build, oxlint
```

Chạy test hẹp nhất trước (một file), rồi mở rộng khi đổi hợp đồng chung.

## Hợp đồng dễ vỡ

- **Kết quả worker → backend:** dict trả về từ `process_video` được `backend/app/api/v1/jobs.py::sync_job_status` ghi vào `Video`, `Summary`, `VideoScene`, `VideoMetadata`. Đổi khóa ở một phía thì phải sửa phía kia, kèm test (`backend/tests/test_scene_ocr_contract.py`, `test_sprint_summary_mapping.py`).
- **Schema DB:** đổi model trong `backend/app/models/` thì thêm migration Alembic trong `backend/alembic/versions/` (`YYYYMMDD_NNN_mo-ta.py`). Video xử lý trước đó không có dữ liệu cột mới; cần xử lý lại.
- **Checkpoint:** đổi hành vi của một stage thì tăng `PIPELINE_VERSION` hoặc đưa tham số mới vào `config_fingerprint` (`ai_workers/core/checkpoint.py`), để checkpoint cũ không bị dùng lại sai.
- **Tên task Celery** (`ai_workers.process_video`, ...) và tên queue (`gpu`, `celery` trong `backend/app/services/worker_routing.py`) được cả backend lẫn notebook Colab dùng.
- **API DTO:** backend trả `BaseDTO` camelCase (`app/middleware/case_converter.py`). Frontend định nghĩa kiểu trong `frontend/src/types/index.ts`.

## Quy ước

- Commit theo conventional commits với scope: `feat(ai-worker)`, `fix(colab)`, `feat(frontend)`, `fix(backend)`, `docs:`... Không nhắc tới AI trong commit.
- Mỗi cờ cấu hình mới của worker đặt trong `ai_workers/core/config.py` kèm comment nói rõ mặc định và lý do. Nếu Colab cần cờ đó, thêm vào hàm `setting(...)` và bảng secret trong notebook.
- Đổi pipeline, schema hoặc API thì cập nhật `docs/current-system-architecture.md`, README, và nhắc người dùng cập nhật board Miro cùng slide (xem `../AGENTS.md`).
