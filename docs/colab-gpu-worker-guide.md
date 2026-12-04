# Chạy pipeline AI trên GPU Colab và Docker

Website (frontend + backend) chạy ở một máy. Pipeline AI (`ai_workers.process_video`) chạy ở worker GPU: Colab, hoặc bất kỳ máy NVIDIA nào có Docker. Khi không có worker GPU nào online, backend gửi job cho worker CPU local.

## 1. Cách định tuyến job

```
Website ──upload──► Backend ──send_task──► Redis (public) ──► queue "gpu"    ──► Colab / Docker GPU worker
                                                          └─► queue "celery" ──► worker CPU local (+ RAG indexing)
```

- **Không có worker local** (`CPU_WORKER_ENABLED=false`, mặc định; `run_win.ps1` không còn mở worker): mọi video vào queue `gpu` và chờ ở đó tới khi Colab bật. Video phải là URL (R2 hoặc YouTube); file lưu trên ổ máy backend bị từ chối. Link YouTube (khi R2 bật) được chính backend tải trong luồng nền rồi đẩy lên R2 và chuyển sang queue `gpu`. `build_rag_index` / `reindex_video` cũng chạy trong backend. Các mục dưới đây mô tả chế độ có worker nghe queue `celery` (`CPU_WORKER_ENABLED=true`, Docker Compose và all-in-one đặt sẵn).
- Backend gọi `choose_video_queue` (`backend/app/services/worker_routing.py`) trước mỗi job: hỏi Redis xem có worker nào nghe queue `gpu` không (timeout 1s).
- Có worker GPU **và** video là URL (R2/YouTube) → queue `gpu`. Ngược lại → queue `celery`.
- Link YouTube sắp vào queue `gpu` (và R2 đang bật) không đi thẳng tới worker GPU: worker local tải video bằng task `ai_workers.prepare_youtube_video`, đẩy lên R2, rồi chuyển `process_video` kèm URL R2 sang queue `gpu`. Lý do: YouTube thường chặn IP datacenter như Colab. Tải hoặc đẩy R2 lỗi thì job báo failed, không thử lại trên Colab.
- Video lưu ở mock storage (đường dẫn trên ổ máy backend) luôn chạy CPU, vì worker từ xa không đọc được.
- `build_rag_index` / `reindex_video` ghi thẳng vào DB nên luôn ở queue `celery`, cần một worker local (hoặc worker có quyền tới DB) nghe queue này.
- Job đã vào queue `gpu` thì ở đó tới khi worker GPU nhận. Nếu Colab tắt giữa chừng, task được giao lại sau `visibility_timeout` của Redis (mặc định 1 giờ) khi một worker `gpu` quay lại.

## 2. Chuẩn bị một lần

### 2.1 Cloudflare R2 (bắt buộc cho worker từ xa)

Worker GPU tải video từ R2 và upload keyframe lên R2 để website hiển thị.

1. Cloudflare Dashboard → R2 → **Create bucket** (ví dụ `lecture-summarizer-assets`).
2. Bucket → Settings → **Public access**: bật `r2.dev` subdomain (hoặc gắn custom domain). Ghi lại URL `https://pub-xxxx.r2.dev`.
3. R2 → **Manage R2 API Tokens** → Create token, quyền *Object Read & Write*, giới hạn vào bucket trên. Ghi lại Access Key ID, Secret Access Key, Account ID.
4. Điền vào `backend/.env`:

```
CF_R2_ACCOUNT_ID=...
CF_R2_ACCESS_KEY_ID=...
CF_R2_SECRET_ACCESS_KEY=...
CF_R2_BUCKET_NAME=lecture-summarizer-assets
CF_R2_PUBLIC_URL=https://pub-xxxx.r2.dev
```

Kiểm tra: khởi động backend, log phải báo kết nối R2 thành công (`R2Service.verify_connection`). Upload một video, `file_path` trong DB phải là URL `https://pub-...`, không phải `/static/mock_r2/...`.

### 2.2 Redis public

Colab chỉ kết nối ra ngoài, nên Redis phải truy cập được từ Internet và có mật khẩu. Ưu tiên TLS (`rediss://`).

- Upstash: chọn gói **fixed-price**. Gói free/pay-as-you-go bị Celery poll hết quota request.
- Redis Cloud: gói free 30 MB đủ cho broker; chỉ có database 0, nên dùng cùng một URL cho broker và result backend.

Với URL `rediss://`, Celery cần tham số `ssl_cert_reqs`:

```
rediss://default:<password>@<host>:<port>/0?ssl_cert_reqs=CERT_REQUIRED
```

Điền cùng một URL vào:
- `backend/.env`: `CELERY_BROKER_URL` và `CELERY_RESULT_BACKEND` (khi chạy backend không dùng Docker).
- `./.env` (thư mục gốc): `SHARED_REDIS_URL` (khi chạy bằng Docker Compose).
- Colab Secrets: `SHARED_REDIS_URL`.

## 3. Chạy bằng Docker

Image dùng chung cho mọi máy: `ai_workers/Dockerfile` (Python 3.11, torch 2.5.1 CUDA 12, Faster-Whisper với cuDNN 9). Máy có GPU chỉ cần driver NVIDIA + NVIDIA Container Toolkit (Windows: Docker Desktop với WSL2).

| Mục đích | Lệnh |
|---|---|
| Cả hệ thống, worker CPU | `docker compose up --build` |
| Cả hệ thống, worker dùng GPU máy này | `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build` |
| Chỉ worker GPU, website ở máy khác | `docker compose -f docker-compose.worker.yml up --build` |

- **Một image cho cả hệ thống** (giao diện, API, worker AI, PostgreSQL, Redis, Chroma chạy chung một container qua supervisord): `docker compose -f docker-compose.all-in-one.yml up --build`, hoặc build thủ công `docker build -f docker/all-in-one/Dockerfile -t multimodal-lecture-summarizer:all-in-one .`. Giao diện http://localhost:3000, API http://localhost:8000/docs. Cơ sở dữ liệu nằm trong volume `mls_pgdata` (tự khởi tạo lần đầu, bỏ qua `POSTGRES_*` của `backend/.env`); `storage`, `cache`, `outputs` là thư mục trên máy. Container dùng Redis cloud trong `./.env` (`SHARED_REDIS_URL`) để gửi job cho worker Colab; worker trong container chỉ nghe hàng đợi `celery` (RAG, dự phòng khi Colab tắt), còn hàng đợi `gpu` dành cho Colab (đặt `WORKER_QUEUES=gpu,celery` nếu muốn GPU máy này nhận cả job `gpu`). Chroma chạy ngay trong container (volume `mls_chroma`, bắt đầu với chỉ mục trống; đặt `AIO_EXTERNAL_CHROMA=true` để dùng lại server Chroma trong `backend/.env`). Để `SHARED_REDIS_URL` rỗng thì container tự dùng Redis nội bộ và chạy độc lập. Chạy bằng `docker run` thì phải thêm `-e` từng biến, vì `--env-file` không bỏ chú thích cuối dòng của `backend/.env` (compose thì có).
- Ngôn ngữ đầu ra mặc định là tiếng Anh (backend, frontend); đổi ở trang Profile. Tài khoản đã lưu `vi` từ trước giữ nguyên lựa chọn đó.
- `docker-compose.gpu.yml` đặt sẵn công tắc cho một GPU 6 GB+: khử nhiễu trên GPU, tải model lúc khởi động, LED thay Groq, 3 khung ứng viên mỗi scene. Chạy song song nhánh audio/visual và giữ model trên GPU cần khoảng 12 GB VRAM; bật bằng `ENABLE_PARALLEL_BRANCHES=true`, `QWEN_KEEP_RESIDENT=true`, `VISUAL_KEEP_RESIDENT=true` trong `./.env`. `docker-compose.worker.yml` (GPU lớn) bật sẵn các tùy chọn đó.
- Frontend: http://localhost:3000, API: http://localhost:8000/docs.
- `VITE_API_BASE_URL` được build vào frontend. Nếu người dùng truy cập từ máy khác, đặt `VITE_API_BASE_URL=http://<ip-may-chu>:8000/api/v1` trong `./.env` rồi build lại.
- Không đặt `SHARED_REDIS_URL` thì mọi service dùng container `redis` nội bộ (không cho Colab tham gia).
- Model (Whisper, CLIP, YOLO, HF) cache ở `./cache`, chỉ tải lần đầu.

## 4. Chạy worker trên Colab

Colab không chạy được Docker, nên notebook cài cùng các file requirements với image Docker vào một venv Python 3.11.

1. Push code lên GitHub (notebook clone nhánh `main`, sửa `BRANCH` nếu khác; nếu `/content/mls` đã có từ lần chạy trước thì cell cài đặt tự đưa nó về commit mới nhất và in commit đó ra).
2. Mở `ai_workers/colab_gpu_worker.ipynb` trên Colab, chọn runtime GPU.
3. Thêm Colab Secrets theo bảng trong notebook (`SHARED_REDIS_URL`, `CF_R2_*`, `GROQ_API_KEY`, tùy chọn `OPENROUTER_API_KEY`, `HF_TOKEN`, `GITHUB_TOKEN`).
4. Chạy lần lượt các cell. Cell cài đặt chạy song song apt/clone/tạo venv rồi LFS/`uv pip install`. Cell cuối chạy worker và in log; khi thấy `colab@... ready.` là website bắt đầu gửi job sang Colab.
5. Dừng cell cuối (hoặc runtime hết hạn) → job mới nằm chờ ở queue `gpu` (không có worker local), hoặc quay về worker CPU nếu `CPU_WORKER_ENABLED=true`.

### 4.1 Chạy hàng loạt và đo thời gian

`ai_workers/colab_batch_30_videos.ipynb` chạy cùng pipeline cho một danh sách video (mặc định 30 video YouTube) mà không cần website, Redis hay R2. Script `ai_workers/batch_runner.py` nạp model một lần, gọi `process_video` tuần tự và ghi mỗi video một dòng vào `MyDrive/mls-batch/<RUN_NAME>.csv` (thời gian tải, thời gian xử lý, thời lượng video, hệ số realtime, thời gian từng giai đoạn, số cảnh, số hộp phần tử slide...). Chạy lại thì video đã xong được bỏ qua. Cell cuối gộp CSV thành `.xlsx` (3 sheet: `videos`, `tổng hợp`, `giai đoạn`) và tải về.

- Các cột `stage_*_sec` là khoảng thời gian giữa log đầu và log cuối của giai đoạn; nhánh audio và visual chạy song song nên đừng cộng chúng, dùng `processing_sec`.
- YouTube hay chặn IP của Colab: video bị chặn ghi `download_failed`. Đặt file `<video_id>.mp4` tải sẵn vào `MyDrive/mls-batch/videos` thì notebook luôn dùng file đó, không tải YouTube. Để tải cả danh sách trên máy bạn: `pip install yt-dlp` rồi `python -m ai_workers.batch_download_videos` (tạo `videos.zip`; dùng đúng cấu hình tải của pipeline, vì yt-dlp mặc định bị YouTube trả 403). Upload `videos.zip` vào `MyDrive/mls-batch/`, notebook tự giải nén.
- Không có R2 nên bước tải keyframe lên R2 bị bỏ qua, các thời gian khác không đổi so với website.

Song song trong một job: notebook đặt `ENABLE_PARALLEL_BRANCHES=true`, nên nhánh audio (ASR + diarization) và nhánh visual (scene → semantic) chạy đồng thời, upload keyframe R2 dùng 8 thread. Nhánh nào hết VRAM/RAM sẽ tự chạy lại tuần tự; đặt `false` để quay về chạy tuần tự hoàn toàn. Mặc định ngoài Colab là `false`. Khi khởi động, worker tự tải sẵn model (Whisper, Qwen3-ASR, CLIP, PaddleOCR, LED) ở luồng nền (`PREFETCH_MODELS=auto`, bật trên Colab); trong nhánh audio, khử nhiễu và nạp Qwen3-ASR chạy cùng lúc. Log có dòng `[Prefetch] <model> ready in …s`. Qwen3-ASR còn được nạp lên GPU ngay lúc khởi động và giữ lại giữa các job (`QWEN_KEEP_RESIDENT=auto`, bật trên Colab), nên job không phải nạp lại ~2 phút; log có `Qwen3-ASR is resident on the GPU`. Job đến sớm hơn sẽ đợi lần nạp này, không nạp lần hai. CLIP, Florence-2 và PaddleOCR cũng được giữ sẵn như vậy (`VISUAL_KEEP_RESIDENT=auto`, thêm ~3,5 GB VRAM); log có `[Resident] <model> loaded in …s and kept`. LED (tóm tắt tiếng Anh) cũng được giữ sẵn (`LED_KEEP_RESIDENT=auto`, ~1 GB VRAM); log job có `[LED] model sẵn sàng sau Xs, sinh N lần trong Ys` để thấy thời gian nạp và sinh. Khi khử nhiễu GPU nhanh (chunk đầu dưới 0,08x thời gian thực) ASR chạy một batch đủ `QWEN_ASR_BATCH_SIZE` chunk, ngược lại giữ batch nhỏ để ASR bắt đầu sớm.

Cấu hình trên Colab: `FLORENCE_DEVICE=cuda` (caption nhanh hơn, nhưng token không giống hệt bản CPU, xem `docs/florence-2-cpu-reproducibility.md`), `SEMANTIC_CLIP_DEVICE=cuda`, Faster-Whisper float16 trên GPU. PaddleOCR vẫn chạy CPU vì gói `paddlepaddle` GPU cần cuDNN 8, xung đột với torch; OCR chỉ chạy trên vài keyframe nên ảnh hưởng nhỏ.

## 5. Giới hạn cần biết

- Colab Pro: session tối đa 12 giờ, có idle timeout, GPU không được bảo đảm. Cần mở lại notebook mỗi session; cài đặt mất vài phút. Cell cài đặt in thời gian từng bước (`[Cài đặt] <bước>: Ns`). Nó chỉ cài `ai_workers/requirements.txt`, vì worker không dùng gói nào của backend.
- Cache model: worker đọc model ở ổ local `/content/mls-cache`. Model Hugging Face (Qwen3-ASR, ForcedAligner, LED, CLIP, RT-DETR, Faster-Whisper, khoảng 6 GB) được cell cài đặt tải thẳng từ Hugging Face, cùng lúc với bước cài gói (log `[Cài đặt] tải <repo>: Ns`), vì đọc Drive chỉ khoảng 30 MB/s. Danh sách nằm trong `HF_MODELS` ở cell cài đặt; model thiếu ở đó hoặc tải lỗi thì worker tự tải lúc khởi động. Drive (`MyDrive/mls-cache`) chỉ giữ `DRIVE_CACHE_PARTS`: trọng số Florence-2 (Git LFS lưu object ở `mls-cache/git-lfs` qua `lfs.storage`, nên `git lfs pull` chỉ tải khi file trong repo đổi) và model PaddleOCR (`~/.paddleocr` là symlink trỏ tới `mls-cache/paddleocr`). Cell cài đặt chép hai phần này xuống ổ local (8 file cùng lúc); sau `[Prefetch] Finished` và sau mỗi job, notebook chép bản mới lên lại Drive ở luồng nền (log `Đồng bộ cache ...`). `job_timings.csv` vẫn được ghi trên Drive. Thư mục `huggingface` và `models--Systran--faster-whisper-small` trên Drive từ các bản trước không còn được dùng, có thể xóa. Chỉ có môi trường Python là cài lại mỗi session.
- Điều khoản Colab cấm chạy distributed worker trên runtime free không còn compute unit. Gói Pro có compute unit thì được.
- Link YouTube được tải trước ở máy backend (hoặc ở worker local nếu `CPU_WORKER_ENABLED=true`). YouTube vẫn có thể chặn cả IP local.
- Job đã xong: backend lưu stage và log cuối vào cột `jobs.runtime_meta_json` rồi xóa kết quả Celery khỏi Redis, nên Redis không phải giữ các kết quả lớn (transcript, keyframe).
- Video từ link YouTube hiện chỉ đạt 360p: các định dạng cao hơn bị 403 sau khoảng 1 MB vì `yt-dlp` không có PO Token. Chữ nhỏ trên slide có thể khó OCR; khi cần chất lượng cao, hãy upload file thay vì dán link.
- Checkpoint (`storage/checkpoints/`) nằm trên đĩa Colab, mất khi session kết thúc.
- Worker Colab chỉ nghe queue `gpu`. Khi `CPU_WORKER_ENABLED=true`, cần worker local nghe `celery` cho RAG indexing và job CPU.
