# AGENTS.md — frontend (React + Vite)

Giao diện web: upload video có preflight, theo dõi tiến độ job, xem kết quả (tóm tắt, chương, keyframe, OCR, vật thể), hỏi đáp RAG, trang admin và benchmark. Xem thêm `../AGENTS.md`.

Stack: React 19, React Router 7, TypeScript, Vite 5, Tailwind 3, i18next (vi/en), lucide-react, framer-motion, chart.js. Lint bằng oxlint.

## Cấu trúc `src/`

| Đường dẫn | Nội dung |
|---|---|
| `App.tsx` | Khai báo route, route có bảo vệ |
| `pages/` | `LandingPage`, `AuthPage`, `UploadPage`, `ResultsPage`, `QaPage`, `HistoryPage`, `ProfilePage`, `AdminPage`, `EvaluationBenchmarkPage`, `DocsPage` |
| `components/` | `VideoPreflightModal`, `SceneOcrExplorer`, `SceneObjectExplorer`, `EvaluationBenchmarkView`, `PerformanceCorrelationWidget`, `Header`, `results/KeyTakeawaysWidget` |
| `services/api.ts` | Client duy nhất gọi backend. Thêm endpoint ở đây, không gọi `fetch` rải rác |
| `types/index.ts` | Kiểu DTO, khớp với schema camelCase của backend (`backend/app/schemas/`) |
| `config/index.ts` | `API_BASE_URL` mặc định `/api/v1` (đường dẫn tương đối); đổi bằng `VITE_API_BASE_URL`, `VITE_BACKEND_URL` |
| `context/` | `DevModeContext` (bật các explorer chỉ dành cho dev), `ToastContext` |
| `i18n/` | `vi.json`, `en.json`. Mọi chuỗi hiển thị thêm vào **cả hai** file |
| `utils/` | `videoValidator.ts` (kiểm tra file phía client theo `VideoStandard`), `ocr-blocks.ts`, `scene-format.ts`, `dateUtils.ts` |

## Chạy và kiểm thử

```powershell
cd frontend
npm install
npm run dev     # Vite dev server, mặc định http://localhost:5173
npm run build   # tsc -b rồi vite build; dùng làm bước kiểm tra kiểu
npm run lint    # oxlint
```

`vite.config.ts` proxy `/api` và `/static` tới `http://127.0.0.1:8000` và cho phép mọi host (ngrok, cloudflared). Backend phải chạy ở cổng 8000.

## Quy tắc khi sửa

- Backend trả `BaseDTO` `{ success, data, error, code, message, metadata }` với key camelCase. Đổi field ở backend thì cập nhật `types/index.ts`.
- Hỏi đáp: backend trả 409 `RAG_NOT_READY` khi chỉ mục chưa sẵn sàng. UI cần hiển thị trạng thái này, không coi là lỗi chung.
- Tính năng chỉ cho dev (OCR blocks, box vật thể, box phần tử slide) đặt sau `DevModeContext`.
- Không commit `dist/` hay `node_modules/`.
