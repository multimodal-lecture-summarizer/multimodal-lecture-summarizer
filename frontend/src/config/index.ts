// Mặc định dùng đường dẫn tương đối (cùng origin); Vite dev server proxy /api và /static tới backend.
// Nhờ vậy truy cập qua ngrok / IP LAN vẫn gọi được backend. Đặt VITE_* để trỏ tới backend khác.
export const CONFIG = {
  API_BASE_URL: import.meta.env.VITE_API_BASE_URL || '/api/v1',
  BACKEND_URL: import.meta.env.VITE_BACKEND_URL || '',
};
