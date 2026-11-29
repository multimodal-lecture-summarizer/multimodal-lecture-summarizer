import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // Cho phép truy cập qua tunnel (ngrok, cloudflared...) với host động
    allowedHosts: true,
    // Chuyển tiếp API và file tĩnh tới backend để trình duyệt từ xa (ngrok) không gọi localhost của chính nó
    proxy: {
      '/api': { target: 'http://127.0.0.1:8000', changeOrigin: true },
      '/static': { target: 'http://127.0.0.1:8000', changeOrigin: true },
    },
  },
})
