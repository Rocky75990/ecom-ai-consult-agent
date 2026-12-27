import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// 开发：vite :5173，API 代理到 FastAPI :8000；生产：FastAPI 直接托管 web/dist
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/chat': 'http://127.0.0.1:8000',
      '/sessions': 'http://127.0.0.1:8000',
      '/health': 'http://127.0.0.1:8000',
      '/ready': 'http://127.0.0.1:8000',
      '/eval': 'http://127.0.0.1:8000',
      '/kb': 'http://127.0.0.1:8000',
      '/cases': 'http://127.0.0.1:8000',
    },
  },
})
