import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        // 代理超时（毫秒)
        timeout: 30000,
      },
      '/ws': {
        target: 'ws://localhost:8000',
        ws: true,
        // WebSocket 超时配置
        timeout: 60000,
      },
    },
  },
});
