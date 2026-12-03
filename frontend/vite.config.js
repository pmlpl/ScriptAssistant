import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  server: {
    host: true, // 同时绑定 IPv4/IPv6：localhost 与 127.0.0.1 都可访问
    port: 5173, // 被占用时 Vite 自动顺延 5174…
    proxy: {
      // 零成本走查：VITE_API_TARGET=http://127.0.0.1:8801 npm run dev 指向 mock 后端，不改文件
      '/api': {
        target: process.env.VITE_API_TARGET || 'http://127.0.0.1:8800',
        changeOrigin: true,
      },
    },
  },
})
