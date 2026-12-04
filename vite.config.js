import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// In development, /api calls go to the local Python server (python3 dev_server.py).
export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/api': 'http://127.0.0.1:8000' } },
});
