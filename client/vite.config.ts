import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

/**
 * Same-origin API: dev and preview proxies forward the server routes to FastAPI (GODSPEED_API,
 * default http://127.0.0.1:8000), including the WebSocket stream. A client on another origin can
 * use ?api=http://host:8000 instead (the server allows the Vite origins through CORS).
 */
const API = process.env.GODSPEED_API ?? 'http://127.0.0.1:8000';
const proxied = ['/worlds', '/adapters', '/branches', '/experiments', '/checkpoints', '/health'];
const proxy = Object.fromEntries(proxied.map((p) => [p, { target: API, changeOrigin: true, ws: true }]));

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, strictPort: true, host: '127.0.0.1', proxy },
  preview: { port: 4173, strictPort: true, host: '127.0.0.1', proxy },
  worker: { format: 'es' },
  test: {
    include: ['src/**/*.test.ts', 'src/**/*.test.tsx'],
    environment: 'node',
  },
});
