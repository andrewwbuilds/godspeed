# GODSEED client

World view, agent inspector, event feed and timeline for GODSEED (Engineer 3). TypeScript,
React 19, PixiJS 8, Zustand, Vite, Vitest, Playwright.

```bash
pnpm install
pnpm dev          # http://127.0.0.1:5173 — SYNTHETIC fixture session
pnpm typecheck && pnpm test
pnpm exec playwright install chromium && pnpm e2e
```

Connect to a server: `http://127.0.0.1:5173/?source=ws&url=ws://127.0.0.1:8000/worlds/1/stream`.

Docs: [docs/game/client.md](../docs/game/client.md) (architecture, data sources, protocol,
tests, limitations), [docs/game/visual_design.md](../docs/game/visual_design.md),
[docs/game/client_benchmarks.md](../docs/game/client_benchmarks.md).

`src/api/generated/` is reserved for the server thread's generated API client.
