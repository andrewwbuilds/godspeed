# Client benchmarks

`run_render_bench.mjs` measures rendering frame times, main-thread work, tick delivery and JS
heap for the SYNTHETIC fixture across populations and map sizes in headless Chromium. It
starts `vite preview` on the existing `client/dist` build, so build first:

```bash
pnpm --dir client exec vite build
node benchmarks/client/run_render_bench.mjs                 # full grid (~3 min)
node benchmarks/client/run_render_bench.mjs --quick         # 2 configs
node benchmarks/client/run_render_bench.mjs --maps 256 --pops 50000 --lod dots --out benchmarks/client/results/x.json
```

Results land in `results/` as JSON with run metadata. Write-up and the caveats on software
rendering: [docs/game/client_benchmarks.md](../../docs/game/client_benchmarks.md).
