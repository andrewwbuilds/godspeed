"""Headless Chromium runner for the render probe. SOFTWARE-RENDERED: NOT REPRESENTATIVE.

Serves index.html on localhost, probes WebGL/WebGPU availability under several Chromium flag
sets, then records mean FPS, p95 frame interval and per-frame cost for Canvas2D and PixiJS
(WebGL; WebGPU only if an adapter exists) at several sprite counts. "cost" is the per-frame
time for step + draw + a forced GPU sync, i.e. the real CPU+SwiftShader work. Each config
runs --repeats times; the table reports medians across repeats. Data is SYNTHETIC.

Run (uses the system Chrome; no browser download):
  uv run --with playwright python docs/game/probes/render_probe/run_render_probe.py
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import statistics
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent
FLAG_SETS = {
    "default headless": [],
    "angle-swiftshader": ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
    "use-gl=swiftshader": ["--use-gl=swiftshader", "--enable-unsafe-swiftshader"],
    "webgpu-unsafe": [
        "--enable-unsafe-webgpu",
        "--enable-unsafe-swiftshader",
        "--use-angle=swiftshader",
        "--enable-features=Vulkan",
    ],
    "webgpu-swiftshader-adapter": [
        "--enable-unsafe-webgpu",
        "--enable-unsafe-swiftshader",
        "--use-webgpu-adapter=swiftshader",
    ],
}


def serve() -> tuple[http.server.ThreadingHTTPServer, int]:
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

    handler = functools.partial(Quiet, directory=str(HERE))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def run_page(pw, exe: str, flags: list[str], url: str, timeout_ms: int) -> dict:
    browser = pw.chromium.launch(executable_path=exe, headless=True, args=flags)
    try:
        page = browser.new_page(viewport={"width": 1280, "height": 720})
        page.goto(url)
        page.wait_for_function("window.__result !== undefined", timeout=timeout_ms)
        out = page.evaluate("window.__result")
        out["browser_version"] = browser.version
        return out
    finally:
        browser.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="/usr/bin/google-chrome-stable")
    ap.add_argument("--sizes", type=int, nargs="+", default=[1_000, 5_000, 20_000, 50_000])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warm", type=int, default=2000)
    ap.add_argument("--ms", type=int, default=5000)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    srv, port = serve()
    base = f"http://127.0.0.1:{port}/index.html"
    print("SOFTWARE-RENDERED (no GPU on this machine): NOT REPRESENTATIVE. Data: SYNTHETIC.")
    caps = {}
    with sync_playwright() as pw:
        for name, flags in FLAG_SETS.items():
            try:
                caps[name] = run_page(pw, args.exe, flags, f"{base}?mode=caps", 30_000)
            except Exception as e:
                caps[name] = {"error": str(e)[:200]}
            c = caps[name]
            print(f"caps[{name}] flags={flags}: gl={c.get('gl')} gpu={c.get('gpu')}")
            if c.get("apis"):
                print(f"  apis: {c['apis']}")
        print("browser:", caps["default headless"].get("browser_version"))
        browser = pw.chromium.launch(
            executable_path=args.exe, headless=True, args=FLAG_SETS["angle-swiftshader"]
        )
        page = browser.new_page()
        page.goto("chrome://gpu")
        page.wait_for_timeout(1500)
        text = page.evaluate(
            "() => { const v = document.querySelector('info-view');"
            " return v && v.shadowRoot ? v.shadowRoot.textContent : document.body.innerText; }"
        )
        browser.close()
        start = text.find("Graphics Feature Status")
        status = " ".join(text[start : text.find("Version Information", start)].split())
        print("chrome://gpu:", status)
        gl_flags = FLAG_SETS["angle-swiftshader"]
        gpu_name = next((n for n, c in caps.items() if (c.get("gpu") or {}).get("adapter")), None)
        configs = [("canvas", "webgl", gl_flags), ("pixi-sprite", "webgl", gl_flags)]
        configs.append(("pixi-particle", "webgl", gl_flags))
        if gpu_name:
            configs.append(("pixi-sprite", "webgpu", FLAG_SETS[gpu_name]))
            configs.append(("pixi-particle", "webgpu", FLAG_SETS[gpu_name]))
        print(f"benchmark flags (WebGL): {gl_flags}; WebGPU flag set: {gpu_name}")
        rows = []
        for mode, pref, flags in configs:
            for n in args.sizes:
                reps = []
                for r in range(args.repeats):
                    url = f"{base}?mode={mode}&n={n}&pref={pref}&warm={args.warm}&ms={args.ms}"
                    url += f"&seed={r}"
                    res = run_page(pw, args.exe, flags, url, args.warm + args.ms + 120_000)
                    if "error" in res:
                        print("error", mode, pref, n, res["error"][:300])
                        break
                    reps.append(res)
                if not reps:
                    continue
                row = {
                    "mode": mode,
                    "pref": pref,
                    "n": n,
                    "renderer": reps[0]["renderer"],
                    "mean_fps": statistics.median(x["mean_fps"] for x in reps),
                    "p95_frame_ms": statistics.median(x["p95_frame_ms"] for x in reps),
                    "mean_cost_ms": statistics.median(x["mean_cost_ms"] for x in reps),
                    "p95_cost_ms": statistics.median(x["p95_cost_ms"] for x in reps),
                    "first_frame_ms": statistics.median(x["first_frame_ms"] for x in reps),
                    "frames": [x["frames"] for x in reps],
                }
                rows.append(row)
                print(json.dumps(row))
    srv.shutdown()
    print("\n| mode | renderer | N | mean FPS | p95 interval ms | mean cost ms | p95 cost ms |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['mode']} | {r['renderer']} | {r['n']:,} | {r['mean_fps']:.1f} | "
            f"{r['p95_frame_ms']:.1f} | {r['mean_cost_ms']:.2f} | {r['p95_cost_ms']:.2f} |"
        )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"caps": caps, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
