// JS-side decode cost of an agent frame (SYNTHETIC), Node/V8 (same JS engine as Chrome, not a
// browser). Run: npm install --no-audit --no-fund && node decode_probe.mjs
import {encode, decode} from "@msgpack/msgpack";
import {tableFromArrays, tableToIPC, tableFromIPC} from "apache-arrow";

function rng(seed) {
  let s = seed >>> 0 || 1;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
}
function median(xs) { const s = [...xs].sort((a, b) => a - b); return s[s.length >> 1]; }
function time(fn, reps = 15) {
  fn();
  const t = [];
  for (let i = 0; i < reps; i++) { const t0 = performance.now(); fn(); t.push(performance.now() - t0); }
  return median(t);
}

console.log(`node ${process.version} | median of 15 | DATA: SYNTHETIC`);
console.log("| N | codec | bytes | decode ms (to typed arrays) |\n|---:|---|---:|---:|");
for (const n of [1000, 10000, 50000]) {
  const r = rng(n);
  const ids = new Int32Array(n).map((_, i) => i * 3);
  const pos = new Float32Array(2 * n).map(() => Math.floor(r() * 256));
  const vis = new Float32Array(4 * n).map(() => r());
  const json = JSON.stringify({ids: Array.from(ids), pos: Array.from(pos), vis: Array.from(vis)});
  const mp = encode({ids: new Uint8Array(ids.buffer), pos: new Uint8Array(pos.buffer),
    vis: new Uint8Array(vis.buffer)});
  const cols = {id: ids, x: pos.filter((_, i) => i % 2 === 0), y: pos.filter((_, i) => i % 2 === 1)};
  for (let k = 0; k < 4; k++) cols[`v${k}`] = vis.filter((_, i) => i % 4 === k);
  const ipc = tableToIPC(tableFromArrays(cols), "stream");
  const rows = [
    ["JSON.parse + Float32Array.from", json.length, () => {
      const o = JSON.parse(json);
      return [Int32Array.from(o.ids), Float32Array.from(o.pos), Float32Array.from(o.vis)];
    }],
    ["msgpack (raw bytes) + typed-array views", mp.length, () => {
      const o = decode(mp);
      const view = (u, T) => new T(u.buffer.slice(u.byteOffset, u.byteOffset + u.byteLength));
      return [view(o.ids, Int32Array), view(o.pos, Float32Array), view(o.vis, Float32Array)];
    }],
    ["arrow ipc stream (id,x,y,v0..v3) + toArray", ipc.length, () => {
      const t = tableFromIPC(ipc);
      return Object.keys(cols).map((c) => t.getChild(c).toArray());
    }],
  ];
  for (const [name, bytes, fn] of rows) {
    console.log(`| ${n} | ${name} | ${bytes} | ${time(fn).toFixed(3)} |`);
  }
}
