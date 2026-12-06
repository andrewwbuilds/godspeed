"""Encoding probe for WorldSnapshot-like frames. All data is SYNTHETIC.

Measures encoded size, encode time and decode time (median of repeats) for agent frames,
a map keyframe (terrain + resources), and a quantized delta frame, then compresses each
payload with raw deflate (what permessage-deflate uses) and zstd.

Run:
  uv run --with numpy --with orjson --with msgpack --with pyarrow --with zstandard \
      --with protobuf python docs/game/probes/encoding_probe.py --seed 0
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
import zlib
from collections.abc import Callable
from importlib.metadata import version

import msgpack
import numpy as np
import orjson
import pyarrow as pa
import zstandard

try:
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    HAVE_PROTOBUF = True
except ImportError:
    HAVE_PROTOBUF = False

H = W = 256
R = 3
V = 4
QSCALE = 64


def make_agents(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    ids = np.sort(rng.choice(10 * n, size=n, replace=False)).astype(np.int64)
    pos = rng.integers(0, H, size=(n, 2)).astype(np.float32)
    vis = np.empty((n, V), dtype=np.float32)
    vis[:, 0] = rng.random(n, dtype=np.float32)
    vis[:, 1] = rng.integers(0, 64, n)
    vis[:, 2] = rng.integers(0, 10, n)
    vis[:, 3] = rng.integers(0, 2, n)
    return {"ids": ids, "pos": pos, "vis": vis}


def make_map(rng: np.random.Generator) -> dict[str, np.ndarray]:
    coarse = rng.random((H // 16 + 1, W // 16 + 1))
    yy, xx = np.meshgrid(np.arange(H) / 16, np.arange(W) / 16, indexing="ij")
    y0, x0 = yy.astype(int), xx.astype(int)
    fy, fx = yy - y0, xx - x0
    smooth = (
        coarse[y0, x0] * (1 - fy) * (1 - fx)
        + coarse[y0 + 1, x0] * fy * (1 - fx)
        + coarse[y0, x0 + 1] * (1 - fy) * fx
        + coarse[y0 + 1, x0 + 1] * fy * fx
    )
    terrain = np.digitize(smooth, [0.2, 0.35, 0.6, 0.8, 0.9]).astype(np.int32)
    res = rng.random((H, W, R), dtype=np.float32) * 10
    res[rng.random((H, W, R)) > 0.2] = 0.0
    return {"terrain": terrain, "resources": res}


def make_delta(rng: np.random.Generator, agents: dict, frac: float) -> dict[str, np.ndarray]:
    n = len(agents["ids"])
    moved = np.sort(rng.choice(n, size=int(frac * n), replace=False)).astype(np.uint32)
    step = rng.integers(-1, 2, size=(len(moved), 2)).astype(np.float32)
    new_pos = np.clip(agents["pos"][moved] + step, 0, H - 1)
    return {"slots": moved, "qpos": (new_pos * QSCALE).astype(np.int16)}


def json_codecs(arrs: dict) -> tuple[Callable[[], bytes], Callable[[bytes], dict]]:
    def enc() -> bytes:
        return json.dumps({k: v.tolist() for k, v in arrs.items()}).encode()

    def dec(b: bytes) -> dict:
        return {k: np.asarray(v) for k, v in json.loads(b).items()}

    return enc, dec


def orjson_codecs(arrs: dict) -> tuple[Callable[[], bytes], Callable[[bytes], dict]]:
    def enc() -> bytes:
        return orjson.dumps(arrs, option=orjson.OPT_SERIALIZE_NUMPY)

    def dec(b: bytes) -> dict:
        return {k: np.asarray(v) for k, v in orjson.loads(b).items()}

    return enc, dec


def msgpack_codecs(arrs: dict) -> tuple[Callable[[], bytes], Callable[[bytes], dict]]:
    def enc() -> bytes:
        return msgpack.packb(
            {k: [v.dtype.str, list(v.shape), v.tobytes()] for k, v in arrs.items()}
        )

    def dec(b: bytes) -> dict:
        out = msgpack.unpackb(b)
        return {k: np.frombuffer(d, dtype=t).reshape(s) for k, (t, s, d) in out.items()}

    return enc, dec


def arrow_batch(arrs: dict) -> pa.RecordBatch:
    cols: dict[str, pa.Array] = {}
    for k, v in arrs.items():
        if v.ndim == 1:
            cols[k] = pa.array(v)
        else:
            flat = pa.array(v.reshape(len(v), -1).ravel())
            cols[k] = pa.FixedSizeListArray.from_arrays(flat, int(np.prod(v.shape[1:])))
    return pa.RecordBatch.from_pydict(cols)


def arrow_codecs(arrs: dict) -> tuple[Callable[[], bytes], Callable[[bytes], dict]]:
    shapes = {k: v.shape for k, v in arrs.items()}

    def enc() -> bytes:
        batch = arrow_batch(arrs)
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, batch.schema) as w:
            w.write_batch(batch)
        return sink.getvalue().to_pybytes()

    def dec(b: bytes) -> dict:
        batch = pa.ipc.open_stream(b).read_next_batch()
        out = {}
        for k in batch.schema.names:
            col = batch.column(k)
            if pa.types.is_fixed_size_list(col.type):
                col = col.flatten()
            out[k] = col.to_numpy(zero_copy_only=True).reshape(shapes[k])
        return out

    return enc, dec


def contract_snapshot_codecs(
    agents: dict, mp: dict
) -> tuple[Callable[[], bytes], Callable[[bytes], dict]]:
    """Arrow IPC of the WorldSnapshot contract shape (nested list columns), one row."""

    def nested(arr: np.ndarray) -> pa.Array:
        out = pa.array(arr.ravel())
        for dim in reversed(arr.shape[1:]):
            n = len(out) // dim
            out = pa.ListArray.from_arrays(pa.array(np.arange(n + 1, dtype=np.int32) * dim), out)
        return pa.ListArray.from_arrays(pa.array([0, len(out)], type=pa.int32()), out)

    def enc() -> bytes:
        pos = pa.FixedSizeListArray.from_arrays(pa.array(agents["pos"].ravel()), 2)
        batch = pa.RecordBatch.from_pydict(
            {
                "schema_version": pa.array(["0.1.0"]),
                "world_id": pa.array([0], pa.int32()),
                "tick": pa.array([0], pa.int64()),
                "terrain": nested(mp["terrain"]),
                "resources": nested(mp["resources"]),
                "agent_ids": nested(agents["ids"]),
                "agent_positions": pa.ListArray.from_arrays(
                    pa.array([0, len(pos)], type=pa.int32()), pos
                ),
                "agent_visual_states": nested(agents["vis"]),
                "population": pa.array([len(agents["ids"])], pa.int32()),
            }
        )
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, batch.schema) as w:
            w.write_batch(batch)
        return sink.getvalue().to_pybytes()

    def dec(b: bytes) -> dict:
        batch = pa.ipc.open_stream(b).read_next_batch()
        t = batch.column("terrain").flatten().flatten().to_numpy().reshape(H, W)
        p = batch.column("agent_positions").flatten().flatten().to_numpy().reshape(-1, 2)
        return {"terrain": t, "pos": p}

    return enc, dec


def protobuf_codecs(arrs: dict) -> tuple[Callable[[], bytes], Callable[[bytes], dict]]:
    """Packed repeated fields via a dynamically built descriptor (no protoc step)."""
    fdp = descriptor_pb2.FileDescriptorProto(
        name=f"probe_{id(arrs)}.proto", package="probe", syntax="proto3"
    )
    msg = fdp.message_type.add(name="Frame")
    fmap = {"int64": 3, "uint32": 13, "float32": 2, "int16": 17, "int32": 17, "uint8": 13}
    lab = descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED
    for i, (k, v) in enumerate(arrs.items(), start=1):
        msg.field.add(name=k, number=i, label=lab, type=fmap[v.dtype.name])
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fdp)
    cls = message_factory.GetMessageClass(pool.FindMessageTypeByName("probe.Frame"))
    shapes = {k: v.shape for k, v in arrs.items()}

    def enc() -> bytes:
        m = cls()
        for k, v in arrs.items():
            getattr(m, k).extend(v.ravel().tolist())
        return m.SerializeToString()

    def dec(b: bytes) -> dict:
        m = cls.FromString(b)
        return {k: np.asarray(getattr(m, k)).reshape(s) for k, s in shapes.items()}

    return enc, dec


def median_time(fn: Callable[[], object], repeats: int) -> float:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1e3


def measure(name: str, codecs, repeats: int) -> dict:
    enc, dec = codecs
    payload = enc()
    dec(payload)
    deflater = zstandard.ZstdCompressor(level=3)

    def deflate() -> bytes:
        c = zlib.compressobj(6, zlib.DEFLATED, -15)
        return c.compress(payload) + c.flush()

    return {
        "codec": name,
        "bytes": len(payload),
        "enc_ms": median_time(enc, repeats),
        "dec_ms": median_time(lambda: dec(payload), repeats),
        "deflate_bytes": len(deflate()),
        "deflate_ms": median_time(deflate, repeats),
        "zstd3_bytes": len(deflater.compress(payload)),
        "zstd3_ms": median_time(lambda: deflater.compress(payload), repeats),
    }


def suite(arrs: dict, repeats: int, skip_slow_json: bool) -> list[dict]:
    rows = []
    if not skip_slow_json:
        rows.append(measure("json (stdlib)", json_codecs(arrs), repeats))
    rows.append(measure("orjson", orjson_codecs(arrs), repeats))
    rows.append(measure("msgpack+raw", msgpack_codecs(arrs), repeats))
    rows.append(measure("arrow ipc", arrow_codecs(arrs), repeats))
    if HAVE_PROTOBUF:
        rows.append(measure("protobuf packed", protobuf_codecs(arrs), repeats))
    return rows


def print_table(title: str, rows: list[dict]) -> None:
    print(f"\n### {title}\n")
    print("| codec | bytes | enc ms | dec ms | defl bytes | defl ms | zstd3 bytes | zstd ms |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['codec']} | {r['bytes']:,} | {r['enc_ms']:.3f} | {r['dec_ms']:.3f} | "
            f"{r['deflate_bytes']:,} | {r['deflate_ms']:.3f} | {r['zstd3_bytes']:,} | "
            f"{r['zstd3_ms']:.3f} |"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1_000, 10_000, 50_000])
    ap.add_argument("--moved", type=float, default=0.3)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    libs = ["numpy", "orjson", "msgpack", "pyarrow", "zstandard"]
    libs += ["protobuf"] if HAVE_PROTOBUF else []
    print("DATA: SYNTHETIC. python", platform.python_version(), platform.machine())
    print("versions:", {lib: version(lib) for lib in libs})
    print(f"seed={args.seed} repeats={args.repeats} (median) map={H}x{W} R={R} V={V}")
    results: dict[str, list[dict]] = {}

    mp = make_map(rng)
    results["map"] = suite(mp, args.repeats, skip_slow_json=False)
    print_table(
        f"Map keyframe: terrain int32 [{H}][{W}] + resources f32 [{H}][{W}][{R}]", results["map"]
    )
    mp8 = {"terrain": mp["terrain"].astype(np.uint8), "resources": mp["resources"]}
    results["map_u8"] = [measure("msgpack+raw", msgpack_codecs(mp8), args.repeats)]
    print_table("Map keyframe with terrain as uint8", results["map_u8"])

    for n in args.sizes:
        agents = make_agents(rng, n)
        key = f"agents_{n}"
        results[key] = suite(agents, args.repeats, skip_slow_json=False)
        print_table(f"Agent frame N={n:,}: ids i64, pos f32x2, visual f32x{V}", results[key])
        q = {
            "ids": agents["ids"].astype(np.uint32),
            "qpos": (agents["pos"] * QSCALE).astype(np.int16),
            "vis": np.clip(agents["vis"] * [255, 1, 1, 1], 0, 255).astype(np.uint8),
        }
        results[f"quant_{n}"] = suite(q, args.repeats, skip_slow_json=True)
        print_table(
            f"Quantized agent keyframe N={n:,}: ids u32, pos i16x2 (1/{QSCALE} cell), "
            f"visual u8x{V}",
            results[f"quant_{n}"],
        )
        delta = make_delta(rng, agents, args.moved)
        results[f"delta_{n}"] = suite(delta, args.repeats, skip_slow_json=True)
        print_table(
            f"Delta N={n:,}, {args.moved:.0%} moved: slot u32 + pos i16x2", results[f"delta_{n}"]
        )
        results[f"contract_{n}"] = [
            measure(
                "arrow ipc (contract WorldSnapshot row)",
                contract_snapshot_codecs(agents, mp),
                args.repeats,
            )
        ]
        print_table(
            f"Contract-shaped WorldSnapshot (nested lists) incl. map, N={n:,}",
            results[f"contract_{n}"],
        )
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
