"""Server-only primary null, with deterministic independent batches."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time, sys, json, subprocess, os
import numpy as np
from tools.v9_factors import CFG, generate, compute, ties, binary, reference, ranks
from tools.run_v5_audit import require_server, stamp
from tools.run_v6_profit import save
from tools.run_v8_small import hashes, archive, read_csv, verify, digest
from tools.v4_null import history


def freeze():
    m = hashes()
    for p, h in {**CFG["inputs"], CFG["plan"]: CFG["plan_hash"]}.items():
        verify(Path(p), h)
        m["inputs"][p] = h
    for p in [
        Path("configs/v9_factors.json"),
        Path("tools/v9_kernel.cpp"),
        *Path("tests").glob("test_v9*.py"),
    ]:
        m["source"][str(p)] = digest(p)
    return m


def one(lib, hist, tie, i):
    a = np.vstack([hist, generate(i, len(tie))])
    ic, _ = compute(lib, a, tie)
    return np.stack([ic.mean(0), ic[:450].mean(0)])


def check(lib, a, tie, prefixes):
    ic, v = compute(lib, a, tie, True)
    for t in prefixes:
        ref = reference(a[:t], tie[t - 2060])
        np.testing.assert_allclose(v[t - 2060], ref, atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            ranks(np.round(ref, 11)[None], binary(a[t : t + 1])),
            ic[t - 2060 : t - 2059],
            atol=1e-12,
            rtol=0,
        )
    np.testing.assert_allclose(ic, ranks(v, binary(a[2060:])), atol=1e-12, rtol=0)
    changed = a.copy()
    changed[-5:] = generate(40010, 5)
    np.testing.assert_array_equal(v[:-4], compute(lib, changed, tie, True)[1][:-4])
    return ic, v


def run(out):
    lib = out / "kernel.so"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-march=native",
            "-std=c++17",
            "-fPIC",
            "-shared",
            "tools/v9_kernel.cpp",
            "-o",
            str(lib),
        ],
        check=True,
    )
    tie = ties(range(800))
    check(lib, generate(50001, 2860), tie, [2060, 2450, 2859])
    start = time.monotonic()
    with ThreadPoolExecutor(8) as pool:
        smoke = list(
            pool.map(lambda i: one(lib, generate(50002, 2060), tie, i), range(50010, 50030))
        )
    elapsed = time.monotonic() - start
    np.testing.assert_array_equal(smoke[2], one(lib, generate(50002, 2060), tie, 50012))
    print("20 synthetic", elapsed, flush=True)
    if elapsed * 500 > 41000:
        raise RuntimeError("Budget estimate")
    data = archive()
    old = read_csv("outputs/v8/v8-01/ledger.csv")
    for r, s in zip([r for g in data.values() for r in g], old, strict=True):
        if {k: str(v) for k, v in r.items()} != s:
            raise ValueError("V8 ledger mismatch")
    ids, balls = history(CFG["history"])
    a = np.int32(balls[:, :5] - 1)
    tie = ties(ids[-800:])
    ic, values = check(lib, a, tie, CFG["prefixes"])
    np.savez(out / "observed.npz", ic=ic, values=values, ids=ids[-800:])
    save(
        out / "checks.json",
        dict(smoke_seconds=elapsed, prefixes=CFG["prefixes"], ledger=len(old), binary=digest(lib)),
    )
    print("A OK", flush=True)
    with ThreadPoolExecutor(8) as pool:
        for i in range(1, 10000, 200):
            batch = np.array(
                list(pool.map(lambda j: one(lib, a[:2060], tie, j), range(i, min(i + 200, 10000))))
            )
            np.save(out / f"batch{i:05}.npy", batch)
            if i % 1000 == 1:
                print(i, time.monotonic() - start, flush=True)
    sims = np.concatenate([np.load(p) for p in sorted(out.glob("batch*.npy"))])
    if sims.shape != (9999, 2, 32) or not np.isfinite(sims).all():
        raise ArithmeticError("Missing replicate")
    np.testing.assert_array_equal(sims[0], one(lib, a[:2060], tie, 1))
    np.save(out / "null.npy", sims)


if __name__ == "__main__":
    require_server()
    folder = Path("outputs/v9") / sys.argv[1]
    if not sys.argv[1].isalnum():
        raise ValueError("run id")
    folder.mkdir(parents=True, exist_ok=False)
    m = dict(status="started", start=stamp(), freeze=freeze(), command=sys.argv)
    save(folder / "manifest.json", m)
    try:
        run(folder)
        if freeze() != m["freeze"]:
            raise ValueError("source/input change")
        m.update(
            status="complete",
            artifacts={p.name: digest(p) for p in folder.iterdir() if p.name != "manifest.json"},
        )
    except BaseException as e:
        m.update(status="failed", error=str(e))
        raise
    finally:
        save(folder / "manifest.json", dict(m, end=stamp()))
