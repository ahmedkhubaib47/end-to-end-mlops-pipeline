"""Local latency/throughput smoke benchmark for the prediction API.

Starts the FastAPI service with uvicorn on a loopback port, waits for
/health, then times POST /predict requests (sequential, then a small
concurrent burst) using httpx. Writes results/benchmark_summary.json
and results/figures/latency_histogram.svg.

This measures a single local process on the machine that ran it -
useful as a smoke check that serving works and is fast enough, not
as a production capacity claim. The summary records the environment
so numbers are not quoted out of context.

Usage: python scripts/benchmark.py [--requests 200] [--concurrency 8]
Requires a promoted champion (run scripts/train.py first).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mlops.data import FEATURES, load_dataset, split_dataset  # noqa: E402
from mlops.figures import latency_figure  # noqa: E402

RESULTS = ROOT / "results"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _sample_payload() -> dict:
    """One real (public) test-split account as the request body."""
    df = load_dataset()
    _train, _val, test = split_dataset(df, seed=42)
    row = test.iloc[0]
    return {col: float(row[col]) if col not in
            ("SEX", "EDUCATION", "MARRIAGE", "AGE") else int(row[col])
            for col in FEATURES}


def _summarize(latencies_ms: list[float], wall_seconds: float) -> dict:
    arr = np.asarray(latencies_ms)
    return {
        "n_requests": int(len(arr)),
        "p50_ms": round(float(np.quantile(arr, 0.50)), 2),
        "p95_ms": round(float(np.quantile(arr, 0.95)), 2),
        "p99_ms": round(float(np.quantile(arr, 0.99)), 2),
        "mean_ms": round(float(arr.mean()), 2),
        "max_ms": round(float(arr.max()), 2),
        "throughput_req_per_sec": round(len(arr) / wall_seconds, 2),
        "wall_seconds": round(wall_seconds, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()

    payload = _sample_payload()
    port = _free_port()
    # Single-threaded BLAS/OpenMP in the server process: for
    # single-row inference, thread-pool spin-up costs more than it
    # saves and makes latency noisy.
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"),
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "mlops.api:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True)
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 60
        health = None
        with httpx.Client(timeout=30, trust_env=False) as client:
            while time.time() < deadline:
                try:
                    resp = client.get(f"{base}/health")
                    if resp.status_code == 200 and resp.json()["status"] == "ok":
                        health = resp.json()
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.25)
            if health is None:
                raise SystemExit("API did not become healthy within 60s; "
                                 "is a champion promoted? (scripts/train.py)")
            for _ in range(args.warmup):
                client.post(f"{base}/predict", json=payload).raise_for_status()

            latencies = []
            start = time.perf_counter()
            for _ in range(args.requests):
                t0 = time.perf_counter()
                resp = client.post(f"{base}/predict", json=payload)
                resp.raise_for_status()
                latencies.append((time.perf_counter() - t0) * 1000)
            sequential = _summarize(latencies, time.perf_counter() - start)

            def one_request(_i: int) -> float:
                with httpx.Client(timeout=30, trust_env=False) as thread_client:
                    t0 = time.perf_counter()
                    thread_client.post(f"{base}/predict",
                                       json=payload).raise_for_status()
                    return (time.perf_counter() - t0) * 1000

            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                concurrent_lat = list(pool.map(one_request,
                                               range(args.requests)))
            concurrent = _summarize(concurrent_lat,
                                    time.perf_counter() - start)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    print(f"Sequential: p50={sequential['p50_ms']}ms "
          f"p95={sequential['p95_ms']}ms "
          f"throughput={sequential['throughput_req_per_sec']} req/s")
    print(f"Concurrent x{args.concurrency}: p50={concurrent['p50_ms']}ms "
          f"p95={concurrent['p95_ms']}ms "
          f"throughput={concurrent['throughput_req_per_sec']} req/s")

    latency_figure(latencies, RESULTS / "figures" / "latency_histogram.svg",
                   title="POST /predict latency - sequential, local uvicorn")
    summary = {
        "endpoint": "POST /predict",
        "server": "uvicorn, single worker, loopback",
        "model_version": health["model_version"],
        "model_type": health["model_type"],
        "warmup_requests": args.warmup,
        "sequential": sequential,
        "concurrent": {**concurrent, "concurrency": args.concurrency},
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "caveat": "Local smoke benchmark on one machine/process; not a "
                  "production capacity or SLA measurement.",
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2))
    print(f"Wrote {RESULTS / 'benchmark_summary.json'}")


if __name__ == "__main__":
    main()
