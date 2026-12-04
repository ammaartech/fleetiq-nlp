"""Latency benchmark for the FleetIQ API, measured at the route layer (validation + NLP, no network).

    python3 scripts/benchmark.py                   # print a table
    python3 scripts/benchmark.py --out before.json # also save the numbers
    python3 scripts/benchmark.py --compare before.json after.json

Two kinds of numbers, because the app runs as Vercel serverless functions:
  cold  - a fresh Python process imports the package and serves one request
          (what a user waits for when Vercel starts a new instance). Median of N processes.
  warm  - the same process serves repeated requests. p50 / p95 over many calls.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SAMPLE_TEXTS = [
    "Engine temperature is very high on KA01AB1234 in Bangalore",
    "Motor is getting heated after 50 km",
    "Brakes are not working, pedal spongy",
    "It is very hot outside today",
    "Battery voltage is 11.2V, vehicle will not start",
    "Coolant leak near the radiator hose, it is cracked",
    "Driver reports vibraton in the steering wheel at high speed",   # contains a typo on purpose
    "Vehicle stopped at toll plaza",
]

# (name, route path, params) - one representative request per endpoint
CASES = [
    ("analyze (1 text)", "/api/analyze", {"text": SAMPLE_TEXTS[0]}),
    ("analyze (typo)", "/api/analyze", {"text": SAMPLE_TEXTS[6]}),
    ("analyze (batch of 50)", "/api/analyze", {"texts": [SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)] + f" #{i}" for i in range(50)]}),
    ("search", "/api/search", {"q": "motor getting heated"}),
    ("ask", "/api/ask", {"question": "Which city has the most brake faults?"}),
    ("stats", "/api/stats", {}),
    ("records", "/api/records", {}),
    ("lab: attention", "/api/lab", {"tool": "attention", "text": SAMPLE_TEXTS[0]}),
    ("lab: neighbours", "/api/lab", {"tool": "neighbours", "word": "overheating"}),
    ("lab: summarize", "/api/lab", {"tool": "summarize", "text": " ".join(SAMPLE_TEXTS)}),
]

COLD_SNIPPET = """
import json, sys, time
t0 = time.perf_counter()
sys.path.insert(0, {root!r})
from fleetiq.routes import resolve
t1 = time.perf_counter()
resolve({path!r}).run(json.loads({params!r}))
t2 = time.perf_counter()
print(json.dumps({{"import": t1 - t0, "first": t2 - t1}}))
"""


def cold(path: str, params: dict, runs: int) -> dict:
    code = COLD_SNIPPET.format(root=ROOT, path=path, params=json.dumps(params))
    samples = []
    for _ in range(runs):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT)
        samples.append(json.loads(out.stdout.strip().splitlines()[-1]))
    total = [s["import"] + s["first"] for s in samples]
    return {"cold_ms": statistics.median(total) * 1000,
            "cold_import_ms": statistics.median(s["import"] for s in samples) * 1000}


def warm(path: str, params: dict, seconds: float, max_calls: int) -> dict:
    from fleetiq.routes import resolve
    run = resolve(path).run
    run(params)  # warm-up: load models and caches
    times, deadline = [], time.perf_counter() + seconds
    while time.perf_counter() < deadline and len(times) < max_calls:
        start = time.perf_counter()
        run(params)
        times.append(time.perf_counter() - start)
    times.sort()
    return {"p50_ms": times[len(times) // 2] * 1000,
            "p95_ms": times[min(len(times) - 1, int(len(times) * 0.95))] * 1000,
            "calls": len(times)}


def run_all(cold_runs: int, warm_seconds: float) -> dict:
    results = {}
    for name, path, params in CASES:
        results[name] = {**cold(path, params, cold_runs), **warm(path, params, warm_seconds, 2000)}
        r = results[name]
        print(f"  {name:<24} cold {r['cold_ms']:8.1f} ms   warm p50 {r['p50_ms']:8.2f} ms   p95 {r['p95_ms']:8.2f} ms",
              flush=True)
    return {"python": platform.python_version(), "machine": platform.platform(), "results": results}


def compare(before_path: str, after_path: str) -> None:
    with open(before_path) as f:
        before = json.load(f)["results"]
    with open(after_path) as f:
        after = json.load(f)["results"]
    print(f"{'endpoint':<24}{'metric':<10}{'before':>11}{'after':>11}{'speed-up':>10}{'saved':>8}")
    for name in before:
        if name not in after:
            continue
        for metric in ("cold_ms", "p50_ms", "p95_ms"):
            b, a = before[name][metric], after[name][metric]
            print(f"{name:<24}{metric:<10}{b:>9.1f}ms{a:>9.1f}ms{b / a:>9.1f}x{(1 - a / b) * 100:>7.0f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", help="write results to this JSON file")
    parser.add_argument("--cold-runs", type=int, default=7)
    parser.add_argument("--warm-seconds", type=float, default=3.0)
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
        return
    report = run_all(args.cold_runs, args.warm_seconds)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
