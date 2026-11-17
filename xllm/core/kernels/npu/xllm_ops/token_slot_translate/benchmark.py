# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Full prepared.run wall-clock comparison, with paired bootstrap statistics."""

import argparse
import hashlib
import json
import random
import statistics
import time
import traceback
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import torch
import torch_npu  # noqa: F401

import golden
from generate_data import generate
from solution import prepare

ROOT = Path(__file__).resolve().parent


def _timed(fn: Callable[[], torch.Tensor], count: int) -> float:
    torch.npu.synchronize()
    start = time.perf_counter_ns()
    for _ in range(count):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter_ns() - start) / (count * 1000)


def _confidence_interval(values: list[float], resamples: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))

    def linear_quantile(q: float) -> float:
        p = q * (len(means) - 1)
        lo, hi = int(p), min(int(p) + 1, len(means) - 1)
        return means[lo] + (means[hi] - means[lo]) * (p - lo)

    return [linear_quantile(0.025), linear_quantile(0.975)]


def _measure(case: dict[str, Any], acceptance: dict[str, Any], device: torch.device) -> dict[str, Any]:
    values, attrs = generate(case)
    xs = [torch.tensor(v, dtype=torch.int32, device=device) for v in values]
    info = {"layers": xs[1].shape[0] if xs[1].ndim == 2 else 1, "blocks": xs[1].shape[-1], "single": xs[1].ndim == 1}
    candidate = prepare(xs, attrs).run
    baseline = golden.reference("baseline").prepare(xs, attrs, info)
    protocol = acceptance["measurement_protocol"]
    for fn in (baseline, candidate):
        for _ in range(protocol["warmup"]):
            fn()
        torch.npu.synchronize()
    cr, br, order = [], [], []
    for i in range(protocol["rounds"]):
        sequence = (("baseline", baseline), ("candidate", candidate))
        if i % 2:
            sequence = sequence[::-1]
        sample = {name: _timed(fn, protocol["iterations_per_round"]) for name, fn in sequence}
        br.append(sample["baseline"])
        cr.append(sample["candidate"])
        order.append([name for name, _ in sequence])
    saving = [b - c for b, c in zip(br, cr)]
    interval = _confidence_interval(saving, acceptance["resamples"], acceptance["seed"])
    mean_saving = statistics.mean(br) - statistics.mean(cr)
    median_saving = statistics.median(br) - statistics.median(cr)
    target = acceptance["max_mean_us"].get(case["id"])
    gates = {
        "mean_saving_positive": mean_saving > 0,
        "median_saving_positive": median_saving > 0,
        "confidence_lower_positive": interval[0] > 0,
    }
    if target is not None:
        gates["target_mean_latency"] = statistics.mean(cr) <= target
    row = {
        "id": case["id"],
        "candidate_us": cr,
        "baseline_us": br,
        "round_execution_order": order,
        "saving_us": saving,
        "candidate_mean_us": statistics.mean(cr),
        "baseline_mean_us": statistics.mean(br),
        "candidate_median_us": statistics.median(cr),
        "baseline_median_us": statistics.median(br),
        "mean_saving_us": mean_saving,
        "median_saving_us": median_saving,
        "saving_bootstrap_95ci_us": interval,
        "target_mean_us": target,
        "checks": gates,
        "status": ("PASS" if all(gates.values()) else "FAIL") if target else "MEASURED",
    }
    print(json.dumps(row), flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="npu:0")
    args = ap.parse_args()
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads((ROOT / "case.json").read_text())
    cases = {x["id"]: x for x in data["input_cases"]}
    device = torch.device(args.device)
    torch.npu.set_device(device)
    result = {
        "status": "RUNNING",
        "protocol": data["acceptance"],
        "benchmarks": [],
        "source_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in ROOT.glob("*.py")},
    }
    try:
        for name in ("slot_perf_small", "slot_perf_large", "slot_route_at_pow2", "slot_route_at_nonpower"):
            result["benchmarks"].append(_measure(cases[name], data["acceptance"], device))
        result["status"] = "PASS" if all(r["status"] == "PASS" for r in result["benchmarks"][:2]) else "FAIL"
    except BaseException:
        result["status"] = "FAIL"
        result["error"] = traceback.format_exc()
        raise
    finally:
        dest.write_text(json.dumps(result, indent=2) + "\n")
        main_result = dest.parent / "result.json"
        if main_result.exists():
            functional = json.loads(main_result.read_text())
            functional["benchmarks"] = result["benchmarks"][:2]
            functional["performance_status"] = result["status"]
            if functional["status"] == "FUNCTIONAL_PASS":
                functional["status"] = result["status"]
            main_result.write_text(json.dumps(functional, indent=2) + "\n")
        general = dest.parent / "generalization.json"
        if general.exists():
            record = json.loads(general.read_text())
            record["benchmarks"] = result["benchmarks"][2:]
            general.write_text(json.dumps(record, indent=2) + "\n")
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
