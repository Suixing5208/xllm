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

"""Device acceptance checks, using the frozen independent CPU oracle."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import platform
import sys
import traceback
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch_npu

import golden
from generate_data import generate
from solution import prepare, run

ROOT = Path(__file__).resolve().parent
I32 = 2**31 - 1
BASELINE = golden.reference("baseline")


def _sync() -> None:
    torch.npu.synchronize()


def _make(case: dict[str, Any], device: torch.device) -> tuple[list[torch.Tensor], dict[str, int]]:
    values, attrs = generate(case)
    xs = [torch.tensor(v, dtype=torch.int32, device=device) for v in values]
    if case.get("offset"):
        for i, x in enumerate(xs):
            buf = torch.empty(x.numel() + 1, dtype=x.dtype, device=device)
            buf[0] = -123
            buf[1:].copy_(x.reshape(-1))
            xs[i] = buf[1:].view(x.shape)
    return xs, attrs


def _info(xs: list[torch.Tensor]) -> dict[str, Any]:
    m = xs[1]
    return {"single": m.ndim == 1, "layers": 1 if m.ndim == 1 else m.shape[0], "blocks": m.shape[-1]}


def _oracle(xs: list[torch.Tensor], attrs: dict[str, int]) -> torch.Tensor:
    values = [x.cpu().tolist() for x in xs]
    shape = tuple(xs[0].shape) if xs[1].ndim == 1 else (xs[1].shape[0], *xs[0].shape)
    return torch.tensor(golden.calculate(values, attrs, xs[1].ndim == 1), dtype=torch.int32).reshape(shape)


def _mismatch(y: torch.Tensor, expected: torch.Tensor) -> int:
    return int((y.cpu() != expected).sum().item())


def _verify_values(name: str, xs: list[torch.Tensor], attrs: dict[str, int]) -> dict[str, Any]:
    expected = _oracle(xs, attrs)
    before = [x.cpu().clone() for x in xs]
    prepared = prepare(xs, attrs)
    baseline = BASELINE.prepare(xs, attrs, _info(xs))
    y, b, second, direct = prepared.run(), baseline(), prepared.run(), run(xs, attrs)
    _sync()
    independent = y.numel() == 0 or len({t.data_ptr() for t in [*xs, y, b, second, direct]}) == 6
    checks = {
        "candidate_mismatches": _mismatch(y, expected),
        "baseline_mismatches": _mismatch(b, expected),
        "second_call_mismatches": _mismatch(second, expected),
        "direct_run_mismatches": _mismatch(direct, expected),
        "shape": tuple(y.shape) == tuple(expected.shape),
        "dtype": y.dtype == torch.int32,
        "npu": y.device == xs[0].device,
        "contiguous": y.is_contiguous(),
        "inputs_unchanged": all(torch.equal(x.cpu(), old) for x, old in zip(xs, before)),
        "independent_storage": independent,
    }
    passed = all(v == 0 if k.endswith("mismatches") else v for k, v in checks.items())
    row = {
        "id": name,
        "status": "PASS" if passed else "FAIL",
        "checks": checks,
        "shape": list(y.shape),
        "input_shapes": [list(x.shape) for x in xs],
        "attributes": attrs,
    }
    print(json.dumps(row), flush=True)
    if not passed:
        raise AssertionError(row)
    return row


def _negative(base_case: dict[str, Any], device: torch.device) -> list[dict[str, Any]]:
    rows = []
    for name in (
        "input_count",
        "unknown_attribute",
        "cpu_input",
        "dtype",
        "noncontiguous",
        "negative_mapping",
        "logical_address_out_of_range",
        "zero_block_size",
        "bool_block_size",
        "output_int32_overflow",
    ):
        xs, attrs = _make(base_case, device)
        if name == "input_count":
            xs.pop()
        elif name == "unknown_attribute":
            attrs["unknown"] = 1
        elif name == "cpu_input":
            xs[0] = xs[0].cpu()
        elif name == "dtype":
            xs[0] = xs[0].to(torch.int64)
        elif name == "noncontiguous":
            xs[0] = xs[0].repeat_interleave(2)[::2]
        elif name == "negative_mapping":
            xs[1].view(-1)[0] = -1
        elif name == "logical_address_out_of_range":
            xs[0][0] = I32
        elif name == "zero_block_size":
            attrs["block_size"] = 0
        elif name == "bool_block_size":
            attrs["block_size"] = True
        elif name == "output_int32_overflow":
            xs[1].view(-1)[0] = I32
        try:
            prepare(xs, attrs)
        except (TypeError, ValueError) as e:
            rows.append({"id": name, "status": "PASS", "exception": type(e).__name__})
            print(json.dumps(rows[-1]), flush=True)
        else:
            raise AssertionError("accepted invalid input: " + name)
    return rows


def _rebind(t: torch.Tensor, value: torch.Tensor) -> dict[str, Any]:
    buf = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
    buf[0] = -321
    buf[1:].copy_(value.reshape(-1))
    old_ptr = t.data_ptr()
    shape, stride = tuple(t.shape), tuple(t.stride())
    t.set_(buf.untyped_storage(), 1, shape, stride)
    assert old_ptr != t.data_ptr() and t.storage_offset() == 1
    return {
        "pointer_changed": True,
        "storage_offset": 1,
        "old_alignment_mod16": old_ptr % 16,
        "new_alignment_mod16": t.data_ptr() % 16,
    }


def _state_checks(case: dict[str, Any], device: torch.device) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    xs, attrs = _make(case, device)
    p = prepare(xs, attrs)
    rows, storage = [], []
    size = attrs["block_size"]
    max_page = (I32 + 1) // size - 1
    # Retain the first output across all input changes.
    old = p.run()
    old_expected = _oracle(xs, attrs)
    _sync()
    xs[0].copy_(torch.remainder(xs[0].to(torch.int64).clamp_min(0) + 17, xs[1].shape[-1] * size).to(torch.int32))
    xs[0][0] = -(2**31)

    def check(name: str) -> dict[str, Any]:
        expected = _oracle(xs, attrs)
        y = p.run()
        _sync()
        n = _mismatch(y, expected)
        assert n == 0 and _mismatch(old, old_expected) == 0
        return {"id": name, "status": "PASS", "candidate_mismatches": n}

    rows.append(check("logical_values_changed"))
    xs[1].copy_((xs[1] + 1) % min(max_page + 1, 10000))
    rows.append(check("mapping_values_changed"))
    xs[1].fill_(max_page)
    if case["id"].endswith("large"):
        xs[0][1] = size - 1
        rows.append(check("large_path_int32_output_boundary"))
    details = _rebind(xs[1], torch.zeros_like(xs[1]))
    storage.append({**check("mapping_set_storage"), **details})
    new_x = torch.remainder(xs[0].to(torch.int64).clamp_min(0) + 31, xs[1].shape[-1] * size).to(torch.int32)
    details = _rebind(xs[0], new_x)
    storage.append({**check("logical_set_storage"), **details})
    print(json.dumps({"id": case["id"], "dynamic_updates": rows, "storage_rebindings": storage}), flush=True)
    return rows, storage


def _memory_sample(fn: Callable[[], torch.Tensor], expected: torch.Tensor) -> dict[str, Any]:
    for _ in range(5):
        fn()
    _sync()
    gc.collect()
    _sync()
    before = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    y = fn()
    _sync()
    peak = torch.npu.max_memory_allocated() - before
    output_bytes = y.numel() * y.element_size()
    assert _mismatch(y, expected) == 0
    del y
    _sync()
    gc.collect()
    _sync()
    for _ in range(20):
        y = fn()
        del y
    _sync()
    gc.collect()
    _sync()
    after = torch.npu.memory_allocated()
    assert after == before, (before, after)
    return {
        "active_before_bytes": before,
        "active_after_bytes": after,
        "peak_increment_bytes": peak,
        "output_bytes": output_bytes,
        "repeat20_released": "PASS",
    }


def _engineering(case: dict[str, Any], device: torch.device) -> dict[str, Any]:
    xs, attrs = _make(case, device)
    p = prepare(xs, attrs)
    b = BASELINE.prepare(xs, attrs, _info(xs))
    expected = _oracle(xs, attrs)
    candidate = _memory_sample(p.run, expected)
    baseline = _memory_sample(b, expected)
    # A write in each nondefault stream must precede that stream's kernel.
    # Waiting between streams makes updates deterministic without device-wide
    # synchronization between the producer and the three retained outputs.
    retained = []
    snapshots = []
    prior = torch.npu.current_stream()
    for value in (3, 7):
        s = torch.npu.Stream()
        s.wait_stream(prior)
        with torch.npu.stream(s):
            xs[0].fill_(value)
            for _ in range(3):
                retained.append(p.run())
        s.synchronize()
        snapshots.extend([_oracle(xs, attrs)] * 3)
        prior = s
    assert len({x.data_ptr() for x in retained}) == 6
    assert not any(x.data_ptr() in {t.data_ptr() for t in xs} for x in retained)
    assert all(_mismatch(y, e) == 0 for y, e in zip(retained, snapshots))
    result = {
        **candidate,
        "two_streams": "PASS",
        "retained_outputs_independent": "PASS",
        "baseline_peak_increment_bytes": baseline["peak_increment_bytes"],
        "baseline_output_bytes": baseline["output_bytes"],
        "baseline_active_before_bytes": baseline["active_before_bytes"],
        "baseline_active_after_bytes": baseline["active_after_bytes"],
        "baseline_repeat20_released": baseline["repeat20_released"],
        "candidate_minus_baseline_peak_bytes": candidate["peak_increment_bytes"] - baseline["peak_increment_bytes"],
        "peak_definition": "Warmed PyTorch NPU active allocations for one complete prepared.run; excludes retained inputs and prepare buffers.",
    }
    print(json.dumps({"id": case["id"], "engineering": result}), flush=True)
    return result


def _extra_boundaries(device: torch.device) -> dict[str, Any]:
    rows = {}
    nonpower = []
    for size in (3, 7, 31):
        case = {
            "id": f"large_nonpower_{size}_near_i32",
            "tokens": 65536,
            "layers": 32,
            "blocks": 4096,
            "block_size": size,
        }
        xs, attrs = _make(case, device)
        max_page = (I32 + 1) // size - 1
        xs[1].copy_((max_page - torch.arange(xs[1].numel(), device=device, dtype=torch.int32) % 3).reshape(xs[1].shape))
        xs[0][1] = 4096 * size - 1
        nonpower.append(_verify_values(case["id"], xs, attrs))
    rows["large_nonpower_boundaries"] = nonpower
    power2 = []
    for size, suffix in ((1073741823, "nonpower"), (1073741824, "power2")):
        pattern = [-(2**31), -1, 0, size - 1, size, 2 * size - 1, I32]
        for n, layers, prefix in ((7, 1, "small"), (1024, 32, "large")):
            values = [(pattern * ((n + 6) // 7))[:n], [0, 1, 0] if layers == 1 else [[0, 1, 0] for _ in range(layers)]]
            xs = [torch.tensor(v, dtype=torch.int32, device=device) for v in values]
            r = _verify_values(f"{prefix}_logical_i32_{suffix}", xs, {"block_size": size})
            if suffix == "power2":
                power2.append(r)
            else:
                rows[f"{prefix}_logical_i32_boundary"] = r
    rows["power2_logical_i32_boundaries"] = power2
    extras = []
    size, blocks = 17, 8193
    values = [[-(2**31), -1, 0, size - 1, size, blocks * size - 1], [0] * blocks]
    xs = [torch.tensor(v, dtype=torch.int32, device=device) for v in values]
    extras.append(_verify_values(f"extended_S{size}_B{blocks}", xs, {"block_size": size}))
    rows["extended_boundaries"] = extras
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="npu:0")
    args = ap.parse_args()
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.npu.set_device(device)
    cases = json.loads((ROOT / "case.json").read_text())["input_cases"]
    result = {
        "status": "RUNNING",
        "cases": [],
        "negative": [],
        "dynamic_updates": {},
        "storage_rebindings": {},
        "engineering_by_case": {},
    }
    generalization = {"cases": []}
    try:
        for i, case in enumerate(cases):
            xs, attrs = _make(case, device)
            row = _verify_values(case["id"], xs, attrs)
            (result if i < 10 else generalization)["cases"].append(row)
            del xs
        perf = [c for c in cases if c.get("performance")]
        assert len(perf) == 2
        result["negative"] = _negative(perf[0], device)
        for case in perf:
            dynamic, storage = _state_checks(case, device)
            result["dynamic_updates"][case["id"]] = dynamic
            result["storage_rebindings"][case["id"]] = storage
            result["engineering_by_case"][case["id"]] = _engineering(case, device)
        result["engineering"] = result["engineering_by_case"][perf[0]["id"]]
        result.update(_extra_boundaries(device))
        result["status"] = "FUNCTIONAL_PASS"
    except BaseException:
        result["status"] = "FAIL"
        result["error"] = traceback.format_exc()
        raise
    finally:
        result["environment"] = {
            "utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_npu": torch_npu.__version__,
            "triton_ascend": importlib.metadata.version("triton-ascend"),
            "device": torch.npu.get_device_name(device),
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob("*.py")},
        }
        dest.write_text(json.dumps(result, indent=2) + "\n")
        (dest.parent / "generalization.json").write_text(json.dumps(generalization, indent=2) + "\n")


if __name__ == "__main__":
    main()
