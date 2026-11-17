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

"""Generate the task-book XLSX/log reports from real acceptance records."""

import argparse
import hashlib
import json
import shutil
import zipfile
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Font


def _flatten(obj: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(obj, dict):
        for k, value in obj.items():
            yield from _flatten(value, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from _flatten(value, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def _workbook(path: Path, sheets: list[tuple[str, list[str], Iterable]]) -> None:
    wb = Workbook()
    wb.remove(wb.active)
    for name, headings, rows in sheets:
        ws = wb.create_sheet(name)
        ws.append(headings)
        for row in rows:
            ws.append(list(row))
        for cell in ws[1]:
            cell.font = Font(bold=True)
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(
                70, max(18, max(len(str(c.value or "")) for c in col[:50]) + 2)
            )
    wb.save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    src, out = Path(args.input).resolve(), Path(args.output).resolve()
    result = json.loads((src / "result.json").read_text())
    general = json.loads((src / "generalization.json").read_text())
    bench = json.loads((src / "benchmarks.json").read_text())
    contract = json.loads(Path(__file__).with_name("case.json").read_text())
    if result.get("status") != "PASS" or bench.get("status") != "PASS":
        raise SystemExit("Acceptance has missing or failed checks")
    expected = contract["expected_checks"]["result.json"]

    def require_record(want: Any, actual: Any, path: str) -> None:
        if isinstance(want, dict):
            if not isinstance(actual, dict):
                raise ValueError(f"Missing record: {path}")
            for key, value in want.items():
                if key in {"compared_with", "peak_definition"}:
                    continue
                if key in actual:
                    observed = actual[key]
                elif key.endswith("mismatches") and key in actual.get("checks", {}):
                    observed = actual["checks"][key]
                else:
                    raise ValueError(f"Missing record: {path}.{key}")
                require_record(value, observed, f"{path}.{key}")
        elif isinstance(want, list):
            if not isinstance(actual, list) or len(actual) < len(want):
                raise ValueError(f"Missing records: {path}")
            for i, value in enumerate(want):
                if isinstance(value, dict) and "id" in value:
                    matches = [item for item in actual if item.get("id") == value["id"]]
                    if len(matches) != 1:
                        raise ValueError(f"Missing or duplicate case: {path}: {value['id']}")
                    observed = matches[0]
                else:
                    observed = actual[i]
                require_record(value, observed, f"{path}[{i}]")
        elif isinstance(want, bool) or want == "PASS" or path.endswith("mismatches"):
            if actual != want:
                raise ValueError(f"Failed check: {path}: {actual}")
        elif path.endswith(".id") and actual != want:
            raise ValueError(f"Unexpected case: {path}: {actual}")

    require_record(expected, result, "result")
    if [r["id"] for r in general["cases"]] != contract["generalization"]["case_ids"]:
        raise ValueError("Missing generalization cases")
    for row in general["cases"]:
        if row["status"] != "PASS" or not all(
            v == 0 if k.endswith("mismatches") else v for k, v in row["checks"].items()
        ):
            raise ValueError("Generalization failed")
    expected_ids = list(contract["acceptance"]["max_mean_us"]) + contract["generalization"]["diagnostic_ids"]
    if [r["id"] for r in bench["benchmarks"]] != expected_ids:
        raise ValueError("Missing benchmark cases")
    for row in bench["benchmarks"]:
        if len(row["candidate_us"]) != 6 or len(row["baseline_us"]) != 6:
            raise ValueError("Missing paired rounds")
        if row["target_mean_us"] is not None and not all(row["checks"].values()):
            raise ValueError("Performance gate failed")
    for name in ("solution.py", "slot_kernel.py"):
        digest = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        if any(record[name] != digest for record in (result["environment"]["source_sha256"], bench["source_sha256"])):
            raise ValueError("Source changed since measurement: " + name)
    out.mkdir(parents=True, exist_ok=True)
    accuracy = {
        k: v for k, v in result.items() if k not in ("benchmarks", "engineering", "engineering_by_case", "environment")
    }
    accuracy["generalization"] = general["cases"]
    _workbook(
        out / "2.1 精度自验证报告.xlsx",
        [
            ("逐项检查", ["检查路径", "实测值"], _flatten(accuracy)),
            ("环境与源码", ["项目", "值"], _flatten(result["environment"])),
        ],
    )
    latency_rows = []
    rounds = []
    for row in bench["benchmarks"]:
        latency_rows.append(
            [
                row["id"],
                row["status"],
                row["candidate_mean_us"],
                row["baseline_mean_us"],
                row["target_mean_us"],
                row["mean_saving_us"],
                row["median_saving_us"],
                *row["saving_bootstrap_95ci_us"],
            ]
        )
        for i, (c, b) in enumerate(zip(row["candidate_us"], row["baseline_us"])):
            rounds.append([row["id"], i + 1, c, b, b - c, ",".join(row["round_execution_order"][i])])
    _workbook(
        out / "3.1 性能自验证报告.xlsx",
        [
            (
                "性能汇总",
                [
                    "用例",
                    "结果",
                    "候选均值us",
                    "基线均值us",
                    "目标上限us",
                    "均值收益us",
                    "中位数收益us",
                    "95CI下界us",
                    "95CI上界us",
                ],
                latency_rows,
            ),
            ("全部配对轮次", ["用例", "轮次", "候选us", "基线us", "收益us", "顺序"], rounds),
            ("协议", ["项目", "值"], _flatten(bench["protocol"])),
        ],
    )
    _workbook(
        out / "4.1 内存自验证报告.xlsx",
        [("分配与回收", ["检查路径", "实测值"], _flatten(result["engineering_by_case"]))],
    )
    shutil.copyfile(src / "functional.log", out / "2.2 精度自验证日志.log")
    shutil.copyfile(src / "performance.log", out / "3.2 性能自验证日志.log")
    with (out / "4.2 内存自验证日志.log").open("w") as f:
        for line in (src / "functional.log").read_text().splitlines():
            if '"engineering"' in line:
                f.write(line + "\n")
        f.write(json.dumps(result["engineering_by_case"], indent=2) + "\n")
    instruction = """# 自验证步骤与结果

设备：DevEnv_109476 / Atlas A3，单个逻辑 NPU；CANN 9.1.0。
实现：slot_kernel.py 的 Triton Ascend 融合核；solution.py 提供 prepare/run。
所有结果为本次实测，逐项数据、原始轮次、环境和源码 SHA256 见随附 JSON。

复现（先安装 requirements.txt 中的配套依赖，Triton 首次调用自动 JIT 编译）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0
export TASK_PYTHON=/usr/local/python3.12.13/bin/python
bash run_acceptance.sh /workspace/task5-slot-acceptance
```

验证包括 14 个正向输入、10 个非法输入、动态 X/M、offset=1 的 set_ 重绑定、
双 stream 各 3 份输出、保留输出独立、大小输入 20 次释放回收、S=3/7/31 的大输出
整数上界，以及 S=1073741823/1073741824 的大小逻辑地址边界。
性能按照完整 prepared.run 的墙钟耗时测量；各预热 50 次，6 轮、每轮 200 次，
同机比较冻结基线，10000 次配对 bootstrap，seed=20261031，线性分位数。

本材料描述单个逻辑 NPU 的组件自测结果；不等于 xLLM 全仓构建或上游 CI 通过。
个人仓库、分支、目录与固定代码 commit 见 source_version.json。
"""
    version_path = src / "source_version.json"
    if version_path.exists():
        version = json.loads(version_path.read_text())
        instruction += (
            "\n固定源码：\n\n"
            + "\n".join(
                f"- {key}: {version.get(key, 'not recorded')}"
                for key in ("repository", "branch", "directory", "code_commit", "code_url", "pr_status")
            )
            + "\n"
        )
    (out / "1 自验证步骤说明.md").write_text(instruction)
    for name in (
        "result.json",
        "generalization.json",
        "benchmarks.json",
        "environment_details.json",
        "source_version.json",
    ):
        if (src / name).exists():
            shutil.copyfile(src / name, out / name)
    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file():
                z.write(p, out.name + "/" + p.name)
    print(archive)


if __name__ == "__main__":
    main()
