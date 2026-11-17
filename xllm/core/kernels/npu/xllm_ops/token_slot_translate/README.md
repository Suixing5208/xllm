# TokenSlotTranslate：Triton Ascend 融合算子

`slot_kernel.py` 是设备计算核；`solution.py` 仅负责 prepare 校验、持有输入、分配输出和启动 Triton。热路径不调用 PyTorch Gather、除余或地址计算算子。

```python
from solution import prepare, run
prepared = prepare([slots, mapping], {"block_size": 128})
y = prepared.run()
z = run([slots, mapping], {"block_size": 128})
```

prepare 按题目校验输入和值域，允许合法的非零 storage_offset。prepared.run 每次传入当前 Tensor 对象，支持原地更新和同形状 set_ 重绑定，使用调用时的 NPU stream，返回新分配的连续 int32 输出。空 slots 不启动设备核。

## 运行

在 DevEnv_109476 已有的配套环境中：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0
export TASK_PYTHON=/usr/local/python3.12.13/bin/python
python -m pip install --target /workspace/task5-slot-report-deps openpyxl==3.1.5
export PYTHONPATH=/workspace/task5-slot-report-deps:${PYTHONPATH:-}
bash run_acceptance.sh /workspace/task5-slot-acceptance
```

全新环境先安装 CANN 9.1.0 及与其匹配的 Python/PyTorch/torch_npu/triton-ascend；当前实测版本见 requirements.txt。不要在已有环境重复覆盖安装。Triton 首次调用自动 JIT 编译，无需 C++、Ninja 或 ACLNN 自定义安装包。

自测入口：

```bash
$TASK_PYTHON verify.py --output /workspace/task5-slot-acceptance/result.json
$TASK_PYTHON benchmark.py --output /workspace/task5-slot-acceptance/benchmarks.json
$TASK_PYTHON build_reports.py --input /workspace/task5-slot-acceptance \
    --output /workspace/task5-slot-acceptance/task_submission
```

所有结果目录都应置于题目原发布包之外。验证使用冻结 golden.calculate 计算独立 CPU 标杆，保存逐项功能、负向、状态、存储、stream、内存和整数边界记录。计时从完整 prepared.run 的 Python 调用开始，包括输出分配和最后的设备同步；两侧各预热 50 次，交替顺序做 6 轮、每轮 200 次，使用全部配对数据计算 10000 次 bootstrap（seed=20261031、线性分位数）。

verify 失败保存错误并返回非零；benchmark 缺测、失败或未达到任一主性能判据时也返回非零，不将历史数据作为本次通过证据。result.json 的两个 benchmarks 条目对应主性能验收，generalization.json 包含四个补充输入及两项诊断计时。

冻结的 `golden.py`、`generate_data.py`、`case.json` 和 `op.json` 来自题目 5 发布包，保留原始内容；局部 Ruff 和 codespell 例外仅用于保留发布方文件。
