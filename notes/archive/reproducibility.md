# 项目实验复现记录（更新至 2026-11-28）

> 历史记录：内容及数值保留当时口径。当前入口为根目录 `main.py`；文中旧命令仅在历史源码回放副本执行。参见 [笔记索引](../README.md) 与 [复现指南](../../docs/reproducibility.md)。

## 环境与版本

当前用于复核经典基线和第 3—4 周分析的环境快照为 `results/environment.json`；11 月 13 日、依赖安装前的初始快照另存为 `results/environment_initial_2026-11-13.json`，两者不能混用。当前解释器是项目 `.venv/Scripts/python.exe`，Python 3.12.13；NumPy 2.5.5、pandas 3.1.1、SciPy 1.18.1、scikit-learn 1.9.1、joblib 1.6.0。PyTorch 和 tqdm 尚未安装。检测到 NVIDIA GeForce RTX 4050 Laptop GPU、驱动 555.97、显存 6141 MiB；当前 PATH 中没有 `nvcc`。这些是本机环境记录，不是公开数据生成时的 GPU、CUDA 或编译环境。

公开上游代码的 commit 为 `d33765dd017f1320f13524e452f167b0e01816ea`。环境快照还记录 `pyproject.toml`、`uv.lock`、输入划分和排除配置的 SHA-256。使用以下命令刷新本机快照：

~~~powershell
.\.venv\Scripts\python.exe scripts/inspect_environment.py
~~~

## 数据与实验口径

- 主实验使用 `config/input_split.json`：输入 1—12 训练、13—15 验证、16—30 最终测试；`lud` 按 `config/data_exclusions.json` 排除。原始公开 CSV 不改写。
- v1 的四类经典分类器先在 13—15 上选择，随后已经在 16—30 上完成一次测试。冻结模型及其输入、预处理器哈希见 `results/classical_baselines/frozen_manifest.json`，测试结果见 `results/classical_test/`。更早的数据质量审计曾读取 16—30 的标签；因此该测试集不能描述为研究全过程中从未查看，也不得用于后续图模型的特征或参数选择。
- 第 3—4 周的 A/B/C 对照由 `scripts/run_feature_robustness.py` 独立运行，四折只在输入 1—12 内轮换，之后在 13—15 上验证；它**不会重训或更新冻结的 v1 模型**。`results/classical_preprocessing_opcode_v2/` 仅存独立的 opcode 预处理器；实际的特征对照记录在 `results/robustness_opcode/`。本轮没有读取 16—30 的故障标签。
- 无故障动态计数的描述性分析由 `scripts/analyze_dynamic_inputs.py` 生成，结果见 `results/dynamic_input_analysis/`。只选择输入 1—15；计数未作为本轮分类器的输入特征。三类结果比例来自已有公开故障注入记录。

在独立副本中，可按 `README.md` 的顺序重建数据划分、经典基线、冻结测试和第 3—4 周分析。当前目录中的冻结模型、测试报告和原始数据作为历史证据保留；核对实验应先比对哈希与配置，不以反复查看最终测试分数挑选新方案。

## 图模型独立环境

2026 年 11 月 28 日新增独立图模型环境 `.venv-graph`，快照为 `results/graph_environment.json`，固定安装版本与完整解析版本分别在 `requirements-graph.txt`、`requirements-graph.lock.txt`。其中 PyTorch 2.6.0+cu124、gensim 4.4.0、NumPy 2.2.6、pandas 2.2.3、SciPy 1.15.3、scikit-learn 1.6.1。上文的 `.venv` 仍用于历史经典实验，两套环境不可混用；图模型记录详见 `notes/week5_6_execution.md`，完成数量与验证结果见 `notes/reports/week5_6_report.md`。

## 已知限制

公开数据缺少逐次故障注入的 golden output、超时阈值和原始运行日志，发布标签不能逐条独立复核。`inputs_di_count.csv` 的静态位置执行次数和非零位置集合可核验，但内核级列的生成定义尚未找到；非零位置集合也不能恢复真实分支边序列。第 3—4 周的统计只作描述性关联；第 5—6 周将位置计数用于预测模型，也不能据此声称识别真实传播路径或因果机制。
