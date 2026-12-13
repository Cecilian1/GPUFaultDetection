# 全程序计数向量实验使用说明

> 历史记录：内容及数值保留当时口径。当前入口为根目录 `main.py`；文中旧命令仅在历史源码回放副本执行。参见 [笔记索引](../README.md) 与 [复现指南](../../docs/reproducibility.md)。

新增 G（当前输入完整归一化计数）与 M（训练输入平均向量）两种模型。主比较 G−M，历史静态 S、局部门控 D 只作补充参照。G−D 同时涉及融合方式和信息范围，不能只归因于“看到更多指令”。本实现保留 Word2Vec 与双流骨干，不是完整 IASCM。

## 数据和模型

复用 `results/graph_preparation/`，不重建图、不重训语义。每输入向量长度为程序节点数 N，与完整内核名/PC 节点顺序对齐；读取现有动态张量的计数通道，不加入非零标志或输入编号。M 先取输入 1—12 的归一化向量，再以 float64 等权平均并转回 float32，固定用于训练和验证。13—15 不参与平均。

模型初始特征为 `ReLU(base_projection(语义、故障上下文、目标标记) + global_projection(完整计数))`。全局投影 N→128 无偏置、零初始化，每样本计算一次后广播。两模型结构和初始化相同；初始化时与对应静态骨干一致。保留两跳入边子图，全局计数仍覆盖子图外的位置。

## 实现阶段与训练边界

默认 `--stage check` 只核验数据和固定批次前后向，不创建优化器、不更新参数、不跑训练 epoch。`--stage smoke` 和 `--stage train` 必须由用户明确手动启动。实现阶段只执行单元测试、check 和旧结果审计，不执行任何真实数据的训练轮次，也不启动后台训练或监控。

依赖沿用 `.venv-graph`，配置为 `config/global_count_experiment.json`。固定输入 1—12 训练、13—15 验证，11 程序、两个版本、42/43/44 三个种子，共 66 次正式运行。有效批量 64、Adam 0.001、最多 30 轮、验证 Macro-F1 patience 5；类别权重只由训练标签得到。

## 本地命令

~~~powershell
cd E:\files\code_pycharm\GPUFaultDetection

# 检查数据、前后向和显存；不会开始训练
.\.venv-graph\Scripts\python.exe -m scripts.run_global_count_experiment --stage check --program all --device cuda

# 可选：手动启动两个程序的两轮抽样训练，结果不进入正式汇总
.\.venv-graph\Scripts\python.exe -m scripts.run_global_count_experiment --stage smoke --program 2mm,nw --variant both --seed 42 --device cuda

# 正式训练：全部 66 次；中断后重复同一命令即可续跑
.\.venv-graph\Scripts\python.exe -m scripts.run_global_count_experiment --stage train --program all --variant both --device cuda

# 训练结束后核验、生成比较表和报告；不会启动训练
.\.venv-graph\Scripts\python.exe -m scripts.analyze_global_count_results
~~~

默认不租卡。当前完整图稀疏计算基础上只新增 N×128 全局投影；check 实测记录见 `results/global_count_comparison/checks/`。显存值为 PyTorch allocated，另有驱动、桌面等占用。若显存不足，训练会降低微批并保持有效批量；若主动指定 `--micro-batch 32`，续跑须继续指定相同值，且 G/M 必须使用相同的初始配置。耗时以本机正式运行计时为准，check 只测固定批次，不能直接当作全部训练耗时。

2026-11-29 实现验收：11 个程序的 G/M 固定批次检查均通过，最高 PyTorch allocated 约 29.3 MiB；这是固定批次测量，不是完整训练峰值。旧 66 次结果仍通过原审计。正式与 smoke 训练尚未启动，结果目录只有 check 记录。

## 文件与恢复

正式结果：`results/global_count_comparison/{global,train_mean}/{program}/seed_{seed}/`。抽样训练在该目录下的 `smoke/`，check 在 `checks/`，两者不计入 66 次。

逐轮原子保存 `latest.pt`（模型、优化器、最佳模型状态、RNG、轮次），`best_model.pt` 为最佳轮次模型。断在轮次中间时，从上一完整轮次重做。`metrics.json`、`epochs.json`、`validation_predictions.csv` 和完成标记用于审计。源数据、代码、依赖或参数签名不一致会报错，不覆盖已有运行；需要修改方案时保留原目录并建立独立实验副本。不要同时在两个终端运行相同的程序/版本/种子。

后处理检查来源哈希、均值来源、输入组、模型/预测文件、概率、分类指标及混淆矩阵。全部成功应显示 `completed_runs: 66`、`missing: []`、`status: complete`。缺失运行时返回退出码 2；此时报告仅列已有完整三种子程序，不能当作全部实验结论。

汇总在 `summary/`：`seed_metrics.csv`、`per_input_metrics.csv`、分类别指标、`program_summary.csv`、`overall.json`、总体 pooled 对照 `pooled_deltas.csv`、逐输入 `paired_deltas.csv` 与 `overall_deltas.json`。报告为 `notes/reports/global_count_report.md`，由后处理命令生成。先在程序内汇总种子，再程序等权；逐输入差值先平均种子，不把三次预测当作独立输入。小幅提升不直接称为显著有效，nn 的相同计数向量是重要检查案例。

所有新入口均不读取 16—30 最终测试标签。训练结束后通知助手，再统一分析结果；训练期间不主动查看或播报中间指标。
