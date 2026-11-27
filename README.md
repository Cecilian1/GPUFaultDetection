# 多输入 GPU 程序软错误弹性分析与预测

本项目对应毕业设计任务书，研究同一 GPU 程序在不同输入下的 Masked、SDC、DUE 结果分布及未见输入预测。第一阶段优先复用 Sera-DI，暂不开展本地大规模故障注入。

## 已有成果

- `external/Sera-DI/`：下载的上游公开代码，未修改。
- `datasets/datasets/`：公开数据解压目录，覆盖 12 个基准程序。
- `scripts/inspect_environment.py`：记录环境及上游代码版本。
- `scripts/explore_data.py`：按程序、原始文件、输入统计三分类分布及 Wilson 95% 区间，检查标签、空值、重复记录和跨文件输入交集。
- `results/`：真实运行输出。
- `notes/`：研究方案、核验记录和汇报材料。

## 复现步骤

在项目根目录打开终端，依次运行：

```powershell
uv sync --locked
.\.venv\Scripts\python.exe scripts/inspect_environment.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/explore_data.py --root datasets --out results/data_audit
.\.venv\Scripts\python.exe scripts/create_input_splits.py
```

上述数据分析与划分脚本仅依赖 Python 标准库；`uv sync --locked` 用于建立与锁文件一致的项目环境。环境记录脚本会尝试检测现有 PyTorch，并记录当前解释器、依赖版本、上游 commit 和关键配置的哈希。当前快照在 `results/environment.json`，安装依赖前的历史快照在 `results/environment_initial_2026-11-13.json`，完整口径见 `notes/reproducibility.md`。当前虚拟环境未安装 PyTorch，图模型阶段需单独配置并再次记录环境。

查看 `results/data_audit/label_distribution.csv` 获取各输入分布，查看 `audit.json` 获取原始数据核验结果。CSV 可在 Excel 中打开。原始 train/val/test 文件分开统计，避免混合采样造成误读。

固定的未见输入划分定义在 `config/input_split.json`：`dataset_train.csv` 的输入 1—12 用于训练、13—15 用于验证，`dataset_test_cleaned.csv` 的输入 16—30 作为冻结测试集。运行划分脚本后，可直接使用 `datasets/splits/{program}/train.csv`、`validation.csv` 和 `test.csv`。核验结果写入 `results/input_split_audit.json`。测试集不能用于调参或模型选择；`dataset_val_cleaned.csv` 不参与主实验划分。

`lud` 当前不参与主实验。论文中的三分类统计与公开 CSV 不一致，且作者确认公开数据有误。排除规则和重新纳入条件记录在 `config/data_exclusions.json`。原始 `datasets/datasets/lud/` 保留不变，待故障注入平台搭建完成后重新采集。

## 经典基线的特征预处理

在项目根目录运行：

```powershell
uv sync --locked
uv run --locked python scripts/prepare_classical_features.py --program all
```

如只检查一个程序，将 `all` 改为 `2mm` 等 `config/input_split.json` 中的名称。此步骤需要 pandas、NumPy、SciPy、scikit-learn 和 joblib，已写入 `pyproject.toml` 与 `uv.lock`；不需要 GPU 或 PyTorch。

脚本为每个程序单独读取 `datasets/splits/{program}/train.csv` 和 `validation.csv`，只用训练输入拟合类别编码器与数值缩放器。`input` 仅用于确认输入划分，`inject_result` 仅作为标签，两者都不会进入特征。`01` 表示 0→1，编码为 1；`10` 表示 1→0，编码为 0。`instID` 是数据中的注入指令编号，不等于 G-SEPM 的每线程动态指令总数。

输出位于 `results/classical_preprocessing/`。每个程序都有 `preprocessor.joblib`、`feature_manifest.json` 和 `audit.json`，根目录的 `summary.json` 汇总行数、特征数和验证集未见指令地址数。后续树模型调用 `transform(features)` 使用未缩放的数值列，SVM 调用 `transform(features, scaled_numeric=True)` 使用训练集拟合的数值缩放。特征矩阵在训练时转换，不在此步重复保存。最终测试集此时不读取、不调参。

这组特征是基于现有注入记录的经典基线，受 G-SEPM 启发；尚未包含论文的指令类型、错误传播切片或共享内存特征，因此不能称为完整复现。

### 指令 opcode 特征的独立版本

`pc_extraction.txt` 的完整内核名和指令偏移可对应到训练、验证记录中的全部 420,000 行。下列命令先核验映射，再生成带有 opcode 和 opcode family 的独立预处理器：

```powershell
uv run --locked python scripts/audit_instruction_mapping.py
uv run --locked python scripts/prepare_opcode_features.py --program all
```

结果在 `results/instruction_mapping_audit.json` 和 `results/classical_preprocessing_opcode_v2/`。这个独立目录只保存用训练输入拟合的预处理器，本身不含训练后的分类器。随后第 3—4 周的 `scripts/run_feature_robustness.py` 在输入 1—12 的四折及输入 13—15 上，独立训练并比较了 v1、v1+opcode 和去静态位置编码三组特征，结果见 `results/robustness_opcode/`；它没有更新原来的冻结 v1 模型，也没有读取 16—30 的最终测试标签。这里的 opcode 是反汇编助记符，不包含错误传播切片，因此仍不是完整 G-SEPM 特征集。字段口径详见 `notes/data_dictionary.md`。

### 输入敏感性分析

```powershell
uv run --locked python scripts/analyze_input_sensitivity.py
```

脚本只分析输入 1～15，统计每个输入的三类结果，并在所有输入都出现且每个输入至少有 10 次注入的静态位置上，计算统一位置权重后的占比、多数标签一致性和熵。输出在 `results/input_sensitivity/`，通俗解读及三个案例已写入原汇报文件 `notes/week1_report.md`。同位置不是同一次故障试验，不能从这些结果单独推断输入因果作用。

## 经典分类器训练与验证

先运行上述预处理，再在项目根目录执行：

```powershell
uv run --locked python scripts/train_classical_baselines.py --program 2mm
```

参数也可改成 `--program all`，分别训练 11 个程序。脚本使用同一程序的输入 1—12 训练线性 SVM、决策树、随机森林和 AdaBoost；SVM 使用缩放数值特征，其余模型使用原始数值特征。四组参数预先固定，随机种子为 42。每个模型在输入 13—15 上计算 pooled Macro-F1、准确率、三类召回率和混淆矩阵，并单独报告每个输入的指标。按 pooled Macro-F1 选择一个模型；分数相同时按脚本中的模型顺序决定。最终测试集不参与此步骤。

查看 `results/classical_baselines/2mm/validation_metrics.csv` 比较四个模型，查看 `per_input_metrics.csv` 分析 13—15 号输入，查看 `validation_metrics.json` 获取完整混淆矩阵和参数。`selected_model.joblib` 保存选中的分类器及对应预处理器，供后续冻结测试使用。`validation_predictions.csv` 保留每条验证记录的真实标签和四个预测标签。训练仍只使用 CPU 上的 scikit-learn，不需要 PyTorch 或 GPU。

训练脚本在每个模型完成后，将模型和验证预测保存到 `results/classical_baselines/{program}/checkpoints/`。同一命令中断后重新运行，会核对数据文件、预处理器、模型参数和 scikit-learn 版本；匹配的模型显示 `restored` 并跳过训练，正在训练时被打断的模型重新训练。`run_state.json` 的 `status=complete` 表示该程序四个模型和汇总结果都已写完。旧检查点与当前配置不匹配时会重新训练，因此重新生成预处理器或改动参数不会误用旧模型。

## 验证诊断与最终测试

完成全部 11 个程序的训练后，先生成验证诊断和冻结清单，再评估未见输入：

```powershell
uv run --locked python scripts/freeze_classical_baselines.py
uv run --locked python scripts/evaluate_frozen_baselines.py
```

前一条命令只使用验证预测，输出 `results/classical_baselines/validation_diagnostics.csv` 和 `frozen_manifest.json`。诊断列出各输入三类样本数及误判去向；缺少某一真实类别的输入要结合样本数解读其三分类 Macro-F1。冻结清单记录所选模型、预处理器、划分和验证报告的哈希，不改变模型或参数。

后一条命令核对冻结文件后，按 50,000 行一批处理 `datasets/splits/{program}/test.csv` 的输入 16—30。结果位于 `results/classical_test/`：`summary.json` 对照 11 个程序的验证与测试 Macro-F1，每个程序的 `test_metrics.json` 和 `per_input_metrics.csv` 记录总体、逐输入指标、样本数与三分类混淆矩阵。已完成且哈希一致的结果会直接复用；中断后只需重新运行相同命令。测试文件中 `fip_tp` 的 `1` 与训练文件中的 `01` 都表示 0→1 翻转，按同一特征编码。

## 数据来源与解释边界

### 第 3—4 周：输入分组稳健性与动态行为

在现有 11 个程序上运行独立的经典特征对照和无故障动态计数分析：

```powershell
.\.venv\Scripts\python.exe scripts/run_feature_robustness.py --program all
.\.venv\Scripts\python.exe scripts/analyze_dynamic_inputs.py
```

第一条命令在训练输入 1—12 上做四折按输入分组验证（每折留出三个输入），并用全部训练输入拟合后在 13—15 上确认。四种原有分类器均比较 v1、v1+opcode、去静态位置编码但保留 opcode 三组特征。每折单独拟合编码器和缩放器；结果及可续跑的逐模型记录在 `results/robustness_opcode/`。其中 `historical_v1_audit.json` 核对新实验的 v1 验证结果与既有同参数基线一致。原冻结模型及其测试报告不被更新。

第二条命令只分析 1—15 号输入的公开无故障动态指令计数，输出逐输入总数、逐内核执行量、非零静态指令位置覆盖率、输入对覆盖集合及描述性关联到 `results/dynamic_input_analysis/`。它将内核列保留为未经证实的原始值，不把它直接称为内核调用次数；非零位置覆盖率也不是真实控制流路径覆盖率。三篇文献阅读记录和本阶段结论在 `notes/`。两条命令均不读取 16—30 号输入的最终测试标签。

来源：https://github.com/Yflyfly/Sera-DI 。下载入口及标签含义来自作者 README；0=Masked、1=SDC、2=DUE。本项目保留原始标签，不沿用上游对 lud 的 2→0 特例转换。

故障注入分布取决于采样方式，不等于真实硬件自然故障率。Wilson 区间暂按独立伯努利试验计算；若存在重复或相关注入，区间可能偏窄。跨输入总体分布差异不能直接归因为输入，还需控制指令、翻转位和采样差异。当前统计并非预测模型性能。

公开数据与代码仍分别遵循原作者的使用条件；本地下载不代表获得重新分发授权。
