# 数据字典与标签口径（2026-11-28）

## 一条记录是什么

公开 CSV 的一行表示一次故障注入试验：在某个程序、输入、GPU 内核和执行位置翻转寄存器中的一位，然后记录运行结果。同一程序和同一输入会有许多行，因此会同时出现 Masked、SDC、DUE。本项目主实验使用 11 个程序，名单和输入划分见 `config/input_split.json`。

训练输入为 1～12，验证输入为 13～15，均来自原始 `dataset_train.csv`；最终测试输入为 16～30，来自 `dataset_test_cleaned.csv`。`dataset_val_cleaned.csv` 不用于主实验。本文的 RQ1 统计只读取已固定的训练和验证副本，不读取最终测试标签。源文件保留原状，筛选后的副本放在 `datasets/splits/{program}/`。

## 故障试验 CSV 字段

| 字段 | 已核验的含义 | 本项目如何使用 | 仍需注意 |
| --- | --- | --- | --- |
| `input` | 如 `2mm_12`，标识程序的一种输入配置 | 按输入分组划分；RQ1 比较组 | 编号不是数据大小或难度；经典模型不把编号作为特征 |
| `kernel_name` | 注入所在 CUDA 内核的完整名称 | 与 `pcOffset` 一起定位静态指令 | 同名内核可多次调用 |
| `kernel_index` | 内核调用序号 | 经典模型数值特征 | 不等同于指令类型 |
| `pcOffset` | 内核中的程序计数器偏移，如 `0x470` | 与完整内核名组成静态位置；查反汇编 opcode | 单独一个偏移不足以跨内核定位 |
| `instID` | 作者 README 称为内核中的指令 ID | 经典模型数值特征 | 精确计数口径尚未由原始注入日志验证；不称为 G-SEPM 的每线程动态指令总数 |
| `regNo` | 注入目标寄存器编号 | 经典模型数值特征；RQ1 较严格的匹配条件 | 同编号在不同线程或时刻不是同一个值 |
| `fip_pos` | 被翻转的位，公开说明范围 0～31 | 数值特征；RQ1 匹配条件 | 只标明位位置，不说明该位原来的具体数据值 |
| `fip_tp` | 翻转方向，训练文件常见 `01`、`10`；部分清洗文件将 `01` 写作 `1` | `01`/`1` 编码为 0→1，`10` 编码为 1→0 | 读取时保留字符串，避免丢失前导零 |
| `blockID` | CUDA 线程块 ID | 经典模型数值特征 | 不能单靠编号断定各输入执行路径相同 |
| `blockTID` | 块内线程 ID | 经典模型数值特征 | 不能单靠编号断定注入发生在同一时刻 |
| `inject_result` | 作者给出的结果标签：`0` Masked、`1` SDC、`2` DUE | 只作预测目标和统计结果 | 不进入特征；原始输出、超时阈值和逐次运行日志未公开，无法逐条独立复核 |

Masked 指错误未影响预定输出；SDC 指运行结束但输出错误；DUE 指运行未能正常给出结果。这三个名称沿用作者 README。本项目不重新映射标签。**`lud` 整个程序暂时排除**：作者确认其发布数据有误，旧代码中的特殊 `2→0` 转换不再适用。排除理由和重新纳入条件见 `config/data_exclusions.json`。不能把 `lud` 的旧标签用于三分类结论。

## 辅助文件和可用性

| 文件 | 含义 | 本次核验结果 |
| --- | --- | --- |
| `pc_extraction.txt` | 按内核列出静态偏移和 SASS 反汇编指令 | 用“完整内核名＋标准化偏移”匹配；11 个程序的训练和验证共 420,000 行全部匹配。可可靠提取 opcode（如 `FFMA`、`LDG.E.SYS`）及句点前的 opcode family（如 `LDG`）。核验见 `results/instruction_mapping_audit.json` |
| `inputs_di_count.csv` | 每个输入的无故障动态指令执行计数，既有内核列也有静态位置列 | 第 3—4 周用于描述分析，第 5—6 周取输入 1—15 的静态位置列，经逐输入 min-max 和非零标记形成门控信号，加入输入感知图模型；经典分类器不使用这些计数。内核列生成定义未核实，未作为调用次数特征；非零位置集合不是实际分支路径 |
| `node_mapping.json` | 作者的静态内核、基本块、指令节点索引 | 保留为来源材料。新图模型按完整内核名与标准化偏移重新编号，节点表见 `results/graph_preparation/{program}/nodes.json`，不假定公开索引与全部反汇编/计数行顺序一致 |
| `instr_embeddings.npy` 等 | 作者提供的指令嵌入 | 生成来源尚未充分核实，新图模型未采用；改用本项目完整静态 SASS 语料训练的 70 维 Word2Vec，并平均池化为节点语义向量 |
| `encode_setting.json` | 作者编码字段时的上限 | 与模型特征不同；不能据此恢复原始运行日志 |

`pc_extraction.txt` 每条指令末尾还有一个数字，本项目未找到充分证据确认它的语义，因此**没有把它当作指令类型**。新版预处理仅从反汇编文本提取 opcode。反汇编版本可能随 CUDA 编译环境变化；这些特征适用于当前公开数据版本，不保证可直接移植到重新编译的二进制。

## 经典特征的两个版本

- **v1，已冻结并完成最终测试：**内核名和静态位置独热编码；`kernel_index`、`instID`、`regNo`、`fip_pos`、翻转方向、`blockID`、`blockTID` 作为数值特征。预处理器仅由训练输入拟合，保存在 `results/classical_preprocessing/`。
- **opcode_v2 预处理器：**在 v1 的基础上加入 opcode 和 opcode family 两列独热编码，11 个程序均只用训练输入拟合，保存在 `results/classical_preprocessing_opcode_v2/`；这个目录本身没有训练后的分类器。
- **第 3—4 周特征对照，已训练和验证：**历史 `run_feature_robustness` 实验（现入口 `main.py task robustness`） 在输入 1—12 内做四折，并在输入 13—15 上验证 v1、v1+opcode、去静态位置编码但保留 opcode 三组特征。每折重新拟合预处理与四类分类器，结果在 `results/robustness_opcode/`；没有更新冻结 v1，也没有对新特征组使用 16—30 最终测试标签。具体结论见 `notes/reports/week3_4_report.md`。
- **仍缺失：**G-SEPM 使用的错误传播切片、共享内存相关统计等无法从当前 11 列故障 CSV 直接核验。当前经典版本都不称为完整 G-SEPM 复现。第 5—6 周的输入感知图模型使用动态计数，不能因此称为补齐了 G-SEPM 的传播特征。

## 可复现命令

以下命令在当前统一环境下生成新的核验/分析结果（`results/current/`），不替代历史逐版本回放；历史复现见 `docs/reproducibility.md`。在项目根目录运行：

~~~powershell
.\.venv\Scripts\python.exe main.py task instruction-audit
.\.venv\Scripts\python.exe main.py task prepare-opcode --program all
.\.venv\Scripts\python.exe main.py task sensitivity
.\.venv\Scripts\python.exe main.py task robustness --program all
.\.venv\Scripts\python.exe main.py task dynamic-analysis
~~~

原始数据和已冻结测试模型不会被这些命令修改。来源依据为 上游[Sera-DI readme](https://github.com/Yflyfly/Sera-DI/blob/d33765dd017f1320f13524e452f167b0e01816ea/readme.md)、其公开数据生成代码、实际 CSV 和本项目的审计结果。未获得的原始故障注入日志、程序输出校验、超时阈值、运行 ID 和编译器版本均标为未知。
