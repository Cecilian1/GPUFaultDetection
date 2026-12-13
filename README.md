# GPUFaultDetection

面向多输入GPU程序的软错误结果预测研究。使用公开Sera-DI数据，预测Masked、SDC、DUE；当前结果主要是输入留出的开发验证，不是论文原始分数的直接复现。

## 安装与首次检查

目前运行验证Windows、Python 3.12、NVIDIA CUDA；依赖锁同时覆盖Linux x86_64，尚未实测Linux GPU。项目只使用根目录`.venv`，依赖统一在`pyproject.toml`与`uv.lock`。环境安装/更新由用户手动执行。

```powershell
uv sync --locked
.\.venv\Scripts\python.exe main.py doctor --cuda
.\.venv\Scripts\python.exe main.py test
```

CPU可去掉doctor的`--cuda`，实验选择`--device cpu`。PyTorch首次下载较大。无需激活环境，所有命令从项目根目录执行。

## 数据与已有结果

从[Sera-DI上游](https://github.com/Yflyfly/Sera-DI)提供的[数据链接](https://drive.google.com/file/d/1ar3go8fFTCCM8Q9HqIi4fuheWef4yNcL/view)取得`Sera-DI.zip`，导入时自动校验冻结哈希。

```powershell
.\.venv\Scripts\python.exe main.py data import --archive "D:\downloads\Sera-DI.zip"
.\.venv\Scripts\python.exe main.py data split --allow-final-test
.\.venv\Scripts\python.exe main.py prepare
.\.venv\Scripts\python.exe main.py audit --metrics
```

已存在的数据、划分和图只做校验；prepare不会重训已有Word2Vec。输入1—12训练、13—15开发验证、16—30最终测试，排除lud。首次split的显式参数仅允许生成冻结测试文件，不进行测试选模。早期经典实验曾查看16—30，后续候选不能根据它们调参。

| 实验 | 状态 | 位置 |
| --- | --- | --- |
| 经典基线、冻结测试、四折特征对照 | 已完成历史结果 | `results/classical_*`、`results/robustness_opcode/` |
| S/D | 66次完成 | `results/static_dual_flow/`、`results/input_aware_dual_flow/` |
| 全程序画像G/M | 66次完成 | `results/global_count_comparison/` |
| 第7周模块消融 | 165次完成 | `results/module_ablations/` |
| 画像交换诊断 | 33个D模型×四条件完成 | `results/profile_diagnostics/` |
| 执行规模scale | 66/66次完成并核验 | `results/candidates/scale/` |
| 传播统计propagation | 66/66次完成并核验 | `results/candidates/propagation/` |
| RDG方向rdg-direction | 99/99次完成并核验 | `results/candidates/rdg_direction/` |
| 类别与位instruction-bit | 66/66次完成并核验 | `results/candidates/instruction_bit/` |
| 完整组合combined | 待开展，共132次 | `results/candidates/combined/` |
| A组四个real语义/消息组合 | 132/132次完成并只读核验，三个语义种子完成 | `results/candidates/semantic_message/real_global_init_v1/` |

A组本轮只运行`wd_real/wh_real/td_real/th_real`。D保持原局部两通道及初始门控；H改用完整程序归一化计数与故障上下文拼接投影，只在初始化接入，后续Q/K/V只读隐藏状态。T为4层静态Transformer，经MLM和对比学习后缓存70维向量。执行顺序、用户手动同步依赖、语义预训练、四条正式训练及核验命令见[A组执行指南](docs/semantic-message.md)。代码交付未执行真实check/smoke/train；本轮不实现mean、消融或最终测试，不能估计动态贡献增量。

2026-12-13训练后分析：四组中W-D六项主要分类指标均值最高；W-H/T-H总体Accuracy接近W-D，但Macro-F1、BA和SDC指标退步，atax收益与nw等程序损失相抵。T-D相对W-D在11程序Accuracy均下降，配对差−0.574个百分点，探索性95%区间[−0.841, −0.299]。完整结果、语义缓存尺度诊断和解释边界见[A组结果分析](notes/reports/semantic_message_real_results_2026-12-13.md)。本次只分析，没有重训或读取最终测试标签。

当前方法对任务书的完成边界、与IASCM语义底座/图算子/故障编码/训练政策及评估设置的差异见[任务书与论文差距核对](notes/reports/taskbook_and_iascm_gap_2026-12-13.md)。H已包含全局画像初始注入，不能继续用旧D的局部门控差异概括H；尺度差异尚不能解释全部指标差距。

轻量Transformer替换指令语义编码的规模和收益边界见[可行性评估](notes/reference/transformer_encoder_feasibility.md)。该方向尚未实现或训练，不计入已完成配置和429次候选计划。

全部已完成配置的六项分类指标、四折结果和效率见[模型指标总表](notes/reports/model_inventory_2026-12-10.md)，开发验证与历史冻结测试分别列示。

轻量动态特征、节点拼接和小型Transformer的结论边界与复杂度评估见[专题分析](notes/reports/fusion_transformer_assessment_2026-12-12.md)，该专题未训练新模型。

IASCM论文公式与公开代码的动态注入差异、当前D的间接注意力条件化及逐层调制的待验证方案见[机制核对](notes/reports/iascm_dynamic_injection_assessment_2026-12-12.md)。论文及公开代码默认图层数为1，逐层重复注入的收益尚未在本项目验证。

以真实/训练平均画像匹配对照检验动态贡献、再分别验证条件消息和语义协同的下一轮设计见[动态贡献路线](notes/reports/iascm_dynamic_contribution_roadmap_2026-12-12.md)，该路线尚未实现或训练，不替代原429次计划。

依据任务书补全的[语义与条件消息研究方案](notes/reports/semantic_message_feasibility_and_cost_2026-12-13.md)保留264/891/1683次后续研究设计及原测速附录；本次实现范围缩为其A组四个real版本，并将H更新为全局画像初始注入。后续mean/桥接/消融/覆盖实验仍未实现或训练，不计入旧429次计划。原完整组合132次保留。论文数值与实现差异见[论文差距说明](notes/reports/paper_gap_and_next_step_recommendation.md)。

四项独立候选均已核验，主对照尚无稳定Accuracy改善证据。新增特征使用、覆盖、程序差异与解释边界见[综合原因分析](notes/reports/independent_candidates_cause_analysis.md)；冻结模型置零属于依赖性诊断，不替代从头训练的正式对照。

整理前`results/candidate_*`仅为旧源码下的准备和check，保留作历史证据，不能算候选正式训练。新输出统一位于`results/candidates/`，支持任务的新输出位于`results/current/`；历史目录不覆盖。

## 接下来运行候选

统一入口`main.py`，不再使用五个独立启动脚本。先完成一个方法的检查、冒烟、正式训练与结果核验，再运行下一项。

```powershell
.\.venv\Scripts\python.exe main.py run scale --stage check --program all --device cuda
.\.venv\Scripts\python.exe main.py run scale --stage smoke --device cuda
.\.venv\Scripts\python.exe main.py run scale --stage train --program all --device cuda
.\.venv\Scripts\python.exe main.py analyze scale --program all
```

| 方法名 | 内容 | 正式次数 |
| --- | --- | ---: |
| `scale` | 执行规模：零标量/真实标量 | 66 |
| `propagation` | 静态下游六维统计：零/真实 | 66 |
| `rdg-direction` | 原向/反向/双向RDG | 99 |
| `instruction-bit` | 类别及类别×翻转位：零/真实 | 66 |
| `combined` | 三特征整体组合和三个方向，含同结构零对照 | 132 |

其余方法只替换`scale`。默认阶段是check，不训练；smoke默认2mm/nw、种子42、两轮、每输入前32条。正式默认三个种子42/43/44；`--seed`可分批启动，`--micro-batch`可降显存占用。相同命令续跑，来源变化拒绝混用旧结果。不会自动串联正式训练。

规格与比较关系见[候选说明](docs/candidates.md)。报告优先展示Accuracy差，保持Macro-F1选轮，并报告SDC漏报等取舍。结果不能保证提高，负向实验同样保留。

## 项目结构与维护

```text
main.py                   唯一公开入口
config/                   固定数据划分、排除规则、唯一候选配置
gpufault/                 按职责分包
  data/ models/           特征、图、骨干与候选注册
  training/ evaluation/   训练、续跑、保存预测与查验
  analysis/               数据描述分析
notes/                    文献、报告、数据参考、历史计划
reproducibility/          数据/结果清单、旧源码及依赖存档
tests/                    当前合成与协议测试
docs/                     完整复现、候选规格和代码规则
results/                  历史证据与新的独立实验输出
```

新增代码规则写入[AGENTS.md](AGENTS.md)，实现路径见[架构说明](docs/architecture.md)。核心规则是一个环境、一个入口、共用训练引擎，新增方法不再复制`run_*.py`。笔记入口是[notes/README.md](notes/README.md)。

## 他人完整复现与交付

Git仓库只保存代码、配置、依赖锁、测试、文档和复现所需的源码存档。`results/`、数据、模型权重、环境、IDE配置和临时文件留在本地，不随代码提交。查看文档中的结果文件链接需要另行取得完整交付包。

[完整复现指南](docs/reproducibility.md)包含数据校验、全部历史训练顺序、版本回放和新候选流程。历史源码存档有82份文件；其88个合成测试可独立解压回放。旧经典实验的依赖版本与当前锁不同，精确回放时显式切换同一个`.venv`中的版本，结束后恢复current；日常无需切换，也没有第二个虚拟环境。

```powershell
.\.venv\Scripts\python.exe main.py package --out release/GPUFaultDetection-full.zip
```

交付包显式包含被git忽略的`.pt`检查点、joblib、概率、配置、报告和源码存档，并生成逐文件及ZIP哈希。数据和论文PDF按原来源另行获取。只发git源码可以重训，但不能核验未交付的历史模型；完整证据交付请使用上述打包命令。

GPU浮点归约可能使重新训练的结果有差异，不能承诺跨硬件位级一致。原始GPU故障注入过程还受公开数据未提供的运行日志等限制；可复现范围和已知限制详见复现指南。
