# A组四个real版本执行指南

实现版本：global_initial_v1。这里只支持wd_real、wh_real、td_real、th_real，不启动mean、消融、其他组或最终测试。四配置×11程序×种子42/43/44=132次图训练；T另有三个种子的静态语义预训练。实现交付时完成Windows合成测试与依赖解析，之后的真实训练状态见下段；Linux x86_64已纳入锁文件，尚未实测Linux GPU。

训练进度更新：2026-12-13，132次图训练和3次语义预训练均已在Windows/RTX4050完成，并通过只读复核。结果与解释见[A组分析](../notes/reports/semantic_message_real_results_2026-12-13.md)；本页命令保留作复现指南。以下“代码交付期间未运行”指实现交付当时，不代表当前训练未完成。Linux GPU仍未实测。

论文对齐边界：参见[任务书与IASCM差异清单](../notes/reports/taskbook_and_iascm_gap_2026-12-13.md)。当前T不是预训练RoBERTa，H的图宽度/层数、关系ReLU顺序、图方向、故障编码与训练政策也未全部对齐论文或公开代码；不能把本轮成绩当作严格IASCM复现分数。

## 模型与数据身份

| 版本 | 语义 | 模型与输入 |
| --- | --- | --- |
| wd_real | 原70维Word2Vec | 原D：局部计数/执行标志，初始乘法门控 |
| td_real | 新70维冻结Transformer缓存 | 原D，其余同wd_real |
| wh_real | 原70维Word2Vec | H：完整程序归一化计数，初始拼接投影 |
| th_real | 新70维冻结Transformer缓存 | H，其余同wh_real |

每程序独立建模。H按固定节点顺序读取所有N个计数，使用F'=WE[f;C(x)]和h0=W0[s;F']，WE宽m+N，W0输出128；没有初始门控、故障标记或初始化ReLU。之后两层四头的Q/K/V只由隐藏状态计算，Q跨关系共享，K/V按CFG/RDG区分；保持每关系ReLU/dropout、逐层融合、残差和节点LayerNorm。它是IASCM启发的改编，不是完整论文复现。即使用两跳子图，输入画像仍是完整N维。

D/H比较同时改变输入范围、初始化与消息机制，只能解释为整体方案差异。输入1—12训练、13—15开发验证，排除lud；不读取16—30标签。Accuracy主要展示，Macro-F1选轮，完整报告分类别指标及SDC取舍。没有mean，不估计动态贡献增量。

T采用4层hidden128、4头、FFN512、dropout0.1、长度32、padding mask，非padding均值池化和共享128→70投影。仅使用已有程序静态代码，规范化序列去重；先30轮MLM再30轮双dropout视图对比学习，不根据故障验证标签选语义检查点。MLM使用15%普通token、每条至少一个、80/10/10替换；词表头也训练共享70维投影。NT-Xent使用全部2B视图、去自身、另一视图为正例，温度0.1。AdamW lr3e-4、weight decay0.01、batch128、clip1.0，阶段切换重建优化器。图种子绑定同号语义缓存。

## 1. 数据与环境准备

从项目根目录执行。每台机器只使用根目录.venv，不复制Windows虚拟环境到Linux。项目保持原直接依赖版本，不需要Transformers/PyG，也不下载外部预训练模型。依赖锁已扩展为Windows AMD64、Linux x86_64，Linux新增CUDA运行库和Triton属于PyTorch的传递依赖。

依赖安装由用户手动执行；下列命令可能下载较大PyTorch/CUDA文件：

```bash
uv sync --locked
uv run --no-sync python main.py doctor --cuda
uv run --no-sync python main.py test
```

doctor --cuda除查询设备外会实际执行小型矩阵和索引归约，检查当前PyTorch/CUDA构建是否能在目标GPU运行。版本固定不代表兼容所有新GPU；失败时保留错误，重新评估统一依赖版本后更新锁，不能仅用pip临时覆盖版本。不要并行执行环境同步和实验。

服务器应携带公开数据、冻结划分及原results/graph_preparation，包括word_vectors.npz和各程序data.npz/nodes.json/audit.json。数据/划分可按[完整复现指南](reproducibility.md)校验恢复；不要为服务器W基线重新训练Word2Vec或覆盖原图。完整结果包由main.py package生成，公开数据另行获取。只有git源码不包含被忽略的数据和.pt权重。

本机PowerShell也可将uv run --no-sync python替换为.\.venv\Scripts\python.exe；Linux使用./.venv/bin/python。所有科学计算仍经过main.py。

## 2. 显式准备语义缓存

以下是用户执行顺序，代码交付期间不会自动运行。

```bash
uv run --no-sync python main.py task semantic-encoder --stage check --device cuda
uv run --no-sync python main.py task semantic-encoder --stage smoke --device cuda
uv run --no-sync python main.py task semantic-encoder --stage train --device cuda
```

check只做固定批前后向，不创建优化器、不更新参数；smoke为种子42、每阶段1轮、每轮最多2批，写入独立目录，不能供正式图训练使用。正式train默认三个种子、每阶段30轮，结束后自动生成冻结缓存，不启动图训练。可用--seed 42只运行一个种子；随后图训练也加--seed 42，或先准备完全部三个缓存再运行默认正式矩阵。

语义阶段的AdamW和图分类阶段的Adam是两个不同目标的训练过程；未复制图训练循环。语义按提交轮次保存双槽检查点和原子提交标记，恢复时还原优化器与Torch/CUDA随机状态。损坏的已提交检查点会拒绝恢复，未提交的新槽不会破坏上一完整轮。

## 3. 图模型检查、冒烟与正式训练

```bash
uv run --no-sync python main.py run semantic-message --stage check --program all --device cuda
uv run --no-sync python main.py run semantic-message --stage smoke --device cuda
```

默认阶段为check；check默认种子42。smoke默认2mm/nw、种子42、两轮、每输入前32条，独立于正式结果。T缓存缺失/损坏会报错，不自动预训练。选择全部版本时，先检查所有需要的正式T缓存，再进行任何图训练。

```bash
uv run --no-sync python main.py run semantic-message --variant wd_real --stage train --program all --device cuda
uv run --no-sync python main.py run semantic-message --variant wh_real --stage train --program all --device cuda
uv run --no-sync python main.py run semantic-message --variant td_real --stage train --program all --device cuda
uv run --no-sync python main.py run semantic-message --variant th_real --stage train --program all --device cuda
```

每条正式命令默认33次运行。统一hidden128、两层、4头、dropout0.2、Adam lr0.001、有效batch64、最多30轮、patience5、训练类别权重N/(3Nc)、Macro-F1选轮。只加载当前输入自己的无故障画像；不以输入编号作为模型特征。四个版本从头初始化，不继承其他版本训练权重。

可添加--seed 42分批执行；--device cuda:1指定其他GPU。需要降显存时添加--micro-batch 16，四版本使用相同初始设置，有效batch仍为64；OOM自动下降的实际微批量保存在日志中。不同GPU/配置/精度可能改变来源身份，不能冒充同一次续跑。这里默认FP32，未加入AMP或分布式训练；多GPU可分配独立程序/种子运行。

同来源重复命令会续跑或复用完成结果。来源变化拒绝混用；保留旧目录，给所有命令指定同一个新的--output-root。默认根目录为results/candidates/semantic_message/real_global_init_v1/。

## 4. 核验与结果解释

```bash
uv run --no-sync python main.py analyze semantic-message --program all
uv run --no-sync python main.py audit --metrics
```

analyze检查四个版本和三个种子，不要求mean；未完成返回退出码2，损坏/不匹配写invalid审计并报错。输出主指标、三类precision/recall/F1、混淆矩阵、Brier、15等宽桶ECE、预测/实测结果比例、效率和配对区间。

固定比较为wh-wd、td-wd、th-wd、th-td、th-wh及(th-td)-(wh-wd)。先在程序—输入内平均三个种子，再重采样程序和程序内输入，10000次、种子20261206。区间是探索性开发验证，不能用故障行数或种子数冒充独立输入数。动态贡献增量标记not_evaluated；四个real结果不能据此声称动态信息独立贡献已提高。

主结果在report.md和summary/：seed_metrics.csv、program_metrics.csv、model_means.csv、per_input.json、paired_input_deltas.csv、comparisons.json；逐运行metrics.json保留完整混淆矩阵。当前维护audit/doctor报告写results/current/verification/，保留旧results/verification不覆盖。统一audit重算已保存图候选指标、校验原源码快照，包含本轮已经完成的图运行；独立语义缓存也校验产物与来源。

默认目录结构：

```text
real_global_init_v1/
  semantic/formal/seed_42/     encoder.pt、corpus.json、embeddings.npz、epochs.json、metrics.json
  semantic/smoke/seed_42/      仅预训练冒烟，不能用于正式图训练
  check_runs/                 图检查，无参数更新
  smoke/                     图冒烟
  wd_real/<program>/seed_42/   检查点、日志、预测与指标
  wh_real/... td_real/... th_real/...
  summary/ audit.json report.md
```

源码、配置、环境、节点顺序、完整画像和语义缓存哈希进入身份。旧候选按其保存快照和特征缓存核验，不把旧签名改成新代码签名。交付使用main.py package，显式包含权重与缓存；本轮没有新增图模型最终测试入口，不执行16—30评估。
