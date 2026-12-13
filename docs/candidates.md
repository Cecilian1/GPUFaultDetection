# 候选实验固定规格

本页原五阶段429次的比较保持不变。新增独立的[A组四个real语义/消息组合](semantic-message.md)已实现统一入口与合成测试，11程序×3种子×4版本=132次，尚未正式训练；H采用global_initial_v1，完整程序计数与故障上下文仅在初始化拼接投影，后续仅由隐藏状态计算Q/K/V。D保留局部两通道门控。本次不注册mean或消融，D/H只能作整体建模方案比较。后文264/891/1683次为更早的后续研究设计，本轮实现与执行以此说明和执行指南为准。

五阶段共享原D、同一Word2Vec、图解析、原门控融合与训练参数；每项从头训练，不继承上一项权重。11程序、种子42/43/44。1—12训练、13—15验证，排除lud，16—30不用于开发。

| 方法名 | 版本 | 唯一改动 | 正式次数 |
| --- | --- | --- | ---: |
| scale | zero_scale、real_scale | 新增执行规模标量 | 66 |
| propagation | zero_propagation、real_propagation | 新增六维静态下游统计 | 66 |
| rdg-direction | original、reversed、bidirectional | 仅RDG消息方向 | 99 |
| instruction-bit | zero_encoding、real_encoding | 10维类别+320维类别与位联合编码 | 66 |
| combined | combined_control、combined_original、combined_reversed、combined_bidirectional | 三块特征整体启用及三个方向 | 132 |

执行规模=`log1p(当前输入所有静态位置原始执行次数之和)`，训练12输入等权拟合缩放，标准差0按1。未使用含义不明的内核级列。

传播统计从原RDG求故障节点全部下游可达节点，排除自身，循环去重。依次为节点数、LDG数、STG数、LDS数、STS数、定义谓词寄存器节点数；log1p后仅由训练故障记录对应节点拟合。访存按基础opcode精确匹配，混合/未知列审计。这是静态可达近似，不是真实错误轨迹。

方向只改变RDG；CFG不变，反向/双向边去重，所有版本重新计算完整两跳入邻域，自环统一。组合的传播统计始终由原始RDG计算。

类别编码保留原Word2Vec和数值fip_pos；联合编码用原始位编号0—31。330维新增块不推测所有寄存器是浮点，也不划分符号/指数/尾数。

| 类别 | 基础opcode |
| --- | --- |
| 整数 | IADD3、IMAD、IABS |
| 浮点 | FFMA、FMUL、FADD、DFMA、DADD、DMUL、MUFU |
| 比较选择 | ISETP、FSETP、DSETP、FCHK、SEL、FSEL |
| 逻辑移位 | LOP3、PLOP3、SHF、PRMT |
| 移动转换 | MOV、BMOV、S2R、CS2R、P2R、SHFL、F2F、I2F、F2I |
| 全局访存 | LDG、STG |
| 共享访存 | LDS、STS |
| 控制同步 | BRA、BAR、BSSY、BSYNC、EXIT、RET、BREAK、CALL |
| 地址 | LEA |
| 其他 | NOP及未列出opcode，记录审计 |

每个新特征块经独立零初始化投影加到初始表示。零/真通道结构、参数形状和骨干随机初始化匹配。原模型训练设定：hidden128、两层、四头、dropout0.2、Adam lr0.001、有效batch64、最多30轮、Macro-F1选轮、patience5；见`config/experiments.json`。

固定比较为每项真实减零通道、方向反向/双向减原向；组合三个方向均比较combined_control，反向/双向另比较combined_original。历史D和简单节点拼接为补充参照，不代替同结构对照。组合同时对照相应单项，不只展示最优方向。

Accuracy、Macro-F1、balanced accuracy、SDC precision/recall/F1、混淆矩阵和效率同时保存。bootstrap先平均程序—输入的三个种子，再分层有放回抽样程序和程序内输入，10000次、种子20261206，报告Accuracy差95%区间；不把种子当作独立输入。允许“支持改善”“存在取舍”“无明确改善”“核验失败”，保留负向结果。冻结后的最终测试仍待后续独立开展。

## 已核验进度

2026-12-10：scale、propagation、instruction-bit各66/66次，RDG方向99/99次通过核验；四项独立实验297/297次完成，全部阶段进度297/429次，剩完整组合132次。所有主对照的Accuracy差区间均跨零。instruction-bit相对自身零通道Accuracy+0.372个百分点、SDC recall−0.071个百分点；相对历史D的Accuracy区间为正，但不能将全部差值归因于编码块。各项分析见[scale](../results/candidates/scale/report.md)、[propagation](../notes/reports/propagation_candidate_report.md)、[RDG方向](../notes/reports/rdg_direction_candidate_report.md)、[类别与翻转位](../notes/reports/instruction_bit_candidate_report.md)。下一步按原计划完整比较组合的四个版本，不只选择单项最优方向，不临时更改比较关系。

## 四项收益有限的解释范围

2026-12-10补充检查显示，三类新增特征99个真实检查点的投影权重均非零；种子42的33模型中，将新增块置零后平均有7.621%（scale）、14.667%（propagation）、18.195%（instruction-bit）的预测改变。该事后诊断证明这些模型会依赖新增块，不能作为相对重新训练零通道控制的增益。opcode映射完整、验证类别×位组合均在训练出现；粗特征的信息增量、现有观测缺口、跨程序取舍、融合与优化适配仍应区分事实和假设。详细证据见[综合原因分析](../notes/reports/independent_candidates_cause_analysis.md)。不改现有训练、选轮与比较口径，不读取最终测试标签。

## 全部模型指标索引

截至2026-12-10，12项经典特征配置、9项历史图配置、9项候选/对照共30项开发验证配置，完整分类指标、四折稳健性和效率见[指标总表](../notes/reports/model_inventory_2026-12-10.md)。零通道和原向重训是对照，不是新的独立算法；不将16—30历史冻结测试与13—15开发验证混排。

## 论文核对后的优先级建议（未执行）

2026-12-10核对IASCM表IV及式7—13后，建议先做小规模单变量对照，检验D的动态调制范围；132次完整组合仍保留作整体效果验证。单项区间跨零不能推导组合无效。该建议尚未实施，不改变旧模型、原配置和比较关系，详细依据见[论文差距与下一步建议](../notes/reports/paper_gap_and_next_step_recommendation.md)。

## 动态融合与编码器的后续解释

2026-12-12补充的S/D/节点拼接配对区间均跨零。拼接相对D的SDC召回下降，不能称各项全面提高；冻结D门控极端值比例很低，不能把普遍饱和当作已确认主因。小型Transformer指令编码器有保留顺序的研究动机，但复杂度、语料和冻结缓存模式应明确，暂无准确率提升证据。详见[专题分析](../notes/reports/fusion_transformer_assessment_2026-12-12.md)。本轮配置、图、Word2Vec、训练与签名不变。

## 逐层调制：后续建议，未进入现有正式计划

2026-12-12核对确认：IASCM正式公式在h0拼接全程序动态/故障向量，后续通过隐藏状态计算Q/K/V；公开代码每层重新拼接input_x；论文和代码入口默认均1层。当前D的RDG注意力已有间接输入依赖。建议另立“当前初始门控”对“每层消息前共享门控”的单变量对照，保留同一局部两通道、两层骨干及参数量，不与更换Word2Vec、全程序画像、关系注意力等同时叠加。重复门控不等于论文Q/K/V实现。该方案尚未实现或运行，原429次计划和签名保持不变；详见[机制核对报告](../notes/reports/iascm_dynamic_injection_assessment_2026-12-12.md)。

## IASCM启发的动态贡献路线（仅设计）

下一轮应分别报告真实画像性能与其相对训练平均画像的收益。首阶段为初始/逐层共享门控×真实/平均画像四版本，全部11程序三种子共132次；这是原429次计划之外的待实现研究设计，尚未启动。后续条件注意力和语义对比学习独立定义，不把整体模型提升直接归因于动态输入。详细方案见[动态贡献路线](../notes/reports/iascm_dynamic_contribution_roadmap_2026-12-12.md)。

## 新语义/消息模型的工程与成本边界

2026-12-13：轻量、稀疏、语义冻结缓存方案工程上可行，需要新增语义与消息模块及注册/来源核验适配，旧D保留。33次历史D的run墙钟相加约44分钟；小编码器仅测了合成前后向，无优化器更新。新消息模型尚未实现，单配置1—3小时、四版本4—12小时、八版本8—24小时仅作规划范围，需真实smoke校准，不作为实测。见[可行性与时间预算](../notes/reports/semantic_message_feasibility_and_cost_2026-12-13.md)。

同日任务书对应修订：上述轻量估计已作为报告附录保留；最新[研究方案](../notes/reports/semantic_message_feasibility_and_cost_2026-12-13.md)明确4层语义编码器、条件Q/K/V与逐层关系融合，按服务器安排八版本264次主矩阵、891次完整研究包及1683次覆盖/稳健性扩展。它们属于原429次之外的待实现研究，不能套用初稿8—24小时预算。原逐层共享门控为可选诊断，不是新主线的必要前置；现有五项注册、签名和运行命令保持不变，原combined计划仍保留。
