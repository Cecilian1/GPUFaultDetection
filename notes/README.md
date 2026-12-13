# 笔记索引

更新时间：2026-12-13。当前命令以根目录[README](../README.md)和[复现指南](../docs/reproducibility.md)为准。

仓库只提交代码与必要文档、配置和源码存档；结果、数据和模型在本地保留，通过`main.py package`交付。结果文件链接需配合完整交付包使用，具体范围见[交付说明](../docs/reproducibility.md#5-给他人交付)。

| 分类 | 内容 |
| --- | --- |
| `literature/` | [G-SEPM](literature/literature_g_sepm.md)、[GPU-Trident](literature/literature_gpu_trident.md)、[IASCM](literature/literature_iascm.md)、[EPKGP](literature/literature_epkgp.md)、[InstrDGM](literature/literature_instrdgm.md)，共五份阅读笔记 |
| `reports/` | [第1周](reports/week1_report.md)、[第3—4周](reports/week3_4_report.md)、[第5—6周S/D](reports/week5_6_report.md)、[全程序画像G/M](reports/global_count_report.md)、[第7周模块消融](reports/week7_report.md)、[执行规模scale](../results/candidates/scale/report.md)、[传播统计propagation](reports/propagation_candidate_report.md)、[RDG方向](reports/rdg_direction_candidate_report.md)、[类别与翻转位](reports/instruction_bit_candidate_report.md)、[四项收益有限原因分析](reports/independent_candidates_cause_analysis.md)、[全部模型与指标](reports/model_inventory_2026-12-10.md)、[动态融合与轻量Transformer评估](reports/fusion_transformer_assessment_2026-12-12.md)、[IASCM注入机制核对](reports/iascm_dynamic_injection_assessment_2026-12-12.md)、[早期动态贡献路线](reports/iascm_dynamic_contribution_roadmap_2026-12-12.md)、[任务书对应的语义/条件消息方案与服务器预算](reports/semantic_message_feasibility_and_cost_2026-12-13.md)、[论文差距与下一步建议](reports/paper_gap_and_next_step_recommendation.md) |
| `reference/` | [数据字典](reference/data_dictionary.md)：字段、未知项、排除政策；[轻量Transformer可行性](reference/transformer_encoder_feasibility.md)：仅评估，未训练 |
| `archive/` | 早期研究计划、旧执行记录、旧复现记录；仅反映当时状态，不作为当前运行指令 |

已完成的图实验为S/D共66次、全程序画像G/M共66次、五种模块消融165次；画像干预诊断覆盖33个D模型，每个模型四种条件。四项独立候选与完整组合共429次正式训练：scale、propagation、instruction-bit各66次，RDG方向99次已完成并核验，四项独立实验共297/297次；完整组合132次尚未开展，全部阶段进度297/429次。check和smoke不计入正式结果。

2026-12-13方案修订：读取任务书及五篇阅读记录，补全语义/条件消息主矩阵264次、含桥接/关键消融/输入数量曲线的研究包891次，以及含训练内四折和固定6000条预算曲线的服务器扩展1683次。全部是待实现设计，旧429次计划不变；不再以6GB显存限制主方案。初稿合成测速保留在报告附录，不是新方案效果或服务器计时。下一轮以增强条件消息和语义协同为主线，早期逐层共享门控可选。

实现交付时：A组先缩为四个real版本，共132次图训练；H按用户选择改为完整程序计数＋拼接投影初始化，后续仅由隐藏状态计算Q/K/V；D不变。[执行指南](../docs/semantic-message.md)包含Windows/Linux手动依赖同步和全部命令。代码交付验收只用合成数据；mean、其他组与消融未实现，旧429次进度不变。方案报告第0节是本轮实现规格，后续旧设计保留作版本历史。

2026-12-13训练后：[A组四个real结果分析](reports/semantic_message_real_results_2026-12-13.md)完成，132/132次图训练和3次语义预训练只读复核通过。W-D六项主要分类均值最高，H在atax收益明显但整体与SDC取舍不佳，T-D的Accuracy在11程序均下降；交互区间跨零。保存结果与新表示诊断均有来源哈希；不重训、不读取最终测试标签，没有mean所以不能估计动态贡献增量。

同日[任务书与IASCM差距核对](reports/taskbook_and_iascm_gap_2026-12-13.md)对照原文、作者代码和当前H/T，补充预训练底座、关系消息激活、图无向化、字段编码、损失/调度/选轮等实质差异；区分表IV与多样性数据表V，重算去lud的共同程序均值。任务书没有必须超过90%的门槛，正式图模型评估、训练输入数量曲线和新方法解释仍待收尾。此核对未改模型、未训练、未读取最终测试标签。

报告正文中的历史数值和结论保留。带旧`scripts/`或`.venv-graph`命令的历史内容，均在原源码回放目录执行；日常项目使用`.venv`与`main.py`。旧计划中“待开展”的内容可能已完成，应按上表和`results`审计判定状态。

第1周和经典基线曾查看16—30标签。后续图模型仅以1—15开发，不能将16—30描述为研究全过程从未查看的数据。本项目尚未完成新候选冻结后的最终测试。
