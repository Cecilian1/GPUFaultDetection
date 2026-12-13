# 代码与新增实验规则

入口是 `main.py → gpufault.cli`，帮助命令只加载标准库。科学计算依赖按子命令加载。

| 路径 | 职责 |
| --- | --- |
| `gpufault/data/` | CSV、划分、opcode、图、训练专用缩放与候选特征 |
| `gpufault/models/` | 双流骨干、候选注册表、方向和子图组装 |
| `gpufault/training/engine.py` | 候选共享检查、训练、早停、续跑和检查点 |
| `gpufault/evaluation/` | 已保存预测的核验、统计比较、画像诊断、冻结测试 |
| `gpufault/analysis/` | 数据描述统计，不负责模型训练 |
| `gpufault/reproduction.py`、`provenance.py` | 数据与结果校验、历史源码回放、交付打包 |
| `config/` | 唯一实验配置、固定输入分组和排除政策 |
| `tests/` | 当前代码的合成数据与协议测试 |
| `reproducibility/legacy/2026-12-06/` | 整理前源码、依赖和逐文件校验，不参与日常导入 |

新增候选依次修改：特征定义（`candidate_features.py`）→模型注册与注入（`candidate_model.py`）→比较关系和报告（`candidate_analysis.py`）→CLI方法名→必要测试→配置/说明。沿用 `engine.py`，不增加方法专属启动脚本。

同一项候选的零特征与真实特征版本必须参数形状、骨干初始化一致。新特征经过独立零初始化投影；保持原D门控。方向实验完整重算两跳入邻域；传播统计固定从原RDG计算。不得为获得正结果临时改换种子、指标、训练超参数或只展示最佳方向。

日常支持任务统一走 `main.py task <名称>`；输出在 `results/current/`。这些是当前锁定环境下的新运行，不能标为历史经典实验的逐版本回放。要复现旧报告必须使用 `main.py reproduce`，详见[复现指南](reproducibility.md)。

2026-12-06清理删除了原扁平`scripts/`：其中持续使用的功能迁入包；五个候选包装器由统一入口替代；Hello占位入口、一次性周报生成器、环境探测脚本和旧训练/报告实现退出活动代码。四份仅测试旧G/M和旧消融实现的测试随旧源码归档。完整路径对照见`reproducibility/migration.json`。历史结果目录保留原名与原内容，避免重命名破坏其来源记录。

开发约束的权威版本在根目录[AGENTS.md](../AGENTS.md)。

## 语义编码器扩展可行性（未实现）

已评估用两层轻量Transformer替换Word2Vec、保留70维缓存与D骨干的规模，详见[可行性评估](../notes/reference/transformer_encoder_feasibility.md)。本轮只计数，不改变模型、配置或入口；准确率需要后续独立实验验证。冻结离线编码与端到端微调须分别定义，不能混作一个单变量。

## 语义与条件消息后续设计（未实现）

依据任务书补全的[研究规格](../notes/reports/semantic_message_feasibility_and_cost_2026-12-13.md)采用4层hidden128静态语义编码器、70维冻结缓存，及hidden128两层稀疏条件多关系组合H。原D、单项RDG替换R、单项CFG替换C、单项逐层融合F及语义替换分别独立起跑；H是明确定义的复合算法，需独立模型类的理由是共享状态逐层更新不同于原末端双流融合，仍复用分类训练引擎。不得只修改旧D的forward覆盖旧实验。

以上为原研究设计。当前已实现的[A组四个real版本](semantic-message.md)在注册表中使用semantic_message，复用training/engine.py：D保持原实现，H为独立的global_initial_v1模型，完整计数与故障上下文只参与初始化，后续Q/K/V只读取隐藏状态。H与D的更新方式确实不同，故单独模型实现，未复制图训练循环。

MLM/对比语义目标独立于图分类，使用单独语义训练模块和冻结缓存；节点顺序、计数与语义来源哈希进入身份。旧候选按保存快照和特征缓存核验，不重算新代码身份。Linux x86_64已加入依赖锁，仅完成解析，尚未Linux GPU实测。mean、桥接、消融、图模型冻结/最终评估仍待后续实现；当前不增加这些入口。
