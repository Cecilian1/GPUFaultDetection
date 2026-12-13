# 完整复现与交付

本项目区分三件事：核验已有结果、从原始数据重训历史实验、运行新的四项候选和组合。核验不能替代重训；check和smoke也不算正式结果。

## 1. 平台、环境与数据

已验证平台：Windows、Python 3.12.13、NVIDIA RTX 4050 Laptop 6GB；统一锁为PyTorch 2.6.0+cu124、gensim 4.4.0、NumPy 2.2.6、pandas 2.2.3、SciPy 1.15.3、scikit-learn 1.6.1、joblib 1.4.2。`uv.lock`包含完整传递依赖和下载哈希，已覆盖Windows AMD64和Linux x86_64/Python3.12；Linux尚未GPU实测，依赖解析不等于运行验证。CUDA运行包随PyTorch安装；运行预编译轮子不要求本机nvcc。依赖同步由用户手动执行，新增语义/消息模型不增加Transformers或PyG。

在项目根目录PowerShell执行：

```powershell
uv sync --locked
.\.venv\Scripts\python.exe main.py doctor --cuda
.\.venv\Scripts\python.exe main.py test
```

没有GPU可用时，doctor去掉`--cuda`，候选使用`--device cpu`。联网安装PyTorch轮子约2.4GB，应预留下载与磁盘空间；网络慢可临时设置`$env:UV_HTTP_TIMEOUT="600"`后重试。不要通过修改版本绕开下载失败。

公开数据来源为[Sera-DI](https://github.com/Yflyfly/Sera-DI)，参考commit `d33765dd017f1320f13524e452f167b0e01816ea`。从上游提供的[Google Drive链接](https://drive.google.com/file/d/1ar3go8fFTCCM8Q9HqIi4fuheWef4yNcL/view)下载`Sera-DI.zip`。本项目冻结压缩包SHA-256为`595817cd367efeb113bb028859d0c45e3ed199b40d559f501b64749fb2cded79`。导入命令检查压缩包、140份解压文件及所有成员路径：

```powershell
.\.venv\Scripts\python.exe main.py data import --archive "D:\downloads\Sera-DI.zip"
.\.venv\Scripts\python.exe main.py data verify
.\.venv\Scripts\python.exe main.py data split --allow-final-test
.\.venv\Scripts\python.exe main.py prepare
```

数据放在`datasets/datasets/`，固定划分放在`datasets/splits/`。首次split会复制冻结的训练/验证/测试行，不做模型选择；若已有划分只核对哈希。`prepare`已有图时只校验，缺失时按固定Word2Vec和原图解析方式生成。若图目录残缺或损坏，先保留并排查；不会静默重建覆盖。

训练输入1—12、开发验证13—15、最终测试16—30，排除lud。Word2Vec只使用静态指令语料；数值缩放器只用训练故障/输入拟合。原始标签0/1/2对应Masked/SDC/DUE，不能将DUE默认为良性或合并类别。

原始注入运行、golden output和超时判据未随公开数据完整发布，所以本项目可复现的是公开数据上的分析和预测实验，无法逐条重做原始GPU注入过程。相关未知字段见[数据字典](../notes/reference/data_dictionary.md)。

## 2. 核验已有证据

```powershell
.\.venv\Scripts\python.exe main.py audit --metrics
```

该命令校验原始数据、33份固定划分、整理前3201个结果文件、82个历史源码文件，并对297次S/D、G/M和模块消融运行重算验证指标、逐输入指标、概率argmax和最佳轮次；同时校验已保存候选运行及本轮语义缓存，旧候选读取原源码快照与冻结特征，不按新代码改签名。不读取最终测试标签值，也不启动训练。新报告在`results/current/verification/project_audit.json`，旧`results/verification/`保留。它还需要完整历史结果包里的检查点，只有git代码时会明确报告缺失。

固定证据清单是`reproducibility/original_results.json`和`public_dataset.json`；历史源码在`legacy/2026-12-06/source.zip`，逐文件哈希见其`manifest.json`。旧结果中的源码哈希指向该存档，绝不能把旧哈希改成新源码哈希。新候选自动存储`results/source_archives/<内容签名>.zip`，支持后续维护追溯。

## 3. 从头重训历史实验

整理前的经典实验用了scikit-learn 1.9.1，图实验用了1.6.1。新项目统一使用后者，并可运行经典算法。**精确回放旧经典实验时仍必须恢复当时版本**，尤其不能跨版本直接加载其joblib并宣称等价。这不是已经证实的依赖冲突，而是历史实验的版本可追溯要求。

因此仅此历史回放步骤会显式更换**同一个`.venv`中的依赖版本**，回放结束恢复current；没有第二个环境目录。切换时停止其他项目Python进程和IDE运行，避免Windows锁定正在使用的包文件。不要并行执行环境切换和实验。

先准备全新的工作目录，原数据和划分复制进去，不复制任何训练模型。所有命令仍从项目根目录运行；`--`后的参数原样传给历史模块：

```powershell
.\.venv\Scripts\python.exe main.py reproduce list
.\.venv\Scripts\python.exe main.py reproduce prepare --directory results/reproductions/full
.\.venv\Scripts\python.exe main.py env --profile historical-classical

# 使用直接解释器；此时不要 uv run，避免它自动切回根项目的当前依赖。
.\.venv\Scripts\python.exe main.py reproduce statistics --directory results/reproductions/full --allow-final-test
.\.venv\Scripts\python.exe main.py reproduce prepare-classical --directory results/reproductions/full -- --program all
.\.venv\Scripts\python.exe main.py reproduce classical --directory results/reproductions/full -- --program all
.\.venv\Scripts\python.exe main.py reproduce freeze --directory results/reproductions/full
.\.venv\Scripts\python.exe main.py reproduce final-test --directory results/reproductions/full --allow-final-test
.\.venv\Scripts\python.exe main.py reproduce prepare-opcode --directory results/reproductions/full -- --program all
.\.venv\Scripts\python.exe main.py reproduce sensitivity --directory results/reproductions/full
.\.venv\Scripts\python.exe main.py reproduce dynamic-analysis --directory results/reproductions/full
.\.venv\Scripts\python.exe main.py reproduce robustness --directory results/reproductions/full -- --program all
.\.venv\Scripts\python.exe main.py reproduce week1-report --directory results/reproductions/full

# 恢复唯一日常环境，再重建图并训练历史图实验。
.\.venv\Scripts\python.exe main.py env --profile current
.\.venv\Scripts\python.exe main.py doctor --cuda
.\.venv\Scripts\python.exe main.py reproduce instruction-audit --directory results/reproductions/full
.\.venv\Scripts\python.exe main.py reproduce graph --directory results/reproductions/full -- --prepare
.\.venv\Scripts\python.exe main.py reproduce graph --directory results/reproductions/full -- --program all --device cuda
.\.venv\Scripts\python.exe main.py reproduce graph-audit --directory results/reproductions/full
.\.venv\Scripts\python.exe main.py reproduce graph-report --directory results/reproductions/full
.\.venv\Scripts\python.exe main.py reproduce global --directory results/reproductions/full -- --stage train --program all --device cuda
.\.venv\Scripts\python.exe main.py reproduce global-report --directory results/reproductions/full
.\.venv\Scripts\python.exe main.py reproduce ablations --directory results/reproductions/full -- --stage train --program all --device cuda
.\.venv\Scripts\python.exe main.py reproduce ablation-report --directory results/reproductions/full
.\.venv\Scripts\python.exe main.py reproduce profiles --directory results/reproductions/full -- --program all --device cuda
```

`graph-audit`由当前审计器校验副本内的原始代码、数据、保存概率、指标与最佳轮次。旧审计器硬编码了本机历史经典结果文件哈希（包含耗时等信息），不适合校验重新训练产生的文件，故回放入口对这一个核验步骤作了明确适配，没有修改存档源码。历史报告的人工论述仍需对照重跑数据阅读，不能把复制的旧论述当作新实验的自动结论。

历史来源与模块路径在该副本内保持原样，日志写入`reproduction.json`。不要在副本中修改原始源码；新研究使用当前包。统计recipe会完整读取早期测试标签，因此需要显式`--allow-final-test`。本项目早期已查看16—30，不能称其为研究全过程未查看；后续候选不得据此调参。

历史独立回放的合成测试可以单独运行，不训练真实数据：

```powershell
.\.venv\Scripts\python.exe main.py reproduce tests --directory tmp/original-tests -- -v
```

GPU scatter归约和不同硬件的浮点计算可能导致非位级一致。复现验收首先核验数据分组、特征定义、配置、种子、运行数和指标计算；不要求训练耗时、CSV序列化时间、模型文件SHA跨机器相同。数值差异必须如实报告，不能修改原结果消除差异。当前整理只验证了原88个测试和已保存结果，未重新执行所有历史全量训练。

## 4. 四项单变量与完整组合

详细规格见[候选实验说明](candidates.md)。统一操作：

```powershell
.\.venv\Scripts\python.exe main.py run scale --stage check --program all --device cuda
.\.venv\Scripts\python.exe main.py run scale --stage smoke --device cuda
.\.venv\Scripts\python.exe main.py run scale --stage train --program all --device cuda
.\.venv\Scripts\python.exe main.py analyze scale --program all
```

逐项替换方法名为`propagation`、`rdg-direction`、`instruction-bit`、`combined`。每项训练完成并查验后再开始下一项，脚本不自动串联。默认check不更新参数；smoke仅2mm/nw、种子42、每输入前32条、两轮，独立于正式目录。正式默认三个种子42/43/44，可用`--seed`分次运行；`--micro-batch`只调整显存，不改变有效batch64。配置、代码或数据变化后必须使用新`--output-root`，不能混用旧检查点。

结果在`results/candidates/<method>/`：preparation、checks、smoke、各版本/程序/种子、summary、audit.json和report.md。主指标展示Accuracy差值，Macro-F1选轮；同报balanced accuracy、SDC指标、混淆矩阵、效率和配对bootstrap。正式训练应有66/66/99/66/132次，共429次。未完成不能当作零增益，也不发布正式结论。

## 5. 给他人交付

代码仓库不包含`results/`、数据集、模型文件、环境、IDE配置和临时文件；停止Git跟踪不会删除本地副本。`reproducibility/legacy/`中的小型源码归档和哈希清单保留在仓库，用于校验历史代码。停止跟踪只影响后续版本，不清除既有提交中的实验产物；如需清理历史，另行安排历史重写。

本轮新增A组四个real版本与语义预训练的完整执行顺序见[独立指南](semantic-message.md)。旧五阶段429次配置保持不变；新132次不自动运行、不读取最终测试标签。

```powershell
.\.venv\Scripts\python.exe main.py package --out release/GPUFaultDetection-full.zip
```

打包器显式包含`.pt`、joblib、预测、报告、当前代码、配置和历史源码；排除`.venv`、缓存、tmp、机器IDE设置、复现工作副本和第三方原始数据/PDF。包内`DELIVERY_MANIFEST.json`列出每个文件的SHA和字节数，旁边生成整个ZIP的SHA清单。接收者解压、`uv sync --locked`、下载/导入原始数据、生成固定划分，再运行audit即可核验证据；需要重新训练则按第3/4节执行。

只提供git源码或`--code-only`包可以从数据重训，但不能核验未交付的历史检查点。请勿用“只发代码已完整保存历史证据”替代完整结果包。论文PDF不随项目分发；阅读记录提供题名/DOI，按各论文授权访问原文。
