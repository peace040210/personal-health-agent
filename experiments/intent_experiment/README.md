# 意图识别实验

## 业务意图

栖步用户端、开发工作台和命令行共用 [Router.plan](../../health_agent/router.py)。每次请求的 [Decision](../../health_agent/domain.py) 分开记录业务意图、指标、操作、时间范围、状态和识别来源。例如「过去七天我的静息心率是多少」对应 `query`。追问「那最高的是哪一天」对应 `analyze` 和 `argmax`，沿用原来的静息心率和日期范围。读数和统计量由本地工具计算。

| 业务意图 | 含义 | 示例 |
| --- | --- | --- |
| `query` | 查询记录 | 昨晚睡了多久？ |
| `analyze` | 统计分析 | 过去七天 HRV 的趋势如何？ |
| `compare` | 对比分析 | 对比这周和上周的步数 |
| `explain` | 解读个人数据或统计方法 | 平均睡眠时长怎么计算？ |
| `knowledge` | 了解健康知识 | 什么是睡眠分期？ |
| `plan` | 讨论改进计划 | 我想改善睡眠，有什么建议？ |
| `review_goal` | 复盘已有目标 | 本周步数达标了吗？ |
| `manage_goal` | 管理目标与行动 | 把步数目标设为每天 8000 步 |
| `memory` | 提议记住偏好 | 我工作日午休只有十分钟 |
| `unknown` | 澄清、暂停或拒绝执行 | 我想聊聊睡眠 |

旧接口的 `records` 按操作拆为查询和统计，`coach` 对应制定计划，行动草稿和 `set_goal` 归入目标与行动管理。结束对话等控制信号放在 `operation`，否定、延期、背景和不确定等信息放在 `status`。复合请求保留每个内部任务及其各自的状态，最后一个有效任务决定主要意图。可执行范围仍取决于具体工具与数据。

用户端提议新目标后，回复「确认设置」「确认设置吧」或「确认」才会保存。回复「保存吧」会再次提示确认，插入无关消息会取消提议。行动和记忆沿用确认按钮。开发工作台与命令行保留明确设置目标时直接保存的行为。模型无权生成写入指令。运行 `python -m unittest discover -s tests -p test_unified_intent.py` 可验证入口一致性、追问和写入边界。

## 十类中文路由评测

本地基准的评测对象是用户端使用的 `Router.plan`。每题只传入问题及固定前文。规则版、Qwen3-4B-Instruct-2507 的 MLX 4 位基座、同一基座加现有 LoRA 分别运行。两种模型都使用相同的 268 条 PHIA 中文参考例句和原有五标签约束。不开通用模型、联网取证或任何写入工具。评测不检查最终回答是否正确。

例如「从 12 月 4 日起一周，步数超过八千步的有几天？」。路由保留逗号前后的完整请求，[时间解析](../../health_agent/periods.py)确定 12 月 4 日至 10 日，[数值解析](../../health_agent/quantities.py)提取严格大于 8,000 步的条件，[本地工具](../../health_agent/measurements.py)按有记录的日期计数。可用[回归测试](../../tests/test_routing_slots.py)验证用户端和工作台的实际回答。

| 路由配置 | 重构前正确数 / 1,031 | 重构后正确数 / 1,031 | 分类器调用次数 |
| --- | ---: | ---: | ---: |
| 纯规则 | 622（60.33%） | 981（95.15%） | 0 → 0 |
| 规则 + 基座 | 656（63.63%） | 981（95.15%） | 368 → 10 |
| 规则 + 现有 LoRA | 657（63.72%） | 980（95.05%） | 368 → 10 |

以上为同题开发回归。题库参与过错误分析和规则改进，结果不能估计未见请求的准确率。两轮使用相同题目、前文和模型权重。LoRA 组改对 328 条、退步 5 条，剩余 51 条错误中 48 条来自专项运动迁移题。新版仅 10 条触发分类器，三组分数接近，无法据此判断模型在新场景中的优劣。

**分类器调用和请求数需要分开统计。** [计数器](bench_run.py)按本地五分类器的 `choose()` 调用次数累加，一条长请求可以按分句触发多次。旧版 121 条触发 1 次、35 条触发 2 次，另有 12 条 MoveBench 长题共触发 177 次。新版 10 条各触发 1 次，均来自项目补充题。按请求去重，触发率由 168/1,031（16.29%）降到 10/1,031（0.97%）。次数和请求数都不衡量端到端延迟、费用或所有模型的调用量。

这 12 条长题新版都直接提示超出支持范围，贡献净减少量的 49.44%。整个 MoveBench 分组的 LoRA 意图正确数从 5/50 降至 2/50。仅作为敏感性分析，去掉该组后，剩余 981 条的调用次数从 191 次降到 10 次。主表保留全部 1,031 条。复核时对每行 `model_choices` 求长度再求和即可得到次数，统计非空行数得到触发请求数。

| 分组 | 数量 | 来源及标签处理 |
| --- | ---: | --- |
| 公开的可穿戴问题 | 299 | Ye Tian 等人的 [LifeAgentBench](https://huggingface.co/datasets/gdfwj/LifeAgentBench)，CC BY 4.0。只取单人单指标原题。按英文题型区分查询、统计和对比，翻译成第一人称中文，保留日期和阈值，去除用户编号和答案要求。每种题型和指标组合最多取 6 条。 |
| 公开的可穿戴问题 | 135 | Mike A. Merrill 等人的 [PHIA](https://github.com/yahskapar/personal-health-insights-agent)，CC BY-NC 4.0。复用中文统计问句转换，排除例句库的原题和同数字模板，选取额外指标。每种指标和操作组合最多 3 条。 |
| 手表指令 | 4 | Pratham Kode 的 [smartwatch-lm-0.2](https://huggingface.co/prathamkode/smartwatch-lm-0.2)，MIT。翻译步数、活动分钟、睡眠查询和步数目标修改。保留原许可文件。 |
| 范围外请求 | 143 | Amazon 的 [MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive)，CC BY 4.0。从简体中文 test 取闹钟、交通等 10 个非健康场景，每个原意图最多 4 条，检查能否返回 unknown。 |
| 运动教练迁移测试 | 50 | [MoveBench Team](https://github.com/Keep-Tech/MoveBench) 的[论文及基准](https://arxiv.org/abs/2610.26185)，CC BY 4.0。保留全部中文开放题，按原任务 DA、PG、QA 分别映射数据解读、制定计划和健康知识。多需求、伤病和未支持运动会影响结果，单独报告。 |
| 本地十类测试 | 400 | [中文补充题](challenge_zh.txt)由 AI 编写，每类 40 条，包含 150 条带指定前文的输入。前文在 [bench_run.py](bench_run.py) 给出，覆盖上周睡眠、上周步数、目标确认和午休修改。 |

公开部分没有完整的十类标签。以上中文翻译、题型映射和自编题均未经独立人工复核。模板题共享表达，不能视作等量独立用户。主评测集共 1,031 条，文件 SHA-256 为 `1fe5ecf6db8f3eba9d569e25fb54ee80309b265dacb3d9e873bf7a23491fe056`。不得把题库或错例加入训练和运行时检索后再用同一份数据衡量泛化。

### 本地复现

准备下文的 PHIA 工作簿、`phia_zh/extra.jsonl`、基座和适配器。按照各来源许可在本地使用。`bench_local/` 不入库，含 PHIA 的混合文件仅供非商业评测。首次运行可用 `--download` 从原作者地址获取并校验公开文件，已有文件时可离线运行。以下命令都从仓库根目录执行。

```sh
python -m experiments.intent_experiment.bench_data --download
python -m experiments.intent_experiment.bench_run rules
python -m experiments.intent_experiment.bench_run base
python -m experiments.intent_experiment.bench_run lora
python -m experiments.intent_experiment.bench_report
```

`cases.jsonl` 保存逐题来源、题型、文本、前文编号及预期意图。生成时会将数字归一化，过滤与项目原有训练、验证、测试、路由示例、参考例句同模板的输入，再按规范化文本去重。此步骤无法排除语义改写或基座预训练中的重叠。各模式结果必须与题库指纹和题号顺序完全一致。

`report.csv` 便于逐题审阅，`report.json` 包含按来源和前文分组的准确率、混淆矩阵、每类 F1 和模型调用统计。主分数严格比较最外层业务意图。仅在十类均出现时计算宏平均 F1。对 393 条具有明确操作和日期的公开问题，另核对意图、指标、操作、日期窗口和激活状态。三个配置的联合匹配数均从 199 增至 393。日期以 2024-12-15 为相对时间基准，绝对时间按自然日判断，和前一日对比要求两个单日窗口。连续变化题在冻结题库中缺少独立的操作标注，仅计入意图得分。执行时按相邻日期的变化次数计算，缺测中断连续计数。

对 LoRA 错题，`no_call` 表示本轮没有调用分类器。`reachable` 和 `unreachable` 表示只调用一次时，逐个替换成五个合法标签是否有机会得到正确的业务意图。`multi_call` 单列多次调用。强制替换仅用于离线定位问题，不参与打分。

另用 [tengomucho 的公开健身助手语料](https://huggingface.co/datasets/tengomucho/fitness-coach-function-calling)做独立加测。使用修订版 `ccb44c5d27f0714718ecd2a046b06c5381c73fd2` 的训练分区，提取全部 37 条 `get_step_goal_progress` 请求，译成中文映射为目标复盘。此来源未标明再分发许可，原始 `sources/coach.parquet` 和译稿 `goals_zh.jsonl` 仅在本机保存。已有本地译稿时可用 `bench_data --verify-goals` 核对原始标签与行号，需要 DuckDB。依次给三个 `bench_run` 命令和 `bench_report` 加 `--goals`，比较无前文、明确步数目标前文两种条件。省略目标的问句单独出现时可能需要澄清，因此不能把两次结果合成 74 条独立任务。

## 现有五分类模型

明确请求先用本地规则解析。已有睡眠时长或步数上下文且规则无法确定动作时，模型从 `analyze`、`explain`、`plan`、`review_goal` 和 `unknown` 中选一个。旧模型的 `analyze` 同时覆盖查记录、统计和对比，路由根据操作及时间范围进一步区分。下面的五分类成绩和 24 条任务序列评测各有独立口径，均不能当作十类业务意图的准确率。

## 网页接入

Apple Silicon 环境可用 `python -m pip install ".[web,intent]"` 安装依赖。运行 `python -m health_agent.web --qibu-home` 时，如果下表前两项都在指定位置，服务会在启动时加载一次意图模型。其他平台和无权重的检出目录默认沿用原来的网页逻辑。可以加 `--no-intent-model` 关闭自动加载。

| 文件 | 相对项目根目录的默认位置 |
| --- | --- |
| [Qwen3-4B-Instruct-2507 的 MLX 4 位权重](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit)及分词器 | `.venv/models/Qwen3-4B-Instruct-2507-4bit/` |
| 云端训练的 PEFT 适配器，含 `adapter_model.safetensors` 和 `adapter_config.json` | `experiments/intent_experiment/artifacts_cloud_4b/adapter/` |
| 选用的 PHIA 中文参考例句，限非商业用途 | `experiments/intent_experiment/phia_zh/extra.jsonl` |

显式指定 `--intent-base` 后，只加载同时给出的适配器和例句。命令行 `python -m health_agent` 也可以使用这三个参数。MLX 原生适配器可加 `--intent-closed-choice`。实验的 PEFT 适配器始终按五类打分，加载时转置 Q/V 的 A、B 矩阵，缩放系数为 `lora_alpha / r`。

```sh
python -m health_agent.web --qibu-home \
  --intent-base .venv/models/Qwen3-4B-Instruct-2507-4bit \
  --intent-adapter experiments/intent_experiment/artifacts_cloud_4b/adapter \
  --intent-examples experiments/intent_experiment/phia_zh/extra.jsonl
```

启动后在 `/api/demo` 查看 `capabilities.intent_model` 和 `capabilities.intent_examples`，分别表示是否加载意图模型和已加载的例句数。开发工作台在 `details.route.decision` 返回业务决策，在 `details.route.model_choices` 记录实际模型选择。命令行的 `--trace` 输出同样的 `route`。栖步的 `/api/qibu/chat` 返回 `decision`，顶层 `intent` 与 `decision.intent` 一致。先问「上周的步数」，再问「那合计呢」，本机模型参与时可看到 `understanding="intent_model"`、`intent="analyze"` 和 `decision.operation="sum"`。无效标签和推理失败会触发澄清。

## PHIA 中文数据

原始问句来自 Mike A. Merrill 等人的 [PHIA 仓库](https://github.com/yahskapar/personal-health-insights-agent)和[论文](https://arxiv.org/abs/2406.06464)，适用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。仅使用两个工作簿的问题列。原表、译稿、改写和混合训练文件仅保存在本地 `phia_zh/`，不随 Apache-2.0 代码提交。工作簿和本项目已有的 Google PHA 合成日记录是不同数据源。

1. 把 `Objective Query - PHIA.xlsx` 和 `Open-Ended Query - PHIA.xlsx` 放入 `experiments/intent_experiment/phia_zh/source/`。生成脚本会校验文件的 SHA-256。
2. 首次翻译在单独环境安装 `ctranslate2` 和 `sentencepiece`，用 `--translator` 指向 [OPUS-MT 英译中模型](https://huggingface.co/gaudi/opus-mt-en-zh-ctranslate2) 的本地目录。已有 `translations.json` 时省略此参数即可重建。可选的 `refined.json` 按英文原题覆盖部分机器译稿。可选的 `edits.json` 以“工作簿名简写:Excel行号”为键，值为包含中文改写和分类标签的二元数组，标签为 null 表示不纳入训练。开放题逐行改写保存在这份本地文件里。缺少该文件时只会筛选规则可识别的统计问句。
3. `bilingual.jsonl` 保存全部 4,172 行中英对照和翻译方式。机器初译只供校对。只将明确的统计问句和已筛选的开放题候选按输入去重，过滤与原有训练、验证和测试输入重复的问句，写入 `extra.jsonl`。原题没有栖步的五类标签，分类由规则和 AI 辅助完成，未经独立人工复核。普通阈值查询归为 `analyze`，核对已保存的目标才归为 `review_goal`。
4. 运行时按相邻双字的 Dice 相似度选最多一个中文例句，至少命中三对且得分超过 0.55 才替换提示中的示例。这不会修改权重。用于训练的 `train.jsonl` 包含原训练集和新增例句，`valid.jsonl`、`test.jsonl` 保持逐字节不变。不要用例句库本身验证泛化能力。

```sh
DATA=experiments/intent_experiment/phia_zh
python -m experiments.intent_experiment.phia_data --source "$DATA/source" --translator "$TRANSLATOR_PATH"
# 仅在另行训练时使用有 BF16 支持的 CUDA 环境和新输出目录
python -m experiments.intent_experiment.train_cuda --data "$DATA" --model "$MODEL_PATH" --out "$NEW_OUTPUT_PATH"
```

## 数据和训练

- 训练 270 条，验证 25 条，留出测试 60 条。留出集五类各 12 条，其中 10 条需要前文。训练集包含 13 个从论文 S1 改写的中文意图种子及其变体，共 52 条。其余样本由 AI 构造和标注，尚未经过独立人工复核。论文分析的 1,370 条原始用户提问没有纳入实验。 [Nature 论文补充材料 S1](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-026-11161-8/MediaObjects/41586_2026_11161_MOESM1_ESM.pdf#page=3)
- 训练变体按种子分组，验证和测试单独编写。`data/*_rows.jsonl` 保留样本来源、上下文和标签。所有输入为合成问题，Google PHA 的日汇总单独用于工作流联调。
- 在 Apple M4 16 GB 上用 MLX 对 Qwen3-0.6B 的 BF16 基础权重做 LoRA SFT，冻结基础权重，在最后 8 层的注意力 Q/V 投影使用 rank 8、scale 16，训练 96 步，batch 4，学习率 `1e-4`，只计算回复 token 的损失。未使用 QLoRA、DPO 或强化学习。

## 评测协议

分类实验向三个本机模型提供同一条提示词、五个标签和相同的用例。Qwen3 的微调前后都通过同一个 MLX 解码及 JSON 校验流程。Ollama Qwen2.5-1.5B 使用服务端 JSON Schema 约束，属于另一条运行基线。分类 P95 为本机预热后的单条调用时延。

路由实验使用另外 24 条输入，比较本地路由器生成的有效任务序列。只有规则未能决定的用例调用模型。用例覆盖复合请求、省略和指代、延后、否定、任务超范围和目标操作。用例原本无需动作却生成任务时，计一次多派。这个实验测到 Router 输出为止，DeepSeek 联调单独检查。

首轮提示词缺少明确的 JSON 输出契约，基础模型在 60 条上全部解析失败。修正后加入五类定义和 JSON 示例，重新训练适配器，并用相同留出集复测。留出集文本和标签的 SHA-256 始终为 `60aa05989ae02f072cb1ff1454224d3ebf13db61e5d9b774856788b330f8af56`。首轮记录见 [试跑结果](artifacts_pilot_v1/comparison.json)。

## 实测结果

| 配置 | 五类准确 | Macro-F1 | 无效输出 | 本地分类 P95 | 有效任务全对 | 多派 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 纯规则 |  |  |  |  | 17/24 | 0 |
| Qwen3-0.6B 基础 | 9/60 | 0.229 | 41/60 | 240 ms | 17/24 | 0 |
| Qwen3-0.6B + LoRA | 29/60 | 0.397 | 0/60 | 222 ms | 20/24 | 1 |
| Ollama Qwen2.5-1.5B | 36/60 | 0.565 | 0/60 | 208 ms | 22/24 | 1 |

实际路由的 24 条用例中，有 10 条触发回退。基础模型答对其中 3 条，LoRA 答对 6 条，Ollama 答对 8 条。LoRA 能接住“给个能塞进午饭后的招”，却把有步数上下文的“按工作日合计一下”派给教练。LoRA 和 Ollama 都把“我想和你说睡眠的事”这一无明确动作的请求派发了出去。LoRA 训练用时约 98 秒，MLX 报告峰值内存约 2.97 GB。 [逐条评测结果](artifacts/comparison.json) · [训练记录](artifacts/training.json)

### 相同输出约束下的复测

在相同提示词下给 Qwen3 的两个版本提供共同的 JSON 前缀，在五个标签分叉的 token 上比较分数。两版都从五个合法标签里选。这轮诊断使用上一轮的相同输入和标签，用于排除格式错误。

| 配置 | 五类准确 | Macro-F1 | 有效任务全对 | 多派 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B 基础 + 限定五类 | 32/60 | 0.518 | 21/24 | 0 |
| Qwen3-0.6B LoRA + 限定五类 | 29/60 | 0.396 | 20/24 | 1 |

LoRA 的主要收益是 JSON 输出合规。统一约束后，这版适配器的分类分数和派发表现均低于同一基础模型，其中 `analyze` 在留出集只得 0/12，基础模型得 7/12。默认路由使用规则与澄清。要试用本机语义回退，可以在 DeepSeek 后端旁启用 Qwen3 基础模型的 `--intent-closed-choice`。离线对比的样本由 AI 标注，后续真实用户验证需要独立数据。 [限定五类逐条结果](artifacts/comparison_closed_choice.json)

在 Google PHA 的 365 天公开合成日汇总上验证了两种接法。本机意图模型根据前文将隐含请求判为 `plan`，DeepSeek 返回的工作流分派和子问题均通过本地校验，教练收到已确认的步数任务。 [基础模型联调](artifacts/workflow_smoke_closed_choice.json) · [LoRA 联调](artifacts/workflow_smoke.json)

## 复现

在项目根目录运行。`MLX_PYTHON` 指向装有 `mlx-lm` 的 Python，`QWEN3_BASE` 指向本地 Qwen3-0.6B 权重，`ECHOMIND_ENV` 指向 EchoMind 的 `.env`。训练要求 `artifacts/adapter` 没有已有权重，评测使用当前的适配器和本机 Ollama `qwen2.5:1.5b`。

```sh
"$MLX_PYTHON" -m experiments.intent_experiment.train --base "$QWEN3_BASE"
"$MLX_PYTHON" -m experiments.intent_experiment.compare --base "$QWEN3_BASE"
"$MLX_PYTHON" -m experiments.intent_experiment.compare --closed-choice --base "$QWEN3_BASE"
python3 -m health_agent --deepseek-env "$ECHOMIND_ENV" --trace pha-demo
"$MLX_PYTHON" -m health_agent --deepseek-env "$ECHOMIND_ENV" \
  --intent-base "$QWEN3_BASE" --intent-closed-choice --trace pha-demo
"$MLX_PYTHON" -m health_agent --deepseek-env "$ECHOMIND_ENV" \
  --intent-base "$QWEN3_BASE" --intent-adapter experiments/intent_experiment/artifacts/adapter \
  --trace pha-demo
```

## 云端 4B 实验

云端实验使用 Qwen3-4B-Instruct-2507 的 BF16 权重和单张 NVIDIA GPU。训练前后都在同一模型、同一提示词下对五个标签打分。LoRA 训练损失只比较五个标签的输出分数，校验集 Macro-F1 用于选取最佳 epoch，同分时优先选择拒识召回更高的版本。

扩充数据由模板和不同指标、时间窗口、既有目标及行动约束组合生成，共 1,515 条训练、160 条验证和 140 条新场景测试。训练集包含 730 条带前文的输入和 147 个模板或种子族。相同短回复会配上不同前文，以检验模型能否区分查询、解释、计划和复盘。完整的模板和场景在生成前分配到各个集合。扩充数据属于合成样本，旧 60 条留出集和 24 条路由用例继续作为对照。

在带 PyTorch CUDA 的 Linux 容器上，从项目根目录运行。`MODEL_PATH` 指向已经下载的官方权重目录，`OUTPUT_PATH` 为新的结果目录。建议参考仓库根目录的 `cloud_qwen4b.ipynb` 准备训练环境。

```sh
python -m experiments.intent_experiment.cloud_data
python -m experiments.intent_experiment.train_cuda --model "$MODEL_PATH" --out "$OUTPUT_PATH"
```

### 云端实测

在并行智算云的单张 RTX 4090 上完成两轮 BF16 LoRA 训练。第 1 轮验证集 Macro-F1 为 0.901，第 2 轮为 0.894，最终选择第 1 轮。加载权重、训练与评测共用时约 130 秒，PyTorch 记录的峰值显存约 10.22 GB。

| 用例 | 微调前 | 微调后 |
| --- | ---: | ---: |
| 原分类集 | 55/60 | 57/60 |
| 新合成场景 | 125/140 | 135/140 |
| 有效任务派发全对 | 22/24 | 23/24 |
| 无需动作却派发任务 | 1 | 1 |

原分类集的目标复盘从 9/12 提升到 12/12，查询从 12/12 降至 9/12。路由用例“这比原定标准还差几成”由误派查询改为正确复盘。“我想和你说睡眠的事”仍触发派发，从微调前的查询变成微调后的解释。新场景成绩适合比较这轮设置，尚需独立人工复核的数据验证真实请求。 [逐条评测与实验设置](artifacts_cloud_4b/comparison.json) · [验证集选点](artifacts_cloud_4b/validation.json) · [PEFT 适配器配置](artifacts_cloud_4b/adapter/adapter_config.json)
