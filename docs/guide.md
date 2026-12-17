# Personal Health Agent

本地运行的睡眠和运动数据助手。首版支持导入每日睡眠时长和步数、查询趋势、对比时间窗口、设定每日目标，以及用新数据复盘。运行时包含一个编排器和三个职责独立的 Agent。

## Web 演示

面向普通用户的「栖步」界面在 [user-web](../user-web/README.md)，提供合成健康记录、问答和七日打卡。

从项目根目录运行 FastAPI 后，打开 [栖步 Agent 页面](http://127.0.0.1:8765/qibu/#chat)。这个入口调用服务器上的意图路由、统计和证据工具。行动先生成提议，经确认后写入 SQLite。可以用 `--qibu-data-dir` 指定持久化目录，也可以用 `--qibu-home` 让网站根地址直接打开栖步。

```sh
python -m health_agent.web --deepseek-env "$MODEL_ENV" \
  --qibu-data-dir ".qibu-data"
```

配置远程模型时，问答内容和本轮需要的结构化状态交给该模型理解。睡眠和步数原始记录由本地统计工具读取。此入口使用合成样例，供本地联调。静态站点继续支持浏览器内体验。

同一浏览器可恢复和切换会话。设置 `--qibu-data-dir` 后，聊天记录、查询上下文和已确认的记忆在服务重启后仍可恢复。「今天午休十分钟」只生成当天行动提议。「我工作日午休只有十分钟」会先请求确认，随后可在新会话安排工作日午休时使用。可以在「我的记忆」移除这项限制。

真实模型的浏览器回归脚本和人工试用任务见[栖步验收与内测](qibu-pilot.md)。

用同一套 Python Agent 核心运行 FastAPI，并通过 React 工作台查看对话、工具调用、执行轨迹和 Skill 的渐进式披露。自进化页可比较 DE 的初始策略、入选策略和淘汰候选，展开同一个场景的查询与评测结果。

![工作台展示对话和三 Agent 执行轨迹](demo-workbench.png)

需要 Python 3.11+ 和 Node.js 22+。在项目根目录执行以下命令，然后打开 [本地工作台](http://127.0.0.1:8765)。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[web]"
npm --prefix web ci
npm --prefix web run build
python -m health_agent.web
```

默认加载 365 天公开合成记录，无需模型密钥。步数查询、本地证据检索和教练对话可以实时运行。三 Agent 联合分析及自进化页使用已保存的回放，并在界面中标明。网页会话存入进程管理的临时 SQLite 文件，服务退出时清理。

在支持沙箱的 macOS 上，配置模型后可实时执行联合分析。`--online-evidence` 开启外部检索。可以接入已有 DeepSeek 网关配置，也可以通过 `--model` 选择已安装的 Ollama 模型。

```sh
python -m health_agent.web --deepseek-env "$MODEL_ENV" --online-evidence
```

在另一个终端运行 `npm --prefix web run dev` 可以使用 Vite 开发服务器。FastAPI 默认监听 `127.0.0.1:8765`，同一地址下的 `/docs` 显示 API。JSON 请求使用 `POST /api/chat`，工作台使用 `POST /api/chat/stream` 接收编排、Agent 开始与完成事件及最终结果。

演示数据的出处和许可见 [Google PHA 样例说明](../examples/google_pha/README.md)。浏览器回放位于 `health_agent/web_samples/`。运行 `python -m scripts.export_web_samples <进化运行目录>` 可从已有实验更新评测回放。另有 [自进化页截图](demo-evolution.png) 可快速浏览。

## 运行

需要 Python 3.11 或更新版本。进入项目目录后即可运行演示，演示使用虚构数据和内存数据库。

```sh
python3 -m health_agent --trace demo
python3 -m unittest discover -s tests -v
```

运行 Nature PHA 作者仓库的 365 天官方合成样例，并查看主辅 Agent、子问题和执行记录。

```sh
python3 -m health_agent --trace pha-demo
```

用 已有的并行智算云网关凭证启用 DeepSeek V4.1 Flash 编排。将 `MODEL_ENV` 设为本项目的本地 `.env` 路径，运行时读取该文件。

```sh
python3 -m health_agent --deepseek-env "$MODEL_ENV" --trace pha-demo
```

DeepSeek 接收当前消息、最近对话和已确认的任务，用于选择工作流和改写子问题。使用真实个人数据测试时，最近对话可能包含已经回复给用户的数据摘要。`pha-demo` 全程使用公开合成数据。

也可以使用本机 Ollama 执行动态工作流，并启用语义识别、统计解释和教练建议。

```sh
python3 -m health_agent --model qwen2.5:1.5b --trace pha-demo
```

默认路径可离线运行。Ollama 调用本机 `127.0.0.1:11434` 并传入 JSON Schema。DeepSeek 使用 JSON 模式，生成的分派和改写由本地编排器校验。模型不可用或工作流无法通过校验时使用本地规则。 [Ollama Chat API](https://docs.ollama.com/api/chat)

## 独立 Skill 与渐进式披露

DS、DE、HC 各有版本化的 `SKILL.md`，可以独立调用，也可以由编排器传递结构化结果。DS 把已核验的统计交给 DE 和 HC，DE 传递来源、范围和局限，HC 根据现有信息决定追问、提议行动或复盘。

1. 发现阶段读取每个已选版本的名称和描述，动态编排模型收到包含角色和版本的目录。
2. 角色实际执行时加载该角色的正文，每个角色在一轮对话中只加载一次。
3. 具体分支按需读材料。DS 重试才读代码修复指南，DE 有匹配资料并用模型提取时才读引文指南，HC 已知阻碍并用模型选择行动时才读调整指南。`--trace` 显示这些阶段和文件名。

```sh
python3 -m health_agent skills-list
python3 -m health_agent --skills --trace demo
python3 -m health_agent --trace skill-run HC "我想多走点" --metric steps
python3 -m health_agent --trace skill-run DE "什么是总睡眠时长"
python3 -m health_agent --deepseek-env "$MODEL_ENV" --skills --ds-sandbox \
  --de-evidence --coach-loop --tool-calls --trace pha-demo
```

`skill-run DS` 接受 SDK 的只读分析工具和 JSON 参数。`--skill-version ROLE=VERSION` 可分别固定三个角色，`--skill-root` 指定其他版本的目录，未指定的角色使用内置 `v1`。 [Agent Skills 规范](https://agentskills.io/specification)

## 对话中的 Skill 自进化

### 让 DeepSeek 分析失败并编写 Skill

在栖步聊天中打开「学习记录」，勾选「允许 DeepSeek 分析失败原因」。本机须先用下面的命令启动，按终端提示输入并行智算云密钥。密钥只在当前进程中使用。也可将最后一个选项换为 `--skill-deepseek-env` 和本机配置文件路径。这个模型只负责学习，独立于普通对话的 `--deepseek-env` 选项。

```sh
python -m health_agent.web --qibu-home --qibu-data-dir .qibu-data --skill-deepseek-prompt
```

先问「从2024年1月21日算起的一周里，哪天我的深睡时长最短？具体是多少？」。如果识别为总睡眠或把同一查询拆成了多项分析，栖步会检测到冲突。用本项目样本，正确答案是 1 月 21 日深睡 38 分钟。展开「最近一次 DeepSeek 分析」下的执行参数可以核对模型生成的触发片段、指标绑定、日期窗口和统计操作。

```mermaid
flowchart TD
  A["收到聊天请求"] --> B{"存在可复用的个人 Skill 吗"}
  B -->|有| C["绑定这次的指标、日期与阈值，重新查数"]
  B -->|无| D["检查常规决策和原问是否一致"]
  D -->|一致| E["正常回答，用户可点「没解决」"]
  E -->|用户纠正| F["仅在本机解析纠正后的查询并重算"]
  D -->|发现冲突或无法识别| G["检查浏览器授权，遮盖日期、读数和未知词"]
  F --> G
  G -->|已授权| H["DeepSeek 分析错因，生成或修订候选 Skill"]
  H --> I{"可从明确的原问或纠正确认目标吗"}
  I -->|含义不明| J["暂存候选，等待用户确认"]
  J --> F
  I -->|可核验| K["核对参数、重算原问题、变更日期、检查既有问答"]
  K -->|自动提案的参数有误，最多一次| H
  K -->|仍不通过| L["保留旧版本并说明原因"]
  K -->|通过| M["当轮返回修正结果，自动保存个人新版本"]
  M --> C
```

- [模型编写的查询技能](../health_agent/generated_skill.py)包含中文诊断、执行说明、触发模板和一个受限查询计划。模型可组合日期偏移、统计操作、条件与指标。应用解释执行 JSON，本机保存 Markdown 和程序，拒绝代码、SQL、写入操作和与明示约束冲突的参数。匹配到可迁移片段时，还要求独立解析的指标、时段和操作都一致。自动生成的参数不合要求时，允许把脱敏校验原因与初稿送回模型改写一次。模型不可用或仍未通过时不发布。
- [本地检查](../health_agent/live_skills.py)要求原问题能复现可信目标的查询结果。它检查记录存在且无重复日，将查询窗口整体前移八天、后移十一天核对参数，并对同会话最近 24 条中匹配同一模板的可核实历史查询检查是否退步。这里的数值来自应用读数工具。评测时另用独立 CSV 评分器检查最终显示结果。
- 上下文不明时，先确认再发布。问「昨天的脚力是多少」，选「步数」。新会话问「前天的脚力是多少」，点「没解决」，输入「前天的活跃分钟是多少」。若新技能通过核验，再问「昨天的脚力是多少」可查到活动分钟。撤销最近一次更新后，同样的问法恢复查询步数。暂停学习保留已启用的版本，取消模型授权会清除待确认候选。
- 默认关闭云端学习。授权后会发送受限的问法模板、指标类型、旧决策、可能的相对日期偏移和条件类型，以及需要修改的脱敏候选。未知词遮盖为 `[N]`，依靠本机带密钥摘要区分。聊天原文、标识、实际记录、查询结果和纠正句原文不进入这条模型请求。不要在对话中输入敏感信息。启用普通对话模型时，另适用其数据发送范围。
- 同时开启 `--online-evidence` 时，[联合检索技能](../health_agent/generated_retrieval.py)会把两次公开查询的结果条数、检索分支和通用指标词交给模型扩展。应用限制检索词范围，最多再查一次 PubMed。必须找到新的直接原文，核实步数、所问睡眠结局、当晚时序和引文，固定返回内容回放，并通过开发与黄金用例检查。模型无法自行宣告生效。下次使用仍检查新引文。默认不联网查文献。

[中文公开题改编评测](../experiments/live_chat_benchmark/README.md)衡量可穿戴读数问答。下面的合成小集单独检查联合检索。

### 未授权模型时的本地学习

在项目根目录运行 `python -m health_agent.web --qibu-home --qibu-data-dir .qibu-data`，打开[栖步聊天](http://127.0.0.1:8765/qibu/#chat)。新会话里问「昨天的步子是多少」，选择「步数」或紧接着回复「步数」。在另一个会话问「前天的步子是多少」。使用仓库内的合成记录，两个回答分别为 6,803 步和 8,782 步。还可以试「什么是 SE」和「sleep efficiency 是什么意思」，第二次会直接核对已学术语的原文。

```mermaid
flowchart TD
    A["栖步收到新对话"] --> B["按浏览器加载本地规则，先检查重试"]
    B --> C{"原有能力能完成吗？"}
    C -->|能完成| D["正常回答"]
    C -->|带日期的查询缺指标| E["用户选定指标，按原日期核对记录并重算"]
    C -->|不认识术语| F["本地知识库中查找唯一的双语定义和原文"]
    C -->|步数与当晚睡眠缺少直接证据| G["已启用联网时，最多额外补查一次 PubMed"]
    G --> H["固定三批返回结果，比较两种策略并检查原文与回归"]
    H --> I{"本次确实得到可核实的修复？"}
    E --> I
    F --> I
    I -->|否| J["保留原规则，说明缺口"]
    I -->|是| K["当轮修正回答，保存个人规则与版本"]
    K --> L["下次对话重新查证或计算"]
    L --> M["学习记录中可暂停、恢复、撤销最近一条"]
```

[聊天接口](../health_agent/web.py)在 `/api/qibu/chat` 中读取当前浏览器的规则。[对话逻辑](../health_agent/qibu.py)和编排器在同一轮共用这一份策略。[学习记录](../health_agent/live_skills.py)保存到本机的 `account.sqlite3`。用户可在对话页看到生效版本、符合学习条件的失败次数、已学规则和近期处理结果。

- [个人说法](../health_agent/skill_repairs.py)只在单个明确时段、未识别指标的只读请求中提供纠正。确认时检查本人最近一轮、版本、原日期和可用记录，拒绝空数据或同日多条记录。普通的「帮我查上周的平均值」仍需补指标。新规则保存说法的带密钥摘要和指标名称。日期、统计操作、数值每次重新解析和计算。
- [术语解释](../health_agent/skill_repairs.py)只接受明确询问英文术语或缩写的定义。按词检索知识库，原句需显式给出中英文对应关系，中文名还要与标题相符。后续命中时再查原文和来源指纹，有歧义或来源变化时放弃复用。
- [联合证据补查](../health_agent/skill_probe.py)需要显式开启 `--online-evidence`。对两次成功请求后仍无直接证据的情况，区分首次为空和首次资料不足。若原方案从严格的步数加睡眠检索退到一般活动，则再试一次只去掉检索式中的时间过滤条件，保留指标。只向 PubMed 发预设的公开查询词。每次逻辑检索可能包含查 ID 和下载摘要两个 HTTP 请求。来源故障不会作为学习依据。
- 额外补查必须提供新的 PubMed 原文，短引文须同时包含步数、所问睡眠指标和当晚时序。两条路径共用本轮固定检索结果进行回放。开发集与黄金集必须逐题保住原先通过的用例，且通过引文和因果限制检查。通过后当轮补上引文，下次直接使用新分支。既有排序权重保持不变。没有证据时继续说明局限。
- 学习默认开启。每个浏览器最多保存 64 条规则和最近 32 条处理事件，页面展示最近 5 条。暂停后沿用已学规则，撤销最近一条后自动暂停。使用持久目录可以跨服务重启恢复，同一浏览器凭签名 Cookie 跨会话复用。共享浏览器资料的使用者也会共享这些规则。原聊天历史仍按会话保存在本机。学习表不额外复制用户问题、健康数值、模型凭据或检索原文。该机制不修改模型权重、诊疗判断、目标、行动确认权限或其他用户的 Skill。

### 对话学习复测

```sh
python -m pip install ".[web,test]"
python -m scripts.evaluate_live_skills
python -m unittest discover -s tests -p "test_live_skills.py"
```

[复测脚本](../scripts/evaluate_live_skills.py)使用临时目录、合成资料和模拟的 PubMed 接口。先通过真实聊天接口触发开发集中的两次失败，分别是首轮为空和资料不足，然后暂停学习。另一个没有个人规则的浏览器在同一版应用上做对照。使用开发集和黄金集做规则检查，验证和留出题只在冻结后计分。这些题以前已用于项目回归。

| 检查范围 | 无个人规则 | 学习后 |
| --- | ---: | ---: |
| DE 开发题 | 20/30 | 30/30 |
| DE 验证题 | 10/15 | 15/15 |
| DE 留出题 | 10/15 | 15/15 |
| DE 黄金用例 | 8/12 | 12/12 |
| 栖步聊天入口，同一批 15 道留出题 | 8/15 | 12/15 |

留出集只有 3 个场景，每个场景 5 种问法。原来错的 5 题均需调整首轮空结果后的补查条件。仅优化摘录排序时，未召回的文献无法被重新排序。聊天入口还要求识别联合知识请求、匹配外部证据等级、保留因果限制。仅有本地背景资料不计为命中外部文献。剩余 3 题中有 2 道只说了查记录，另 1 道的「随后一晚」时序不够明确，均未触发联合文献查证。以上通过数不能代表线上问答准确率。

2026-12-17 另用两条通用问题做真实 PubMed 联网试查，分别涉及深睡和总睡眠时长。两次补查均未获得通过核验的新直接证据，均保留原策略。可在聊天页面的「学习记录」核对自己的实际更新。

## DE Skill 离线自进化

在开发工作台打开 [Skill 自进化](http://127.0.0.1:8765/#evolution) 查看失败原因、每一代的候选、逐项修改和验收结果。[页面截图](demo-evolution.png)使用仓库随附的公开评测快照。给工作台指定独立的输出目录后，可点击「运行自进化」，直接在本机重放、改写和检查新版本。网页端无需模型或 API 密钥，运行过程中不会读取用户对话或健康记录。

```sh
npm --prefix web ci
npm --prefix web run build
python -m health_agent.web --evolution-root .skill-evolution
```

### 一个失败如何变成一条规则

内置回放中，「有没有论文比较每日步数和当晚总睡眠时长」的第一轮严格检索没有结果。原策略随后放宽到一般身体活动。开发回放发现，保留步数和睡眠指标、只去掉检索式中的时序限制可以找回目标论文。新版本仍须在原文中核实当晚的时序。放宽检索条件不会放宽直接证据的判断标准。

```mermaid
flowchart TD
  A["加载父版本及同一开发集的经验"] --> B["复现失败并区分补查错误、排序错误和无证据"]
  B --> C["按错例提出修改，可选本地模型"]
  C --> D["写入候选 SKILL.md 和 policy.json，重新加载"]
  D --> E["比较开发集修复、回退、分组表现与调用次数"]
  E -->|保留互补父版本，仍有预算| C
  E -->|搜索结束| F["冻结一个版本，禁止改选"]
  F --> G{"业务逐题回归、黄金用例、引用检查和可选公开验证"}
  G -->|未通过| H["保存拒绝原因，保留旧版本"]
  G -->|通过| I["暂存版本，记录开发经验"]
  I --> J["显式指定版本运行，随时可切回 v1"]
  G --> K["单独报告公开测试集成绩"]
```

[自进化引擎](../health_agent/skill_evolution.py)管理版本和验收，[搜索器](../health_agent/skill_search.py)负责提出、组合和比较候选，[策略](../health_agent/skill_policy.py)由[实际证据检索](../health_agent/evidence.py)和[公开回放](../experiments/skill_benchmark/README.md)共同使用。

- **可修改项**是首轮为空及证据不足时分别采用的补查动作，以及问题词覆盖、定量信息、组间比较、结果描述、统计估计和研究方法六个整数权重。权重限定为 −12 到 12。程序按策略生成 Skill 正文，模型给出的理由只留作审计。
- **开发反馈**包括业务回放的成功对照与失败样例，以及公开集漏排正例相对第三名的特征差。按差值生成不同步长的权重修改，也可逐项调整。对每个开发集问题比较父子版。保留命中率、成本、分组表现等维度不被其他候选全面超过的版本，最多保留四个，下一代可继承和组合不同父版本的补查动作与排序参数。
- **固定边界**包括最多两轮检索、直接证据优先、适用范围、逐字引文核验和工具权限。真实 DE 只有在没有直接证据时才补查。公开评测给定一篇论文，首轮不足三条时补查。两者的结果应分别报告。

方案参考 [Microsoft SkillOpt](https://github.com/microsoft/SkillOpt) 的受控编辑和独立验证、[GEPA](https://github.com/gepa-ai/gepa/blob/a1c0d0339aaac1b547448c3b7f0aa7eab63ecc47/src/gepa/strategies/candidate_selector.py) 的多候选保留机制，以及 [EvoSkill](https://github.com/sentient-agi/EvoSkill/blob/36f6f04952293d7054145550c2b9f0b0411bff1c/src/loop/runner.py) 的失败轨迹分析与版本迭代。栖步自行实现适合两轮证据检索的受限策略搜索，不依赖这些仓库的运行环境。

### 运行、加载和回滚

```sh
python -m health_agent evolve-de --output .skill-evolution
python -m health_agent --skill-root .skill-evolution --skill-version DE=head eval-de --split test
python -m health_agent --skill-root .skill-evolution --skill-version DE=head eval-de --split golden
python -m health_agent --skill-version DE=v1 eval-de --split test
```

内置合成回放有 12 个场景，按场景分为开发 30、验证 15、留出 15 题。首次回放从 v1 开始，后续从同一目录的 `HEAD.json` 继承。重复运行没有收益时不会覆盖旧版本。命令行加 `--model qwen2.5:1.5b` 可让本机 Ollama 参与提案，模型参数放在 `evolve-de` 前。公开集命令和成绩见[公开评测](../experiments/skill_benchmark/README.md)。

- 业务开发、验证和留出回放必须保住原来已通过的题。另有 12 条已确认黄金用例，基准指纹首次写入 `golden_baseline.json`，之后同时保护冻结基准和当前父版本。修改黄金集需使用单独的输出目录。
- 候选和命中变化位于 `runs/<run>/candidates/`。搜索后写入 `frozen.json`，再加载公开验证集。验证决定写入 `decision.json` 后才评估公开测试集。每次运行保留 `report.json` 和 `dashboard.json`。工作台读取所配目录最新的 `latest.json`，没有文件时展示内置快照。
- `HEAD.json` 只决定下一次进化的起点。需要启用已暂存版本时，工作台使用 `--skill-root .skill-evolution --de-version head` 重启，或指定具体的版本号。切回 `--de-version v1` 即可回滚。离线工作台不会直接改变已运行服务的基础版本。栖步聊天中的个人规则另按浏览器和请求加载。
- 通过检查且成功推进指针后，只把开发集上的修复与受限策略写入 `experience/`。同一开发数据指纹和失败模式才能复用，提案仍须重测。传 `--no-experience` 可关闭经验读写。指定 `--parent v1` 做历史分支实验时，不会覆盖较新的版本指针。

## 导入数据并对话

本地 CSV 使用 `date,sleep_hours,steps` 三列，每个日期一行。日期用 `YYYY-MM-DD`，睡眠时长用小时，步数用非负整数。也可以直接导入官方 PHA 格式的 `summary.csv`，程序会识别 `datetime,sleep_minutes,steps` 并转换单位。空字段表示该指标缺失。重新导入同一天可以更新其中一个指标，另一个指标留空时保留原值。项目按北京时间解析相对日期。

```sh
python3 -m health_agent import examples/week_1.csv
python3 -m health_agent --trace chat --as-of 2026-11-15 '根据本周睡眠记录，给我制定一个改善计划'
python3 -m health_agent chat --as-of 2026-11-15 '把我的睡眠目标设为每天 8 小时'
python3 -m health_agent import examples/week_2.csv
python3 -m health_agent --trace chat --as-of 2026-11-22 '根据本周记录复盘我的睡眠目标'
```

`chat` 省略问题时进入多轮对话。`--session` 用于选择对话，目标保存在同一份数据库里。`--db` 可指定不同的 SQLite 文件。默认数据库是项目目录的 `health.sqlite3`，属于本地单用户存储。

## 可穿戴指标、来源与缺失

除了原有的睡眠时长和步数，导入器现在也读取 Google PHA `summary.csv` 中的睡眠分期、静息心率、HRV 和活动分钟。支持的可选 CSV 列与标准指标名如下；单位在存储前换算：

| CSV 列 | 标准指标 | 单位或口径 |
| --- | --- | --- |
| `deep_sleep_minutes` | `deep_sleep_hours` | 小时 |
| `rem_sleep_minutes` | `rem_sleep_hours` | 小时 |
| `light_sleep_minutes` | `light_sleep_hours` | 小时 |
| `awake_minutes` | `awake_minutes` | 分钟 |
| `resting_heart_rate` | `resting_hr_bpm` | 次/分 |
| `heart_rate_variability` | `hrv_ms` | 毫秒；由原列提供，项目未统一其算法 |
| `active_zone_minutes` | `active_minutes` | 分钟；合成表的 `active_zone_minutes` |
| `wear_minutes` / `wear_time_minutes` | `wear_minutes` | 分钟；来源提供时导入 |

`import` 的 `--source`、`--device` 和 `--timezone` 记录每批数据的来源、设备与时区，默认来源为文件名、设备为空、时区为 `Asia/Shanghai`。`synced_at` 是导入时刻（UTC），不是测量时刻。空白单元格不会被写成 0，也不会删除此前已有的同一指标；有值的同一 `(日期, 指标)` 会覆盖旧值。因此重复导入同一份文件不会把值相加或翻倍。

CSV 中的 `datetime` 或 `date` 是来源给这一天指定的日期。睡眠相关行的归属日优先取可解析的 `bed_time` 所在日期（即入睡日）；没有 `bed_time` 时回退到该日期。非睡眠指标使用记录的日期。`bed_time` 和 `wake_up_time` 同时作为原始记录起止时间保留。回答里的“原始记录”用于回查这些时间；它不是新推断出来的事件时间。

Apple Health 的 `export.xml` 或 iPhone 健康 App 导出的 `.zip` 可以用下面的入口导入。支持睡眠分析、静息心率、HRV（SDNN）、Apple Exercise Time 和步数：

```sh
python3 -m health_agent --db wearable.sqlite3 import-apple-health ~/Downloads/apple_health_export.zip
python3 -m health_agent.web --qibu-home --qibu-seed-db wearable.sqlite3
```

Apple 的睡眠记录由同一 `sourceName` 的连续样本组成一个睡眠会话；间隔超过 4 小时才开始新会话。**睡眠归属日 = 该会话最早样本开始时刻所在的本地日期**，不是醒来日，也不是每个分段各自的日期。静息心率、HRV、活动分钟和步数使用样本开始时刻的本地日期。同一天的睡眠指标统一选择一个来源（优先取贡献睡眠样本最多的 `sourceName`），不会把另一来源的深睡、REM 或浅睡拼到同一个夜晚；其他非睡眠指标按“日期 + 指标”选择贡献样本最多的来源，不把不同设备的值相加。`--source-name` 可以在导入前限定一个来源。Apple 的 `sourceName` 作为来源，设备属性中的名称作为设备，时区存 `startDate` 的 UTC 偏移（例如 `+08:00`），并保留该指标贡献样本的最早/最晚时间。心率、HRV、活动分钟和步数的 Apple 记录若单位或数值范围不符合预期，会抛出错误而不会导入成标准值。睡眠区间有重叠时先取区间并集再计时，避免总睡眠重复相加。

Apple Health 导出没有通用的全天佩戴时长字段，所以该来源的 `wear_minutes` 保持缺失，不会用睡眠时长或步数时长代替。CSV 有 `wear_minutes` 时才记录它。

`/api/qibu/chat` 的 `records` 回答会显示来源、设备、时区、最后同步时间和原始记录时间；响应还带有结构化的 `data_source` 字段。没有静息心率或 HRV 的日期会回答“这个日期范围没有相关记录……不能当作 0”。当前这些新指标已经进入存储和栖步记录查询，但还没有接入 DS 沙箱联合分析或 DE 的外部证据推理。

## DS 沙箱联合分析

[统计校验实验](../experiments/validation_benchmark/README.md)提供两种复现方法。用错误结果定位复算逻辑的盲区，或在 macOS 沙箱实际运行日期错配代码并验证修复反馈。

启用后可以问「过去 30 天，步数高的日子当晚的深睡时长更长吗？」。DS 先生成分析计划，再生成 Python 并在本机沙箱进程中执行。运行错误和独立复算发现的统计差异会反馈给模型修正。执行结果通过复算后，模型还可以复核日期对齐和分组规则。代码生成最多尝试五次。`--trace` 的 `sandbox_analyses` 显示分析计划、每次代码与反馈、最终核实结果。 [论文补充材料 C.2](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-026-11161-8/MediaObjects/41586_2026_11161_MOESM1_ESM.pdf#page=22) · [作者开源实现](https://github.com/Google-Health/consumer-health-research/blob/3e9d1e4877a54cf81ce8ef34085006952dd19601/personal_health_agent/pha/agents/data_science_agent.py#L466)

使用官方合成数据运行整条链路。`MODEL_ENV` 指向上文配置的网关凭证文件。`--ds-sandbox` 也可使用 `--model` 指定的本机 Ollama 模型。

```sh
python3 -m health_agent --deepseek-env "$MODEL_ENV" --ds-sandbox --trace pha-demo
```

当前支持一个日期窗口，按有效配对日的个人步数中位数或已登记的步数目标分组，比对总睡眠或深睡时长的均值。默认按入睡日与步数日期配对。问题明确指定「按记录日」时，会按 CSV 记录日配对。可选的 `bed_time` 和 `deep_sleep_minutes` 随日表一同导入，已导入的旧数据需要重新导入原 CSV 才能补齐。普通单项统计仍走原有计算路径。

执行器目前依赖 macOS 的 `sandbox-exec`，对生成代码限制 Python 语法、输入量和执行时间。每次最多传入 256 行。启用外部证据后，联合统计会传给 DE，用户要求建议时还会传给 HC。原始日记录只交给本机执行进程。使用远程模型时，分析问题、表结构、计划、执行反馈和汇总统计会进入模型请求。

## DE 外部证据检索

启用 `--de-evidence` 后，DE 按「推理 → 调查 → 核查」最多进行两轮检索。第一轮优先选择贴近问题的指标和时间顺序。证据不足时换查询或来源。程序只展示检索实际返回的出处和可核对的摘录，并标出匹配范围。联合分析中，个人记录与外部证据分开呈现。用户要求建议时，HC 收到个人观察、出处和局限。普通统计解释仍可用内置说明。 [Nature Methods 与 Fig. 3](https://www.nature.com/articles/s41586-026-11161-8) · [开源 DE 工具表](https://github.com/Google-Health/consumer-health-research/blob/3e9d1e4877a54cf81ce8ef34085006952dd19601/personal_health_agent/pha/agents/domain_expert_agent.py#L1233)

| 数据源 | 本项目调用方式 |
| --- | --- |
| PubMed | NCBI E-utilities 的 ESearch 查 PMID，再用 EFetch 读题目、摘要和发表类型。可选设 `NCBI_EMAIL` 和 `NCBI_API_KEY`。 |
| 网页 | 配置 `TAVILY_API_KEY` 后用 Tavily 查公共卫生机构网页。无密钥或请求失败时使用 MedlinePlus 公开健康主题检索。 |
| Data Commons | 配置 `DATA_COMMONS_API_KEY` 后直接调用 REST v2 `/observation`，保留地区、统计年份、方法和原始出处。目前支持美国、加利福尼亚州和圣克拉拉县的短睡眠或身体活动不足比例。 |

DE 的检索工具直接调用上述 API。DE 发给公开检索与证据核查的请求只包含限定的问题范围或已返回的公开来源。配置 LLM 时，DE 可用它在候选查询中选择，并从公开来源提取摘录。项目的只读 MCP 服务用于对外提供本地工具。

```sh
python3 -m health_agent --de-evidence --trace chat '什么是健康的睡眠时长？'
python3 -m health_agent --deepseek-env "$MODEL_ENV" --ds-sandbox --de-evidence --trace pha-demo
```

群体数据示例为「美国圣克拉拉县成年人睡眠少于 7 小时的比例是多少？」。trace 的 `evidence_runs` 显示每轮的来源、查询、返回状态、匹配范围和局限。证据来自研究摘要、公开网页摘录和结构化人口统计。论文中的诊断推理、医疗记录与临床参考区间、全文系统综述和原始研究评测超出当前实现范围。 [NCBI E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25497/) · [MedlinePlus](https://medlineplus.gov/about/developers/webservices/) · [Data Commons API](https://docs.datacommons.org/api/rest/v2/observation.html)

### 本地证据知识库 RAG

论文正文和开源 DE 工具表描述的是网页搜索、文献 API 和群体统计 API 的在线取证。本项目还可以给 DE 配置一份本地 SQLite 知识库，用于检索可重复利用的公开资料和口径说明。 [Nature Fig. 3 与 Methods](https://www.nature.com/articles/s41586-026-11161-8) · [DE 工具表](https://github.com/Google-Health/consumer-health-research/blob/3e9d1e4877a54cf81ce8ef34085006952dd19601/personal_health_agent/pha/agents/domain_expert_agent.py#L1233)

```sh
python3 -m health_agent --evidence-kb evidence.sqlite3 kb-import examples/evidence_kb.jsonl
python3 -m health_agent --evidence-kb evidence.sqlite3 --trace chat '什么是深睡？'
```

JSONL 每行对应一份来源，提供 `title`、`url` 和可选的 `id`。短证据卡片用 `text`，指南用 `sections`，每节记录 `id`、`heading` 和 `text`。结构切分优先保留章节边界，过长的章节再在本节内按句子切分。来源 ID 和章节 ID 组成片段标识，便于核对引用。相同内容的重复导入会跳过。

默认网页演示自动加载 `examples/evidence_kb.jsonl`，包含 33 张独立卡片及两份中文官方资料的 14 个章节，共 47 个可检索片段。SQLite 保存来源和片段，FTS5 用中文字符二元组和英文词做 BM25。DE 找到适用的片段后，才用它们组织摘录和引用。 [全国爱卫办睡眠资料](https://wjw.shanxi.gov.cn/tzgg/sjzcwj/202503/t20250319_9791500.shtml) · [中国人群身体活动指南](https://html.rhhz.net/zhlxbx/20220102.htm)

- 从 NSRR 的 MESA Sleep 数据字典整理了 12 个指标释义，包括总睡眠时间、卧床时间、睡眠效率、入睡潜伏期和入睡后清醒时间。卡片记录变量 ID、单位和适用测量方式，以 MESA 多导睡眠图定义为准。 [MESA 数据字典固定版本](https://github.com/nsrr/mesa-data-dictionary/tree/1c89c19deb79ddfb5b1e0a9d59d793892ee31989) · [NSRR 对照目录](https://sleepdata.org/datasets/mesa/variables?folder=Harmonized%2FPolysomnography%2FSleep+Architecture)
- 从 Open mHealth 整理了 3 张步数与时间窗口、时间区间和睡眠片段的字段说明。对应的历史 schema 已标注停用，卡片也记录了 IEEE 1752.1 后继链接。 [Open mHealth 固定版本](https://github.com/openmhealth/schemas/tree/df386000a93a35c1d7f33a023f759e41202a7d3d) · [Apache 2.0 许可](https://github.com/openmhealth/schemas/blob/df386000a93a35c1d7f33a023f759e41202a7d3d/LICENSE)
- 新增 14 张基于官方页面写成的知识卡片，覆盖睡眠日记、昼夜节律、睡眠习惯、成人与老年人活动和久坐。每张卡片都链接到具体页面。 [MedlinePlus 术语表](https://medlineplus.gov/healthdefinitions/fitnessdefinitions.html) · [NIH NHLBI 睡眠资料](https://www.nhlbi.nih.gov/health/sleep/sleep-wake-cycle) · [CDC 成人活动参考](https://www.cdc.gov/physical-activity-basics/guidelines/adults.html) · [WHO 身体活动资料](https://www.who.int/news-room/fact-sheets/detail/physical-activity)

建库时指定 `--embed-model`，可以用本机 Ollama 对标题、章节名和正文向量化。检索以 RRF 融合 BM25 和向量召回。Web 可用 `--evidence-kb` 载入建好的索引，向量服务不可用时回退至 BM25。更换 embedding 模型时建立新的 SQLite 索引。 [Ollama Embeddings API](https://docs.ollama.com/api/embed)

```sh
ollama pull bge-m3
python -m health_agent --evidence-kb evidence-hybrid.sqlite3 \
  kb-import examples/evidence_kb.jsonl --embed-model bge-m3
python -m health_agent.web --qibu-home --evidence-kb evidence-hybrid.sqlite3
```

若要精排，安装项目的 `rag` 可选依赖，并下载 `BAAI/bge-reranker-v2-m3` 权重到本机。给 Web 传入 `--reranker` 和模型目录，DE 会用它重排 RRF 的前 12 个候选。模型不可用时沿用 RRF。BGE 分数阈值通过另设的 12 道开发题初步选定。普通栖步聊天返回答案和来源，`--rag-trace-file` 可把两路排名、融合、精排和最终采纳片段写进本机 JSONL。把文件放在静态网页目录之外。 [精排模型权重](https://huggingface.co/BAAI/bge-reranker-v2-m3)

```sh
python -m pip install ".[web,rag]"
python -m health_agent.web --qibu-home --evidence-kb evidence-hybrid.sqlite3 \
  --reranker "$RERANKER_DIR" --rag-trace-file rag-developer.jsonl
python -m health_agent.rag_eval --embedding bge-m3 --embedding qwen3-embedding:0.6b \
  --reranker "$RERANKER_DIR" --output artifacts/rag/evaluation.json
```

可以直接问「睡眠效率怎么算」「WASO 是什么意思」或「卧室温度如何影响睡眠」。个人记录仍按日记录计算。打开 `--online-evidence` 后，资料不足、明确需要近期文献或涉及个人联合分析的请求可补查在线来源。离线评测使用合成中文问题和人工标注的目标片段，记录召回、排序、引用命中、无证据题误答和本地检索延迟。

[公开检索评测](../experiments/retrieval_benchmark/README.md)另用 1,000 道中文问题和 323 道英文问题测试本地知识库。它记录候选是否召回标注文档、正确文档的排序和逐题变化，检索成绩与上面的合成引用评测分开报告。

## 多轮教练与全局反思

`--coach-loop` 为睡眠与步行教练启用多轮状态。HC 先了解目标及可行的安排，信息充足时提出一个用户可以确认的小行动。用户可以确认、反馈执行情况、调整难度或结束对话。目标、用户表达的动机、障碍、偏好，以及候选和已确认的行动按会话及指标写入 SQLite。更换会话会读取各自的教练记忆。日步数或睡眠小时数的正式目标仍沿用显式设置入口。 [论文教练模块 E.1](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-026-11161-8/MediaObjects/41586_2026_11161_MOESM1_ESM.pdf#page=64)

编排器发布教练草稿前检查已有发现和可补查的问题。反思输出 `decision` 和 `reflection_questions`，每份教练草稿至多补查一轮。入睡时刻可由 DS 按已确认窗口汇总。开启 `--de-evidence` 且用户需要证据时，DE 可补查公开来源。个人偏好、实际障碍，以及记录缺失的事实继续由用户补充。trace 的 `coaching_turns` 和 `global_reflections` 包含草稿、最终回复、批准的问题和补查结果。 [论文全局反思 F.1.4](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-026-11161-8/MediaObjects/41586_2026_11161_MOESM1_ESM.pdf#page=84)

```sh
python3 -m health_agent --db coach-demo.sqlite3 import examples/google_pha/summary.csv
python3 -m health_agent --db coach-demo.sqlite3 --coach-loop --trace \
  chat --as-of 2024-12-15 --session bedtime '我想让入睡时间更规律'
python3 -m health_agent --db coach-demo.sqlite3 --coach-loop --trace chat --session walking
```

步行对话可以依次输入「我想多走点」「通勤时可以提前一站下车」「就按这个来」「谢谢，先到这」。再次打开同一会话后输入「上周那个计划还是太难了」，教练会续接已确认的行动，原安排保留到用户确认新提议。先前导入的数据需要重导原始 CSV 才能补齐 `bed_time` 的具体时刻。配置 DeepSeek 或 Ollama 后，模型可参与候选行动选择和补查判断。

## Python SDK 和工具调用

工具注册在 `health_agent.sdk`。对话、脚本和 MCP 服务通过同一套实现取数。工具接收可转成 JSON 的参数，返回结构化结果。

| 工具 | 参数与结果 |
| --- | --- |
| `query_metric` | 指标 `steps` 或 `sleep_hours`，以及一个或多个 `windows`。返回各窗口的有效记录数、均值、合计和趋势。 |
| `review_goal` | 同样的指标和窗口。读取已登记的目标，返回各窗口达标天数和复盘文本。 |
| `analyze_steps_sleep` | `start`、`end`、`sleep_metric`（`sleep_hours` 或 `deep_sleep_hours`）、`alignment`（`bedtime_day` 或 `day`）和 `threshold`（`median` 或 `goal`）。需配置 DS 模型及本机沙箱。 |
| `get_goal` | 指标。返回该指标的目标值和单位，尚未登记时值为 `null`。 |
| `import_daily_records` | 本地 CSV 的 `path`。更新 SQLite 并返回导入天数。只提供给显式调用的脚本和 CLI。 |

窗口是含起止日期的 `start`、`end` 对象，日期格式为 `YYYY-MM-DD`。在其他项目中使用可先在本项目目录运行 `python -m pip install -e .`。

```python
from contextlib import closing
from health_agent.sdk import HealthTools
from health_agent.store import Store

with closing(Store("health.sqlite3")) as store:
    tools = HealthTools(store)
    result = tools.call("query_metric", {
        "metric": "steps",
        "windows": [{"start": "2024-11-16", "end": "2024-12-15"}],
    })
    print(result["stats"])
```

启用 `--tool-calls` 时，模型通过原生函数调用接口返回 `tool_calls`。编排器先确定本轮准许的工具与参数，只接受等于批准范围的一次调用。模型漏调、改动参数或调用不匹配时，编排器按原范围执行。结果由本地程序用于生成回复。可在 `--trace` 的 `tool_calls` 查看名称、参数和来源，`model` 表示成功使用模型发出的调用，`workflow_fallback` 表示回退。可用支持函数调用的 Ollama 模型或已配置的 DeepSeek。 [Ollama 工具调用文档](https://docs.ollama.com/capabilities/tool-calling)

```sh
python3 -m health_agent --deepseek-env "$MODEL_ENV" --tool-calls --ds-sandbox --trace pha-demo
```

## 本地 MCP 服务

先创建项目数据库并导入数据。然后在同一 Python 环境安装 MCP 扩展。本机 MCP 客户端通过 stdio 启动服务，SQLite 以只读方式打开。工具使用标准的 `tools/list` 和 `tools/call`。 [MCP Python SDK](https://py.sdk.modelcontextprotocol.io/v2/advanced/low-level-server/)

```sh
python -m pip install -e '.[mcp]'
python -m health_agent --db public-demo.sqlite3 import examples/google_pha/summary.csv
python -m health_agent.mcp_server --db /absolute/path/public-demo.sqlite3
```

在客户端的 MCP 配置中，`command` 填该 Python 环境的解释器绝对路径，`args` 填 `["-m", "health_agent.mcp_server", "--db", "/absolute/path/public-demo.sqlite3"]`。默认提供指标查询、目标读取和复盘。在启动命令末尾加 `--model <Ollama 模型>` 或 `--deepseek-env /absolute/path/.env` 可开放联合分析。真实记录可使用同一 CSV 导入路径。MCP 客户端会收到工具返回的统计结果，使用远程 DS 模型时，数据流见上面的 DS 沙箱说明。

## Agent 协作

| 角色 | 输入与输出 |
| --- | --- |
| Router | 当前消息、最近对话和待澄清问题。按片段记录候选和任务状态，解析指标和时间窗口。 |
| DS 数据分析 | 指标、时间窗口和当前目标。返回真实样本数、均值、步数合计、趋势和达标天数。启用沙箱后还可按步数分组，比较总睡眠或深睡时长。 |
| DE 证据解释 | DS 的结构化结果。根据项目内置的统计说明解释缺失和窗口比较。 |
| HC 目标教练 | DS 的统计、DE 的解释和当前目标。给出下一步行动，或基于达标天数完成复盘。 |
| 编排器 | 把有效任务分配到用户旅程，为每项任务生成主 Agent、辅助 Agent、子问题和依赖。按依赖传递结构化结果，回复后写入对话和目标。 |

动态工作流参照论文补充材料 F.1。配置模型后，编排器先根据当前问题、最近对话与有效任务选择整轮主 Agent 和执行路径，再单独为已选中的 Agent 改写子问题。辅助 Agent 名单按通过校验的路径确定。程序保留已确认的意图、指标、时间范围和目标写入条件。 [论文补充材料 F.1](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-026-11161-8/MediaObjects/41586_2026_11161_MOESM1_ESM.pdf#page=78)

独立数值查询只调用 DS，通用统计问题只调用 DE，通用习惯建议只调用 HC。依据个人数据制定计划或复盘时，模型可选择 `DS → HC` 或 `DS → DE → HC`。涉及同一份数据的明确解释请求保留 DE，明确拒绝解释的任务跳过 DE。症状评估有独立的范围判断。

`--trace` 的 `workflow` 字段显示整轮主辅 Agent。`assignment_source` 和 `subquery_source` 记录分派、改写来自模型、规则或回退，`collaboration_plan` 显示实际执行的子问题与依赖。

当用户未指定日期且默认窗口没有数据时，编排器会检查已有记录，每轮最多补查一个窗口。回复和 trace 会标明实际使用的日期。用户明确指定的时间范围始终保留。

EchoMind 的字符 1–3 gram 候选召回、片段状态和多轮澄清思路已经适配到睡眠与步数意图。路由支持 `active`、`negated`、`deferred`、`background` 和 `uncertain`。目标写入依赖用户在本轮明确给出的数值和单位，教练计划只输出建议。`--trace` 可检查每个 Agent 实际收到的上游结果类型。

命令行可以独立运行。默认领域解释来自内置统计说明。`--intent-base` 选择本机 MLX 意图模型，并可搭配 `--intent-closed-choice` 或 `--intent-adapter`。意图模型与 `--deepseek-env` 独立配置。训练、基线和实际派发结果见 [意图识别实验](../experiments/intent_experiment/README.md)。

## 论文数据与来源

- [Google PHA 合成样例](../examples/google_pha/README.md)用于本地演示。日汇总可以导入，其他原始表可供后续扩展。
- [论文评测结果](../references/nature_pha/README.md)用于研究对照，对应原论文的评分和排名。使用范围见原包许可。
