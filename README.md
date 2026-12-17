# 栖步 · Personal Health Agent

一个用于个人睡眠与运动数据的多 Agent 应用。它把记录查询、证据检索和健康教练拆成三个可独立运行的 Agent，由编排器按任务组合。上手使用 365 天合成记录，无需 API 密钥；记录层同时支持睡眠分期、静息心率、HRV、活动分钟和 Apple Health 导出。

[快速开始](#快速开始) · [架构](#架构) · [评测](#评测) · [开发指南](docs/guide.md) · [许可证](LICENSE)

![栖步用户端的健康概览](docs/qibu-user-overview.png)

## 快速开始

在仓库根目录运行。需要 Python 3.11 或更新版本。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[web]"
python -m health_agent.web --qibu-home --qibu-data-dir .qibu-data
```

打开 [栖步用户端](http://127.0.0.1:8765/qibu/#chat)，依次问「昨晚睡了多久」「那深睡呢」，也可以问「昨晚静息心率」「昨晚 HRV」「昨晚活动分钟」或「昨晚睡眠分期」。查询以样例日期 2024-12-15 为基准，追问会沿用上一轮的日期。回答会显示来源、设备、时区和最后同步时间。也可以说「今天午休十分钟」，确认后在「我的计划」查看。刷新可恢复同一浏览器的会话。CSV 新增列、Apple Health 导出导入、缺失与睡眠归属日的口径见[开发指南](docs/guide.md)。

试试[对话中的 Skill 自进化](docs/guide.md#对话中的-skill-自进化)。本地模式可确认个人说法。要让 DeepSeek 分析失败并生成技能，在启动命令末尾加上 `--skill-deepseek-prompt`，在终端安全输入密钥，然后在聊天页的「学习记录」勾选「允许 DeepSeek 分析失败原因」。问「从2024年1月21日算起的一周里，哪天我的深睡时长最短？具体是多少？」。打开学习记录查看诊断、执行参数和核验结果，或撤销更新。

用户端、开发工作台和命令行共用[十类业务意图](experiments/intent_experiment/README.md#业务意图)。先问「过去七天我的静息心率是多少」，再问「那最高的是哪一天」，可以看到助手沿用指标和时间范围，改为计算最高值及对应日期。用户端设置目标时需要再回复「确认设置」才会保存。

[十类中文路由评测](experiments/intent_experiment/README.md#十类中文路由评测)按来源区分公开原题、中文翻译与项目补充题，并分别核对意图、指标、统计操作及日期。

在 Apple Silicon 上，Web 启动命令可自动加载本机的 Qwen3-4B 意图模型和 LoRA。先说「上周的步数」，再问「那合计呢」，可以检查模型如何利用前文。打开 [运行状态](http://127.0.0.1:8765/api/demo) 查看 `capabilities.intent_model`。没有本地权重时仍可运行规则版。模型路径、PHIA 中文例句许可、关闭方法和评测见[意图识别实验](experiments/intent_experiment/README.md#网页接入)。

开发工作台展示 Agent 分派、工具调用和评测轨迹。安装 Node.js 22 后执行 `npm --prefix web ci` 和 `npm --prefix web run build`，然后去掉 `--qibu-home` 重启服务并打开 [开发工作台](http://127.0.0.1:8765/)。工作台默认提供联合分析和 Skill 评测回放。

配置语言模型时，使用 `--model` 连接本机 Ollama，或复制 [.env.example](.env.example) 并用 `--deepseek-env .env` 连接并行智算云。此时用户问题和相关对话状态会发往所选模型端点。在线取证通过 `--online-evidence` 开启，外部来源使用当前进程的环境变量。生成代码的实时沙箱执行依赖 macOS 的 `sandbox-exec`。

## 架构

```mermaid
flowchart LR
    U["栖步 · Web / CLI"] --> O["意图路由与动态编排"]
    O --> DS["DS · 日期对齐、统计与沙箱复算"]
    O --> DE["DE · 本地 RAG 与公开证据"]
    O --> HC["HC · 多轮追问、计划与复盘"]
    DS --> DE
    DS --> HC
    DE --> HC
    HC --> C["确认后保存行动或记忆"]
    C --> S["SQLite"]
```

- **工具调用** 使用同一套 Python SDK 校验参数并调用数据工具，也通过 stdio MCP 提供只读接口。
- **渐进式披露** 编排时读取 Skill 名称和描述，执行时加载正文，具体分支按需加载参考材料。
- **确认与持久化** 当天行动和长期限制分别处理。用户确认后才保存长期限制，后续会话可复用支持的限制。
- **[对话中的 Skill 自进化](docs/guide.md#对话中的-skill-自进化)** DeepSeek 分析脱敏的失败决策或纠正信号，生成、修订只读查询或文献补查技能。栖步在本地核验、按浏览器保存，通过后自动生效。[查看学习逻辑](health_agent/live_skills.py)
- **[离线 Skill 搜索](docs/guide.md#de-skill-离线自进化)** 用固定的检索结果比较不同补查策略和证据排序权重，验证通过后暂存，部署时显式选择。[查看工作台](docs/demo-evolution.png)

## 评测

| 实验 | 结果 | 复现资料 |
| --- | --- | --- |
| 十类中文意图路由 | 固定现有 LoRA，在 1,031 条中文开发题上重构前后同题回放，意图准确率由 63.72% 提升至 95.05%，触发本地分类器的请求由 168 条降至 10 条 | [三组对照、题源与局限](experiments/intent_experiment/README.md#十类中文路由评测) |
| Qwen3-4B-Instruct-2507 BF16 LoRA | 新场景合成分类由 125/140 提升至 135/140，有效任务派发全对由 22/24 提升至 23/24 | [训练与逐例评测](experiments/intent_experiment/README.md) |
| 中文文档检索 | 在 MedicalRetrieval 的 1,000 道中文开发题上，从 100,999 篇文档中检索。BM25 召回后用 BGE 重排，前三命中率从 32.1% 提升至 38.0%。615 题的标注文档未进入前 12 个候选 | [检索对照与漏召回分析](experiments/retrieval_benchmark/README.md) |
| 英文文献检索 | BEIR NFCorpus 的 323 道测试题中，BM25、融合 BGE-M3 向量召回、融合后重排的前三命中率依次为 54.18%、62.23%、63.78% | [分步对照和置信区间](experiments/retrieval_benchmark/README.md#英文检索结果) |
| DeepSeek 对话学习 | 60 道开发题中自动修复 2 道并冻结技能。在 544 道 LifeAgentBench 中文改编题上，最终版通过真实 HTTP 聊天接口答对 507 → 521 道，修复 14 道，退步 0 道。改善均来自睡眠极值子问。另 60 道验证题答对 56 → 58 道。该题集在开发中重复使用。 | [题目来源、逐项评分和局限](experiments/live_chat_benchmark/README.md) |
| 本地联合检索回归 | 15 道合成留出题中，联合检索模块通过数从 10 提升到 15，聊天入口通过数从 8 提升到 12。这项回归使用模拟检索服务，未调用 DeepSeek。 | [小样本回归](docs/guide.md#对话学习复测) |
| DE Skill 离线搜索 | 5 代共评估 40 个候选。在 Evidence Inference 2.0 的 295 篇测试论文、1,046 道题上，前三条摘录命中率从 43.69% 提升至 51.91%，修复 103 题、退步 17 题 | [公开评测与消融](experiments/skill_benchmark/README.md) · [工作台和版本管理](docs/guide.md#de-skill-离线自进化) |
| 统计结果校验 | 用同一份合成记录的 338 个重叠窗口注入 8 类错误，拦截全部 3,610 份统计量发生变化的结果。同组配对互换未改变汇总值，无法靠汇总复算识别 | [故障注入与沙箱执行](experiments/validation_benchmark/README.md) |
| 用户端浏览器验收 | 6 个场景覆盖追问、改口、确认、会话恢复、缺数据和故障重试 | [验收脚本](scripts/qibu_acceptance.mjs) · [运行步骤](docs/qibu-pilot.md) |

```sh
python -m pip install ".[web,mcp,test]"
python -m unittest discover -s tests
node --test user-web/tests/health.test.mjs
python -m health_agent eval-de --split test
python -m health_agent --skill-root examples/evolved-skills \
  --skill-version DE=de-20261123-084104-9d44e9-g1-c1 eval-de --split test
```

## 数据与许可

项目代码采用 [Apache-2.0](LICENSE)。演示使用公开合成数据，来源和第三方许可见 [NOTICE](NOTICE)。项目供健康记录分析与 Agent 开发演示使用。
