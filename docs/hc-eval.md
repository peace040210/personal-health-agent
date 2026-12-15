# HC 离线评测

30 条合成任务通过栖步正在使用的 FastAPI 接口运行。每个任务用独立的临时 SQLite 和浏览器身份。默认固定工作日，周末用例使用周六。会话里可以明确模拟确认行动、记住或移除记忆，以及切换会话。

| 评测 | 检查内容 |
| --- | --- |
| 程序 | 行动类型、日期、周期和分钟数，旧提议是否失效，实际确认状态，长期记忆与回复恢复。逐轮验证聊天接口是否绕过显式确认。 |
| LLM Judge | 判断是否追问了真正缺失的信息，以及答复是否遵守用户已给的约束。输出通过、失败或无法判断，判分引用在原回复中逐字核对。 |
| 人工复核 | 逐例填写各维度判定。复核绑定对话、答复和程序检查的指纹，汇总时对比 Judge 和人工结果。 |

评审模型还会处理 12 道预标注参照题，报告一致项目和错误放行数。这些参照由测试作者编写，项目的真人复核单独记录。评测使用用户端 API，浏览器交互继续由 Playwright 验收。

## 运行

从项目根目录运行，安装 Web 和测试依赖。

```sh
python -m pip install ".[web,test]"
python -m health_agent eval-hc --output artifacts/hc-eval/rules
python -m health_agent --deepseek-env "$MODEL_ENV" eval-hc \
  --judge-deepseek-env "$JUDGE_ENV" --workers 4 \
  --output artifacts/hc-eval/model
```

`MODEL_ENV` 是 Agent 使用的配置路径，`JUDGE_ENV` 是评审配置路径。也可以用 `--judge-model` 指定本机 Ollama 模型。两者可以来自同一供应商，报告会注明各自模型。省略 Judge 参数时，只运行程序检查。

每次输出 `report.md`、`report.json`、`blind-review.md` 和 `human-review.json`。人工盲评使用 `blind-review.md` 的对话和逐项标准。把对应维度的 `null` 改成 `pass`、`fail` 或 `uncertain`，然后执行下面的命令。汇总使用已经跑出的答复。

```sh
python -m health_agent eval-hc \
  --from-report artifacts/hc-eval/model/report.json \
  --human-labels artifacts/hc-eval/model/human-review.json \
  --output artifacts/hc-eval/model-reviewed
```

Judge 目前用于离线找错例。改 Skill 或路由时，用相同任务和评分规则对比版本，并独立查看程序检查、Judge 判断和人工复核意见。
可给 `--from-report` 同时指定评审模型，在同一份答复上重评分，便于对比 Judge 版本。模型返回格式无效时会重试一次，仍无法校验的结果记为无法判断。
