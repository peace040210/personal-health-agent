import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { createHealthData } from '../dist/health.mjs'
import { createAgentClient } from '../dist/agent-client.mjs'
import { analysisStatus, learningRecord, learningReply, repairExpired } from '../dist/learning.mjs'

const dataset = JSON.parse(readFileSync(new URL('../dist/data.json', import.meta.url)))
const health = createHealthData(dataset)

test('the overview and questions use the requested date window', () => {
  assert.equal(health.summary(7).rows.length, 7)
  assert.equal(health.summary(30).first, '2024-11-16')
  assert.match(health.reply('过去7天一共走了多少步？', 30).title, /62,058/)
  assert.match(health.reply('我想知道过去七天平均走了多少步', 30).title, /8,865/)
})

test('the comparison groups by median and pairs sleep by bedtime date', () => {
  const answer = health.reply('过去30天，步数高的日子当晚深睡更长吗？', 7)
  assert.match(answer.title, /多睡 1.3 分钟/)
  assert.match(answer.lines[0], /30 个可配对日期/)
  assert.match(answer.lines[1], /不能据此判断/)
})

test('definitions and coach actions stay within the demo scope', () => {
  assert.match(health.reply('深睡和总睡眠有什么区别？', 7).link.url, /^https:/)
  assert.equal(health.reply('帮我定个步行计划', 7).plan, '午饭后散步十分钟')
  assert.match(health.reply('帮我诊断一下', 7).title, /咨询专业人士/)
})

test('infant sleep guidance is age-specific and accepts an age-only follow-up', () => {
  const reply = health.reply('婴儿每天睡几小时合适', 7)
  assert.match(reply.lines[0], /0–3 个月.*14–17 小时/)
  assert.match(reply.lines[1], /4–12 个月.*12–16 小时.*含小睡/)
  assert.equal(reply.awaitingSleepAge, true)
  assert.equal(new URL(reply.link.url).hostname, 'www.cdc.gov')
  const followup = health.reply('六个月', 7, { awaitingSleepAge: reply.awaitingSleepAge })
  assert.match(followup.lines[0], /每 24 小时.*12–16 小时/)
  assert.match(health.reply('2个月大的宝宝每天睡多久？', 7).lines[0], /14–17 小时/)
  assert.match(health.reply('1岁孩子每天睡几小时合适？', 7).lines[0], /11–14 小时/)
})

test('personal statistics and a turn ending never inherit an age suggestion', () => {
  const context = { awaitingSleepAge: true }
  assert.match(health.reply('过去七天我平均睡多久', 7, context).title, /睡眠日均/)
  assert.equal(health.reply('没什么', 7, context).title, '好的，先聊到这里。')
  assert.equal(health.reply('没什么', 7, context).awaitingSleepAge, undefined)
  assert.equal(health.reply('六个月', 7).awaitingSleepAge, undefined)
  assert.equal(health.reply('那今天几号？', 7).title, '这类问题暂不在演示范围内')
})

test('last-night requests use the date of going to bed and retain it across follow-ups', () => {
  const first = health.reply('我昨天晚上睡了几小时', 7)
  assert.equal(first.title, '当晚睡眠 6 小时 35 分')
  assert.match(first.lines[0], /2024-12-14.*入睡日/)
  assert.match(first.lines[1], /入睡 23:07.*次日 05:42.*深睡 1 小时 13 分/)
  const context = { lastMeasurement: first.measurement }
  const next = health.reply('昨天晚上的数据', 30, context)
  assert.equal(next.title, first.title)
  assert.deepEqual(next.measurement, first.measurement)
  assert.equal(health.reply('那深睡呢？', 30, context).title, '当晚深睡 1 小时 13 分')
  assert.equal(health.reply('那今天几号？', 7, context).title, '这类问题暂不在演示范围内')
})

test('supports explicit dates and reuses the metric when the user changes the window', () => {
  const first = health.reply('2024-12-12 晚上睡了多久', 30)
  assert.equal(first.title, '当晚睡眠 7 小时')
  const revised = health.reply('那前晚呢？', 7, { lastMeasurement: first.measurement })
  assert.equal(revised.title, '当晚睡眠 7 小时 15 分')
  assert.equal(health.reply('两天前的睡眠数据', 7).title, revised.title)
  const priorWeek = health.reply('上周呢？', 30, { lastMeasurement: first.measurement })
  assert.match(priorWeek.lines[0], /2024-12-02 至 2024-12-08/)
})

test('invalid and missing dates never return a silent default average', () => {
  const missing = health.reply('2026-11-22 晚上睡了多久', 7)
  assert.equal(missing.title, '这个时间范围没有睡眠记录')
  assert.match(missing.lines[0], /2026-11-22/)
  assert.equal(health.reply('2024-02-30 睡眠记录', 7).title, '需要确认查询日期')
  assert.equal(health.reply('昨天和今天的睡眠记录', 7).title, '需要确认查询日期')
  assert.equal(health.reply('昨天晚上走了多少步？', 7).title, '步数记录按整天汇总')
})

test('a nap request proposes one action today and preserves the stated duration', () => {
  const reply = health.reply('我今天需要午休十分钟', 7)
  assert.equal(reply.title, '今天午休 10 分钟')
  assert.deepEqual(reply.todayAction, { kind: 'nap', minutes: 10 })
  assert.equal(reply.plan, undefined)
  assert.deepEqual(health.reply('我中午只有一刻钟可以午休', 7).todayAction, { kind: 'nap', minutes: 15 })
  assert.deepEqual(health.reply('今天下午想散步 20 分钟', 7).todayAction, { kind: 'walk', minutes: 20 })
  assert.equal(health.reply('今天不想安排午休十分钟', 7).todayAction, undefined)
  assert.equal(health.reply('帮我制定一周走路计划', 7).todayAction, undefined)
})

test('a draft action can be clarified or revised and is never proposed for another date', () => {
  const draft = health.reply('我今天想午休', 7)
  assert.equal(draft.title, '你想安排多长时间？')
  assert.equal(draft.todayAction, undefined)
  const context = { pendingTodayAction: draft.pendingTodayAction }
  assert.deepEqual(health.reply('那就十五分钟', 7, context).todayAction, { kind: 'nap', minutes: 15 })
  assert.deepEqual(health.reply('改成五分钟', 7, context).todayAction, { kind: 'nap', minutes: 5 })
  assert.equal(health.reply('明天想午休十分钟', 7, context).todayAction, undefined)
  assert.equal(health.reply('我今天已经午休了十分钟', 7).todayAction, undefined)
  assert.equal(health.reply('昨天午休了几分钟', 7).title, '这里没有单独的午休记录')
})

test('learning reads and writes use the selected conversation and the displayed version', async t => {
  const calls = []
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    calls.push([path, options.body ? JSON.parse(options.body) : options.cache])
    return Response.json({ ok: true })
  })
  const client = createAgentClient()
  const first = client.current()
  await client.learning()
  await client.changeLearning('pause', 0)
  const second = crypto.randomUUID()
  client.select(second)
  await client.changeLearning('resume', 2)
  await client.changeLearning('rollback', 3)
  const turn = crypto.randomUUID()
  await client.repair(turn, 'steps')
  assert.deepEqual(calls, [
    ['/api/qibu/learning?session_id=' + first, 'no-store'],
    ['/api/qibu/learning', { session_id: first, operation: 'pause', version: 0 }],
    ['/api/qibu/learning', { session_id: second, operation: 'resume', version: 2 }],
    ['/api/qibu/learning', { session_id: second, operation: 'rollback', version: 3 }],
    ['/api/qibu/repair', { session_id: second, turn_id: turn, metric: 'steps' }],
  ])
})

test('a stale correction preserves the server explanation for the user', async t => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({ detail: '该回复已处理。' }, { status: 409 }))
  await assert.rejects(createAgentClient().repair(crypto.randomUUID(), 'steps'),
    { status: 409, message: '该回复已处理。' })
})

test('paused learning still lists current rules and the five latest events as text', () => {
  const state = { enabled: false, version: 2, failures: 3, rules: ['“<步>”指步数'],
    recent: Array.from({ length: 6 }, (_, i) => ({ summary: '记录' + i, at: '2026-12-17T0' + i + ':00:00Z' })) }
  const html = learningRecord(state)
  assert.match(html, /已暂停.*v2.*失败 3 次/)
  assert.match(html, /“&lt;步&gt;”指步数/)
  assert.match(html, /记录5.*记录4.*记录3.*记录2.*记录1/)
  assert.doesNotMatch(html, /记录0/)
  assert.match(learningRecord({ enabled: true, version: 0, failures: 0, rules: [], recent: [] }),
    /学习中.*v0.*失败 0 次.*还没有学会新规则/)
})

test('only the latest failed reply offers repair and old notes are labelled as historical', () => {
  const reply = { learning_note: '处理 <提示>', repair: {
    turn_id: crypto.randomUUID(), options: [{ metric: 'steps', label: '步数' }, { metric: 'sleep', label: '<睡眠>' }],
  } }
  const offered = learningReply(reply, { historical: true })
  assert.match(offered, /历史提示.*处理 &lt;提示&gt;/)
  assert.ok(offered.includes('data-turn-id="' + reply.repair.turn_id + '"'))
  assert.match(offered, /data-repair-metric="steps".*步数.*&lt;睡眠&gt;/)
  assert.doesNotMatch(learningReply(reply, { historical: true, latest: false }), /data-repair-metric/)
  assert.doesNotMatch(learningReply({ learning_note: '已按步数重新计算' }), /data-repair-metric|历史提示/)
  assert.equal(learningReply({}), '')
})

test('a previous offer stays expired after resuming learning or changing the reference date', () => {
  const offer = { version: '0', asOf: '2024-12-15' }
  assert.equal(repairExpired(offer, { version: 0 }, '2024-12-15'), false)
  assert.equal(repairExpired(offer, { version: 2 }, '2024-12-15'), true)
  assert.equal(repairExpired(offer, { version: 0 }, '2024-12-16'), true)
  assert.equal(repairExpired({}, { version: 1 }, '2024-12-15'), false)
})

test('a correction is sent only to the local feedback endpoint, independently of AI consent', async t => {
  const calls = []
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    calls.push([url, init.method, JSON.parse(init.body)])
    return Response.json({ ok: true })
  })
  const client = createAgentClient()
  const session_id = client.current()
  const turn_id = crypto.randomUUID()
  const correction = '我想看昨天步数的平均值'
  await client.feedback(turn_id, correction)
  await client.changeLearning('enable_ai', 1)
  await client.changeLearning('disable_ai', 2)
  assert.deepEqual(calls, [
    ['/api/qibu/feedback', 'POST', { session_id, turn_id, correction }],
    ['/api/qibu/learning', 'POST', { session_id, operation: 'enable_ai', version: 1 }],
    ['/api/qibu/learning', 'POST', { session_id, operation: 'disable_ai', version: 2 }],
  ])
})

test('the newest eligible answer has a short correction form without a prefilled prompt', () => {
  const answer = { feedback: { turn_id: crypto.randomUUID(), message: '原始问法' } }
  const html = learningReply(answer)
  assert.match(html, /没解决.*correction-form.*maxlength="160".*重新计算/)
  assert.doesNotMatch(html, /原始问法/)
  assert.equal(learningReply(answer, { latest: false }), '')
  assert.equal(learningReply({ feedback: {} }), '')
  assert.equal(learningReply({ intent: 'query' }), '')
})

test('AI opt-in is distinct from learning, availability and local rule activation', () => {
  const ai = { available: true, enabled: true, model: 'deepseek-chat', pending: 2 }
  assert.equal(analysisStatus({ enabled: true }), '')
  assert.match(analysisStatus({ enabled: true, ai }), /已允许.*deepseek-chat.*待处理 2 条/)
  assert.match(analysisStatus({ enabled: true, ai: { ...ai, enabled: false } }), /未授权/)
  assert.match(analysisStatus({ enabled: false, ai }), /已暂停.*不会生成/)
  assert.match(analysisStatus({ enabled: true, ai: { ...ai, available: false } }), /尚未配置/)
})

test('the opt-in starts disabled and links the data disclosure to its checkbox', () => {
  const html = readFileSync(new URL('../dist/index.html', import.meta.url), 'utf8')
  const input = html.match(/<input id="deepseek-opt-in"[^>]*>/)?.[0] ?? ''
  assert.match(input, /type="checkbox".*disabled/)
  assert.doesNotMatch(input, /checked/)
  assert.match(input, /aria-describedby="deepseek-help deepseek-state"/)
  const help = html.match(/<div id="deepseek-help"[^>]*>([\s\S]+?)<\/div>/)?.[1] ?? ''
  assert.match(help, /遮盖.*日期和数值.*失败类型.*参数类型.*触发模板/)
  assert.match(help, /不会发送.*健康记录.*原回答.*纠正句原文.*会话标识/)
  assert.match(help, /本机核验.*没有写入权限/)
})

test('the review shows only the model assessment and its decision, with no raw prompt fields', () => {
  const state = { enabled: true, version: 1, failures: 1, recent: [], rules: [] }
  const latest = {
    diagnosis: '统计方式不匹配', name: '日均步数', instructions: '按天计算 <平均值>',
    reason: '本地回放通过', message: '原始问法', correction: '原始纠正句', tool_arguments: '原始参数',
  }
  for (const [status, label] of Object.entries({
    accepted: '已采纳', rejected: '已拒绝', failed: '处理失败', pending: '等待核验',
  })) {
    const html = learningRecord({ ...state, ai: { latest: { ...latest, status } } })
    assert.ok(html.includes(label))
    assert.match(html, /统计方式不匹配.*日均步数.*按天计算 &lt;平均值&gt;.*本地回放通过/)
    assert.doesNotMatch(html, /原始|<平均值>/)
  }
  assert.doesNotMatch(learningRecord(state), /DeepSeek/)
})
