import { useState } from 'react'
import { ChevronDown, CircleAlert, CircleCheck, FileCode2, FlaskConical, GitBranch, ListChecks, Search } from 'lucide-react'
import type { Comparison, EvolutionReport, Proposal, RetrievalScore } from './types'
import './evolution.css'

const decisions = {
  staged: { title: '已暂存', color: 'green' },
  rejected: { title: '已拒绝', color: 'amber' },
  unchanged: { title: '保留原版', color: 'neutral' },
}

function rate(score: RetrievalScore) {
  return score.total ? score.hits / score.total : 0
}

function HitRate({ score }: { score: RetrievalScore }) {
  return <>{score.hits}/{score.total}{score.total > 0 && <small>（{(rate(score) * 100).toFixed(2)}%）</small>}</>
}

function ScoreRow({ name, result }: { name: string; result: Comparison | Pick<Comparison, 'before' | 'after'> | null }) {
  if (!result) return <tr><th scope="row">{name}</th><td colSpan={4}>未运行留出评测</td></tr>
  const { before, after } = result
  return <tr>
    <th scope="row">{name}</th>
    <td><HitRate score={before} /></td>
    <td><strong><HitRate score={after} /></strong></td>
    <td>{'fixed' in result ? result.fixed + ' / ' + result.lost : '—'}</td>
    <td>{before.calls} → {after.calls}</td>
  </tr>
}

function Interval({ name, result }: { name: string; result: Comparison | null }) {
  if (!result?.ci95 || !result.groups || !result.before.total || !result.after.total) return null
  const delta = rate(result.after) - rate(result.before)
  const [lower, upper] = result.ci95
  return <p>
    {name} · {result.groups} 篇论文 · 命中率变化 <strong>{delta > 0 ? '+' : ''}{(delta * 100).toFixed(2)} 个百分点</strong>
    （按论文重采样的 95% 置信区间为 {(lower * 100).toFixed(2)} 至 {(upper * 100).toFixed(2)} 个百分点）
  </p>
}

function Results({ data }: { data: EvolutionReport }) {
  const transfer = data.dataset === 'public'
  const metric = transfer ? '命中' : '通过'
  return <section className="panel report-scores">
    <table aria-label={'初始策略与送验版本的' + metric + '数和逻辑检索次数'}>
      <thead><tr>
        <th scope="col">评测集</th>
        <th scope="col">初始{metric}</th>
        <th scope="col">送验{metric}</th>
        <th scope="col">修复 / 回退</th>
        <th scope="col">逻辑检索<wbr />次数</th>
      </tr></thead>
      <tbody>
        <ScoreRow name="开发集" result={{ before: data.baseline, after: data.final }} />
        <ScoreRow name="验证集" result={data.validation} />
        <ScoreRow name="留出集" result={data.test} />
      </tbody>
    </table>
    <div className="report-notes">
      {transfer ? <>
        <p>公开迁移评测使用 Evidence Inference 2.0。前三条摘录中，任一条与人工标注区间的字符 F1 ≥ 0.5 即算命中。公开留出集仅用于报告。</p>
        <Interval name="验证集" result={data.validation} />
        <Interval name="留出集" result={data.test} />
      </> : <p>合成业务回放按预期行为与引文校验统计通过数。</p>}
    </div>
  </section>
}

function Diagnosis({ data }: { data: EvolutionReport }) {
  const max = Math.max(1, ...data.diagnosis.map(item => item.count))
  return <section className="panel">
    <div className="panel-heading"><span className="heading-icon"><Search size={18} /></span>
      <div><h2>失败归因</h2><span>初始策略在开发集中的失败记录</span></div></div>
    <div className="strategy-content">
      {data.diagnosis.map(item => <div className="failure-row" key={item.label}>
        <span>{item.label}</span><strong>{item.count}</strong>
        <div className="report-meter"><span style={{ width: (item.count / max * 100) + '%' }} /></div>
      </div>)}
      {!data.diagnosis.length && <p>没有失败归因记录。</p>}
    </div>
  </section>
}

function Strategy({ data }: { data: EvolutionReport }) {
  return <section className="panel">
    <div className="panel-heading"><span className="heading-icon"><FileCode2 size={18} /></span>
      <div><h2>送验策略</h2><span>可执行的检索分支与排序规则</span></div></div>
    <div className="strategy-content">
      <dl className="version-pair">
        <dt>初始</dt><dd><code>{data.parent}</code></dd>
        <dt>送验</dt><dd><code>{data.probed || '未送验'}</code>
          {data.status === 'staged' && data.version === data.probed && ' · 已暂存'}</dd>
      </dl>
      {data.changes.map((change, index) => <div key={index} className="policy-change">{change}</div>)}
      {!data.changes.length && <p>没有策略改动记录。</p>}
    </div>
  </section>
}

function ProposalItem({ item, data, expanded }: { item: Proposal; data: EvolutionReport; expanded: boolean }) {
  const metric = data.dataset === 'public' ? '命中' : '通过'
  const probed = data.probed === item.id
  return <details className="proposal" open={expanded}>
    <summary>
      <ChevronDown size={16} />
      <span><strong>{item.edit}</strong>
        <small>{metric} {item.dev.hits}/{item.dev.total} · 逻辑检索 {item.dev.calls} 次{probed && ' · 最终送验'}</small>
      </span>
      <span className={'pill ' + (item.frontier ? 'green' : 'neutral')}>{item.frontier ? '当代保留' : '未保留'}</span>
    </summary>
    <div className="proposal-body">
      <p>相较父版本，修复 {item.fixed} 条，回退 {item.lost} 条。</p>
      <p>提案依据 · {item.reason}</p>
      {item.disposition && <p>筛选原因 · {item.disposition}</p>}
      <dl className="version-pair">
        <dt>父版本</dt><dd><code>{item.parent}</code></dd>
        <dt>候选</dt><dd><code>{item.id}</code></dd>
      </dl>
    </div>
  </details>
}

function Generations({ data }: { data: EvolutionReport }) {
  const { rounds, baseline, probed } = data
  const [selected, setSelected] = useState(() =>
    rounds.find(round => round.candidates.some(item => item.id === probed)) ?? rounds.at(-1))
  const metric = data.dataset === 'public' ? '命中率' : '通过率'
  const candidates = [...(selected?.candidates ?? [])].sort((a, b) =>
    Number(b.id === probed) - Number(a.id === probed) || rate(b.dev) - rate(a.dev))

  return <section className="panel generations">
    <div className="panel-heading">
      <span className="heading-icon"><GitBranch size={18} /></span>
      <div><h2>代际进展</h2><span>各代新候选的开发集最高{metric}，点击查看详情</span></div>
    </div>
    <div className="round-list" role="group" aria-label={'开发集' + metric}>
      <div className="round-row"><span>初始策略</span>
        <span className="report-meter"><span style={{ width: (rate(baseline) * 100) + '%' }} /></span>
        <span><HitRate score={baseline} /></span>
      </div>
      {rounds.map(round => {
        const best = round.candidates.reduce<RetrievalScore | undefined>((score, item) =>
          !score || rate(item.dev) > rate(score) ? item.dev : score, undefined)
        return <button className="round-row" type="button" key={round.generation}
          aria-pressed={round === selected} onClick={() => setSelected(round)}>
          <span>第 {round.generation} 代</span>
          <span className="report-meter"><span style={{ width: (best ? rate(best) * 100 : 0) + '%' }} /></span>
          <span>{best ? <HitRate score={best} /> : '无候选'}</span>
        </button>
      })}
    </div>
    {selected ? <div key={selected.generation}>
      <h3>第 {selected.generation} 代 · {candidates.length} 个候选</h3>
      {candidates.map((item, index) => <ProposalItem item={item} data={data} key={item.id} expanded={index === 0} />)}
    </div> : <p className="strategy-content">本次运行没有生成候选。</p>}
  </section>
}

function Checks({ data }: { data: EvolutionReport }) {
  return <section className="panel report-checks">
    <div className="panel-heading"><span className="heading-icon"><ListChecks size={18} /></span>
      <div><h2>验收检查</h2><span>逐项核对送验版本的验证结果</span></div>
    </div>
    {data.guards.map(item => <div className="guard-result" key={item.name}>
      <span className={'pill ' + (item.passed ? 'green' : 'amber')}>
        {item.passed ? <CircleCheck size={14} /> : <CircleAlert size={14} />}{item.passed ? '通过' : '未通过'}
      </span>
      <strong>{item.name}</strong><p>{item.detail}</p>
    </div>)}
    {!data.guards.length && <p className="strategy-content">未记录验收结果。</p>}
  </section>
}

export function EvolutionReportPanel({ data }: { data: EvolutionReport }) {
  const decision = decisions[data.status]
  const count = data.rounds.reduce((n, round) => n + round.candidates.length, 0)
  const compact = data.rounds.every(round => round.candidates.length <= 3)
  return <div className="evolution-view evolution-report">
    <section className="evolution-banner">
      <span className="banner-icon"><FlaskConical size={25} /></span>
      <div>
        <h2>DE 检索策略 · {data.dataset === 'public' ? '公开迁移评测' : '合成业务回归'}</h2>
        <p>{data.proposer} · {count ? data.rounds.length + ' 代 · ' + count + ' 个候选' : '未生成新候选'}</p>
        <p>{data.reason}</p>
      </div>
      <span className={'pill ' + decision.color}>{decision.title}</span>
    </section>
    <Results data={data} />
    <div className={compact ? 'evolution-grid compact-report' : 'evolution-grid'}>
      <Diagnosis data={data} />
      <Generations data={data} />
      <Strategy data={data} />
      <Checks data={data} />
    </div>
    <details className="panel report-replay">
      <summary>在本机运行 Skill 自进化</summary>
      <p>{data.origin === 'sample' ? '当前为随仓库提供的运行快照' : '当前为本机运行结果'} · <code>{data.run}</code></p>
      {data.can_run ? <p>点击页面顶部的“运行自进化”即可在本机执行，无需调用付费模型。</p> : <>
        <p>在项目目录用以下命令启动工作台，可启用“运行自进化”按钮，在本机执行，无需调用付费模型。</p>
        <code className="policy-change">python -m health_agent.web --evolution-root .skill-evolution</code>
      </>}
      <p>也可单独执行以下命令，默认使用内置合成回放。完成后点击页面顶部的“重新加载”。</p>
      <code className="policy-change">python -m health_agent evolve-de --output .skill-evolution</code>
      <p>工作台默认读取 <code>.skill-evolution/latest.json</code>，文件不存在时展示内置快照。使用其他目录时，在启动工作台时指定 <code>--evolution-root &lt;目录&gt;</code>，并将上述命令的输出目录改为同一个目录。</p>
    </details>
  </div>
}
