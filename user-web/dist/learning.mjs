export const escapeHTML = value => String(value).replace(/[&<>"']/g, char => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[char])

const localTime = new Intl.DateTimeFormat('zh-CN', {
  month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false,
})

function recentItem(event) {
  const date = new Date(event.at)
  const time = Number.isFinite(date.getTime())
    ? '<time datetime="' + date.toISOString() + '">' + localTime.format(date) + '</time>' : ''
  return '<li>' + time + '<span>' + escapeHTML(event.summary) + '</span></li>'
}

export function analysisStatus(state) {
  const ai = state?.ai
  if (!ai) return ''
  if (!ai.available) return '本机尚未配置 DeepSeek，无法启用模型分析。'
  const model = ai.model ? '（' + ai.model + '）' : ''
  const active = !state.enabled ? '学习已暂停，恢复前不会生成新技能。' :
    ai.enabled ? '已允许 DeepSeek 分析失败原因' + model + '。' : '未授权 DeepSeek 分析失败原因。'
  return active + (ai.pending > 0 ? ' 待处理 ' + ai.pending + ' 条。' : '')
}

function skillReview(latest) {
  if (!latest) return ''
  const labels = { accepted: '已采纳', rejected: '已拒绝', pending: '等待核验', failed: '处理失败', rolled_back: '已撤销' }
  const status = Object.hasOwn(labels, latest.status) ? latest.status : 'unknown'
  const fields = [
    ['失败原因', latest.diagnosis], ['技能名称', latest.name],
    ['执行摘要', latest.instructions], ['处理依据', latest.reason],
  ]
  const rows = fields.filter(([, text]) => typeof text === 'string' && text.trim())
    .map(([label, text]) => '<dt>' + label + '</dt><dd>' + escapeHTML(text) + '</dd>').join('')
  const plan = latest.plan && Object.keys(latest.plan).length
    ? '<details><summary>查看脱敏的执行参数</summary><pre>' + escapeHTML(JSON.stringify(latest.plan, null, 2)) +
      '</pre></details>' : ''
  return '<section class="skill-review"><h3>最近一次 DeepSeek 分析' +
    '<span class="review-' + status + '">' + (labels[status] ?? '状态未知') + '</span></h3>' +
    (rows ? '<dl>' + rows + '</dl>' : '') + plan + '</section>'
}

export function learningRecord(state) {
  const rules = state.rules.map(text => '<li>' + escapeHTML(text) + '</li>').join('')
  const recent = [...state.recent].sort((a, b) => Date.parse(b.at) - Date.parse(a.at)).slice(0, 5)
  return '<div class="learning-stats"><strong>' + (state.enabled ? '学习中' : '已暂停') + '</strong>' +
    '<span>生效版本 v' + escapeHTML(state.version) + '</span><span>失败 ' + escapeHTML(state.failures) + ' 次</span></div>' +
    skillReview(state.ai?.latest) +
    '<div class="learning-columns"><section><h3>已学规则</h3>' +
    (rules ? '<ul>' + rules + '</ul>' : '<p class="fine-print">还没有学会新规则。</p>') +
    '</section><section><h3>最近处理</h3>' +
    (recent.length ? '<ol>' + recent.map(recentItem).join('') + '</ol>' : '<p class="fine-print">还没有处理记录。</p>') +
    '</section></div>'
}

export function learningReply(reply, { historical = false, latest = true } = {}) {
  const note = reply.learning_note ? '<p class="learning-note"><span>' +
    (historical ? '历史提示 · ' : '') + '</span>' + escapeHTML(reply.learning_note) + '</p>' : ''
  if (!latest) return note
  const repair = reply.repair
  if (!repair?.turn_id || !repair.options?.length) {
    const feedback = reply.feedback
    if (!feedback?.turn_id) return note
    return note + offerHTML(feedback,
      '<button type="button" class="button secondary" data-edit-query aria-expanded="false" aria-controls="correction-form">没解决</button>' +
      '<form id="correction-form" hidden>' +
      '<label for="correction-text">请写下你原本想问的问题</label>' +
      '<input id="correction-text" type="text" required maxlength="160" autocomplete="off" ' +
      'placeholder="例如，我想看昨天步数的平均值">' +
      '<p class="fine-print">最多 160 字。提交后会重新计算并替换本条回复，不会修改行动目标。</p>' +
      '<div class="repair-choices"><button type="submit" class="button primary">重新计算</button>' +
      '<button type="button" class="button remove-action" data-cancel-query>取消</button></div></form>')
  }
  const choices = repair.options.map(item =>
    '<button type="button" class="button secondary" data-repair-metric="' + escapeHTML(item.metric) + '">' +
    escapeHTML(item.label) + '</button>').join('')
  return note + offerHTML(repair,
    '<div class="repair-choices" role="group" aria-label="选择指标并重新计算">' + choices + '</div>' +
    '<p class="fine-print">点选后按原日期重算。学习仅对本浏览器生效，不改动行动目标。</p>')
}

function offerHTML(offer, content) {
  return '<div class="repair-offer" data-turn-id="' + escapeHTML(offer.turn_id) +
    '" data-version="' + escapeHTML(offer.version ?? '') + '" data-as-of="' + escapeHTML(offer.as_of ?? '') + '" hidden>' +
    content + '</div>' +
    '<p class="fine-print repair-expired" hidden>这次纠正已失效，请重新提问。</p>'
}

export function repairExpired(offer, state, asOf) {
  return Boolean((offer.version && Number(offer.version) !== state.version) ||
    (offer.asOf && asOf && offer.asOf !== asOf))
}
