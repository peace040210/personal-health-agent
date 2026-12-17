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

export function learningRecord(state) {
  const rules = state.rules.map(text => '<li>' + escapeHTML(text) + '</li>').join('')
  const recent = [...state.recent].sort((a, b) => Date.parse(b.at) - Date.parse(a.at)).slice(0, 5)
  return '<div class="learning-stats"><strong>' + (state.enabled ? '学习中' : '已暂停') + '</strong>' +
    '<span>生效版本 v' + escapeHTML(state.version) + '</span><span>失败 ' + escapeHTML(state.failures) + ' 次</span></div>' +
    '<div class="learning-columns"><section><h3>已学规则</h3>' +
    (rules ? '<ul>' + rules + '</ul>' : '<p class="fine-print">还没有学会新规则。</p>') +
    '</section><section><h3>最近处理</h3>' +
    (recent.length ? '<ol>' + recent.map(recentItem).join('') + '</ol>' : '<p class="fine-print">还没有处理记录。</p>') +
    '</section></div>'
}

export function learningReply(reply, { historical = false, latest = true } = {}) {
  const note = reply.learning_note ? '<p class="learning-note"><span>' +
    (historical ? '历史提示 · ' : '') + '</span>' + escapeHTML(reply.learning_note) + '</p>' : ''
  const repair = reply.repair
  if (!latest || !repair?.turn_id || !repair.options?.length) return note
  const choices = repair.options.map(item =>
    '<button type="button" class="button secondary" data-repair-metric="' + escapeHTML(item.metric) + '">' +
    escapeHTML(item.label) + '</button>').join('')
  return note + '<div class="repair-offer" data-turn-id="' + escapeHTML(repair.turn_id) +
    '" data-version="' + escapeHTML(repair.version ?? '') + '" data-as-of="' + escapeHTML(repair.as_of ?? '') + '" hidden>' +
    '<div class="repair-choices" role="group" aria-label="选择指标并重新计算">' + choices + '</div>' +
    '<p class="fine-print">点选后按原日期重算。学习仅对本浏览器生效，不改动行动目标。</p></div>' +
    '<p class="fine-print repair-expired" hidden>这次纠正已失效，请重新提问。</p>'
}

export function repairExpired(offer, state, asOf) {
  return Boolean((offer.version && Number(offer.version) !== state.version) ||
    (offer.asOf && asOf && offer.asOf !== asOf))
}
