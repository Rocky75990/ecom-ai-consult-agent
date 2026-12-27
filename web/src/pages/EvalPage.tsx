import { useEffect, useState } from 'react'
import {
  fetchEvalCompare,
  fetchEvalReport,
  fetchEvalRuns,
  fetchEvalStatus,
  startEvalRun,
  type EvalCompare,
  type EvalReport,
  type EvalRunSummary,
  type EvalSummary,
} from '../api'

const pct = (v: number | null | undefined) => (typeof v === 'number' ? `${(v * 100).toFixed(1)}%` : '—')

const SERIES: { key: string; label: string; color: string; get: (s: EvalSummary) => number }[] = [
  { key: 'recall', label: 'recall@5', color: '#2563eb', get: (s) => s.recall_at_k ?? 0 },
  { key: 'mrr', label: 'MRR', color: '#16a34a', get: (s) => s.mrr ?? 0 },
  { key: 'intent', label: '意图准确率', color: '#f59e0b', get: (s) => s.intent_acc ?? 0 },
  { key: 'answer', label: '回答通过率', color: '#dc2626', get: (s) => s.answer_overall_rate ?? 0 },
]

function TrendChart({ runs }: { runs: EvalRunSummary[] }) {
  const sorted = [...runs].sort((a, b) => a.run_id.localeCompare(b.run_id))
  const n = sorted.length
  if (n === 0) return <p className="tip">暂无评测数据</p>
  const W = 640
  const H = 220
  const P = 30
  const x = (i: number) => (n <= 1 ? W / 2 : P + (i * (W - 2 * P)) / (n - 1))
  const y = (v: number) => H - P - v * (H - 2 * P)
  return (
    <div>
      <div className="legend">
        {SERIES.map((s) => (
          <span key={s.key} className="legend-item">
            <i style={{ background: s.color }} />
            {s.label}
          </span>
        ))}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label="指标趋势">
        {[0, 0.25, 0.5, 0.75, 1].map((g) => (
          <g key={g}>
            <line x1={P} x2={W - P} y1={y(g)} y2={y(g)} stroke="#eef0f4" />
            <text x={4} y={y(g) + 4} className="axis">
              {g.toFixed(2)}
            </text>
          </g>
        ))}
        {SERIES.map((s) => (
          <g key={s.key}>
            {n > 1 && (
              <polyline
                fill="none"
                stroke={s.color}
                strokeWidth={2}
                points={sorted.map((r, i) => `${x(i)},${y(s.get(r.summary))}`).join(' ')}
              />
            )}
            {sorted.map((r, i) => (
              <circle key={r.run_id} cx={x(i)} cy={y(s.get(r.summary))} r={3.2} fill={s.color}>
                <title>{`${s.label} · ${r.run_id}：${(s.get(r.summary) * 100).toFixed(1)}%`}</title>
              </circle>
            ))}
          </g>
        ))}
      </svg>
      <div className="tip">横轴：评测轮次（按 run_id 时间序）；悬停圆点看数值</div>
    </div>
  )
}

export default function EvalPage() {
  const [runs, setRuns] = useState<EvalRunSummary[]>([])
  const [selected, setSelected] = useState('')
  const [report, setReport] = useState<EvalReport | null>(null)
  const [error, setError] = useState('')
  const [judge, setJudge] = useState('both')
  const [mock, setMock] = useState(true)
  const [running, setRunning] = useState(false)
  const [cmpA, setCmpA] = useState('')
  const [cmpB, setCmpB] = useState('')
  const [cmp, setCmp] = useState<EvalCompare | null>(null)

  async function reload(): Promise<EvalRunSummary[]> {
    const data = await fetchEvalRuns()
    setRuns(data.runs)
    return data.runs
  }

  useEffect(() => {
    reload()
      .then((rs) => {
        if (rs.length) {
          setSelected(rs[0].run_id)
          setCmpA(rs[1]?.run_id ?? rs[0].run_id)
          setCmpB(rs[0].run_id)
        }
      })
      .catch((e) => setError(String(e)))
  }, [])

  useEffect(() => {
    if (!selected) return
    fetchEvalReport(selected)
      .then(setReport)
      .catch((e) => setError(String(e)))
  }, [selected])

  async function runEval() {
    setRunning(true)
    setError('')
    try {
      const { run_id } = await startEvalRun(judge, mock)
      const deadline = Date.now() + 15 * 60 * 1000
      for (;;) {
        await new Promise((r) => setTimeout(r, 2000))
        if (Date.now() > deadline) throw new Error('评测超时（15 分钟）')
        const st = await fetchEvalStatus()
        const job = st.jobs[run_id]
        if (job?.state === 'error') throw new Error(job.error ?? '评测失败')
        // job 完成时会被移到真实 run_id 下，原 key 消失 → 视为完成
        if (!job || job.state === 'done') break
      }
      const rs = await reload()
      if (rs.length) {
        setSelected(rs[0].run_id)
        setCmpA(rs[1]?.run_id ?? rs[0].run_id)
        setCmpB(rs[0].run_id)
        const rep = await fetchEvalReport(rs[0].run_id)
        setReport(rep)
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setRunning(false)
    }
  }

  async function compare() {
    if (!cmpA || !cmpB) return
    setError('')
    try {
      setCmp(await fetchEvalCompare(cmpA, cmpB))
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const s = report?.summary

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>评测看板</h1>
          <p className="muted">检索 / 意图 / 回答三对象 + 双判官 + badcase 回归</p>
        </div>
        <div className="head-actions">
          <select value={judge} onChange={(e) => setJudge(e.target.value)}>
            <option value="both">判官：双判官</option>
            <option value="keyword">判官：关键词</option>
            <option value="llm">判官：LLM</option>
          </select>
          <label className="field-inline">
            <input type="checkbox" checked={mock} onChange={(e) => setMock(e.target.checked)} />
            Mock
          </label>
          <button className="btn primary" onClick={() => void runEval()} disabled={running || runs.length === 0}>
            {running ? '评测中…' : '▶ 跑一轮评测'}
          </button>
        </div>
      </header>

      {error && <div className="error-banner">{error}</div>}
      {runs.length === 0 && (
        <div className="card">
          <p className="tip">暂无评测存档。先建一份结果：<code>python eval/run.py --judge keyword --mock</code>，再回来刷新。</p>
        </div>
      )}

      {runs.length > 0 && (
        <>
          <div className="card">
            <div className="row">
              <div className="field">
                <span>查看评测</span>
                <select value={selected} onChange={(e) => setSelected(e.target.value)} style={{ minWidth: 230 }}>
                  {runs.map((r) => (
                    <option key={r.run_id} value={r.run_id}>
                      {r.run_id} · {r.summary.judge} · {r.summary.mode}
                    </option>
                  ))}
                </select>
              </div>
              <div className="tip" style={{ marginBottom: 7 }}>
                知识库：{s?.kb_total ?? '—'} 条 · 版本 {s?.kb_versions?.join(', ') || '—'} · 耗时 {s?.latency_s ?? '—'}s
              </div>
            </div>
          </div>

          {s && (
            <div className="metric-grid">
              <div className="metric">
                <div className="metric-label">用例数</div>
                <div className="metric-value">{s.n_cases ?? '—'}</div>
              </div>
              <div className="metric">
                <div className="metric-label">recall@5</div>
                <div className="metric-value">{s.recall_at_k?.toFixed(3) ?? '—'}</div>
              </div>
              <div className="metric">
                <div className="metric-label">MRR</div>
                <div className="metric-value">{s.mrr?.toFixed(3) ?? '—'}</div>
              </div>
              <div className="metric">
                <div className="metric-label">意图准确率</div>
                <div className="metric-value">{pct(s.intent_acc)}</div>
              </div>
              <div className="metric">
                <div className="metric-label">关键词判官</div>
                <div className="metric-value">{pct(s.answer_keyword_rate)}</div>
              </div>
              <div className="metric">
                <div className="metric-label">LLM 判官</div>
                <div className="metric-value">{pct(s.answer_llm_rate)}</div>
              </div>
              <div className="metric">
                <div className="metric-label">综合通过率</div>
                <div className="metric-value ok">{pct(s.answer_overall_rate)}</div>
              </div>
              <div className="metric">
                <div className="metric-label">badcase</div>
                <div className={`metric-value${(s.badcase_count ?? 0) > 0 ? ' warn' : ' ok'}`}>
                  {s.badcase_count ?? 0}
                </div>
              </div>
            </div>
          )}

          <div className="card">
            <h3>指标趋势</h3>
            <TrendChart runs={runs} />
          </div>

          {report && (
            <div className="card">
              <h3>badcase（{report.badcases.length} 条）</h3>
              {report.badcases.length === 0 ? (
                <div className="info-banner">本轮无 badcase 🎉</div>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>id</th>
                        <th>意图</th>
                        <th>问题</th>
                        <th>失败原因</th>
                      </tr>
                    </thead>
                    <tbody>
                      {report.badcases.map((b) => (
                        <tr key={b.id}>
                          <td>{b.id}</td>
                          <td>{b.intent ?? '-'}</td>
                          <td>{b.question}</td>
                          <td>{b.fail_reasons.join('；')}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          <div className="card">
            <h3>回归对比</h3>
            <div className="row" style={{ marginBottom: 10 }}>
              <div className="field">
                <span>旧版本 A</span>
                <select value={cmpA} onChange={(e) => setCmpA(e.target.value)} style={{ minWidth: 210 }}>
                  {runs.map((r) => (
                    <option key={r.run_id} value={r.run_id}>
                      {r.run_id}
                    </option>
                  ))}
                </select>
              </div>
              <div className="field">
                <span>新版本 B</span>
                <select value={cmpB} onChange={(e) => setCmpB(e.target.value)} style={{ minWidth: 210 }}>
                  {runs.map((r) => (
                    <option key={r.run_id} value={r.run_id}>
                      {r.run_id}
                    </option>
                  ))}
                </select>
              </div>
              <button className="btn" onClick={() => void compare()} disabled={!cmpA || !cmpB}>
                对比
              </button>
            </div>
            {cmp && (
              <>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>指标</th>
                        <th>A</th>
                        <th>B</th>
                        <th>Δ</th>
                      </tr>
                    </thead>
                    <tbody>
                      {cmp.metrics.map((m) => (
                        <tr key={m.metric}>
                          <td>{m.metric}</td>
                          <td>{typeof m.a === 'number' ? m.a.toFixed(4) : '—'}</td>
                          <td>{typeof m.b === 'number' ? m.b.toFixed(4) : '—'}</td>
                          <td>
                            {typeof m.delta === 'number' ? (
                              <span className={`tag ${m.delta > 0 ? 'ok' : m.delta < 0 ? 'err' : ''}`}>
                                {m.delta > 0 ? '+' : ''}
                                {m.delta.toFixed(4)}
                              </span>
                            ) : (
                              '—'
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="row" style={{ marginTop: 10 }}>
                  <span className="tag ok">修复：{cmp.fixed.length ? cmp.fixed.join(', ') : '无'}</span>
                  <span className="tag err">退化：{cmp.regressed.length ? cmp.regressed.join(', ') : '无'}</span>
                  <span className="tag">仍失败：{cmp.still_fail.length ? cmp.still_fail.join(', ') : '无'}</span>
                  <span className="tag">仍通过：{cmp.still_pass_count}</span>
                </div>
              </>
            )}
          </div>
        </>
      )}
    </div>
  )
}
