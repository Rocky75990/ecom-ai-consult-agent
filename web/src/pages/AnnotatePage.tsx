import { useEffect, useState } from 'react'
import {
  createCase,
  fetchCases,
  searchKB,
  updateCase,
  type EvalCase,
  type KBDoc,
} from '../api'

const INTENTS = ['spec', 'policy', 'price', 'complaint', 'recommend', 'unknown']

export default function AnnotatePage() {
  const [cases, setCases] = useState<EvalCase[]>([])
  const [selId, setSelId] = useState('')
  const [docs, setDocs] = useState<KBDoc[]>([])
  const [picked, setPicked] = useState<string[]>([])
  const [q, setQ] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')

  const sel = cases.find((c) => c.id === selId) ?? null

  // 新增用例表单
  const [newQuestion, setNewQuestion] = useState('')
  const [newIntent, setNewIntent] = useState('spec')
  const [newKeywords, setNewKeywords] = useState('')
  const [newCitation, setNewCitation] = useState(true)

  useEffect(() => {
    fetchCases()
      .then((data) => {
        setCases(data.cases)
        const first = data.cases[0]
        if (first) {
          setSelId(first.id)
          setPicked(first.gold_docs ?? [])
        }
      })
      .catch((e) => setError(e instanceof Error ? e.message : String(e)))
  }, [])

  useEffect(() => {
    const c = cases.find((x) => x.id === selId)
    if (!c) return
    setPicked(c.gold_docs ?? [])
    setQ(c.question)
    searchKB(c.question, 10)
      .then((r) => setDocs(r.docs))
      .catch(() => {})
  }, [selId, cases])

  async function doSearch() {
    if (!q.trim()) return
    try {
      const r = await searchKB(q.trim(), 10)
      setDocs(r.docs)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  async function save() {
    if (!sel) return
    setBusy(true)
    setError('')
    setMessage('')
    try {
      const updated = await updateCase(sel.id, { gold_docs: picked })
      setCases((prev) => prev.map((c) => (c.id === updated.id ? updated : c)))
      setMessage(`已保存 ${sel.id} 的 gold_docs（${picked.length} 条）`)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  async function addCase() {
    if (!newQuestion.trim()) return
    setBusy(true)
    setError('')
    setMessage('')
    try {
      const created = await createCase({
        question: newQuestion.trim(),
        intent: newIntent,
        required_keywords: newKeywords
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean),
        expect_citation: newCitation,
      })
      const data = await fetchCases()
      setCases(data.cases)
      setSelId(created.id)
      setNewQuestion('')
      setNewKeywords('')
      setMessage(`已新增用例 ${created.id}（共 ${data.cases.length} 条）`)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  function toggleDoc(id: string) {
    setPicked((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]))
  }

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>评测集标注</h1>
          <p className="muted">检索 top-10 勾选 gold_docs，回写 eval/cases.json（评测集治理闭环）</p>
        </div>
      </header>

      {error && <div className="error-banner">{error}</div>}
      {message && <div className="info-banner">{message}</div>}

      <div className="two-col">
        <div className="card">
          <h3>复核已有用例（共 {cases.length} 条）</h3>
          <div className="row">
            <div className="field" style={{ flex: 1 }}>
              <span>选择用例</span>
              <select value={selId} onChange={(e) => setSelId(e.target.value)}>
                {cases.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.id} · {c.question}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {sel && (
            <>
              <p style={{ marginTop: 10 }}>
                <strong>问题：</strong>
                {sel.question}
              </p>
              <p className="tip">
                意图 <code>{sel.intent}</code> ｜ 要求关键词 <code>{JSON.stringify(sel.required_keywords ?? [])}</code>{' '}
                ｜ 禁止词 <code>{JSON.stringify(sel.forbidden_keywords ?? [])}</code> ｜ 需引用{' '}
                <code>{String(sel.expect_citation ?? true)}</code>
              </p>
              <div className="row" style={{ marginTop: 8 }}>
                <input
                  value={q}
                  onChange={(e) => setQ(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') void doSearch()
                  }}
                  style={{ flex: 1, minWidth: 200 }}
                  placeholder="用问题检索候选文档"
                />
                <button className="btn small" onClick={() => void doSearch()}>
                  搜索
                </button>
              </div>

              <div className="list-scroll" style={{ marginTop: 10 }}>
                {docs.map((d) => (
                  <div key={d.doc_id} className="doc-item">
                    <label className="check-doc">
                      <input
                        type="checkbox"
                        checked={picked.includes(d.doc_id)}
                        onChange={() => toggleDoc(d.doc_id)}
                      />
                      <span>
                        <code>{d.doc_id}</code> <span className="tip">score {typeof d.score === 'number' ? d.score.toFixed(2) : '-'}</span>
                        <br />
                        <span className="doc-content">{d.content.slice(0, 100)}</span>
                      </span>
                    </label>
                  </div>
                ))}
                {docs.length === 0 && <p className="tip">暂无检索结果</p>}
              </div>

              <div className="row" style={{ marginTop: 10 }}>
                <span className="tag">已选 gold_docs：{picked.length}</span>
                <button className="btn primary" onClick={() => void save()} disabled={busy}>
                  保存标注
                </button>
              </div>

              {picked.length > 0 && (
                <p className="tip" style={{ marginTop: 6 }}>
                  {picked.join('、')}
                </p>
              )}
            </>
          )}
        </div>

        <div className="card">
          <h3>新增用例</h3>
          <div className="field" style={{ marginBottom: 8 }}>
            <span>问题</span>
            <input value={newQuestion} onChange={(e) => setNewQuestion(e.target.value)} placeholder="例如：充电宝保修多久？" />
          </div>
          <div className="row">
            <div className="field">
              <span>意图</span>
              <select value={newIntent} onChange={(e) => setNewIntent(e.target.value)}>
                {INTENTS.map((it) => (
                  <option key={it} value={it}>
                    {it}
                  </option>
                ))}
              </select>
            </div>
            <div className="field" style={{ flex: 1 }}>
              <span>要求关键词（逗号分隔）</span>
              <input value={newKeywords} onChange={(e) => setNewKeywords(e.target.value)} placeholder="例如：12 个月" />
            </div>
            <div className="field">
              <span>引用要求</span>
              <label className="field-inline">
                <input type="checkbox" checked={newCitation} onChange={(e) => setNewCitation(e.target.checked)} />
                需引用
              </label>
            </div>
          </div>
          <div className="row" style={{ marginTop: 12 }}>
            <button className="btn primary" onClick={() => void addCase()} disabled={busy || !newQuestion.trim()}>
              新增用例
            </button>
          </div>
          <p className="tip" style={{ marginTop: 10 }}>
            新用例生成后可在左侧选中，勾选 gold_docs 再保存（标注闭环：标注 → 评测 → badcase → 再标注）。
          </p>
        </div>
      </div>
    </div>
  )
}
