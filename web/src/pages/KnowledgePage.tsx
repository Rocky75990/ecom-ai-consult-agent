import { useEffect, useState } from 'react'
import {
  chunkAB,
  fetchKBStatus,
  ingestKB,
  rebuildKB,
  searchKB,
  type ChunkABRow,
  type KBDoc,
  type KBStatus,
} from '../api'

export default function KnowledgePage() {
  const [status, setStatus] = useState<KBStatus | null>(null)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)

  const [ingestPath, setIngestPath] = useState('')
  const [ingestSource, setIngestSource] = useState('')
  const [chunkSize, setChunkSize] = useState(200)
  const [overlap, setOverlap] = useState(40)

  const [abRows, setAbRows] = useState<ChunkABRow[] | null>(null)
  const [q, setQ] = useState('')
  const [docs, setDocs] = useState<KBDoc[]>([])

  async function load() {
    try {
      setStatus(await fetchKBStatus())
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  useEffect(() => {
    void load()
  }, [])

  async function run(fn: () => Promise<void>) {
    setBusy(true)
    setError('')
    setMessage('')
    try {
      await fn()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  async function doIngest() {
    if (!ingestPath.trim()) return
    await run(async () => {
      const r = await ingestKB({
        path: ingestPath.trim(),
        source: ingestSource.trim() || undefined,
        chunk_size: chunkSize,
        overlap,
      })
      setMessage(`入库完成：新增 ${r.added}，更新 ${r.updated}，未变 ${r.unchanged}（版本 ${r.version ?? '-'}）`)
      await load()
    })
  }

  async function doRebuild() {
    await run(async () => {
      const r = await rebuildKB(chunkSize, overlap)
      setMessage(`重切完成：新增 ${r.added}，更新 ${r.updated}，未变 ${r.unchanged}（版本 ${r.version ?? '-'}）`)
      await load()
    })
  }

  async function doAB() {
    await run(async () => {
      const r = await chunkAB([
        { name: '默认键值行', chunk_size: 0, overlap: 0 },
        { name: '200/40', chunk_size: 200, overlap: 40 },
        { name: '400/80', chunk_size: 400, overlap: 80 },
      ])
      setAbRows(r.results)
    })
  }

  async function doSearch() {
    if (!q.trim()) return
    await run(async () => {
      const r = await searchKB(q.trim(), 8)
      setDocs(r.docs)
    })
  }

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>知识库</h1>
          <p className="muted">版本化入库 / 切片参数 A/B / 检索预览（BM25）</p>
        </div>
        <button className="btn" onClick={() => void load()}>
          刷新
        </button>
      </header>

      {error && <div className="error-banner">{error}</div>}
      {message && <div className="info-banner">{message}</div>}

      <div className="metric-grid">
        <div className="metric">
          <div className="metric-label">知识块总数</div>
          <div className="metric-value">{status?.total ?? '—'}</div>
        </div>
        <div className="metric">
          <div className="metric-label">版本数</div>
          <div className="metric-value">{status?.versions.length ?? '—'}</div>
        </div>
        <div className="metric">
          <div className="metric-label">来源数</div>
          <div className="metric-value">{status?.sources.length ?? '—'}</div>
        </div>
      </div>

      <div className="two-col">
        <div className="card">
          <h3>版本 / 来源</h3>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>版本</th>
                  <th>块数</th>
                  <th>最近入库</th>
                </tr>
              </thead>
              <tbody>
                {(status?.versions ?? []).map((v) => (
                  <tr key={v.version}>
                    <td>
                      <code>{v.version}</code>
                    </td>
                    <td>{v.n}</td>
                    <td>{v.latest}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="table-wrap" style={{ marginTop: 10 }}>
            <table>
              <thead>
                <tr>
                  <th>来源</th>
                  <th>块数</th>
                </tr>
              </thead>
              <tbody>
                {(status?.sources ?? []).map((s) => (
                  <tr key={s.source}>
                    <td>{s.source}</td>
                    <td>{s.n}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h3>入库外部文档</h3>
          <p className="tip">服务器本地路径，支持 txt / docx / pdf / md / html</p>
          <div className="field" style={{ marginBottom: 8 }}>
            <span>文件路径</span>
            <input value={ingestPath} onChange={(e) => setIngestPath(e.target.value)} placeholder="例如 data/new_spec.md 或绝对路径" />
          </div>
          <div className="row">
            <div className="field">
              <span>来源名（可空）</span>
              <input value={ingestSource} onChange={(e) => setIngestSource(e.target.value)} placeholder="默认取文件名" />
            </div>
            <div className="field">
              <span>chunk_size</span>
              <input type="number" value={chunkSize} onChange={(e) => setChunkSize(Number(e.target.value))} style={{ width: 90 }} />
            </div>
            <div className="field">
              <span>overlap</span>
              <input type="number" value={overlap} onChange={(e) => setOverlap(Number(e.target.value))} style={{ width: 90 }} />
            </div>
            <button className="btn primary" onClick={() => void doIngest()} disabled={busy || !ingestPath.trim()}>
              入库
            </button>
          </div>
          <div className="row" style={{ marginTop: 12 }}>
            <button className="btn" onClick={() => void doRebuild()} disabled={busy}>
              用当前切片参数重切数据文件
            </button>
            <button className="btn" onClick={() => void doAB()} disabled={busy}>
              切片 A/B 对比
            </button>
          </div>
          {abRows && (
            <div className="table-wrap" style={{ marginTop: 10 }}>
              <table>
                <thead>
                  <tr>
                    <th>配置</th>
                    <th>块数</th>
                    <th>recall@5</th>
                    <th>MRR</th>
                  </tr>
                </thead>
                <tbody>
                  {abRows.map((r) => (
                    <tr key={r.name}>
                      <td>{r.name}</td>
                      <td>{r.n_chunks}</td>
                      <td>{r.recall.toFixed(3)}</td>
                      <td>{r.mrr.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      <div className="card">
        <h3>检索预览（BM25）</h3>
        <div className="row">
          <input
            value={q}
            onChange={(e) => setQ(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') void doSearch()
            }}
            placeholder="输入问题，查看检索结果"
            style={{ flex: 1, minWidth: 260 }}
          />
          <button className="btn" onClick={() => void doSearch()} disabled={busy || !q.trim()}>
            搜索
          </button>
        </div>
        <div style={{ marginTop: 10 }}>
          {docs.map((d) => (
            <div key={d.doc_id} className="doc-item">
              <div className="doc-head">
                <code>{d.doc_id}</code>
                <span>score {typeof d.score === 'number' ? d.score.toFixed(3) : '-'}</span>
              </div>
              <div className="doc-content">{d.content}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
