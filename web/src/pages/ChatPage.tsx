import { useEffect, useRef, useState } from 'react'
import { chatStream, fetchSessionMessages, type ChatMeta } from '../api'

interface UiMessage {
  role: 'user' | 'assistant'
  content: string
  meta?: ChatMeta
  streaming?: boolean
  error?: boolean
}

const QUICK = [
  '耳机续航多久',
  '耳机蓝牙版本是多少',
  '充电宝能带上飞机吗',
  '帮我推荐个耳机',
  '这款耳机多少钱',
  '有什么售后政策',
  '我要退款',
]

function newSessionId(): string {
  if (typeof crypto !== 'undefined' && 'randomUUID' in crypto) return crypto.randomUUID()
  return `web-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}

function extractSources(text: string): string[] {
  const out = new Set<string>()
  for (const m of text.matchAll(/\[来源:\s*([^\]]+)\]/g)) out.add(m[1].trim())
  return [...out]
}

export default function ChatPage() {
  const [messages, setMessages] = useState<UiMessage[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [sessionId, setSessionId] = useState<string>(() => {
    const saved = localStorage.getItem('ecom.session_id')
    if (saved) return saved
    const id = newSessionId()
    localStorage.setItem('ecom.session_id', id)
    return id
  })
  const [userId, setUserId] = useState(() => localStorage.getItem('ecom.user_id') ?? 'web-user')
  const listRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)

  // 刷新后从服务端会话缓存恢复历史
  useEffect(() => {
    let cancelled = false
    fetchSessionMessages(sessionId)
      .then((data) => {
        if (cancelled || !data.messages?.length) return
        setMessages(
          data.messages.map((m) => ({
            role: m.role === 'assistant' ? 'assistant' : 'user',
            content: m.content,
          })),
        )
      })
      .catch(() => {})
    return () => {
      cancelled = true
    }
  }, [sessionId])

  useEffect(() => {
    listRef.current?.scrollTo({ top: listRef.current.scrollHeight, behavior: 'smooth' })
  }, [messages])

  async function send(text?: string) {
    const q = (text ?? input).trim()
    if (!q || busy) return
    setInput('')
    setBusy(true)
    setMessages((prev) => [
      ...prev,
      { role: 'user', content: q },
      { role: 'assistant', content: '', streaming: true },
    ])
    try {
      await chatStream(q, sessionId, userId, {
        onMeta: (meta) =>
          setMessages((prev) =>
            prev.map((m, i) => (i === prev.length - 1 ? { ...m, meta } : m)),
          ),
        onDelta: (delta) =>
          setMessages((prev) =>
            prev.map((m, i) =>
              i === prev.length - 1 ? { ...m, content: m.content + delta } : m,
            ),
          ),
        onDone: () =>
          setMessages((prev) =>
            prev.map((m, i) => (i === prev.length - 1 ? { ...m, streaming: false } : m)),
          ),
      })
    } catch (e) {
      setMessages((prev) =>
        prev.map((m, i) =>
          i === prev.length - 1
            ? {
                ...m,
                streaming: false,
                error: true,
                content: `请求失败：${e instanceof Error ? e.message : String(e)}`,
              }
            : m,
        ),
      )
    } finally {
      setBusy(false)
      inputRef.current?.focus()
    }
  }

  function reset() {
    const id = newSessionId()
    localStorage.setItem('ecom.session_id', id)
    setSessionId(id)
    setMessages([])
  }

  return (
    <div className="page chat-page">
      <header className="page-head">
        <div>
          <h1>商品咨询</h1>
          <p className="muted">意图路由 → 混合检索 → LLM 重排 → 证据式回答，无据拒答</p>
        </div>
        <div className="head-actions">
          <label className="field-inline">
            用户
            <input
              value={userId}
              onChange={(e) => {
                setUserId(e.target.value)
                localStorage.setItem('ecom.user_id', e.target.value)
              }}
              placeholder="user_id（画像记忆）"
            />
          </label>
          <button className="btn ghost" onClick={reset} disabled={busy}>
            新会话
          </button>
        </div>
      </header>

      <div className="chat-body" ref={listRef}>
        {messages.length === 0 && (
          <div className="empty-chat">
            <div className="empty-icon">💬</div>
            <h3>问点什么？</h3>
            <p className="muted">支持规格、政策、价格、投诉、导购推荐；多轮会记住你的预算与指代</p>
            <div className="quick-list">
              {QUICK.map((q) => (
                <button key={q} className="chip" onClick={() => void send(q)}>
                  {q}
                </button>
              ))}
            </div>
          </div>
        )}
        {messages.map((m, i) => (
          <div key={i} className={`msg ${m.role}`}>
            <div className="avatar">{m.role === 'user' ? '我' : 'AI'}</div>
            <div className={`bubble${m.error ? ' error' : ''}`}>
              <div className="bubble-text">
                {m.content}
                {m.streaming ? <span className="cursor">▍</span> : null}
              </div>
              {m.role === 'assistant' && !m.streaming && extractSources(m.content).length > 0 && (
                <div className="sources">
                  {extractSources(m.content).map((s) => (
                    <span key={s} className="source-tag">
                      {s}
                    </span>
                  ))}
                </div>
              )}
              {m.role === 'assistant' && m.meta && (
                <div className="meta-line">
                  <span>意图 {m.meta.intent ?? '-'}</span>
                  <span>skill {m.meta.skill ?? '-'}</span>
                  <span>商品 {m.meta.product ?? '-'}</span>
                  {typeof m.meta.latency_ms === 'number' && (
                    <span>耗时 {m.meta.latency_ms}ms</span>
                  )}
                </div>
              )}
            </div>
          </div>
        ))}
        {busy && messages.length > 0 && messages[messages.length - 1].content === '' && (
          <div className="typing">正在检索并生成…</div>
        )}
      </div>

      <div className="composer">
        <textarea
          ref={inputRef}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              void send()
            }
          }}
          placeholder="输入问题，Enter 发送，Shift+Enter 换行"
          rows={2}
        />
        <button className="btn primary" onClick={() => void send()} disabled={busy || !input.trim()}>
          发送
        </button>
      </div>
    </div>
  )
}
