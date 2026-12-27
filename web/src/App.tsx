import { useEffect, useState } from 'react'
import { NavLink, Route, Routes } from 'react-router-dom'
import { fetchHealth } from './api'
import ChatPage from './pages/ChatPage'
import EvalPage from './pages/EvalPage'
import KnowledgePage from './pages/KnowledgePage'
import AnnotatePage from './pages/AnnotatePage'

const NAV = [
  { to: '/', label: '对话', icon: '💬', end: true },
  { to: '/dashboard', label: '评测看板', icon: '📊', end: false },
  { to: '/knowledge', label: '知识库', icon: '📚', end: false },
  { to: '/annotate', label: '标注', icon: '🏷️', end: false },
]

export default function App() {
  const [health, setHealth] = useState<{ embedding: string; reranker: string; cache: string } | null>(null)
  const [online, setOnline] = useState<boolean | null>(null)

  useEffect(() => {
    fetchHealth()
      .then((h) => {
        setHealth(h)
        setOnline(true)
      })
      .catch(() => setOnline(false))
  }, [])

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-logo">AI</div>
          <div>
            <div className="brand-title">电商 AI 咨询平台</div>
            <div className="brand-sub">RAG · Agent · 测评中台</div>
          </div>
        </div>
        <nav className="nav">
          {NAV.map((n) => (
            <NavLink
              key={n.to}
              to={n.to}
              end={n.end}
              className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`}
            >
              <span className="nav-icon">{n.icon}</span>
              {n.label}
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-footer">
          <div className="status-row">
            <span className={`status-dot ${online ? 'ok' : online === false ? 'err' : ''}`} />
            {online === null ? '连接中…' : online ? '服务在线' : '服务离线'}
          </div>
          {health && (
            <div className="health-meta">
              <div>embedding：{health.embedding}</div>
              <div>reranker：{health.reranker}</div>
              <div>cache：{health.cache}</div>
            </div>
          )}
        </div>
      </aside>
      <main className="main">
        <Routes>
          <Route path="/" element={<ChatPage />} />
          <Route path="/dashboard" element={<EvalPage />} />
          <Route path="/knowledge" element={<KnowledgePage />} />
          <Route path="/annotate" element={<AnnotatePage />} />
          <Route path="*" element={<div className="page"><h2>页面不存在</h2></div>} />
        </Routes>
      </main>
    </div>
  )
}
