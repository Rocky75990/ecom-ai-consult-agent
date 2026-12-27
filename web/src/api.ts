// 统一 API 客户端：类型定义 + fetch 封装 + SSE 流式解析
export interface ChatMeta {
  intent?: string
  skill?: string
  product?: string | null
  latency_ms?: number
}

export interface ChatResponse {
  answer: string
  meta: ChatMeta
}

export interface ChatHistoryMessage {
  role: string
  content: string
}

export interface EvalSummary {
  mode?: string
  judge?: string
  embedding?: string
  reranker?: string
  cache?: string
  retrieval_mode?: string
  n_cases?: number
  recall_at_k?: number
  mrr?: number
  intent_acc?: number
  answer_keyword_rate?: number
  answer_llm_rate?: number | null
  answer_overall_rate?: number
  badcase_count?: number
  kb_total?: number
  kb_versions?: string[]
  latency_s?: number
}

export interface EvalBadcase {
  id: string
  intent?: string
  question: string
  answer_preview?: string
  fail_reasons: string[]
}

export interface EvalRunSummary {
  run_id: string
  created_at: string
  summary: EvalSummary
}

export interface EvalReport {
  run_id: string
  created_at: string
  summary: EvalSummary
  retrieval: {
    recall_at_k: number
    precision_at_k: number
    mrr: number
    n_annotated: number
    miss: { id: string; question: string; gold: string[]; retrieved: string[] }[]
  }
  intent: {
    accuracy: number
    passed: number
    total: number
    errors: { id: string; question: string; expected: string; got: string }[]
  }
  answer: {
    keyword: { passed: number; total: number; rate: number }
    llm: { passed: number; total: number; rate: number | null; unavailable: boolean; error?: string }
    overall: { passed: number; total: number; rate: number }
  }
  judge_consistency: {
    n_compared: number
    agreement: number | null
    kw_pass_llm_fail: number
    kw_fail_llm_pass: number
  }
  badcases: EvalBadcase[]
}

export interface EvalCompare {
  metrics: { metric: string; a: number | null; b: number | null; delta: number | null }[]
  fixed: string[]
  regressed: string[]
  still_fail: string[]
  still_pass_count: number
}

export interface KBStatus {
  total: number
  versions: { version: string; n: number; latest: string }[]
  sources: { source: string; n: number }[]
}

export interface KBDoc {
  doc_id: string
  source?: string
  title?: string
  content: string
  score?: number
}

export interface KBIngestResult {
  added: number
  updated: number
  unchanged: number
  total: number
  version?: string
  added_ids?: string[]
  updated_ids?: string[]
}

export interface ChunkABRow {
  name: string
  chunk_size: number
  overlap: number
  n_chunks: number
  recall: number
  mrr: number
}

export interface EvalCase {
  id: string
  intent: string
  question: string
  history?: ChatHistoryMessage[]
  gold_docs?: string[]
  required_keywords?: string[]
  forbidden_keywords?: string[]
  expect_citation?: boolean
}

export interface EvalJobStatus {
  state: 'running' | 'done' | 'error'
  summary?: EvalSummary
  error?: string
}

const JSON_HEADERS = { 'Content-Type': 'application/json' }

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { ...JSON_HEADERS, ...((init?.headers as Record<string, string>) ?? {}) },
  })
  if (!res.ok) {
    let detail = ''
    try {
      const body = await res.json()
      detail = typeof body?.detail === 'string' ? body.detail : JSON.stringify(body?.detail ?? body)
    } catch {
      detail = await res.text()
    }
    throw new Error(`${res.status}: ${detail}`)
  }
  return res.json() as Promise<T>
}

// ---------------- 对话 ----------------
export function sendChat(question: string, sessionId?: string, userId?: string): Promise<ChatResponse> {
  return request<ChatResponse>('/chat', {
    method: 'POST',
    body: JSON.stringify({ question, session_id: sessionId, user_id: userId }),
  })
}

export interface StreamEvents {
  onStatus?: (status: string) => void
  onMeta?: (meta: ChatMeta) => void
  onDelta?: (delta: string) => void
  onDone?: () => void
}

export async function chatStream(
  question: string,
  sessionId: string,
  userId: string,
  events: StreamEvents,
): Promise<void> {
  const res = await fetch('/chat/stream', {
    method: 'POST',
    headers: JSON_HEADERS,
    body: JSON.stringify({ question, session_id: sessionId, user_id: userId }),
  })
  if (!res.ok || !res.body) throw new Error(`stream failed: ${res.status}`)
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    let idx: number
    while ((idx = buffer.indexOf('\n\n')) >= 0) {
      const raw = buffer.slice(0, idx)
      buffer = buffer.slice(idx + 2)
      const line = raw.split('\n').find((l) => l.startsWith('data:'))
      if (!line) continue
      const payload = line.slice(5).trim()
      if (payload === '[DONE]') {
        events.onDone?.()
        continue
      }
      try {
        const obj = JSON.parse(payload)
        if (obj.status) events.onStatus?.(obj.status)
        if (obj.meta) events.onMeta?.(obj.meta)
        if (typeof obj.delta === 'string') events.onDelta?.(obj.delta)
      } catch {
        // 忽略非法 SSE 行
      }
    }
  }
}

export function fetchSessionMessages(sessionId: string): Promise<{ messages: ChatHistoryMessage[] }> {
  return request(`/sessions/${encodeURIComponent(sessionId)}/messages`)
}

export function fetchHealth(): Promise<{ status: string; embedding: string; reranker: string; cache: string }> {
  return request('/health')
}

// ---------------- 评测中台 ----------------
export function fetchEvalRuns(): Promise<{ runs: EvalRunSummary[] }> {
  return request('/eval/runs')
}

export function fetchEvalReport(runId: string): Promise<EvalReport> {
  return request(`/eval/report/${encodeURIComponent(runId)}`)
}

export function fetchEvalCompare(a: string, b: string): Promise<EvalCompare> {
  return request(`/eval/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`)
}

export function startEvalRun(judge = 'both', mock = true): Promise<{ run_id: string; state: string }> {
  return request('/eval/run', { method: 'POST', body: JSON.stringify({ judge, mock }) })
}

export function fetchEvalStatus(): Promise<{ jobs: Record<string, EvalJobStatus> }> {
  return request('/eval/status')
}

// ---------------- 数据中台 ----------------
export function fetchKBStatus(): Promise<KBStatus> {
  return request('/kb/status')
}

export function searchKB(q: string, topK = 10): Promise<{ query: string; docs: KBDoc[] }> {
  return request(`/kb/search?q=${encodeURIComponent(q)}&top_k=${topK}`)
}

export function ingestKB(payload: {
  path: string
  source?: string
  chunk_size?: number
  overlap?: number
}): Promise<KBIngestResult> {
  return request('/kb/ingest', { method: 'POST', body: JSON.stringify(payload) })
}

export function rebuildKB(chunkSize: number, overlap: number): Promise<KBIngestResult> {
  return request('/kb/rebuild', {
    method: 'POST',
    body: JSON.stringify({ chunk_size: chunkSize, overlap }),
  })
}

export function chunkAB(configs: { name: string; chunk_size: number; overlap: number }[]): Promise<{ results: ChunkABRow[] }> {
  return request('/kb/chunk-ab', { method: 'POST', body: JSON.stringify({ configs }) })
}

// ---------------- 标注 ----------------
export function fetchCases(): Promise<{ total: number; cases: EvalCase[] }> {
  return request('/cases')
}

export function updateCase(id: string, patch: Partial<EvalCase>): Promise<EvalCase> {
  return request(`/cases/${encodeURIComponent(id)}`, { method: 'PUT', body: JSON.stringify(patch) })
}

export function createCase(payload: {
  question: string
  intent: string
  required_keywords?: string[]
  forbidden_keywords?: string[]
  expect_citation?: boolean
}): Promise<EvalCase> {
  return request('/cases', { method: 'POST', body: JSON.stringify(payload) })
}
