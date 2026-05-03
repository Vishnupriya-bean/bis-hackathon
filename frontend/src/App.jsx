import { useState } from 'react'
import './index.css'

const API_URL = 'http://localhost:8000'

const EXAMPLES = [
  "We manufacture 33 Grade Ordinary Portland Cement. Which BIS standard applies?",
  "Looking for the standard for corrugated asbestos cement roofing sheets.",
  "What standard covers precast concrete pipes for water mains?",
  "We produce hollow lightweight concrete masonry blocks.",
  "Which standard governs Portland pozzolana cement (calcined clay based)?",
]

const METRICS = [
  { value: '90%', label: 'Hit Rate @3' },
  { value: '0.775', label: 'MRR @5' },
  { value: '<0.1s', label: 'Avg Latency' },
  { value: '556', label: 'Standards Indexed' },
]

function RankBadge({ rank }) {
  const cls = rank === 1 ? 'rank-1' : rank === 2 ? 'rank-2' : rank === 3 ? 'rank-3' : 'rank-other'
  return <div className={`rank-badge ${cls}`}>#{rank}</div>
}

function ResultCard({ result, rank }) {
  const scorePercent = Math.min(100, Math.round(result.relevance_score * 100))
  return (
    <div className={`result-card ${rank === 1 ? 'top' : ''}`}>
      <RankBadge rank={rank} />
      <div className="result-body">
        <div className="result-std-id">{result.std_id}</div>
        <div className="result-rationale">{result.rationale}</div>
        <div className="result-footer">
          <div className="score-bar-wrap">
            <div className="score-bar" style={{ width: `${scorePercent}%` }} />
          </div>
          <span className="score-text">Relevance {scorePercent}%</span>
        </div>
      </div>
    </div>
  )
}

export default function App() {
  const [query, setQuery] = useState('')
  const [results, setResults] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [latency, setLatency] = useState(null)

  async function handleSearch() {
    if (!query.trim()) return
    setLoading(true)
    setError(null)
    setResults(null)
    try {
      const res = await fetch(`${API_URL}/recommend`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: query.trim(), top_k: 5 }),
      })
      if (!res.ok) throw new Error(`Server error: ${res.status}`)
      const data = await res.json()
      setResults(data.standards)
      setLatency(data.latency_seconds)
    } catch (e) {
      setError(e.message || 'Failed to connect to the API. Make sure the backend is running.')
    } finally {
      setLoading(false)
    }
  }

  function handleKeyDown(e) {
    if (e.key === 'Enter' && e.ctrlKey) handleSearch()
  }

  return (
    <div className="app">
      {/* ── Nav ── */}
      <nav className="nav">
        <div className="nav-brand">
          <div className="nav-logo">⚖️</div>
          <span>BIS Comply</span>
        </div>
        <span className="nav-badge">BxS Hackathon 2026</span>
      </nav>

      {/* ── Hero ── */}
      <section className="hero">
        <div className="hero-chip">
          <span className="hero-chip-dot" />
          AI-Powered · Offline · &lt;0.1s Latency
        </div>
        <h1>Find Your BIS Standard<br />in Seconds</h1>
        <p>
          Describe your product and our RAG engine instantly identifies the relevant
          Bureau of Indian Standards regulations — no manual search needed.
        </p>
        <div className="metrics-bar">
          {METRICS.map((m) => (
            <div className="metric-item" key={m.label}>
              <div className="metric-value">{m.value}</div>
              <div className="metric-label">{m.label}</div>
            </div>
          ))}
        </div>
      </section>

      {/* ── Search ── */}
      <div className="search-container">
        <div className="search-card">
          <label className="search-label" htmlFor="query-input">
            Describe Your Product or Compliance Need
          </label>
          <textarea
            id="query-input"
            className="search-textarea"
            placeholder="e.g. We manufacture 43 Grade Ordinary Portland Cement and need to know the applicable BIS standard for chemical requirements…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={handleKeyDown}
          />
          <div className="search-footer">
            <span className="search-hint">Press Ctrl+Enter to search</span>
            <button
              id="search-btn"
              className="search-btn"
              onClick={handleSearch}
              disabled={loading || !query.trim()}
            >
              {loading ? (
                <><span className="spinner" /> Searching…</>
              ) : (
                <>🔍 Find Standards</>
              )}
            </button>
          </div>
          <div className="examples">
            {EXAMPLES.map((ex, i) => (
              <button
                key={i}
                className="example-chip"
                onClick={() => setQuery(ex)}
              >
                {ex.length > 55 ? ex.slice(0, 55) + '…' : ex}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* ── Results ── */}
      <section className="results-section">
        {error && (
          <div className="error-card">
            ⚠️ {error}
          </div>
        )}

        {results && results.length > 0 && (
          <>
            <div className="results-header">
              <span className="results-title">Top {results.length} Relevant Standards</span>
              {latency !== null && (
                <span className="latency-badge">⚡ {latency}s response</span>
              )}
            </div>
            <div className="results-grid">
              {results.map((r, i) => (
                <ResultCard key={r.std_id} result={r} rank={i + 1} />
              ))}
            </div>
          </>
        )}

        {results && results.length === 0 && (
          <div className="empty-state">
            <div className="empty-icon">🔍</div>
            <p>No standards found for this query. Try rephrasing.</p>
          </div>
        )}
      </section>

      {/* ── Footer ── */}
      <footer className="footer">
        BIS Comply · Built for BxS Hackathon 2026 · Dataset: BIS SP 21 (Building Materials)
      </footer>
    </div>
  )
}
