import { useState, useRef, useEffect } from 'react';
import { Send, User, Bot, Search, FileText, Database, Info, Clock, ShieldCheck, ExternalLink } from 'lucide-react';
import { motion } from 'framer-motion';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { postJson } from '../api';

const QUICK_QUESTIONS = [
  'Which of my results are out of range?',
  'How has my hemoglobin changed over time?',
  'What does a high HbA1c mean?',
  'What can cause low platelets?',
];

// The answer cites evidence inline as [R1] (patient report) or [S2] (reference).
// We turn each marker into a markdown link "#cite-R1" so that ReactMarkdown
// hands it to our custom <a> renderer below, which draws it as a coloured chip.
function linkCitations(text) {
  return text.replace(/\[([RS]\d+)\]/g, '[$1](#cite-$1)');
}

// Custom link renderer for ReactMarkdown: citation links become chips, other links open in a new tab.
function MarkdownLink({ href, children }) {
  if (href?.startsWith('#cite-')) {
    const id = href.slice('#cite-'.length);
    const isReport = id.startsWith('R');
    return (
      <span className={`cite-chip ${isReport ? 'cite-report' : 'cite-reference'}`} title={isReport ? 'From your report' : 'From a medical reference'}>
        {id}
      </span>
    );
  }
  return <a href={href} target="_blank" rel="noreferrer">{children}</a>;
}

function Answer({ text }) {
  return <ReactMarkdown remarkPlugins={[remarkGfm]} components={{ a: MarkdownLink }}>{linkCitations(text)}</ReactMarkdown>;
}

export default function QATab({ patient }) {
  // Each message: { role: 'user' | 'assistant', content, result?, error? }
  // `result` holds the full /qa/ask response for assistant messages.
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const messagesEndRef = useRef(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  const ask = async (text) => {
    const question = text.trim();
    if (question.length < 3 || isLoading) return;

    // Earlier turns (minus failed requests) let the backend rewrite follow-ups like "what about last year?".
    const chatHistory = messages.filter((m) => !m.error).map((m) => ({ role: m.role, content: m.content }));

    setInput('');
    setMessages((prev) => [...prev, { role: 'user', content: question }]);
    setIsLoading(true);
    try {
      const result = await postJson('/qa/ask', { patient_id: patient.id, question, chat_history: chatHistory });
      setMessages((prev) => [...prev, { role: 'assistant', content: result.answer, result }]);
    } catch (err) {
      const content = err.status ? err.message : 'Could not reach the backend. Is it running?';
      setMessages((prev) => [...prev, { role: 'assistant', content, error: true }]);
    } finally {
      setIsLoading(false);
    }
  };

  const latest = [...messages].reverse().find((m) => m.result)?.result;

  return (
    <div className="qa-layout">
      {/* Chat */}
      <div style={{ flex: 3, display: 'flex', flexDirection: 'column', minWidth: 0 }}>
        {messages.length === 0 && (
          <div style={{ marginBottom: '1rem' }}>
            <p className="sidebar-label">Quick questions</p>
            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              {QUICK_QUESTIONS.map((q) => (
                <button key={q} className="btn-secondary" style={{ fontSize: '0.85rem' }} onClick={() => ask(q)}>{q}</button>
              ))}
            </div>
          </div>
        )}

        <div className="glass-card chat-box">
          {messages.length === 0 && (
            <div style={{ margin: 'auto', textAlign: 'center', color: 'var(--text-muted)' }}>
              <Bot size={48} style={{ opacity: 0.2, margin: '0 auto 1rem' }} />
              <p>Ask about {patient.name}'s reports or about a lab test in general.</p>
            </div>
          )}

          {messages.map((msg, idx) => {
            const refused = msg.result?.refused;
            const kind = msg.role === 'user' ? 'msg-user' : msg.error ? 'msg-error' : refused ? 'msg-refused' : 'msg-assistant';
            return (
              <motion.div key={idx} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} className={`msg ${kind}`}>
                <div className="msg-avatar">
                  {msg.role === 'user' ? <User size={20} /> : refused ? <Info size={20} /> : <Bot size={20} />}
                </div>
                <div className="markdown-body" style={{ flex: 1, minWidth: 0 }}>
                  {refused && <p className="refused-label">No grounded answer</p>}
                  {msg.role === 'assistant' && msg.result
                    ? <Answer text={msg.content} />
                    : <p>{msg.content}</p>}
                </div>
              </motion.div>
            );
          })}

          {isLoading && (
            <div className="msg" style={{ color: 'var(--primary)', alignItems: 'center' }}>
              <Search size={16} className="spin" /> Searching your reports & medical references…
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        <form onSubmit={(e) => { e.preventDefault(); ask(input); }} style={{ display: 'flex', gap: '12px' }}>
          <input
            className="input"
            style={{ flex: 1, padding: '1rem 1.5rem', fontSize: '1rem' }}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Type your question here..."
            maxLength={1000}
            disabled={isLoading}
          />
          <button type="submit" className="btn-primary" disabled={input.trim().length < 3 || isLoading} style={{ padding: '0 1.5rem' }}>
            <Send size={20} />
          </button>
        </form>
      </div>

      {/* Retrieval inspector: the exact evidence behind the latest answer */}
      <div style={{ flex: 2, display: 'flex', flexDirection: 'column', minWidth: 0 }}>
        <h3 style={{ marginBottom: '0.5rem', display: 'flex', alignItems: 'center', gap: '8px', fontSize: '1.2rem' }}>
          <Search size={20} color="var(--primary)" /> Retrieval Inspector
        </h3>
        <p className="muted-small" style={{ marginBottom: '1rem' }}>
          Every chunk retrieved for the latest answer. Highlighted chunks were cited in the answer.
        </p>
        <div className="glass-card" style={{ flex: 1, overflowY: 'auto', padding: '1.25rem' }}>
          {latest ? <Inspector result={latest} /> : (
            <p style={{ textAlign: 'center', color: 'var(--text-muted)', marginTop: '2rem' }}>
              No queries yet. Ask a question to see the retrieved evidence.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}

function Inspector({ result }) {
  const citedIds = result.source_citations.map((c) => c.id);
  return (
    <div>
      <div className="inspector-meta">
        {result.refused && <span className="meta-pill">Refused — not enough evidence</span>}
        {result.grounded && <span className="meta-pill meta-good"><ShieldCheck size={12} /> Grounded</span>}
        {!result.refused && citedIds.length === 0 && <span className="meta-pill meta-warn">No citations</span>}
        {result.unsupported_numbers.length > 0 && (
          <span className="meta-pill meta-warn">Not in evidence: {result.unsupported_numbers.join(', ')}</span>
        )}
        <span className="meta-pill">Top similarity {result.top_similarity.toFixed(2)}</span>
        {result.latency_ms != null && <span className="meta-pill"><Clock size={12} /> {result.latency_ms} ms</span>}
      </div>

      {result.rewritten_query && (
        <p className="muted-small" style={{ marginBottom: '1rem' }}>
          Follow-up rewritten as: <em style={{ color: 'var(--text-main)' }}>“{result.rewritten_query}”</em>
        </p>
      )}

      {result.invalid_citations.length > 0 && (
        <p className="muted-small" style={{ color: 'var(--status-abnormal)', marginBottom: '1rem' }}>
          Removed citations to evidence that was never retrieved: {result.invalid_citations.join(', ')}
        </p>
      )}

      <ChunkList
        title="Store A: Your Reports"
        icon={<FileText size={14} />}
        chunks={result.report_chunks}
        citedIds={citedIds}
        className="chunk-report"
      />
      <ChunkList
        title="Store B: Medical References"
        icon={<Database size={14} />}
        chunks={result.reference_chunks}
        citedIds={citedIds}
        className="chunk-reference"
      />
    </div>
  );
}

function ChunkList({ title, icon, chunks, citedIds, className }) {
  return (
    <div style={{ marginBottom: '1.5rem' }}>
      <h4 className={`chunk-heading ${className}`}>{icon} {title} ({chunks.length})</h4>
      {chunks.length === 0 && <div className="chunk-empty">No chunks retrieved.</div>}
      {chunks.map((chunk) => {
        const cited = citedIds.includes(chunk.id);
        return (
          <div key={chunk.id} className={`chunk ${className} ${cited ? 'chunk-cited' : ''}`}>
            <div className="chunk-title">
              <span className="chunk-id">{chunk.id}</span>
              <span style={{ flex: 1 }}>{chunk.source_name}</span>
              {chunk.source_url && (
                <a href={chunk.source_url} target="_blank" rel="noreferrer" title="Open source"><ExternalLink size={14} /></a>
              )}
            </div>
            <div className="chunk-snippet">
              {chunk.snippet.length > 300 ? `${chunk.snippet.slice(0, 300)}…` : chunk.snippet}
            </div>
            <div style={{ display: 'flex', gap: '6px', marginTop: '8px' }}>
              <span className="meta-pill">similarity {chunk.score.toFixed(2)}</span>
              {cited && <span className="meta-pill meta-good">cited</span>}
            </div>
          </div>
        );
      })}
    </div>
  );
}
