import { useState, useEffect } from 'react';
import { Printer, AlertCircle, ClipboardList } from 'lucide-react';
import { api } from '../api';
import { trendText, statusChangeText, formatValue } from '../format';
import StatusBadge from './StatusBadge';

// One-page summary a patient can take to a doctor's visit.
// Findings and trends are copied from stored data; only the questions are LLM-written.
export default function BriefTab({ patient }) {
  const [brief, setBrief] = useState(null); // null = still loading
  const [error, setError] = useState(null);

  useEffect(() => {
    let ignore = false;
    setBrief(null);
    setError(null);
    api(`/patients/${patient.id}/brief`)
      .then((data) => { if (!ignore) setBrief(data); })
      .catch((err) => { if (!ignore) setError(err.message); });
    return () => { ignore = true; };
  }, [patient.id]);

  if (error) return <div className="banner banner-error"><AlertCircle size={16} /> {error}</div>;
  if (brief === null) return <p style={{ color: 'var(--text-muted)' }}>Preparing the visit brief…</p>;
  if (!brief.has_data) {
    return (
      <div className="glass-card empty-state">
        <ClipboardList size={48} style={{ opacity: 0.3, margin: '0 auto 1rem' }} />
        <p>No reports on file for {patient.name} yet. Upload a report to generate a visit brief.</p>
      </div>
    );
  }

  const report = brief.latest_report;

  return (
    <div className="glass-card brief" style={{ padding: '2rem' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '1rem', marginBottom: '1.5rem' }}>
        <div>
          <h2 style={{ fontSize: '1.6rem' }}>Visit Brief — {brief.patient}</h2>
          <p className="muted-small" style={{ marginTop: '0.25rem' }}>
            Latest report: {report.type} on {report.date || 'unknown date'}{report.lab ? ` (${report.lab})` : ''} ·{' '}
            {brief.reports_on_file} report{brief.reports_on_file === 1 ? '' : 's'} on file ·
            generated {new Date(brief.generated_at).toLocaleString()}
          </p>
        </div>
        <button className="btn-primary no-print" onClick={() => window.print()}>
          <Printer size={18} /> Print
        </button>
      </div>

      <section className="brief-section">
        <h3>Results outside the reference range (latest report)</h3>
        {brief.findings.length === 0 ? (
          <p className="muted-small">All results in the latest report are within their reference ranges.</p>
        ) : (
          <table className="brief-table">
            <thead>
              <tr><th>Test</th><th>Value</th><th>Reference</th><th>Status</th></tr>
            </thead>
            <tbody>
              {brief.findings.map((f, i) => (
                <tr key={`${f.test}-${i}`}>
                  <td>{f.test}</td>
                  <td>
                    {formatValue(f.value)} {f.unit}
                    {f.verified === false && <span className="unverified-badge" title="Not found in the report text — check against the original">not verified</span>}
                  </td>
                  <td>{f.reference_range}</td>
                  <td><StatusBadge status={f.status} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      <section className="brief-section">
        <h3>Changes over time</h3>
        {brief.trends.length === 0 ? (
          <p className="muted-small">Not enough reports yet to compare results over time.</p>
        ) : (
          <ul className="brief-list">
            {brief.trends.map((t) => {
              const statusChange = statusChangeText(t);
              return (
                <li key={t.test}>
                  <strong>{t.test}</strong>: {formatValue(t.first_value)} → {formatValue(t.latest_value)} {t.unit}{' '}
                  <span className={`trend-${t.direction}`}>({trendText(t)})</span>
                  {statusChange && <span className="muted-small"> · status {statusChange}</span>}
                </li>
              );
            })}
          </ul>
        )}
      </section>

      <section className="brief-section">
        <h3>Questions to ask your doctor</h3>
        {brief.questions.length === 0 ? (
          <p className="muted-small">No suggested questions available right now.</p>
        ) : (
          <ol className="brief-list">
            {brief.questions.map((q, i) => <li key={i}>{q}</li>)}
          </ol>
        )}
      </section>

      <p className="muted-small" style={{ marginTop: '1.5rem' }}>
        This brief is for discussion with your doctor and is not a diagnosis.
      </p>
    </div>
  );
}
