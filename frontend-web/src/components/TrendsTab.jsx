import { useState, useEffect } from 'react';
import { TrendingUp, AlertCircle } from 'lucide-react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { api } from '../api';
import { trendText, statusChangeText, formatValue } from '../format';
import StatusBadge from './StatusBadge';

// Shows one small chart per test. All numbers (change, % change, direction)
// come from the backend's deterministic trend engine, not from the LLM.
export default function TrendsTab({ patient }) {
  const [trends, setTrends] = useState(null); // null = still loading
  const [error, setError] = useState(null);

  useEffect(() => {
    let ignore = false; // drop a late response if the patient changed meanwhile
    setTrends(null);
    setError(null);
    api(`/patients/${patient.id}/trends`)
      .then((data) => { if (!ignore) setTrends(data.trends); })
      .catch((err) => { if (!ignore) setError(err.message); });
    return () => { ignore = true; };
  }, [patient.id]);

  if (error) return <div className="banner banner-error"><AlertCircle size={16} /> {error}</div>;
  if (trends === null) return <p style={{ color: 'var(--text-muted)' }}>Loading trends…</p>;
  if (trends.length === 0) {
    return (
      <div className="glass-card empty-state">
        <TrendingUp size={48} style={{ opacity: 0.3, margin: '0 auto 1rem' }} />
        <p>No results yet for {patient.name}. Upload a report to start tracking trends.</p>
      </div>
    );
  }

  return (
    <div>
      <p style={{ color: 'var(--text-muted)', marginBottom: '1.5rem' }}>
        {trends.length} test{trends.length === 1 ? '' : 's'} tracked for <strong style={{ color: 'var(--text-main)' }}>{patient.name}</strong>.
        Flagged tests are listed first. Values are compared in standard units.
      </p>
      <div className="trend-grid">
        {trends.map((t) => <TrendCard key={t.test} trend={t} />)}
      </div>
    </div>
  );
}

function TrendCard({ trend }) {
  const single = trend.points.length < 2;
  const statusChange = statusChangeText(trend);

  return (
    <div className="glass-card trend-card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '8px' }}>
        <div>
          <h3 style={{ fontSize: '1.1rem' }}>{trend.test}</h3>
          <p className="muted-small">{trend.unit}</p>
        </div>
        <StatusBadge status={trend.latest_status} />
      </div>

      {single ? (
        <div style={{ padding: '1.5rem 0' }}>
          <span style={{ fontSize: '2rem', fontWeight: 700, color: 'var(--primary)' }}>{formatValue(trend.points[0].value)}</span>{' '}
          <span className="muted-small">{trend.unit} on {trend.points[0].date}</span>
          <p className="muted-small" style={{ marginTop: '0.5rem' }}>Only one result so far — upload another report to see a trend.</p>
        </div>
      ) : (
        <>
          <p className={`trend-line trend-${trend.direction}`}>{trendText(trend)}</p>
          <p className="muted-small">
            {formatValue(trend.first_value)} → {formatValue(trend.latest_value)} {trend.unit}
            {statusChange && <> · status {statusChange}</>}
          </p>
          <div style={{ height: 170, marginTop: '0.75rem' }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={trend.points} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                <XAxis dataKey="date" stroke="var(--text-muted)" tick={{ fill: 'var(--text-muted)', fontSize: 11 }} />
                <YAxis
                  stroke="var(--text-muted)"
                  tick={{ fill: 'var(--text-muted)', fontSize: 11 }}
                  domain={['auto', 'auto']}
                  width={50}
                  label={{ value: trend.unit, angle: -90, position: 'insideLeft', fill: 'var(--text-muted)', fontSize: 11 }}
                />
                <Tooltip
                  contentStyle={{ background: '#0b1626', border: '1px solid var(--border)', borderRadius: 8 }}
                  formatter={(value, _name, item) => [`${formatValue(value)} ${trend.unit} (${item.payload.status})`, trend.test]}
                />
                <Line type="monotone" dataKey="value" stroke="var(--primary)" strokeWidth={2.5}
                  dot={{ fill: 'var(--bg-color)', stroke: 'var(--primary)', strokeWidth: 2, r: 4 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </>
      )}
    </div>
  );
}
