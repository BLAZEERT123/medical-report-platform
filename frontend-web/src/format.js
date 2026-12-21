// Small display helpers shared by the Trends and Visit Brief tabs.
// The numbers themselves (change, pct_change, direction, days) are computed
// by the backend trend engine — the UI only formats them.

const ARROWS = { up: '▲', down: '▼', stable: '■' };

// e.g. "▼ 20.0% over 90 days" or "■ stable (+2.1%) over 30 days"
export function trendText(trend) {
  if (trend.points.length < 2) return 'Only one result so far';
  const arrow = ARROWS[trend.direction] || '';
  if (trend.pct_change === null) {
    // no percentage exists when the first value was 0
    return `${arrow} ${formatValue(Math.abs(trend.change))} ${trend.unit} over ${trend.days} days`;
  }
  const pct = Math.abs(trend.pct_change).toFixed(1);
  const over = `over ${trend.days} day${trend.days === 1 ? '' : 's'}`;
  if (trend.direction === 'stable') {
    const sign = trend.pct_change >= 0 ? '+' : '-';
    return `${arrow} stable (${sign}${pct}%) ${over}`;
  }
  return `${arrow} ${pct}% ${over}`;
}

// e.g. "NORMAL → ABNORMAL", or null when the status did not change
export function statusChangeText(trend) {
  if (!trend.status_changed) return null;
  const pts = trend.points;
  return `${pts[0].status} → ${pts[pts.length - 1].status}`;
}

// Shows numbers without float noise: 13.200000001 -> "13.2"
export function formatValue(value) {
  return typeof value === 'number' ? String(Number(value.toFixed(4))) : String(value ?? '');
}
