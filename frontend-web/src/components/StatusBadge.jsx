// Coloured pill for a test status (NORMAL / BORDERLINE / ABNORMAL / CRITICAL / UNKNOWN).
// Colours come from the CSS classes .status-NORMAL etc. in index.css.
export default function StatusBadge({ status }) {
  const value = status || 'UNKNOWN';
  return <span className={`status-badge status-${value}`}>{value}</span>;
}
