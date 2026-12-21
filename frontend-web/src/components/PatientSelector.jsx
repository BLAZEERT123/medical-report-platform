import { useState } from 'react';
import { UserPlus, Users } from 'lucide-react';

// Sidebar control: pick an existing patient profile or create a new one.
// Every report, trend and Q&A answer is scoped to the selected profile.
export default function PatientSelector({ patients, patientId, onSelect, onCreate }) {
  const [newName, setNewName] = useState('');
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const handleCreate = async (e) => {
    e.preventDefault();
    if (!newName.trim()) return;
    setBusy(true);
    setError(null);
    try {
      await onCreate(newName.trim());
      setNewName('');
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="glass-card" style={{ padding: '1rem' }}>
      <h4 className="sidebar-label" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
        <Users size={14} /> Patient Profile
      </h4>

      <select
        className="input"
        value={patientId ?? ''}
        onChange={(e) => onSelect(e.target.value ? Number(e.target.value) : null)}
      >
        <option value="">{patients.length ? '— Select a patient —' : 'No patients yet'}</option>
        {patients.map((p) => (
          <option key={p.id} value={p.id}>{p.name}</option>
        ))}
      </select>

      <form onSubmit={handleCreate} style={{ display: 'flex', gap: '6px', marginTop: '0.75rem' }}>
        <input
          className="input"
          value={newName}
          onChange={(e) => setNewName(e.target.value)}
          placeholder="New patient name"
          maxLength={256}
        />
        <button type="submit" className="btn-secondary" disabled={busy || !newName.trim()} title="Create patient">
          <UserPlus size={16} />
        </button>
      </form>

      {error && <p style={{ color: 'var(--status-abnormal)', fontSize: '0.8rem', marginTop: '0.5rem' }}>{error}</p>}
    </div>
  );
}
