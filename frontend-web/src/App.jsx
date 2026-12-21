import { useState, useEffect } from 'react';
import { Hospital, UploadCloud, MessageSquare, Activity, ClipboardList, Database, FileText, UserRound } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import { api, postJson } from './api';
import PatientSelector from './components/PatientSelector';
import UploadTab from './components/UploadTab';
import QATab from './components/QATab';
import TrendsTab from './components/TrendsTab';
import BriefTab from './components/BriefTab';

const TABS = [
  { id: 'upload', label: 'Upload & Analyze', icon: UploadCloud },
  { id: 'qa', label: 'Q&A with Sources', icon: MessageSquare },
  { id: 'trends', label: 'Trends', icon: Activity },
  { id: 'brief', label: 'Visit Brief', icon: ClipboardList },
];

// The selected patient is remembered across page reloads.
const STORAGE_KEY = 'selectedPatientId';

function loadSavedPatientId() {
  const saved = Number(localStorage.getItem(STORAGE_KEY));
  return saved > 0 ? saved : null;
}

function App() {
  const [activeTab, setActiveTab] = useState('upload');
  const [health, setHealth] = useState(false);
  const [stats, setStats] = useState({ report_chunks: 0, reference_corpus: 0 });
  const [patients, setPatients] = useState([]);
  const [patientId, setPatientId] = useState(loadSavedPatientId);
  const [lastUpload, setLastUpload] = useState(null); // result of the latest upload, kept across tab switches

  const refreshStats = () => api('/qa/store-stats').then(setStats).catch(() => {});

  const refreshPatients = async () => {
    setPatients(await api('/patients'));
  };

  // On first load: check the backend, load chunk counts and patient profiles.
  useEffect(() => {
    api('/health').then(() => setHealth(true)).catch(() => setHealth(false));
    refreshStats();
    api('/patients')
      .then((list) => {
        setPatients(list);
        // Forget a saved patient that no longer exists (e.g. the database was reset).
        setPatientId((id) => (list.some((p) => p.id === id) ? id : null));
      })
      .catch(() => {});
  }, []);

  // Keep localStorage in sync with the selection.
  useEffect(() => {
    if (patientId) localStorage.setItem(STORAGE_KEY, String(patientId));
    else localStorage.removeItem(STORAGE_KEY);
  }, [patientId]);

  const selectPatient = (id) => {
    setPatientId(id);
    setLastUpload(null); // an upload result belongs to the previous patient
  };

  const createPatient = async (name) => {
    const patient = await postJson('/patients', { name }); // returns the existing profile if the name is taken
    await refreshPatients();
    selectPatient(patient.id);
  };

  const patient = patients.find((p) => p.id === patientId) || null;

  const renderTab = () => {
    if (!patient) {
      return (
        <div className="glass-card empty-state">
          <UserRound size={48} style={{ opacity: 0.3, margin: '0 auto 1rem' }} />
          <h3 style={{ marginBottom: '0.5rem' }}>Select or create a patient first</h3>
          <p>Reports, trends and answers are kept separate for each patient profile.
            Use the <strong>Patient Profile</strong> box in the sidebar to get started.</p>
        </div>
      );
    }
    switch (activeTab) {
      case 'upload':
        return <UploadTab patient={patient} lastUpload={lastUpload} setLastUpload={setLastUpload} onUploaded={refreshStats} />;
      case 'qa':
        // key={patient.id}: switching patient remounts the tab, which clears the chat.
        return <QATab key={patient.id} patient={patient} />;
      case 'trends':
        return <TrendsTab patient={patient} />;
      case 'brief':
        return <BriefTab patient={patient} />;
      default:
        return null;
    }
  };

  return (
    <div className="app-container">
      <aside className="sidebar no-print">
        <div style={{ textAlign: 'center', marginBottom: '2rem' }}>
          <Hospital size={48} color="var(--primary)" style={{ filter: 'drop-shadow(0 0 10px rgba(0, 240, 255, 0.5))' }} />
          <h2 style={{ marginTop: '1rem', letterSpacing: '1px' }}>MedIntel</h2>
          <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Medical Report Intelligence</p>
        </div>

        <div className="glass-card" style={{ padding: '0.75rem', display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '1.5rem' }}>
          <div className={`health-dot ${health ? 'online' : 'offline'}`} />
          <span style={{ fontSize: '0.85rem', fontWeight: 500 }}>Backend {health ? 'Connected' : 'Offline'}</span>
        </div>

        <div style={{ marginBottom: '1.5rem' }}>
          <PatientSelector patients={patients} patientId={patientId} onSelect={selectPatient} onCreate={createPatient} />
        </div>

        <h4 className="sidebar-label">Vector Store Status</h4>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
          <div className="glass-card" style={{ padding: '0.75rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '4px' }}>
              <FileText size={16} color="var(--primary)" />
              <span style={{ fontSize: '0.85rem' }}>Report Chunks</span>
            </div>
            <div style={{ fontSize: '1.25rem', fontWeight: 700 }}>{stats.report_chunks}</div>
          </div>
          <div className="glass-card" style={{ padding: '0.75rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '4px' }}>
              <Database size={16} color="var(--accent)" />
              <span style={{ fontSize: '0.85rem' }}>Reference Chunks</span>
            </div>
            <div style={{ fontSize: '1.25rem', fontWeight: 700 }}>{stats.reference_corpus}</div>
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="no-print" style={{ marginBottom: '2rem' }}>
          <h1 className="heading-gradient" style={{ fontSize: '2.5rem', marginBottom: '0.5rem' }}>Medical Report Intelligence</h1>
          <p style={{ color: 'var(--text-muted)' }}>
            Upload lab reports → Extract & verify structured data → Ask questions with grounded citations
          </p>
        </header>

        <nav className="tab-bar no-print">
          {TABS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              className={`btn-secondary tab-button ${activeTab === id ? 'active' : ''}`}
              onClick={() => setActiveTab(id)}
            >
              <Icon size={18} /> {label}
            </button>
          ))}
        </nav>

        <AnimatePresence mode="wait">
          <motion.div
            key={activeTab}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -10 }}
            transition={{ duration: 0.25 }}
          >
            {renderTab()}
          </motion.div>
        </AnimatePresence>
      </main>
    </div>
  );
}

export default App;
