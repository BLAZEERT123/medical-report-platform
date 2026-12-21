import { useState, useRef, useEffect } from 'react';
import { Upload, FileText, AlertTriangle, AlertCircle, CheckCircle2, Info, Loader2 } from 'lucide-react';
import { motion } from 'framer-motion';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { BACKEND_URL, api } from '../api';
import { formatValue } from '../format';
import StatusBadge from './StatusBadge';

const UNVERIFIED_NOTE = 'This value could not be found in the report text — please check it against your report.';

export default function UploadTab({ patient, lastUpload, setLastUpload, onUploaded }) {
  const [file, setFile] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState(null);
  const [reports, setReports] = useState([]);
  const fileInputRef = useRef(null);

  // Reports already on file for this patient.
  useEffect(() => {
    api(`/patients/${patient.id}/reports`).then(setReports).catch(() => setReports([]));
  }, [patient.id, lastUpload]);

  const chooseFile = (f) => {
    if (!f) return;
    setFile(f);
    setError(null);
  };

  const handleAnalyze = async () => {
    if (!file) return;
    setIsAnalyzing(true);
    setError(null);

    const formData = new FormData();
    formData.append('patient_id', patient.id);
    formData.append('file', file);

    try {
      const data = await api('/reports/upload', { method: 'POST', body: formData });
      setLastUpload(data);
      setFile(null);
      onUploaded();
    } catch (err) {
      if (err.status === 409) {
        setError(`This file was already uploaded for ${patient.name} (report #${err.detail?.report_id}). Nothing was changed.`);
      } else if (err.status === undefined) {
        setError(`Could not reach the backend at ${BACKEND_URL}. Is it running?`);
      } else {
        setError(err.message);
      }
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <div>
      <div className="glass-card" style={{ padding: '2rem', marginBottom: '2rem' }}>
        <h2 style={{ marginBottom: '0.25rem', fontSize: '1.5rem' }}>Upload Report</h2>
        <p style={{ color: 'var(--text-muted)', marginBottom: '1.5rem', fontSize: '0.9rem' }}>
          Uploading for <strong style={{ color: 'var(--text-main)' }}>{patient.name}</strong>
        </p>

        <div style={{ display: 'flex', gap: '1.5rem', alignItems: 'flex-start' }}>
          <div
            className={`dropzone ${file ? 'has-file' : ''}`}
            onClick={() => fileInputRef.current.click()}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => { e.preventDefault(); chooseFile(e.dataTransfer.files[0]); }}
          >
            <input
              type="file"
              ref={fileInputRef}
              onChange={(e) => {
                chooseFile(e.target.files[0]);
                e.target.value = '';   // so choosing the same file again still fires onChange
              }}
              style={{ display: 'none' }}
              accept=".pdf,.png,.jpg,.jpeg,.tiff,.bmp"
            />
            {file ? (
              <>
                <FileText size={48} color="var(--primary)" style={{ margin: '0 auto 1rem' }} />
                <p style={{ fontWeight: 600 }}>{file.name}</p>
                <p className="muted-small">{(file.size / 1024).toFixed(1)} KB</p>
              </>
            ) : (
              <>
                <Upload size={48} color="var(--text-muted)" style={{ margin: '0 auto 1rem' }} />
                <p style={{ marginBottom: '0.5rem', fontWeight: 500 }}>Click to browse or drag and drop</p>
                <p className="muted-small">PDF, PNG, JPG, TIFF, BMP — up to 15 MB</p>
              </>
            )}
          </div>

          <div style={{ width: '250px', display: 'flex', flexDirection: 'column', gap: '1rem' }}>
            <button className="btn-primary" style={{ width: '100%', padding: '1rem' }} onClick={handleAnalyze} disabled={!file || isAnalyzing}>
              {isAnalyzing ? <><Loader2 size={20} className="spin" /> Analyzing…</> : <><FileText size={20} /> Analyze Report</>}
            </button>

            {error && (
              <div className="banner banner-error">
                <AlertCircle size={16} style={{ flexShrink: 0 }} /> <span>{error}</span>
              </div>
            )}
          </div>
        </div>

        {reports.length > 0 && (
          <div style={{ marginTop: '1.5rem' }}>
            <h4 className="sidebar-label">Reports on file ({reports.length})</h4>
            <ul className="report-list">
              {reports.map((r) => (
                <li key={r.id}>
                  <span>#{r.id}</span> {r.report_date || 'no date'} · {r.report_type}{r.lab_name ? ` · ${r.lab_name}` : ''}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>

      {lastUpload && (
        <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="glass-card" style={{ padding: '2rem' }}>
          <ReportResults report={lastUpload} profileName={patient.name} />
        </motion.div>
      )}
    </div>
  );
}

function ReportResults({ report, profileName }) {
  const { structured } = report;
  const hasUnverified = structured.tests.some((t) => t.verified === false);

  return (
    <div>
      {report.urgency && (
        <div className="banner banner-critical">
          <AlertTriangle size={32} style={{ flexShrink: 0 }} />
          <div>
            <h4 style={{ margin: 0 }}>CRITICAL VALUES DETECTED</h4>
            <p style={{ margin: '4px 0 0', fontSize: '0.9rem' }}>Please consult a doctor promptly about the critical results below.</p>
          </div>
        </div>
      )}

      {report.name_mismatch && (
        <div className="banner banner-warning">
          <AlertTriangle size={20} style={{ flexShrink: 0 }} />
          <span>
            The name printed on this report (<strong>{structured.patient}</strong>) doesn't match the selected
            profile (<strong>{profileName}</strong>). Make sure you uploaded it to the right patient.
          </span>
        </div>
      )}

      {report.ocr_warning && (
        <div className="banner banner-warning">
          <Info size={20} style={{ flexShrink: 0 }} />
          <span>
            Low text-recognition confidence ({report.ocr.confidence.toFixed(0)}%). The scan may be blurry —
            double-check the values below against the original.
          </span>
        </div>
      )}

      <div className="info-grid">
        <InfoCard label="Name on report" value={structured.patient} />
        <InfoCard label="Date" value={structured.report_date} />
        <InfoCard label="Type" value={structured.report_type} />
        <InfoCard label="Lab" value={structured.lab_name} />
      </div>

      <h3 style={{ marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
        <CheckCircle2 size={20} color="var(--primary)" /> Plain-Language Explanation
      </h3>
      <div className="glass-card markdown-body" style={{ padding: '1.5rem', marginBottom: '2rem' }}>
        <ReactMarkdown remarkPlugins={[remarkGfm]}>{report.summary}</ReactMarkdown>
      </div>

      <h3 style={{ marginBottom: '1rem' }}>Extracted Tests ({structured.tests.length})</h3>
      <div className="test-table">
        <div className="test-row test-header">
          <div>Test</div>
          <div>Value</div>
          <div>Unit</div>
          <div>Reference Range</div>
          <div>Status</div>
        </div>
        {structured.tests.map((t, idx) => {
          const renamed = t.canonical_name && t.canonical_name.toLowerCase() !== t.name.toLowerCase();
          return (
            <div key={idx} className={`test-row ${t.status === 'CRITICAL' ? 'critical-row' : ''}`}>
              <div>
                <div style={{ fontWeight: 500 }}>{renamed ? t.canonical_name : t.name}</div>
                {renamed && <div className="muted-small">printed as “{t.name}”</div>}
              </div>
              <div>
                <span style={{ fontWeight: 600, color: 'var(--primary)' }}>{formatValue(t.value)}</span>
                {t.verified === false && (
                  <span className="unverified-badge" title={UNVERIFIED_NOTE}>not verified</span>
                )}
              </div>
              <div className="muted-small">{t.unit}</div>
              <div className="muted-small">{t.reference_range}</div>
              <div><StatusBadge status={t.status} /></div>
            </div>
          );
        })}
      </div>

      {hasUnverified && (
        <p className="muted-small" style={{ marginTop: '0.75rem', display: 'flex', gap: '6px', alignItems: 'center' }}>
          <Info size={14} /> <span><strong>not verified:</strong> {UNVERIFIED_NOTE} Unverified values are left out of trends.</span>
        </p>
      )}
    </div>
  );
}

function InfoCard({ label, value }) {
  return (
    <div className="glass-card" style={{ padding: '1.25rem' }}>
      <p className="sidebar-label" style={{ marginBottom: 0 }}>{label}</p>
      <p style={{ fontSize: '1.1rem', fontWeight: 600, marginTop: '0.25rem' }}>{value || 'N/A'}</p>
    </div>
  );
}
