import { FileUp, X } from 'lucide-react';
import { useState } from 'react';
import { parseFlashGpuTsv, readUploadedTextOrGzip } from '../parsers/parseFlashGpuTsv';
import { parseKanataLog } from '../parsers/parseKanata';
import { parseVizBundleJson } from '../parsers/parseVizBundle';
import type { VizBundle } from '../types/trace';

interface UploadModalProps {
  onClose: () => void;
  onLoaded: (bundle: VizBundle) => void;
}

export function UploadModal({ onClose, onLoaded }: UploadModalProps) {
  const [dragging, setDragging] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    setError(null);
    setStatus('Parsing uploaded file(s)...');
    try {
      const files = Array.from(fileList);
      const vizJson = files.find((f) => f.name.endsWith('.viz.json'));
      if (vizJson) {
        const text = await vizJson.text();
        const bundle = parseVizBundleJson(text);
        onLoaded(bundle);
        onClose();
        return;
      }

      const kanataFile = files.find(
        (f) => f.name.endsWith('.kanata') || f.name.endsWith('.log'),
      );
      if (kanataFile) {
        const text = await kanataFile.text();
        const bundle = parseKanataLog(text, kanataFile.name);
        onLoaded(bundle);
        onClose();
        return;
      }

      const tsvFile = files.find(
        (f) => f.name.endsWith('.tsv') || f.name.endsWith('.tsv.gz'),
      );
      if (tsvFile) {
        const tsvText = await readUploadedTextOrGzip(tsvFile);
        const sumFile = files.find((f) => f.name.includes('summary') && f.name.endsWith('.json'));
        const manFile = files.find((f) => f.name.includes('manifest') && f.name.endsWith('.json'));
        const sumText = sumFile ? await sumFile.text() : undefined;
        const manText = manFile ? await manFile.text() : undefined;
        const bundle = parseFlashGpuTsv(tsvText, tsvFile.name, sumText, manText);
        onLoaded(bundle);
        onClose();
        return;
      }

      throw new Error(
        'Unsupported file type. Upload a .viz.json bundle, pipeline.kanata / .log file, or trace.tsv(.gz) (optionally alongside summary.json and manifest.json).',
      );
    } catch (err) {
      setStatus(null);
      setError((err as Error).message);
    }
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="upload-modal-title">
      <div className="modal-dialog">
        <div className="panel-header">
          <h2 id="upload-modal-title" className="panel-title">
            <FileUp size={16} />
            Load Custom FlashGPU-Sim or Konata Trace
          </h2>
          <button
            id="upload-modal-close"
            type="button"
            className="btn btn-sm btn-icon"
            onClick={onClose}
            aria-label="Close modal"
          >
            <X size={15} />
          </button>
        </div>

        <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div
            className={`dropzone ${dragging ? 'dragging' : ''}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              void handleFiles(e.dataTransfer.files);
            }}
          >
            <p style={{ margin: '0 0 8px', fontWeight: 600 }}>
              Drop trace files here or browse from disk
            </p>
            <p style={{ margin: '0 0 12px', fontSize: 12.5, color: 'var(--muted)' }}>
              Supports <code>.viz.json</code> bundles, <code>Kanata 0004</code> (<code>.kanata</code>),
              or raw <code>trace.tsv</code> / <code>trace.tsv.gz</code> (select{' '}
              <code>summary.json</code> &amp; <code>manifest.json</code> together if available).
            </p>
            <label htmlFor="upload-file-input" className="btn btn-primary" style={{ display: 'inline-flex' }}>
              <FileUp size={14} />
              Choose File(s)
            </label>
            <input
              id="upload-file-input"
              type="file"
              multiple
              accept=".json,.tsv,.gz,.kanata,.log"
              style={{ display: 'none' }}
              onChange={(e) => void handleFiles(e.target.files)}
            />
          </div>

          {status && <div className="banner-info">{status}</div>}
          {error && <div className="banner-error">{error}</div>}
        </div>
      </div>
    </div>
  );
}
