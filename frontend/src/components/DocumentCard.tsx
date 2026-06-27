import React from 'react';
import { Upload, CheckCircle2, X, AlertCircle } from 'lucide-react';

export interface FileState {
  file: File | null;
  status: 'idle' | 'uploading' | 'scanning' | 'extracting' | 'success' | 'failed' | 'validation_error';
  timeMs?: number;
  result?: any;
  errorMsg?: string;
}

interface DocumentCardProps {
  docKey: string;
  title: string;
  desc: string;
  fileState: FileState;
  onFileChange: (e: React.ChangeEvent<HTMLInputElement>, docKey: string) => void;
  onRemoveFile: (docKey: string) => void;
}

export function DocumentCard({ docKey, title, desc, fileState, onFileChange, onRemoveFile }: DocumentCardProps) {
  return (
    <div className="surface group relative flex flex-col justify-between gap-5 overflow-hidden p-5 shadow-card transition-all hover:border-brand/40 hover:shadow-glow">
      <div className="flex flex-col gap-1.5">
        <h3 className="text-sm font-bold tracking-tight">{title}</h3>
        <p className="text-xs leading-relaxed text-muted-foreground">{desc}</p>
      </div>

      {!fileState.file ? (
        <label className="flex cursor-pointer flex-col items-center justify-center gap-2.5 rounded-xl border border-dashed border-border bg-muted/30 p-6 text-center transition-all hover:border-brand/50 hover:bg-brand/5">
          <span className="grid h-10 w-10 place-items-center rounded-full bg-brand/10 text-brand transition-transform group-hover:-translate-y-0.5">
            <Upload className="h-5 w-5" />
          </span>
          <span className="text-xs font-semibold">Choose File</span>
          <span className="text-[10px] text-muted-foreground">PDF · PNG · JPEG · TIFF</span>
          <input
            type="file"
            className="hidden"
            accept="application/pdf,image/png,image/jpeg,image/tiff,.pdf,.png,.jpg,.jpeg,.tif,.tiff"
            onChange={(e) => onFileChange(e, docKey)}
          />
        </label>
      ) : (
        <div className="flex items-center justify-between gap-2 rounded-xl border border-border bg-muted/30 px-3.5 py-3 text-xs">
          <div className="flex max-w-[80%] items-center gap-2 overflow-hidden">
            <CheckCircle2 className="h-4 w-4 shrink-0 text-success" />
            <span className="truncate font-medium">{fileState.file.name}</span>
          </div>
          <button onClick={() => onRemoveFile(docKey)} className="text-muted-foreground transition-colors hover:text-destructive">
            <X className="h-4 w-4" />
          </button>
        </div>
      )}

      {fileState.status === 'failed' && (
        <div className="absolute inset-0 z-10 flex animate-fade-in flex-col items-center justify-center rounded-xl border border-destructive/40 bg-destructive/90 p-5 text-center backdrop-blur-sm">
          <X className="mb-2 text-white" size={30} />
          <p className="mb-1 font-bold text-white">Upload Failed</p>
          <p className="mb-4 text-xs text-white/85">{fileState.errorMsg}</p>
          <button
            onClick={(e) => { e.stopPropagation(); onRemoveFile(docKey); }}
            className="rounded-lg border border-white/30 bg-white/15 px-4 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-white/25"
          >
            Try Again
          </button>
        </div>
      )}

      {fileState.status === 'validation_error' && fileState.result && (
        <div className="absolute inset-0 z-20 flex animate-fade-in flex-col items-center justify-center overflow-y-auto rounded-xl border border-warning/60 bg-warning/95 p-4 text-center">
          <AlertCircle className="mb-2 shrink-0 text-warning-foreground" size={26} />
          <p className="mb-1 text-sm font-bold leading-tight text-warning-foreground">{fileState.result.title}</p>
          <p className="mb-2 text-[10px] leading-snug text-warning-foreground/80">{fileState.result.message}</p>
          {fileState.result.missing_fields?.length > 0 && (
            <div className="mb-3 w-full rounded border border-warning-foreground/20 bg-warning-foreground/10 p-2 text-left">
              <span className="mb-1 block text-[9px] font-bold uppercase tracking-wider text-warning-foreground/70">Missing / Unclear</span>
              <p className="text-[10px] text-warning-foreground">{fileState.result.missing_fields.join(', ')}</p>
            </div>
          )}
          <button
            onClick={(e) => { e.stopPropagation(); onRemoveFile(docKey); }}
            className="mt-auto w-full rounded bg-warning-foreground px-4 py-1.5 text-[10px] font-bold text-warning shadow-lg transition-opacity hover:opacity-90"
          >
            {fileState.result.action || 'Re-upload Document'}
          </button>
        </div>
      )}
    </div>
  );
}
