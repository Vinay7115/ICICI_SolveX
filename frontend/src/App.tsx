import { useEffect, useState } from 'react';
import { AlertTriangle, X, ArrowRight, ArrowLeft, Sparkles, ScanLine, ShieldCheck, FileText } from 'lucide-react';
import { DocumentCard, FileState } from './components/DocumentCard';
import { BrandHeader } from './components/Brand';
import { PipelineRail } from './components/PipelineRail';
import { Kpis } from './components/Kpis';
import { CrossDocEvidence, DocumentResults } from './components/Evidence';
import { AnalysisVerdict, FacePanel, ReportButton } from './components/Verdict';
import { Card, cn } from './components/ui';
import { Batch } from './lib/pipeline';

type DocType = 'CLAIMANT_RECENT_PHOTOGRAPH' | 'CLAIMANT_STATEMENT_FORM' | 'DEATH_CERTIFICATE' | 'IDENTITY_PROOF' | 'ADDRESS_PROOF' | 'PAN_CARD' | 'BANK_PROOF';

// Documents submitted at the time of claim (PDF · PNG · JPEG · TIFF).
const STEP1_DOC_CONFIG: Record<DocType, { title: string; desc: string }> = {
  CLAIMANT_RECENT_PHOTOGRAPH: { title: 'Claimant Photograph', desc: 'Recent photo of the claimant — used only for face verification.' },
  CLAIMANT_STATEMENT_FORM: { title: 'Claim Form', desc: 'Signed claimant statement / claim intimation form.' },
  DEATH_CERTIFICATE: { title: 'Death Certificate', desc: 'Official death registry certificate of the life assured.' },
  IDENTITY_PROOF: { title: 'Photo Identity Proof (KYC)', desc: 'Passport / Aadhaar / PAN / Driving Licence / Voter ID — auto-detected.' },
  ADDRESS_PROOF: { title: 'Address Proof (KYC)', desc: 'Aadhaar / Passport / Driving Licence / Voter ID — auto-detected.' },
  PAN_CARD: { title: 'PAN Card / Form 60', desc: 'Permanent Account Number card or Form 60.' },
  BANK_PROOF: { title: 'Cancelled Cheque / Bank Proof', desc: 'Cancelled cheque, passbook, or bank statement of the claimant.' },
};

// Natural / medical death — supporting documents.
const NATURAL_DOC_CONFIG: Record<string, { title: string; desc: string }> = {
  MEDICO_LEGAL_CERT: { title: 'Medico-legal Certificate', desc: 'Medical cause-of-death certificate.' },
  HOSPITALIZATION_RECORDS: { title: 'Medical Documents & Discharge Summary', desc: 'Admission notes, discharge summary, ICPs, lab reports (combine into one PDF).' },
  TREATING_DOCTOR_CERT: { title: 'Treating Doctor Certificate', desc: 'Duly filled by the treating doctor.' },
  HOSPITAL_ATTENDANT_CERT: { title: 'Hospital / Attendant Certificate', desc: 'Medical attendant certificate.' },
  EMPLOYER_CERT: { title: 'Employer Certificate', desc: 'Only if the life assured was salaried.' },
};

// Unnatural death — accident / murder / suicide (FIR + postmortem are mandatory).
const UNNATURAL_DOC_CONFIG: Record<string, { title: string; desc: string }> = {
  FIR: { title: 'FIR Copy', desc: 'First Information Report — mandatory for accident, murder or suicide.' },
  POSTMORTEM_REPORT: { title: 'Postmortem Report (PMR)', desc: 'Post-mortem report issued by the hospital — mandatory.' },
  MEDICO_LEGAL_CERT: { title: 'Medico-legal Certificate', desc: 'Medical cause-of-death certificate.' },
  INQUEST_REPORT: { title: 'Inquest / Panchnama', desc: 'Inquest or Panchnama report.' },
  FINAL_POLICE_REPORT: { title: 'Final Police Report', desc: 'Final police investigation report / charge sheet.' },
  VISCERA_REPORT: { title: 'Viscera / Chemical Report', desc: 'Viscera or chemical examination report, if any.' },
  NEWSPAPER_CUTTING: { title: 'Newspaper Cutting', desc: 'News cutting about the incident, if any.' },
  DRIVING_LICENCE_STEP2: { title: 'Driving Licence (Life Assured)', desc: 'If death was due to a road accident.' },
  HOSPITALIZATION_RECORDS: { title: 'Medical / Hospitalization Records', desc: 'If any treatment was provided before death.' },
};

const createInitialState = (config: Record<string, any>) => {
  const state: Record<string, FileState> = {};
  Object.keys(config).forEach(k => { state[k] = { file: null, status: 'idle' }; });
  return state;
};

const isFaceVerificationTerminal = (face: any) => {
  if (!face || !face.status) return true;
  return ['completed', 'skipped', 'dependency_missing', 'error', 'disabled'].includes(face.status);
};

export default function App() {
  const [currentStep, setCurrentStep] = useState<1 | 2>(1);
  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [deathCategory, setDeathCategory] = useState<'NATURAL_OR_MEDICAL' | 'UNNATURAL' | null>(null);
  const [showCategoryModal, setShowCategoryModal] = useState(false);
  const [modalDetectionType, setModalDetectionType] = useState<'AUTO' | 'MANUAL'>('MANUAL');
  const [analysisResult, setAnalysisResult] = useState<any>(null);
  const [batch, setBatch] = useState<Batch | null>(null);

  const [files, setFiles] = useState<Record<string, FileState>>(createInitialState(STEP1_DOC_CONFIG));
  const [step2Files, setStep2Files] = useState<Record<string, FileState>>({});

  // Dev-only hook: lets a sample/completed batch be injected for visual review
  // and instant demos (e.g. window.__claimosDemo(batch)). Stripped from prod.
  useEffect(() => {
    if (import.meta.env.DEV) {
      (window as any).__claimosDemo = (b: any) => { setBatch(b); setAnalysisResult(b?.analysis_result || null); };
    }
  }, []);

  const activeFiles = currentStep === 1 ? files : step2Files;
  const setActiveFiles = currentStep === 1 ? setFiles : setStep2Files;
  const activeConfig = currentStep === 1 ? STEP1_DOC_CONFIG : (deathCategory === 'NATURAL_OR_MEDICAL' ? NATURAL_DOC_CONFIG : UNNATURAL_DOC_CONFIG);

  const isProceedReady = Object.values(activeFiles).some(f => f.file !== null);
  const hasResults = Object.values(activeFiles).some(f => f.result !== null && !f.result?.face_only);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>, docType: string) => {
    if (e.target.files && e.target.files[0]) {
      setActiveFiles(prev => ({ ...prev, [docType]: { file: e.target.files![0], status: 'idle' } }));
    }
  };

  const removeFile = (docType: string) => {
    setActiveFiles(prev => ({ ...prev, [docType]: { file: null, status: 'idle' } }));
  };

  const triggerParallelOCR = async () => {
    if (!isProceedReady) return;
    setIsProcessing(true);
    setAnalysisResult(null);
    setBatch(null);

    const selectedEntries = Object.entries(activeFiles).filter(([, state]) => state.file);
    const batchStartedAt = Date.now();
    let results: any[] = [];

    try {
      const formData = new FormData();
      selectedEntries.forEach(([docType, fileState]) => {
        if (!fileState.file) return;
        formData.append('files', fileState.file);
        formData.append('doc_types', docType);
      });

      const startResponse = await fetch('/v1/claims/pipeline/start', { method: 'POST', body: formData });
      if (!startResponse.ok) {
        const errData = await startResponse.json().catch(() => ({ detail: 'Pipeline start failed' }));
        throw new Error(errData.detail || `Server returned ${startResponse.status}`);
      }

      let batchResp: any = await startResponse.json();
      const applyBatchState = (nextBatch: any) => {
        setBatch(nextBatch);
        const docs = nextBatch.docs || [];
        setAnalysisResult(nextBatch.analysis_result || null);
        setActiveFiles(prev => {
          const updated = { ...prev };
          docs.forEach((doc: any) => {
            const existing = updated[doc.doc_type];
            if (!existing) return;
            let status: FileState['status'] = 'scanning';
            if (['queued_llm', 'llm_running', 'queued_validation', 'validation_running'].includes(doc.status)) status = 'extracting';
            else if (doc.status === 'success') status = 'success';
            else if (doc.status === 'validation_error') status = 'validation_error';
            else if (doc.status === 'failed') status = 'failed';
            updated[doc.doc_type] = { ...existing, status, timeMs: Date.now() - batchStartedAt, result: doc.result || existing.result, errorMsg: doc.errorMsg || existing.errorMsg };
          });
          return updated;
        });
      };

      applyBatchState(batchResp);
      // Wait for all docs terminal, face terminal, AND the background fraud/policy
      // analysis to finish (it runs after the batch completes). Bounded.
      let analysisPolls = 0;
      const MAX_ANALYSIS_POLLS = 40;
      const stagesReady = (b: any) => b.status === 'completed' && isFaceVerificationTerminal(b.face_verification);
      const analysisReady = (b: any) => {
        const ar = b.analysis_result;
        if (ar == null) return analysisPolls >= MAX_ANALYSIS_POLLS;
        return ar.status === 'completed' || ar.status === 'error';
      };
      while (!stagesReady(batchResp) || !analysisReady(batchResp)) {
        await new Promise(resolve => setTimeout(resolve, 700));
        if (stagesReady(batchResp)) analysisPolls++;
        const statusResponse = await fetch(`/v1/claims/pipeline/${batchResp.batch_id}`);
        if (!statusResponse.ok) {
          const errData = await statusResponse.json().catch(() => ({ detail: 'Pipeline status failed' }));
          throw new Error(errData.detail || `Server returned ${statusResponse.status}`);
        }
        batchResp = await statusResponse.json();
        applyBatchState(batchResp);
      }

      results = (batchResp.docs || []).map((doc: any) => ({ docType: doc.doc_type, data: doc.result, error: doc.status === 'failed' ? doc.errorMsg : undefined }));
    } catch (err: any) {
      setActiveFiles(prev => {
        const updated = { ...prev };
        selectedEntries.forEach(([docType]) => {
          updated[docType] = { ...updated[docType], status: 'failed', timeMs: Date.now() - batchStartedAt, errorMsg: err.message || 'Pipeline failed' };
        });
        return updated;
      });
      setIsProcessing(false);
      return;
    }
    setIsProcessing(false);

    if (currentStep === 1) {
      let detectedCategory: any = null;
      results.forEach(res => { if (res?.data?.extracted_data?.DeathCategory?.value) detectedCategory = res.data.extracted_data.DeathCategory.value; });
      if (detectedCategory === 'NATURAL_OR_MEDICAL' || detectedCategory === 'UNNATURAL') {
        setDeathCategory(detectedCategory); setModalDetectionType('AUTO');
      } else { setDeathCategory('NATURAL_OR_MEDICAL'); setModalDetectionType('MANUAL'); }
      setShowCategoryModal(true);
    }
  };

  const proceedToStep2 = () => {
    setShowCategoryModal(false);
    setCurrentStep(2);
    setBatch(null);
    setStep2Files(createInitialState(deathCategory === 'NATURAL_OR_MEDICAL' ? NATURAL_DOC_CONFIG : UNNATURAL_DOC_CONFIG));
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const analysisDone = analysisResult && (analysisResult.status === 'completed' || analysisResult.status === 'error');
  const showPipeline = isProcessing || !!batch;

  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground">
      <BrandHeader stepLabel={`Intake · Step ${currentStep}`} />

      <main className="mx-auto flex w-full max-w-7xl flex-1 flex-col gap-7 px-4 py-7 md:px-8">
        {/* Hero */}
        <section className="ambient-grid relative overflow-hidden rounded-2xl border border-border bg-card p-6 md:p-8">
          <div className="relative z-10 max-w-3xl">
            <div className="mb-3 inline-flex items-center gap-2 rounded-full border border-brand/25 bg-brand/10 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-brand">
              <Sparkles className="h-3.5 w-3.5" /> Autonomous Death-Claim Assessment
            </div>
            <h1 className="font-display text-3xl font-extrabold leading-tight tracking-tight md:text-4xl">
              {currentStep === 1 ? 'Mandatory Document Intake' : 'Supporting Contextual Documents'}
            </h1>
            <p className="mt-3 max-w-2xl text-sm leading-relaxed text-muted-foreground md:text-[15px]">
              {currentStep === 1
                ? 'Upload the claimant documents once. CLAIMOS runs OCR, structured extraction, cross-document verification, face matching, a 7-agent fraud engine and policy reasoning — then issues an explainable decision and report.'
                : `Based on the identified ${deathCategory === 'UNNATURAL' ? 'unnatural' : 'natural / medical'} cause of death, upload the supporting documents below. Multiple pages can be combined into one PDF.`}
            </p>
            <div className="mt-5 flex flex-wrap gap-2.5 text-xs">
              {[['OCR + Extraction', <ScanLine className="h-3.5 w-3.5" key="a" />], ['Cross-Doc Verification', <ShieldCheck className="h-3.5 w-3.5" key="b" />], ['Fraud + Policy AI', <Sparkles className="h-3.5 w-3.5" key="c" />], ['Explainable PDF', <FileText className="h-3.5 w-3.5" key="d" />]].map(([t, icon], i) => (
                <span key={i} className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-background/60 px-2.5 py-1.5 font-semibold text-muted-foreground">
                  {icon as any} {t as string}
                </span>
              ))}
            </div>
          </div>
        </section>

        {/* Upload grid */}
        <section className="flex flex-col gap-5">
          <div className="flex flex-col gap-1.5 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <h2 className="font-display text-lg font-extrabold tracking-tight">
                {currentStep === 1
                  ? 'Documents submitted at the time of claim'
                  : deathCategory === 'UNNATURAL'
                    ? 'Unnatural death — accident / murder / suicide'
                    : 'Natural / medical death — supporting documents'}
              </h2>
              <p className="text-xs text-muted-foreground">
                {currentStep === 1
                  ? 'Claim form, death certificate, KYC, cancelled cheque, photo ID and more. Upload at least one to begin.'
                  : 'FIR copy and postmortem documents are mandatory for unnatural death.'}
              </p>
            </div>
            <span className="inline-flex w-fit items-center gap-1.5 rounded-lg border border-border bg-muted/40 px-2.5 py-1 text-[11px] font-semibold text-muted-foreground">
              Accepted: PDF · PNG · JPEG · TIFF
            </span>
          </div>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {Object.entries(activeConfig).map(([docKey, config]) => (
              <DocumentCard
                key={docKey}
                docKey={docKey}
                title={config.title}
                desc={config.desc}
                fileState={activeFiles[docKey]}
                onFileChange={handleFileChange}
                onRemoveFile={removeFile}
              />
            ))}
          </div>

          {/* Controls */}
          <Card className="flex flex-col items-center justify-between gap-4 p-4 sm:flex-row">
            <div className="text-xs text-muted-foreground">
              {isProceedReady ? 'Ready to process. At least one document selected.' : 'Select at least one document to begin.'}
            </div>
            <div className="flex w-full flex-col gap-3 sm:w-auto sm:flex-row">
              {currentStep === 2 && (
                <button onClick={() => { setCurrentStep(1); setBatch(null); }} className="inline-flex items-center justify-center gap-2 rounded-xl border border-border px-5 py-2.5 text-sm font-bold text-muted-foreground transition-colors hover:text-foreground">
                  <ArrowLeft className="h-4 w-4" /> Back to Step 1
                </button>
              )}
              {currentStep === 1 && hasResults && !isProcessing && (
                <button onClick={() => setShowCategoryModal(true)} className="inline-flex items-center justify-center gap-2 rounded-xl border border-warning/30 bg-warning/10 px-5 py-2.5 text-sm font-bold text-warning transition-colors hover:bg-warning/20">
                  Review Cause of Death <ArrowRight className="h-4 w-4" />
                </button>
              )}
              <button
                onClick={triggerParallelOCR}
                disabled={!isProceedReady || isProcessing}
                className={cn('btn-brand inline-flex items-center justify-center gap-2 rounded-xl px-7 py-2.5 text-sm', (!isProceedReady || isProcessing) && 'opacity-50')}
              >
                {isProcessing ? 'Processing…' : 'Upload & Run Pipeline'}
                {!isProcessing && <ArrowRight className="h-4 w-4" />}
              </button>
            </div>
          </Card>
        </section>

        {/* Live pipeline + results */}
        {showPipeline && (
          <section className="flex flex-col gap-5">
            <PipelineRail batch={batch} processing={isProcessing} />
            {(batch?.docs?.length || hasResults) && <Kpis batch={batch} />}
            {analysisResult && (
              <div className="flex items-center justify-between gap-4">
                <h2 className="font-display text-xl font-extrabold tracking-tight">Decision &amp; Evidence</h2>
                <ReportButton batchId={batch?.batch_id} disabled={!analysisDone} />
              </div>
            )}
            {analysisResult && <AnalysisVerdict batch={batch} />}
            <CrossDocEvidence batch={batch} />
            <DocumentResults batch={batch} />
            <FacePanel batch={batch} />
          </section>
        )}
      </main>

      <footer className="border-t border-border py-6 text-center text-xs text-muted-foreground">
        CLAIMOS AI · ICICI Prudential Life · Built for autonomous, explainable death-claim assessment
      </footer>

      {/* Cause-of-death modal */}
      {showCategoryModal && (
        <div className="fixed inset-0 z-[100] flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm">
          <Card className="w-full max-w-md animate-scale-in p-6">
            <div className="flex items-start justify-between">
              <div className="flex items-center gap-2">
                <AlertTriangle className="h-5 w-5 text-warning" />
                <h3 className="font-display text-lg font-extrabold">Confirm Cause of Death</h3>
              </div>
              <button onClick={() => setShowCategoryModal(false)} className="text-muted-foreground hover:text-foreground"><X className="h-5 w-5" /></button>
            </div>
            <p className="mt-2 text-xs text-muted-foreground">
              {modalDetectionType === 'AUTO'
                ? 'Auto-detected from the death certificate. Confirm or override to load the correct supporting documents.'
                : 'Could not auto-detect — please select the cause of death to load the correct supporting documents.'}
            </p>
            <div className="mt-4 grid grid-cols-2 gap-3">
              {(['NATURAL_OR_MEDICAL', 'UNNATURAL'] as const).map(cat => (
                <button
                  key={cat}
                  onClick={() => setDeathCategory(cat)}
                  className={cn('rounded-xl border p-4 text-left transition-all', deathCategory === cat ? 'border-brand bg-brand/10 shadow-glow' : 'border-border hover:border-brand/40')}
                >
                  <div className="text-sm font-bold">{cat === 'NATURAL_OR_MEDICAL' ? 'Natural / Medical' : 'Unnatural'}</div>
                  <div className="mt-1 text-[11px] text-muted-foreground">{cat === 'NATURAL_OR_MEDICAL' ? 'Illness, disease, medical condition' : 'Accident, suicide, homicide'}</div>
                </button>
              ))}
            </div>
            <button onClick={proceedToStep2} className="btn-brand mt-5 w-full rounded-xl py-2.5 text-sm">
              Continue to Supporting Documents
            </button>
          </Card>
        </div>
      )}
    </div>
  );
}
