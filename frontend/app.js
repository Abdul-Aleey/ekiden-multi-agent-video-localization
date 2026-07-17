// Talks only to the Python backend (FastAPI) over HTTP -- no Kimi/ElevenLabs calls here.

const els = {
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  fileInfo: document.getElementById("file-info"),
  targetLang: document.getElementById("target-lang"),
  ttsEngine: document.getElementById("tts-engine"),
  ttsEngineNote: document.getElementById("tts-engine-note"),
  voiceMode: document.getElementById("voice-mode"),
  providerBadge: document.getElementById("provider-badge"),
  providerSelectGroup: document.getElementById("provider-select-group"),
  llmProvider: document.getElementById("llm-provider"),
  runBtn: document.getElementById("run-btn"),
  status: document.getElementById("status"),
  resultsSection: document.getElementById("results-section"),
  summaryReportSection: document.getElementById("summary-report-section"),
  pipelineReportSection: document.getElementById("pipeline-report-section"),
  originalVideo: document.getElementById("original-video"),
  localizedVideo: document.getElementById("localized-video"),
  downloadLink: document.getElementById("download-link"),
  transcriptTbody: document.getElementById("transcript-tbody"),
  transcriptDownloadCsv: document.getElementById("transcript-download-csv"),
  glossaryTbody: document.getElementById("glossary-tbody"),
  glossaryDownloadCsv: document.getElementById("glossary-download-csv"),
  styleTbody: document.getElementById("style-tbody"),
  qaSummary: document.getElementById("qa-summary"),
  qaTbody: document.getElementById("qa-tbody"),
  qaDownloadCsv: document.getElementById("qa-download-csv"),
  summaryReportView: document.getElementById("summary-report-view"),
  summaryReportDownload: document.getElementById("summary-report-download"),
  verificationSection: document.getElementById("verification-section"),
  verificationSummary: document.getElementById("verification-summary"),
  verificationTbody: document.getElementById("verification-tbody"),
  verificationIntro: document.getElementById("verification-intro"),
  verificationActualHeader: document.getElementById("verification-actual-header"),
  dispatcherDesc: document.getElementById("dispatcher-desc"),
  verificationDesc: document.getElementById("verification-desc"),
  resultsEngineTag: document.getElementById("results-engine-tag"),
  testConnectionsBtn: document.getElementById("test-connections-btn"),
  connections: {
    kimi: document.querySelector('.connection-row[data-conn="kimi"]'),
    gemini: document.querySelector('.connection-row[data-conn="gemini"]'),
    elevenlabs: document.querySelector('.connection-row[data-conn="elevenlabs"]'),
  },
  agents: {
    transcriber: document.querySelector('.agent-card[data-step="transcriber"]'),
    glossary: document.querySelector('.agent-card[data-step="glossary"]'),
    context_advisor: document.querySelector('.agent-card[data-step="context_advisor"]'),
    translator: document.querySelector('.agent-card[data-step="translator"]'),
    qa: document.querySelector('.agent-card[data-step="qa"]'),
    dispatcher: document.querySelector('.agent-card[data-step="dispatcher"]'),
    verification: document.querySelector('.agent-card[data-step="verification"]'),
  },
};

let selectedFile = null;
let pollTimer = null;
let tickTimer = null;
let defaultProvider = "kimi";

const PROVIDER_LABELS = { kimi: "Kimi K2", gemini: "Gemini (Vertex AI)" };
const STEP_LABELS = {
  transcriber: "① Transcriber",
  glossary: "② Glossary",
  context_advisor: "③ Context Advisor",
  translator: "④ Translator",
  qa: "⑤ QA Reviewer",
  dispatcher: "⑥ Dispatcher",
  verification: "⑦ Verification",
};
const stepStartedAt = {}; // step -> Date.now() while active, for the elapsed-time counter

async function loadProviderConfig() {
  try {
    const resp = await fetch("/health");
    const health = await resp.json();
    defaultProvider = health.default_llm_provider || "kimi";
    els.providerBadge.textContent = `Powered by: ${PROVIDER_LABELS[defaultProvider] || defaultProvider} · Transcriber: Gemini (Vertex AI)`;
    if (health.allow_provider_switch) {
      els.providerSelectGroup.hidden = false;
      els.llmProvider.value = defaultProvider;
      els.llmProvider.addEventListener("change", () => {
        const selected = els.llmProvider.value;
        els.providerBadge.textContent = `Powered by: ${PROVIDER_LABELS[selected] || selected} (selected, not yet run) · Transcriber: Gemini (Vertex AI)`;
      });
    }
  } catch (err) {
    els.providerBadge.textContent = "";
  }
}
loadProviderConfig();

function setConnectionRow(key, state, detail) {
  const row = els.connections[key];
  if (!row) return;
  row.classList.remove("ok", "fail", "testing");
  if (state) row.classList.add(state);
  row.querySelector(".conn-detail").textContent = detail;
}

async function testConnections() {
  els.testConnectionsBtn.disabled = true;
  for (const key of Object.keys(els.connections)) {
    setConnectionRow(key, "testing", "testing...");
  }
  try {
    const resp = await fetch("/connections/status");
    if (!resp.ok) throw new Error(`Status check failed (${resp.status})`);
    const status = await resp.json();
    for (const [key, info] of Object.entries(status)) {
      setConnectionRow(key, info.connected ? "ok" : "fail", info.detail);
    }
  } catch (err) {
    for (const key of Object.keys(els.connections)) {
      setConnectionRow(key, "fail", err.message);
    }
  } finally {
    els.testConnectionsBtn.disabled = false;
  }
}
els.testConnectionsBtn.addEventListener("click", testConnections);

function setStatus(msg, isError = false) {
  els.status.textContent = msg;
  els.status.classList.toggle("error", isError);
}

function setAgent(step, state, preview = "") {
  const card = els.agents[step];
  if (!card) return;
  card.classList.remove("active", "done", "error");
  if (state) card.classList.add(state);
  card.querySelector(".agent-state").textContent = state || "pending";
  card.querySelector(".agent-preview").textContent = preview || "";

  if (state === "active") {
    if (!stepStartedAt[step]) stepStartedAt[step] = Date.now();
    const elapsed = Math.round((Date.now() - stepStartedAt[step]) / 1000);
    card.querySelector(".agent-timer").textContent = `${elapsed}s`;
  } else if (state === "done" || state === "error") {
    // Freeze the final elapsed time instead of clearing it -- the report
    // should show how long each real reasoning step actually took.
    if (stepStartedAt[step]) {
      const elapsed = Math.round((Date.now() - stepStartedAt[step]) / 1000);
      card.querySelector(".agent-timer").textContent = `${elapsed}s`;
      delete stepStartedAt[step];
    }
  } else {
    delete stepStartedAt[step];
    card.querySelector(".agent-timer").textContent = "";
  }
}

function tickTimers() {
  for (const [step, startedAt] of Object.entries(stepStartedAt)) {
    const card = els.agents[step];
    if (!card) continue;
    const elapsed = Math.round((Date.now() - startedAt) / 1000);
    card.querySelector(".agent-timer").textContent = `${elapsed}s`;
  }
}

function clearAgents() {
  stopTimers();
  Object.keys(els.agents).forEach((step) => setAgent(step, "pending", ""));
  els.resultsSection.hidden = true;
  els.summaryReportSection.hidden = true;
  els.pipelineReportSection.hidden = true;
  els.verificationSection.hidden = true;
  els.downloadLink.hidden = true;
  downloadUrls.forEach((url) => URL.revokeObjectURL(url));
  downloadUrls = [];
}

function selectFile(file) {
  selectedFile = file;
  els.fileInfo.hidden = false;
  els.fileInfo.textContent = `${file.name} (${(file.size / 1024 / 1024).toFixed(1)} MB)`;
  els.runBtn.disabled = false;
  clearAgents();
  setStatus("");
}

els.dropzone.addEventListener("click", () => els.fileInput.click());
els.fileInput.addEventListener("change", (e) => {
  if (e.target.files[0]) selectFile(e.target.files[0]);
});
els.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropzone.classList.add("dragover");
});
els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("dragover"));
els.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropzone.classList.remove("dragover");
  if (e.dataTransfer.files[0]) selectFile(e.dataTransfer.files[0]);
});

const CLONE_OPTION = els.voiceMode.querySelector('option[value="clone"]');

// Every one of these labels used to be static HTML text hardcoded to
// "ElevenLabs" regardless of which tts_engine actually ran -- misleading
// once tts_engine="web" (zero ElevenLabs calls) existed. Called both on
// dropdown change (best guess before a run) and on job completion (the
// real, authoritative dubbing.tts_engine from the actual result).
function syncEngineDependentLabels(engine) {
  const isWeb = engine === "web";
  els.dispatcherDesc.textContent = isWeb
    ? "Synthesizing approved script with a free web voice (no ElevenLabs)"
    : "Submitting approved script to ElevenLabs for dubbing";
  els.verificationDesc.textContent = isWeb
    ? "Skipped -- TTS (Web) mode makes no ElevenLabs calls"
    : "Confirming ElevenLabs voiced exactly the approved translation";
  els.resultsEngineTag.textContent = isWeb ? "TTS (Web) output (no ElevenLabs)" : "ElevenLabs Dubbing output";
  els.verificationIntro.textContent = isWeb
    ? "Skipped in TTS (Web) mode -- this step's only mechanism is an ElevenLabs Speech-to-Text call, and this mode makes zero ElevenLabs calls by design."
    : "Re-transcribes the synthesized dub audio (ElevenLabs Speech-to-Text) and compares it, segment by segment, against the QA-approved translation above -- proof the words actually voiced match what the agent chain approved, not just an architectural claim.";
  els.verificationActualHeader.textContent = isWeb ? "Actual" : "Actual (ElevenLabs)";
}

function syncVoiceModeToTtsEngine() {
  const isWeb = els.ttsEngine.value === "web";
  els.ttsEngineNote.hidden = !isWeb;
  CLONE_OPTION.disabled = isWeb;
  CLONE_OPTION.hidden = isWeb;
  if (isWeb && els.voiceMode.value === "clone") {
    els.voiceMode.value = "male";
  }
  syncEngineDependentLabels(els.ttsEngine.value);
}
els.ttsEngine.addEventListener("change", syncVoiceModeToTtsEngine);
syncVoiceModeToTtsEngine();

els.runBtn.addEventListener("click", runPipeline);

async function runPipeline() {
  if (!selectedFile) return;
  clearAgents();
  els.runBtn.disabled = true;
  setStatus("Uploading video...");

  const form = new FormData();
  form.append("file", selectedFile);
  form.append("target_lang", els.targetLang.value);
  form.append("voice_mode", els.voiceMode.value);
  form.append("tts_engine", els.ttsEngine.value);
  if (!els.providerSelectGroup.hidden) {
    form.append("llm_provider", els.llmProvider.value);
  }

  let jobId;
  try {
    const resp = await fetch("/pipeline/run", { method: "POST", body: form });
    if (!resp.ok) throw new Error(`Upload failed (${resp.status})`);
    const data = await resp.json();
    jobId = data.job_id;
  } catch (err) {
    setStatus(`Error: ${err.message}`, true);
    els.runBtn.disabled = false;
    return;
  }

  setStatus("Uploaded. Starting pipeline...");
  if (tickTimer) clearInterval(tickTimer);
  tickTimer = setInterval(tickTimers, 1000);
  pollJob(jobId);
}

function stopTimers() {
  if (pollTimer) clearInterval(pollTimer);
  if (tickTimer) clearInterval(tickTimer);
  pollTimer = null;
  tickTimer = null;
}

function pollJob(jobId) {
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(async () => {
    try {
      const resp = await fetch(`/pipeline/jobs/${jobId}`);
      if (!resp.ok) throw new Error(`Status check failed (${resp.status})`);
      const job = await resp.json();
      renderJob(job);

      if (job.status === "completed") {
        stopTimers();
        setStatus("Done.");
        els.runBtn.disabled = false;
      } else if (job.status === "failed") {
        stopTimers();
        setStatus(`Error: ${job.error}`, true);
        els.runBtn.disabled = false;
      } else {
        const activeStep = Object.entries(job.steps).find(([, info]) => info.state === "active");
        setStatus(activeStep ? `Running: ${STEP_LABELS[activeStep[0]] || activeStep[0]}...` : "Pipeline running...");
      }
    } catch (err) {
      stopTimers();
      setStatus(`Error: ${err.message}`, true);
      els.runBtn.disabled = false;
    }
  }, 1000);
}

function renderJob(job) {
  for (const [step, info] of Object.entries(job.steps)) {
    setAgent(step, info.state, info.preview);
  }

  if (job.status !== "completed" || !job.result) return;

  els.resultsSection.hidden = false;
  els.originalVideo.src = job.original_video_url;
  els.localizedVideo.src = job.result.dubbing.video_url;
  els.downloadLink.href = job.result.dubbing.video_url;
  els.downloadLink.hidden = false;

  // Use the REAL tts_engine the job actually ran with, not the dropdown's
  // current (possibly since-changed) value.
  syncEngineDependentLabels(job.result.dubbing.tts_engine || "elevenlabs");

  const usedProvider = job.result.llm_provider;
  els.providerBadge.textContent = `Powered by: ${PROVIDER_LABELS[usedProvider] || usedProvider} · Transcriber: Gemini (Vertex AI)`;

  els.summaryReportSection.hidden = false;
  els.pipelineReportSection.hidden = false;

  const transcript = job.result.transcript;
  els.transcriptTbody.innerHTML = "";
  for (const seg of transcript.segments) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${seg.start.toFixed(1)}–${seg.end.toFixed(1)}s</td>
      <td>${escapeHtml(seg.speaker)}</td>
      <td>${escapeHtml(seg.original_text)}</td>
    `;
    els.transcriptTbody.appendChild(tr);
  }

  const glossary = job.result.glossary;
  els.glossaryTbody.innerHTML = "";
  for (const term of glossary.terms) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${escapeHtml(term.term)}</td><td>${escapeHtml(term.translation)}</td>`;
    els.glossaryTbody.appendChild(tr);
  }

  const style = job.result.style_guidance;
  els.styleTbody.innerHTML = "";
  const styleRows = [
    ["Content type", style.content_type],
    ["Target audience", style.target_audience],
    ["Tone", style.tone],
    ["Style notes", style.style_notes],
  ];
  for (const [label, value] of styleRows) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td class="style-label">${escapeHtml(label)}</td><td>${escapeHtml(value)}</td>`;
    els.styleTbody.appendChild(tr);
  }

  const qa = job.result.qa;
  els.qaSummary.textContent =
    `${qa.clean_count} clean / ${qa.flagged_count} flagged` +
    ` — reasoning by ${PROVIDER_LABELS[usedProvider] || usedProvider}`;
  els.qaTbody.innerHTML = "";
  for (const seg of qa.segments) {
    const tr = document.createElement("tr");
    if (seg.flag) tr.classList.add("flagged");
    tr.innerHTML = `
      <td>${seg.start.toFixed(1)}–${seg.end.toFixed(1)}s</td>
      <td>${escapeHtml(seg.original_text)}</td>
      <td>${highlightGlossaryTerms(seg.translated_text || "", glossary.terms)}</td>
      <td>${seg.flag ? escapeHtml(seg.flag) : "—"}</td>
    `;
    els.qaTbody.appendChild(tr);
  }

  const verification = job.result.verification;
  els.verificationSection.hidden = false;
  els.verificationTbody.innerHTML = "";
  if (verification.segments.length === 0) {
    // "0 matched / 0 mismatched" reads identically to "everything failed"
    // at a glance -- say "not run" explicitly instead when nothing was
    // actually checked (e.g. tts_engine="web" skips this step entirely).
    els.verificationSummary.textContent = `Not run — ${verification.note || "no segments to verify"}`;
    els.verificationTbody.innerHTML = `<tr><td colspan="4" class="empty">Verification did not run for this job -- see note above.</td></tr>`;
  } else {
    els.verificationSummary.textContent =
      `${verification.matched_count} matched / ${verification.mismatched_count} mismatched` +
      (verification.note ? ` — ${verification.note}` : "");
    for (const seg of verification.segments) {
      const tr = document.createElement("tr");
      if (!seg.matched) tr.classList.add("mismatch");
      tr.innerHTML = `
        <td>${seg.index + 1}</td>
        <td>${escapeHtml(seg.expected_text)}</td>
        <td>${escapeHtml(seg.actual_text)}</td>
        <td>${seg.matched ? "✓" : "✗"}</td>
      `;
      els.verificationTbody.appendChild(tr);
    }
  }

  wireTranscriptDownloads(job, transcript);
  wireGlossaryDownloads(job, glossary);
  wireQaDownloads(job, qa);
  wireSummaryReport(job, { glossary, style, qa, verification, usedProvider });
}

let downloadUrls = [];

function makeDownload(link, filename, content, mimeType) {
  const url = URL.createObjectURL(new Blob([content], { type: mimeType }));
  downloadUrls.push(url);
  link.href = url;
  link.download = filename;
}

function wireTranscriptDownloads(job, transcript) {
  const csv = buildCsv(
    ["start", "end", "speaker", "original_text"],
    transcript.segments.map((s) => [s.start, s.end, s.speaker, s.original_text])
  );
  makeDownload(els.transcriptDownloadCsv, `transcript-${job.id}.csv`, csv, "text/csv");
}

function wireGlossaryDownloads(job, glossary) {
  const csv = buildCsv(
    ["term", "translation"],
    glossary.terms.map((t) => [t.term, t.translation])
  );
  makeDownload(els.glossaryDownloadCsv, `glossary-${job.id}.csv`, csv, "text/csv");
}

function wireQaDownloads(job, qa) {
  const csv = buildCsv(
    ["start", "end", "speaker", "original_text", "translated_text", "flag"],
    qa.segments.map((s) => [s.start, s.end, s.speaker, s.original_text, s.translated_text || "", s.flag || ""])
  );
  makeDownload(els.qaDownloadCsv, `qa-report-${job.id}.csv`, csv, "text/csv");
}

const TARGET_LANG_LABELS = { ja: "English → Japanese", en: "Japanese → English" };
const FLAG_LABELS = {
  "check terminology": "Check terminology",
  "check tone": "Check tone",
  "idiom may not translate": "Idiom may not translate",
};

function buildSummaryReportHtml(job, { glossary, style, qa, verification, usedProvider }) {
  const providerLabel = `${PROVIDER_LABELS[usedProvider] || usedProvider} (Glossary/Context/Translator/QA) + Gemini (Vertex AI) (Transcriber)`;
  const langLabel = TARGET_LANG_LABELS[job.result.target_lang] || job.result.target_lang;
  const generatedAt = new Date().toLocaleString();

  // matched_count + mismatched_count === 0 means Verification didn't run at
  // all (e.g. tts_engine="web" skips it entirely, no ElevenLabs calls in
  // that mode) -- NOT "0 mismatches out of 0 checked", which would
  // otherwise read as a false "all good" verdict.
  const verificationSkipped = verification.matched_count + verification.mismatched_count === 0;
  const matchRate = verificationSkipped
    ? null
    : Math.round((verification.matched_count / (verification.matched_count + verification.mismatched_count)) * 100);
  const verificationOk = !verificationSkipped && verification.mismatched_count === 0;

  const glossaryRows = glossary.terms.length
    ? glossary.terms.map((t) => `<tr><td>${escapeHtml(t.term)}</td><td>${escapeHtml(t.translation)}</td></tr>`).join("")
    : `<tr><td colspan="2" class="empty">No locked terms identified for this content.</td></tr>`;

  // Voice breakdown -- "clone" mode: one cloned voice per distinct speaker
  // (ElevenLabs only, tts_engine can't be "web" for this mode). "male"/
  // "female" mode: one shared voice for the whole video (either an
  // ElevenLabs Voice Library voice, or a free Microsoft neural voice if
  // tts_engine="web"), so there's only ever one row regardless of speaker count.
  const voiceMode = job.result.dubbing.voice_mode || "clone";
  const ttsEngine = job.result.dubbing.tts_engine || "elevenlabs";
  const voiceIds = job.result.dubbing.voice_ids || {};
  const speakers = Object.keys(voiceIds);
  const voiceDescription = voiceMode === "clone"
    ? "Cloned voice (ElevenLabs Instant Voice Cloning)"
    : ttsEngine === "web"
    ? `Shared ${voiceMode} voice (free Microsoft neural voice, whole video, no ElevenLabs)`
    : `Shared ${voiceMode} voice (ElevenLabs Voice Library, whole video)`;
  const speakerRows = speakers.length
    ? speakers.map((s) => `<tr><td>${escapeHtml(s)}</td><td>${escapeHtml(voiceDescription)}</td></tr>`).join("")
    : `<tr><td colspan="2" class="empty">No speaker data available.</td></tr>`;

  // QA flag breakdown by category -- counts only, no flagged text itself.
  const flagCounts = {};
  for (const seg of qa.segments) {
    if (seg.flag) flagCounts[seg.flag] = (flagCounts[seg.flag] || 0) + 1;
  }
  const flagEntries = Object.entries(flagCounts);
  const flagRows = flagEntries.length
    ? flagEntries.map(([flag, count]) => `<tr><td>${escapeHtml(FLAG_LABELS[flag] || flag)}</td><td>${count}</td></tr>`).join("")
    : `<tr><td colspan="2" class="empty">No segments flagged -- QA found nothing to double-check.</td></tr>`;

  // Verification mismatches by timestamp only -- where to look in the
  // video, not what the text said.
  const qaByIndex = Object.fromEntries(qa.segments.map((s, i) => [i, s]));
  const mismatchRows = verification.segments
    .filter((s) => !s.matched)
    .map((s) => {
      const seg = qaByIndex[s.index];
      const time = seg ? `${seg.start.toFixed(1)}–${seg.end.toFixed(1)}s` : "—";
      return `<tr><td>#${s.index + 1}</td><td>${time}</td></tr>`;
    })
    .join("");

  // Pipeline step timing -- read from the live agent cards' frozen elapsed
  // timers (set once each step finishes, see setAgent()).
  const stepRows = Object.keys(STEP_LABELS)
    .map((step) => {
      const card = els.agents[step];
      const timer = card ? card.querySelector(".agent-timer").textContent : "";
      const state = card ? card.querySelector(".agent-state").textContent : "";
      return `<tr><td>${escapeHtml(STEP_LABELS[step])}</td><td>${escapeHtml(timer || "—")}</td><td>${escapeHtml(state || "—")}</td></tr>`;
    })
    .join("");

  const elevenLabsCallNote = ttsEngine === "web"
    ? `Whole video voiced with a free Microsoft neural voice (${voiceMode}) → 0 ElevenLabs calls (no cloning, no background-sound separation, and no closed-loop verification -- all three are ElevenLabs-only features, skipped here to keep this mode fully free).`
    : voiceMode !== "clone"
    ? `Whole video voiced in one shared ${voiceMode} voice → 1 Voice Library lookup + 1 synthesis + 1 background-separation + 1 verification call to ElevenLabs total, regardless of speaker count (no cloning).`
    : speakers.length
    ? `${speakers.length} speaker${speakers.length === 1 ? "" : "s"} detected → ${speakers.length} voice clone + ${speakers.length} synthesis + ${speakers.length} verification call${speakers.length === 1 ? "" : "s"} + 1 background-separation call to ElevenLabs (one combined call per speaker, not one per line).`
    : "";

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Ekiden Localization Report</title>
<style>
  :root { --accent: #4b5eff; --done: #1a9c5b; --warn: #d38b00; --border: #e2e2ea; --bg-card: #f7f7fb; }
  * { box-sizing: border-box; }
  body {
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    max-width: 820px; margin: 0 auto; padding: 0 1.5rem 3rem; color: #1c1c24; line-height: 1.55;
  }
  header.hero {
    margin: 0 -1.5rem 2rem; padding: 2.5rem 1.5rem 2rem;
    background: linear-gradient(135deg, var(--accent), #7c3aed);
    color: #fff;
  }
  header.hero h1 { margin: 0 0 0.3rem; font-size: 1.6rem; }
  header.hero .meta { font-size: 0.9rem; opacity: 0.9; }
  header.hero .meta span { display: inline-block; margin-right: 1.2rem; }

  .stat-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.75rem; margin-bottom: 2rem; }
  .stat-card {
    border: 1px solid var(--border); border-radius: 10px; padding: 0.9rem 0.75rem;
    background: var(--bg-card); text-align: center;
  }
  .stat-card .num { font-size: 1.6rem; font-weight: 700; color: var(--accent); }
  .stat-card .label { font-size: 0.72rem; color: #666; margin-top: 0.2rem; text-transform: uppercase; letter-spacing: 0.03em; }

  section { margin-bottom: 2.2rem; }
  h2 { font-size: 1.15rem; border-bottom: 2px solid var(--border); padding-bottom: 0.4rem; margin-bottom: 0.9rem; }
  h2 .step-num { color: var(--accent); }

  table { width: 100%; border-collapse: collapse; }
  th, td { text-align: left; padding: 0.5rem 0.6rem; border-bottom: 1px solid var(--border); font-size: 0.9rem; }
  th { font-size: 0.75rem; text-transform: uppercase; color: #888; letter-spacing: 0.03em; }
  td.empty { color: #999; font-style: italic; }

  .profile-grid { display: grid; grid-template-columns: 160px 1fr; gap: 0.6rem 1rem; }
  .profile-grid dt { font-weight: 600; color: #555; font-size: 0.85rem; }
  .profile-grid dd { margin: 0; font-size: 0.92rem; }

  .verdict-banner {
    display: flex; align-items: center; gap: 0.75rem;
    border-radius: 10px; padding: 1rem 1.2rem; font-weight: 600;
  }
  .verdict-banner.ok { background: rgba(26, 156, 91, 0.1); color: var(--done); }
  .verdict-banner.warn { background: rgba(211, 139, 0, 0.1); color: var(--warn); }
  .verdict-banner.skip { background: rgba(120, 120, 130, 0.1); color: #666; }
  .verdict-banner .icon { font-size: 1.4rem; }
  .verdict-sub { font-size: 0.85rem; color: #666; font-weight: normal; margin-top: 0.2rem; }

  .code-tag {
    display: inline-block; font-size: 0.68rem; font-weight: normal; padding: 0.15rem 0.5rem;
    border-radius: 999px; background: var(--bg-card); border: 1px solid var(--border); color: #888;
    vertical-align: middle; margin-left: 0.5rem;
  }

  .note { font-size: 0.85rem; color: #666; margin-top: 0.75rem; }

  footer { margin-top: 2.5rem; padding-top: 1.2rem; border-top: 1px solid var(--border); font-size: 0.78rem; color: #888; }

  @media print {
    header.hero { background: var(--accent) !important; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
    body { padding: 0 1rem; }
    section { break-inside: avoid; }
  }
</style>
</head>
<body>

<header class="hero">
  <h1>Ekiden — Localization Report</h1>
  <div class="meta">
    <span>${escapeHtml(langLabel)}</span>
    <span>Powered by ${escapeHtml(providerLabel)}</span>
    <span>Generated ${escapeHtml(generatedAt)}</span>
  </div>
</header>

<div class="stat-grid">
  <div class="stat-card"><div class="num">${glossary.terms.length}</div><div class="label">Glossary terms locked</div></div>
  <div class="stat-card"><div class="num">${qa.clean_count}/${qa.clean_count + qa.flagged_count}</div><div class="label">QA clean segments</div></div>
  <div class="stat-card"><div class="num">${matchRate === null ? "—" : matchRate + "%"}</div><div class="label">Verification match rate</div></div>
  <div class="stat-card"><div class="num">${speakers.length || "—"}</div><div class="label">Speaker${speakers.length === 1 ? "" : "s"} cloned</div></div>
</div>

<section>
  <h2><span class="step-num">②</span> Glossary</h2>
  <table>
    <thead><tr><th>Term</th><th>Locked translation</th></tr></thead>
    <tbody>${glossaryRows}</tbody>
  </table>
</section>

<section>
  <h2><span class="step-num">③</span> Context Advisor</h2>
  <dl class="profile-grid">
    <dt>Content type</dt><dd>${escapeHtml(style.content_type)}</dd>
    <dt>Target audience</dt><dd>${escapeHtml(style.target_audience)}</dd>
    <dt>Tone</dt><dd>${escapeHtml(style.tone)}</dd>
    <dt>Style notes</dt><dd>${escapeHtml(style.style_notes)}</dd>
  </dl>
</section>

<section>
  <h2><span class="step-num">⑤</span> QA Review Summary</h2>
  <table>
    <thead><tr><th>Flag category</th><th>Count</th></tr></thead>
    <tbody>${flagRows}</tbody>
  </table>
</section>

<section>
  <h2><span class="step-num">⑥</span> Speakers &amp; Voice Cloning</h2>
  <table>
    <thead><tr><th>Speaker</th><th>Voice</th></tr></thead>
    <tbody>${speakerRows}</tbody>
  </table>
  ${elevenLabsCallNote ? `<p class="note">${escapeHtml(elevenLabsCallNote)}</p>` : ""}
</section>

<section>
  <h2>Closed-Loop Verification <span class="code-tag">code-based check, not an LLM</span></h2>
  <div class="verdict-banner ${verificationSkipped ? "skip" : verificationOk ? "ok" : "warn"}">
    <span class="icon">${verificationSkipped ? "–" : verificationOk ? "✓" : "⚠"}</span>
    <div>
      ${verificationSkipped
        ? "Verification did not run for this job"
        : `${verification.matched_count} of ${verification.matched_count + verification.mismatched_count} segments confirmed spoken exactly as translated`}
      <div class="verdict-sub">${
        verificationSkipped
          ? escapeHtml(verification.note || "No segments were available to verify.")
          : verificationOk
          ? "The dubbed audio was independently re-transcribed and matches the QA-approved translation."
          : `${verification.mismatched_count} segment(s) flagged for review below -- full text detail is in the "Closed-Loop Verification" table in the main report view.`
      }</div>
    </div>
  </div>
  ${mismatchRows ? `<table><thead><tr><th>Segment</th><th>Time</th></tr></thead><tbody>${mismatchRows}</tbody></table>` : ""}
</section>

<section>
  <h2>Pipeline Performance</h2>
  <table>
    <thead><tr><th>Step</th><th>Elapsed</th><th>Result</th></tr></thead>
    <tbody>${stepRows}</tbody>
  </table>
</section>

<footer>
  Pipeline: 5 Kimi/Gemini reasoning steps (Transcriber, Glossary, Context Advisor, Translator, QA Reviewer)
  + 2 deterministic code steps (Dispatcher, Verification -- not LLM calls, since matching text is a deterministic
  problem, not a reasoning one). Full per-segment transcript/translation/QA detail is available in the CSV
  downloads and the main report view. To save this report as PDF, use your browser's Print function.
</footer>

</body>
</html>`;
}

function wireSummaryReport(job, data) {
  const html = buildSummaryReportHtml(job, data);
  const url = URL.createObjectURL(new Blob([html], { type: "text/html" }));
  downloadUrls.push(url);
  els.summaryReportView.href = url;
  els.summaryReportView.target = "_blank";
  els.summaryReportDownload.href = url;
  els.summaryReportDownload.download = `ekiden-report-${job.id}.html`;
}

function csvField(value) {
  const str = String(value ?? "");
  return /[",\n]/.test(str) ? `"${str.replace(/"/g, '""')}"` : str;
}

function buildCsv(header, rows) {
  const lines = rows.map((row) => row.map(csvField).join(","));
  // Leading UTF-8 BOM -- without it, Excel (the overwhelmingly common way
  // these get opened) ignores the file's actual UTF-8 encoding and falls
  // back to the system ANSI codepage, turning Japanese (or any non-ASCII)
  // text into mojibake. The BOM signals "this is UTF-8" and fixes it.
  return "﻿" + [header.join(","), ...lines].join("\r\n");
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

function highlightGlossaryTerms(translatedText, glossaryTerms) {
  const escaped = escapeHtml(translatedText);
  const translations = (glossaryTerms || [])
    .map((t) => t.translation)
    .filter(Boolean)
    .sort((a, b) => b.length - a.length); // longest first, avoid partial-overlap issues
  return translations.reduce((text, term) => {
    const escapedTerm = escapeHtml(term).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    return text.replace(new RegExp(escapedTerm, "g"), (match) => `<mark class="glossary-hit">${match}</mark>`);
  }, escaped);
}
