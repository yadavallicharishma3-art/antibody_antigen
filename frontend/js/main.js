/**
 * main.js - Master Application Controller
 * Pure Vanilla ES6+ application state, API communication, and sub-view orchestration.
 */

import { initHeroCanvas } from './hero.js';
import { initMolecularViewer, prewarmMolecularViewer, highlightResiduePair, resizeViewer } from './viewer3d.js';
import { renderContactHeatmap } from './heatmap.js';
import { renderClassificationEvidence } from './evidence.js';
import { renderCdrArchitecture } from './cdr.js';
import { renderInterfaceTopology } from './topology.js';
import { renderJsonInspector } from './jsonInspector.js';
import { initPipelineSection } from './pipeline.js';

// Application State
let currentAnalysisResult = null;
let currentUploadedFile = null;
let isLoading = false;
let currentActiveResultTab = '3d';

document.addEventListener('DOMContentLoaded', () => {
  initHeroCanvas();
  initPipelineSection();
  setupNavigation();
  setupWorkbench();
  setupResultsTabs();

  // Warm the 3Dmol WebGL context & shaders during post-load idle time
  if (typeof requestIdleCallback === 'function') {
    requestIdleCallback(() => prewarmMolecularViewer(), { timeout: 1200 });
  } else {
    setTimeout(() => prewarmMolecularViewer(), 450);
  }
});

function setupNavigation() {
  document.querySelectorAll('[data-scroll-to]').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      const targetId = btn.getAttribute('data-scroll-to');
      const targetEl = document.getElementById(targetId);
      if (targetEl) {
        targetEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    });
  });
}

function setupWorkbench() {
  const tabPdbBtn = document.getElementById('tab-mode-pdb');
  const tabFileBtn = document.getElementById('tab-mode-file');
  const formPdb = document.getElementById('form-pdb');
  const formFile = document.getElementById('form-file');
  const inputPdb = document.getElementById('input-pdb');
  const inputFile = document.getElementById('input-file');
  const dropZone = document.getElementById('file-dropzone');
  const selectedFileNameEl = document.getElementById('selected-file-name');
  const btnDismissError = document.getElementById('btn-dismiss-error');

  // Mode Tab Switcher
  if (tabPdbBtn && tabFileBtn && formPdb && formFile) {
    tabPdbBtn.onclick = () => {
      tabPdbBtn.classList.add('is-active');
      tabFileBtn.classList.remove('is-active');
      formPdb.classList.remove('hidden');
      formFile.classList.add('hidden');
      clearError();
    };

    tabFileBtn.onclick = () => {
      tabFileBtn.classList.add('is-active');
      tabPdbBtn.classList.remove('is-active');
      formFile.classList.remove('hidden');
      formPdb.classList.add('hidden');
      clearError();
    };
  }

  // PDB Form Submit
  if (formPdb) {
    formPdb.onsubmit = (e) => {
      e.preventDefault();
      const rawVal = (inputPdb?.value || '').trim();
      const cleanId = rawVal.toLowerCase().startsWith('pdb_') ? rawVal : rawVal.toUpperCase();
      if (!cleanId) {
        showError('Please enter a valid 4-character PDB ID or extended PDB code.');
        return;
      }
      clearError();
      runAnalysis({ pdbId: cleanId, cutoff: 5.0 });
    };
  }

  // File Form Submit
  if (formFile) {
    formFile.onsubmit = (e) => {
      e.preventDefault();
      if (!currentUploadedFile) {
        showError('Please drag & drop or select a valid .cif or .pdb file.');
        return;
      }
      clearError();
      runAnalysis({ file: currentUploadedFile, cutoff: 5.0 });
    };
  }

  // File Input Change
  if (inputFile) {
    inputFile.onchange = (e) => {
      const file = e.target.files?.[0];
      if (file) {
        currentUploadedFile = file;
        if (selectedFileNameEl) {
          selectedFileNameEl.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
          selectedFileNameEl.classList.remove('hidden');
        }
        clearError();
      }
    };
  }

  // File Drag & Drop + Click-to-Browse
  if (dropZone) {
    dropZone.onclick = () => inputFile?.click();
    dropZone.ondragover = (e) => {
      e.preventDefault();
      dropZone.classList.add('is-dragover');
    };
    dropZone.ondragleave = (e) => {
      e.preventDefault();
      dropZone.classList.remove('is-dragover');
    };
    dropZone.ondrop = (e) => {
      e.preventDefault();
      dropZone.classList.remove('is-dragover');
      const file = e.dataTransfer?.files?.[0];
      if (file) {
        currentUploadedFile = file;
        if (selectedFileNameEl) {
          selectedFileNameEl.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
          selectedFileNameEl.classList.remove('hidden');
        }
        clearError();
      }
    };
  }

  // Benchmark Preset Buttons
  document.querySelectorAll('[data-benchmark-pdb]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const pdbId = btn.getAttribute('data-benchmark-pdb');
      if (pdbId) {
        if (inputPdb) inputPdb.value = pdbId;
        if (tabPdbBtn) tabPdbBtn.click();
        const wbEl = document.getElementById('workbench-section');
        if (wbEl) wbEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
        runAnalysis({ pdbId, cutoff: 5.0 });
      }
    });
  });

  if (btnDismissError) {
    btnDismissError.onclick = () => clearError();
  }
}

function nextFrame() {
  return new Promise((resolve) => requestAnimationFrame(resolve));
}

function clearError() {
  const errorAlert = document.getElementById('error-alert');
  if (errorAlert) errorAlert.classList.add('hidden');
}

function showError(msg) {
  const errorAlert = document.getElementById('error-alert');
  const errorMsg = document.getElementById('error-message');
  if (errorAlert && errorMsg) {
    errorMsg.textContent = msg;
    errorAlert.classList.remove('hidden');
    errorAlert.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }
}

async function runAnalysis({ pdbId, file, cutoff = 5.0 }) {
  if (isLoading) return;
  isLoading = true;
  clearError();
  currentUploadedFile = file || null;

  const progressScanner = document.getElementById('progress-scanner');
  const progressStepText = document.getElementById('progress-step-text');
  const submitBtnPdb = document.getElementById('btn-submit-pdb');
  const submitBtnFile = document.getElementById('btn-submit-file');

  if (progressScanner) progressScanner.classList.remove('hidden');
  if (submitBtnPdb) submitBtnPdb.disabled = true;
  if (submitBtnFile) submitBtnFile.disabled = true;

  const steps = [
    'Step 1/5: Ingesting macromolecular structure coordinates (RCSB / BioPython)...',
    'Step 2/5: Computing heavy-atom Euclidean distance graph at 5.0 Å cutoff...',
    'Step 3/5: Extracting 20×20 intra-partner normalized contact frequencies...',
    'Step 4/5: Analyzing SAbDab IMGT CDR loop boundaries & paratopes...',
    'Step 5/5: Executing TensorFlow CNN dual-triangle inference...'
  ];

  let stepIdx = 0;
  if (progressStepText) progressStepText.textContent = steps[0];
  const stepTimer = setInterval(() => {
    stepIdx++;
    if (stepIdx < steps.length && progressStepText) {
      progressStepText.textContent = steps[stepIdx];
    }
  }, 1200);

  try {
    const formData = new FormData();
    if (file) {
      formData.append('structure', file);
    } else if (pdbId) {
      formData.append('pdb_id', pdbId);
    } else {
      throw new Error('Please specify a PDB identifier or select a structure file.');
    }
    formData.append('cutoff', cutoff.toString());

    const response = await fetch('/api/predict', {
      method: 'POST',
      body: formData,
    });

    clearInterval(stepTimer);

    const json = await response.json();

    if (!response.ok) {
      throw new Error(json.error || json.message || `Analysis rejected (HTTP ${response.status})`);
    }

    if (json.validation_status === 'rejected') {
      throw new Error(json.error || json.message || 'Structure was rejected during validation.');
    }

    currentAnalysisResult = json;
    await displayResults(json);

    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        const resultsEl = document.getElementById('results-section');
        if (resultsEl) {
          resultsEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      });
    });
  } catch (err) {
    clearInterval(stepTimer);
    showError(err.message || 'Failed to communicate with prediction service.');
  } finally {
    isLoading = false;
    if (progressScanner) progressScanner.classList.add('hidden');
    if (submitBtnPdb) submitBtnPdb.disabled = false;
    if (submitBtnFile) submitBtnFile.disabled = false;
  }
}

async function displayResults(data) {
  currentAnalysisResult = data;
  const resultsSection = document.getElementById('results-section');
  if (!resultsSection) return;
  resultsSection.classList.remove('hidden');

  const pred = data.prediction || {};
  const meta = data.feature_metadata || {};
  const isAbAg = pred.label === 1;
  const prob = pred.probability_antibody_antigen ?? 0;
  const probPercent = (prob * 100).toFixed(2);
  const confPercent = ((pred.confidence ?? 0) * 100).toFixed(2);
  const cutoffVal = meta.cutoff_angstrom ?? 5.0;

  // Executive Banner Elements
  const bannerGlow = document.getElementById('res-banner-glow');
  const pdbBadge = document.getElementById('res-pdb-badge');
  const candidateBadge = document.getElementById('res-candidate-badge');
  const cutoffBadge = document.getElementById('res-cutoff-badge');
  const verdictPill = document.getElementById('res-verdict-pill');
  const partnerABadge = document.getElementById('res-partner-a');
  const partnerBBadge = document.getElementById('res-partner-b');
  const contactsBadge = document.getElementById('res-contacts-count');

  if (bannerGlow) {
    bannerGlow.className = `banner-accent-bar ${isAbAg ? '' : 'is-negative'}`.trim();
  }
  if (pdbBadge) pdbBadge.textContent = data.pdb_id;
  if (candidateBadge) candidateBadge.textContent = `${data.candidate_interactions || 1} candidate interface(s) evaluated`;
  if (cutoffBadge) cutoffBadge.textContent = `BioPython ${cutoffVal} Å Verified`;
  if (partnerABadge) partnerABadge.textContent = pred.partner_a_chains?.join(', ') || 'N/A';
  if (partnerBBadge) partnerBBadge.textContent = pred.partner_b_chains?.join(', ') || 'N/A';
  if (contactsBadge) {
    const contactVal = meta.cross_partner_residue_contacts ?? meta.n_contact_pairs ?? meta.contact_pairs ?? 0;
    contactsBadge.textContent = contactVal.toLocaleString();
  }

  if (verdictPill) {
    verdictPill.className = `verdict-pill ${isAbAg ? 'is-positive' : 'is-negative'}`;
    verdictPill.innerHTML = `
      ${isAbAg
        ? '<svg fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>'
        : '<svg fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 11H5m14 0a2 2 0 012 2v6a2 2 0 01-2 2H5a2 2 0 01-2-2v-6a2 2 0 012-2m14 0V9a2 2 0 00-2-2M5 11V9a2 2 0 012-2m0 0V5a2 2 0 012-2h6a2 2 0 012 2v2M7 7h10"/></svg>'
      }
      <span>${pred.class_name || (isAbAg ? 'Antibody-Antigen Interaction' : 'General Protein-Protein Interaction')}</span>
    `;
  }

  // Probability Gauge
  const probValEl = document.getElementById('res-prob-val');
  const confValEl = document.getElementById('res-conf-val');
  const thresholdBadge = document.getElementById('res-threshold-badge');
  const probMeterBar = document.getElementById('res-prob-meter-bar');
  const interpretationEl = document.getElementById('res-interpretation');

  if (probValEl) probValEl.textContent = `${probPercent}%`;
  if (confValEl) confValEl.textContent = `(Conf: ${confPercent}%)`;
  if (interpretationEl) interpretationEl.textContent = pred.interpretation || 'Model score derived from spatial contact topology.';

  if (thresholdBadge) {
    thresholdBadge.className = `threshold-pill ${isAbAg ? 'is-positive' : 'is-negative'}`;
    thresholdBadge.textContent = prob >= 0.5 ? 'Threshold Exceeded' : 'Below Threshold';
  }

  if (probMeterBar) {
    probMeterBar.style.width = `${Math.min(Math.max(prob * 100, 2), 100)}%`;
    probMeterBar.className = `meter-fill ${isAbAg ? 'is-positive' : 'is-negative'}`;
  }

  // Switch to default 3D tab first so container has non-zero dimensions for WebGL
  switchResultTab('3d');

  // Initialize Sub-views with frame yielding to prevent blocking animation frames
  await initMolecularViewer(data, currentUploadedFile);
  renderContactHeatmap(data.matrix, data.amino_acid_order, () => {
    switchResultTab('3d');
    const partnerA = data.prediction?.partner_a_chains?.[0] || 'A';
    const partnerB = data.prediction?.partner_b_chains?.[0] || 'B';
    highlightResiduePair(partnerA, partnerB);
  });
  await nextFrame();
  renderCdrArchitecture(data.cdr_analysis, data.pdb_id);
  renderInterfaceTopology(meta, pred, data.matrix, data.amino_acid_order);
  await nextFrame();
  renderClassificationEvidence(data);
  renderJsonInspector(data);
}

function setupResultsTabs() {
  document.querySelectorAll('[data-result-tab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const tabId = btn.getAttribute('data-result-tab');
      if (tabId) switchResultTab(tabId);
    });
  });
}

function switchResultTab(tabId) {
  const normalizedTab = (tabId === 'matrix' || tabId === 'heatmap') ? 'heatmap' : tabId;
  currentActiveResultTab = normalizedTab;

  document.querySelectorAll('[data-result-tab]').forEach((btn) => {
    const id = btn.getAttribute('data-result-tab');
    const active = id === tabId || (normalizedTab === 'heatmap' && (id === 'heatmap' || id === 'matrix'));
    btn.classList.toggle('is-active', active);
  });

  const panels = ['tab-viewer3d', 'tab-heatmap', 'tab-cdr', 'tab-topology', 'tab-evidence', 'tab-json'];
  panels.forEach((p) => {
    const el = document.getElementById(p);
    if (!el) return;
    const match = p === `tab-${normalizedTab}` || (normalizedTab === '3d' && p === 'tab-viewer3d');
    el.classList.toggle('hidden', !match);
    el.setAttribute('aria-hidden', match ? 'false' : 'true');
  });

  if (normalizedTab === 'heatmap' && currentAnalysisResult) {
    renderContactHeatmap(currentAnalysisResult.matrix, currentAnalysisResult.amino_acid_order, () => {
      switchResultTab('3d');
      const partnerA = currentAnalysisResult.prediction?.partner_a_chains?.[0] || 'A';
      const partnerB = currentAnalysisResult.prediction?.partner_b_chains?.[0] || 'B';
      highlightResiduePair(partnerA, partnerB);
    });
  } else if (normalizedTab === '3d') {
    requestAnimationFrame(() => resizeViewer());
  }
}
