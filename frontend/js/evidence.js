/**
 * evidence.js - Dedicated Scientific Classification Evidence View
 * Separates biophysical structural evidence from CNN inference and documents unavailable metrics.
 */

export function renderClassificationEvidence(data) {
  const container = document.getElementById('evidence-container');
  if (!container) return;

  const pred = data.prediction || {};
  const meta = data.feature_metadata || {};
  const cdr = data.cdr_analysis || {};

  const isAbAg = pred.label === 1;
  const prob = pred.probability_antibody_antigen ?? 0;
  const probPercent = (prob * 100).toFixed(2);
  const cdrAvailable = cdr.status === 'available' && (cdr.antibody_domains?.length ?? 0) > 0;
  const cutoff = meta.cutoff_angstrom ?? 5.0;
  const contactPairs = meta.cross_partner_residue_contacts ?? meta.n_contact_pairs ?? meta.contact_pairs ?? 0;

  container.innerHTML = `
    <div class="subview-card">
      <div class="panel-header-row">
        <div>
          <div class="panel-eyebrow">SCIENTIFIC CLASSIFICATION EVIDENCE</div>
          <h3 class="panel-title">Evidence Basis for Interaction Classification</h3>
          <p class="panel-desc">
            Biophysical structural measurements and convolutional model predictions returned by the backend for <strong class="mono">${data.pdb_id}</strong>.
          </p>
        </div>
      </div>

      <div class="evidence-pillars-grid">
        <!-- PILLAR 1: Structural Evidence -->
        <div class="pillar-card">
          <div class="pillar-header">
            <div class="pillar-title" style="color:var(--accent-partner-a);">
              <svg fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 11H5m14 0a2 2 0 012 2v6a2 2 0 01-2 2H5a2 2 0 01-2-2v-6a2 2 0 012-2m14 0V9a2 2 0 00-2-2M5 11V9a2 2 0 012-2m0 0V5a2 2 0 012-2h6a2 2 0 012 2v2M7 7h10"/></svg>
              <span>1. Biophysical &amp; Structural Evidence</span>
            </div>
            <span class="pillar-source-chip">BioPython Coordinates</span>
          </div>

          <div class="evidence-item">
            <div class="evidence-item-top">
              <span class="evidence-item-title">Contacting Chain Assignment</span>
              <span class="evidence-item-src">prediction.partner_*_chains</span>
            </div>
            <div class="evidence-item-value">
              <span>Partner A: <strong class="partner-a-code">${pred.partner_a_chains?.join(', ') || 'N/A'}</strong> | Partner B: <strong class="partner-b-code">${pred.partner_b_chains?.join(', ') || 'N/A'}</strong></span>
            </div>
            <p class="evidence-item-desc">
              Identified by automated chain distance scan across ${data.candidate_interactions || 1} candidate interface pair(s).
            </p>
          </div>

          <div class="evidence-item">
            <div class="evidence-item-top">
              <span class="evidence-item-title">Heavy-Atom Contact Threshold</span>
              <span class="evidence-item-src">feature_metadata.cross_partner_residue_contacts</span>
            </div>
            <div class="evidence-item-value">
              <span>Threshold: <strong style="color:var(--accent-cobalt);">&le; ${cutoff} Å</strong></span>
              <strong style="color:var(--accent-positive);" class="num-tabular">${contactPairs.toLocaleString()} contact pairs</strong>
            </div>
            <p class="evidence-item-desc">
              Pairwise Euclidean heavy-atom cutoff defining direct cross-partner contacts.
            </p>
          </div>

          <div class="evidence-item">
            <div class="evidence-item-top">
              <span class="evidence-item-title">Distinct Interface Residues</span>
              <span class="evidence-item-src">feature_metadata.partner_*_interface_residues</span>
            </div>
            <div class="evidence-item-value">
              <span>Partner A: <strong>${meta.partner_a_interface_residues ?? meta.n_distinct_res_a ?? '—'}</strong></span>
              <span>Partner B: <strong>${meta.partner_b_interface_residues ?? meta.n_distinct_res_b ?? '—'}</strong></span>
              <span style="color:var(--accent-cobalt);">Sidechains: ${(meta.partner_a_observed_sidechain_contacts ?? 0) + (meta.partner_b_observed_sidechain_contacts ?? 0)}</span>
            </div>
            <p class="evidence-item-desc">
              Unique residues contributing at least one cross-partner heavy-atom contact.
            </p>
          </div>

          <div class="evidence-item">
            <div class="evidence-item-top">
              <span class="evidence-item-title">IMGT CDR Domain Identification</span>
              <span class="evidence-item-src" style="color:var(--accent-cdr);">cdr_analysis.status</span>
            </div>
            <div class="evidence-item-value">
              <span>Status: <strong style="color:${cdrAvailable ? 'var(--accent-cdr)' : 'var(--ink-muted)'};">${cdr.status || 'unavailable'}</strong></span>
              <span style="font-size:0.75rem;color:var(--ink-secondary);">${cdrAvailable ? `${cdr.antibody_domains?.length} variable domain(s)` : 'No immunoglobulin loops'}</span>
            </div>
            <p class="evidence-item-desc">
              ${cdrAvailable
                ? 'IMGT structural numbering confirmed canonical antibody variable domain loops (CDR1, CDR2, CDR3).'
                : 'No antibody variable domains recognized by IMGT numbering rules (consistent with general protein–protein complex).'}
            </p>
          </div>
        </div>

        <!-- PILLAR 2: CNN Inference -->
        <div class="pillar-card">
          <div class="pillar-header">
            <div class="pillar-title" style="color:var(--accent-cobalt);">
              <svg fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m18-6h-2m2 6h-2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2zM9 9h6v6H9V9z"/></svg>
              <span>2. Convolutional Neural Network Output</span>
            </div>
            <span class="pillar-source-chip">TensorFlow 3-Conv Model</span>
          </div>

          <div class="evidence-item">
            <div class="evidence-item-top">
              <span class="evidence-item-title">Predicted Probability P(Ab–Ag)</span>
              <span class="evidence-item-src">prediction.probability_antibody_antigen</span>
            </div>
            <div class="evidence-item-value">
              <strong style="font-size:1.5rem;" class="num-tabular">${probPercent}%</strong>
              <span class="badge-chip ${isAbAg ? 'badge-positive' : 'badge-negative'}">Label: ${pred.label} (${pred.class_name})</span>
            </div>
            <p class="evidence-item-desc">
              Sigmoid output computed from the bidirectional 20×20 normalized contact frequency matrix.
            </p>
          </div>

          <div class="evidence-item">
            <div class="evidence-item-top">
              <span class="evidence-item-title">Binary Decision Threshold</span>
              <span class="evidence-item-src">Cutoff: 0.50</span>
            </div>
            <div class="evidence-item-value">
              <span>Result: <strong style="color:${prob >= 0.5 ? 'var(--accent-positive)' : 'var(--accent-partner-b)'};">${prob >= 0.5 ? 'Above Threshold (≥ 0.50)' : 'Below Threshold (< 0.50)'}</strong></span>
            </div>
            <p class="evidence-item-desc">
              Predictions ≥ 0.50 classify as Antibody–Antigen complexes; values &lt; 0.50 indicate general protein–protein interfaces.
            </p>
          </div>

          <div class="evidence-item">
            <div class="evidence-item-top">
              <span class="evidence-item-title">Pattern Interpretation</span>
              <span class="evidence-item-src">prediction.interpretation</span>
            </div>
            <p style="margin-top:6px;font-size:0.8rem;font-style:italic;color:var(--ink-secondary);">
              "${pred.interpretation || 'Inference derived from 20x20 contact manifold.'}"
            </p>
          </div>

          <div class="boundary-callout">
            <svg fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
            <span>
              <strong>Scientific Methodology Note:</strong> The ML probability represents pattern similarity to known antibody interfaces in the training set. It is an algorithmic estimation and does not replace experimental biophysical confirmation.
            </span>
          </div>
        </div>
      </div>

      <!-- PILLAR 3: Unavailable Metrics Registry -->
      <div class="unavailable-registry">
        <div class="evidence-item-top" style="justify-content:flex-start;color:var(--ink-muted);">
          <svg style="width:14px;height:14px;" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"/></svg>
          <span style="letter-spacing:0.06em;text-transform:uppercase;font-weight:700;">UNAVAILABLE BIOPHYSICAL METRICS REGISTRY</span>
        </div>

        <div class="unavailable-grid">
          <div class="unavailable-item">
            <span>Dissociation Constant (Kd):</span>
            <span>Not returned by current endpoint</span>
          </div>
          <div class="unavailable-item">
            <span>Buried Surface Area (ΔSASA):</span>
            <span>Not returned by current endpoint</span>
          </div>
          <div class="unavailable-item">
            <span>Binding Free Energy (ΔG):</span>
            <span>Not returned by current endpoint</span>
          </div>
          <div class="unavailable-item">
            <span>Kinetic Off-Rate (k_off):</span>
            <span>Not returned by current endpoint</span>
          </div>
        </div>

        <p class="evidence-item-desc" style="margin-top:var(--space-3);">
          The current model classifies contact topology geometry. Thermodynamic binding free energy and experimental affinity constants require calorimetric or surface plasmon resonance assays.
        </p>
      </div>
    </div>
  `;
}
