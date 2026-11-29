/**
 * cdr.js - IMGT CDR Architecture & Variable Domain Breakdown
 * Displays domain cards, loop sequences, interface contact counts, and SAbDab mmCIF download.
 */

export function renderCdrArchitecture(cdrAnalysis, pdbId) {
  const container = document.getElementById('cdr-container');
  if (!container) return;

  const isAvailable = cdrAnalysis?.status === 'available' && cdrAnalysis.antibody_domains?.length;

  if (!isAvailable) {
    const statusMessage = cdrAnalysis?.message || 'The analyzed complex does not contain recognized antibody variable domains (consistent with general protein–protein interfaces).';
    container.innerHTML = `
      <div class="subview-card" style="text-align:center; padding-block: 3rem;">
        <svg style="width:40px;height:40px;color:var(--ink-faint);margin:0 auto 12px;" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"/></svg>
        <h4 style="font-size:1rem;font-weight:700;color:var(--ink-primary);">No Immunoglobulin CDR Loops Identified</h4>
        <p style="font-size:0.82rem;color:var(--ink-muted);max-width:46ch;margin:6px auto 0;">
          ${statusMessage}
        </p>
      </div>
    `;
    return;
  }

  let domainsHtml = '';
  cdrAnalysis.antibody_domains.forEach((domain) => {
    let loopsHtml = '';
    const regions = domain.cdr_regions || [];
    regions.forEach((region) => {
      const contacts = region.interface_residue_count ?? 0;
      const range = region.residues && region.residues.length > 0
        ? `${region.residues[0].pdb_residue_number} – ${region.residues[region.residues.length - 1].pdb_residue_number}`
        : 'N/A';
      const seq = region.sequence || region.reference_sequence || 'Sequence not extracted';

      loopsHtml += `
        <div class="cdr-loop-card">
          <div class="cdr-loop-top">
            <span>${region.name}</span>
            <span class="cdr-loop-range num-tabular">${range}</span>
          </div>
          <span class="cdr-seq-label">Sequence Segment</span>
          <span class="cdr-seq-box">${seq}</span>
          <div class="cdr-loop-footer">
            <span>Interface Contacts:</span>
            <strong class="num-tabular">${contacts}</strong>
          </div>
        </div>
      `;
    });

    const domainLabel = domain.chain_type === 'heavy'
      ? 'Antibody Heavy Chain (VH)'
      : domain.chain_type === 'light'
      ? 'Antibody Light Chain (VL)'
      : (domain.domain || 'Antibody Variable Domain');

    domainsHtml += `
      <div class="cdr-domain-box">
        <div class="cdr-domain-header">
          <div class="cdr-domain-title-row">
            <svg fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 5a2 2 0 012-2h10a2 2 0 012 2v16l-7-3.5L5 21V5z"/></svg>
            <strong style="font-family:var(--font-display);font-size:1rem;">${domainLabel}</strong>
            <span class="chain-chip">Chain ${domain.chain_id}</span>
            ${domain.partner ? `<span class="meta-chip">${domain.partner}</span>` : ''}
          </div>
          <span class="badge-chip badge-positive">IMGT Numbered</span>
        </div>
        <div class="cdr-loops-grid">
          ${loopsHtml}
        </div>
      </div>
    `;
  });

  const downloadHref = cdrAnalysis.structure_download_url || `/api/sabdab-structure/${pdbId}`;
  const warnings = Array.isArray(cdrAnalysis.mapping_warnings) && cdrAnalysis.mapping_warnings.length
    ? `<div class="cdr-status-note">Warnings: ${cdrAnalysis.mapping_warnings.join(' · ')}</div>`
    : (cdrAnalysis.message ? `<div class="cdr-status-note">${cdrAnalysis.message}</div>` : '');

  container.innerHTML = `
    <div class="subview-card">
      <div class="panel-header-row" style="margin-bottom: var(--space-4);">
        <div>
          <div class="panel-eyebrow" style="color:var(--accent-cdr);">IMGT CDR ARCHITECTURE</div>
          <h3 class="panel-title">Complementarity-Determining Regions (SAbDab IMGT)</h3>
          <p class="panel-desc">Hypervariable paratope loops mapped through IMGT structural boundaries aligned to observed structural residues.</p>
        </div>
        <a
          href="${downloadHref}"
          download="${pdbId}_sabdab_imgt.cif"
          class="btn-amber-download"
        >
          <svg fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4"/></svg>
          <span>DOWNLOAD IMGT mmCIF</span>
        </a>
      </div>
      ${warnings}
      <div>
        ${domainsHtml}
      </div>
    </div>
  `;
}
