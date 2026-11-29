/**
 * topology.js - Interface Biophysics & Residue Composition
 * Renders heavy-atom graph parameters and amino acid contact enrichment bars.
 */

export function renderInterfaceTopology(metadata, prediction, matrix, aminoAcidOrder = 'ACDEFGHIKLMNPQRSTVWY') {
  const container = document.getElementById('topology-container');
  if (!container) return;

  const aaList = (aminoAcidOrder || 'ACDEFGHIKLMNPQRSTVWY').split('');
  const cutoff = metadata.cutoff_angstrom ?? 5.0;

  // Calculate total contacts per amino acid row from real 20x20 matrix
  const aaSums = aaList.map((aa, idx) => {
    let sum = 0;
    if (matrix && matrix[idx]) {
      for (let c = 0; c < 20; c++) {
        sum += matrix[idx][c] || 0;
      }
    }
    return { aa, sum };
  });

  aaSums.sort((a, b) => b.sum - a.sum);
  const maxAaSum = Math.max(...aaSums.map((d) => d.sum), 0.001);

  let aaBarsHtml = '';
  aaSums.forEach(({ aa, sum }) => {
    const pct = Math.round((sum / maxAaSum) * 100);
    aaBarsHtml += `
      <div class="enrichment-row">
        <span class="enrichment-aa">${aa}</span>
        <div class="enrichment-track">
          <div class="enrichment-fill" style="width: ${pct}%"></div>
        </div>
        <span class="enrichment-val num-tabular">${sum.toFixed(3)}</span>
      </div>
    `;
  });

  const contactsVal = metadata.cross_partner_residue_contacts ?? metadata.n_contact_pairs ?? metadata.contact_pairs ?? '—';
  const excludedDiag = (metadata.partner_a_homotypic_contacts_excluded_by_zero_diagonal ?? 0)
    + (metadata.partner_b_homotypic_contacts_excluded_by_zero_diagonal ?? 0);

  container.innerHTML = `
    <div class="subview-card">
      <div class="panel-header-row">
        <div>
          <div class="panel-eyebrow">INTERFACE BIOPHYSICS &amp; TOPOLOGY</div>
          <h3 class="panel-title">Contact Composition &amp; Geometric Manifold</h3>
          <p class="panel-desc">Heavy-atom spatial graph parameters within the ${cutoff} Å distance cutoff.</p>
        </div>
      </div>

      <div class="topology-metrics-grid">
        <div class="metric-well">
          <div class="metric-well-label">INTERFACE RES (A)</div>
          <div class="metric-well-val num-tabular">
            ${metadata.partner_a_interface_residues ?? metadata.n_distinct_res_a ?? '—'}
          </div>
          <div class="metric-well-sub">Chains: ${prediction.partner_a_chains?.join(', ') || 'N/A'}</div>
        </div>

        <div class="metric-well">
          <div class="metric-well-label">INTERFACE RES (B)</div>
          <div class="metric-well-val num-tabular">
            ${metadata.partner_b_interface_residues ?? metadata.n_distinct_res_b ?? '—'}
          </div>
          <div class="metric-well-sub">Chains: ${prediction.partner_b_chains?.join(', ') || 'N/A'}</div>
        </div>

        <div class="metric-well">
          <div class="metric-well-label">CONTACT PAIRS</div>
          <div class="metric-well-val is-positive num-tabular">
            ${typeof contactsVal === 'number' ? contactsVal.toLocaleString() : contactsVal}
          </div>
          <div class="metric-well-sub">&le; ${cutoff} Å Distance</div>
        </div>

        <div class="metric-well">
          <div class="metric-well-label">SIDECHAIN (A)</div>
          <div class="metric-well-val num-tabular">
            ${metadata.partner_a_observed_sidechain_contacts ?? '—'}
          </div>
          <div class="metric-well-sub">Observed contacts</div>
        </div>

        <div class="metric-well">
          <div class="metric-well-label">SIDECHAIN (B)</div>
          <div class="metric-well-val num-tabular">
            ${metadata.partner_b_observed_sidechain_contacts ?? '—'}
          </div>
          <div class="metric-well-sub">Observed contacts</div>
        </div>

        <div class="metric-well">
          <div class="metric-well-label">EXCLUDED DIAG</div>
          <div class="metric-well-val is-cobalt num-tabular">
            ${excludedDiag}
          </div>
          <div class="metric-well-sub">Homotypic zeroed</div>
        </div>
      </div>

      <div class="enrichment-wrap">
        <h4 class="enrichment-title">Interface Amino Acid Contact Enrichment Ranking</h4>
        <div class="enrichment-list">
          ${aaBarsHtml}
        </div>
      </div>
    </div>
  `;
}
