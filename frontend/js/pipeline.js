/**
 * pipeline.js - Interactive 4-Stage Structural Processing Pipeline Tabs
 */

const PIPELINE_STEPS = [
  {
    id: 1,
    title: 'Macromolecular Ingestion & Validation',
    subtitle: 'BioPython PDBx/mmCIF Parser',
    badge: 'STAGE 1',
    description: 'The platform ingests crystallographic or cryo-EM coordinates directly from RCSB PDB or uploaded files. Standard BioPython parsers inspect residue continuity, discard non-amino-acid heteroatoms and solvents, and extract atomic coordinates.',
    details: [
      'Accepts PDBx/mmCIF (.cif, .mmcif) and standard PDB (.pdb, .ent) structures',
      'Excludes hydrogen/deuterium atoms, water molecules, and non-standard heteroatoms',
      'Requires at least two distinct interacting protein chains'
    ]
  },
  {
    id: 2,
    title: '5.0 Å Spatial Interface Extraction',
    subtitle: 'Heavy-Atom NeighborSearch Graph',
    badge: 'STAGE 2',
    description: 'Pairwise Euclidean distances between heavy atoms of opposing chains are scanned via BioPython NeighborSearch. A strict 5.0 Å cutoff identifies physical interface residues across the macromolecular boundary.',
    details: [
      'Heavy-atom distance threshold: r ≤ 5.0 Å',
      'Identifies distinct contacting chain pairs (Partner A vs Partner B)',
      'Calculates unique interface residue counts and cross-partner contacts'
    ]
  },
  {
    id: 3,
    title: 'Intra-Partner Contact Matrix Construction',
    subtitle: '20 × 20 Normalized Frequency Manifold',
    badge: 'STAGE 3',
    description: 'For each validated contacting chain pair, side-chain heavy-atom contacts between distinct interface residues are computed within each partner and projected onto a 20×20 matrix ordered by IUPAC amino-acid codes (ACDEFGHIKLMNPQRSTVWY).',
    details: [
      'Upper Triangle: Encodes Partner B (Antigen / Second Partner) contacts normalized to sum 1.0',
      'Lower Triangle: Encodes Partner A (Antibody / First Partner) contacts normalized to sum 1.0',
      'Diagonal: Strictly zeroed (homotypic same-amino-acid contacts omitted from matrix)'
    ]
  },
  {
    id: 4,
    title: '3-Stage Convolutional Neural Network',
    subtitle: 'Dual-Triangle Pattern Classification (ml_pipeline.py)',
    badge: 'STAGE 4',
    description: 'A trained TensorFlow Keras convolutional network evaluates bidirectional orientation matrices (A×B and B×A) of shape 20×20×1 and averages their sigmoid outputs to yield P(Ab–Ag).',
    details: [
      '3 Convolutional Stages: Conv2D(32, 3×3, ReLU) + MaxPooling2D(2×2) each stage',
      'Dense Classifier Head: Flatten → Dense(512, ReLU) → Dense(64, ReLU)',
      'Output Layer: Dense(1, Sigmoid) yielding calibrated antibody–antigen score'
    ]
  }
];

export function initPipelineSection() {
  const stepButtons = document.querySelectorAll('.pipeline-step-btn');
  const titleEl = document.getElementById('pipeline-card-title');
  const subtitleEl = document.getElementById('pipeline-card-subtitle');
  const badgeEl = document.getElementById('pipeline-card-badge');
  const descEl = document.getElementById('pipeline-card-desc');
  const detailsEl = document.getElementById('pipeline-card-details');

  function showStep(stepId) {
    const step = PIPELINE_STEPS.find(s => s.id === stepId) || PIPELINE_STEPS[0];

    stepButtons.forEach(btn => {
      const id = parseInt(btn.getAttribute('data-step') || '1', 10);
      const active = id === stepId;
      btn.classList.toggle('is-active', active);
      btn.classList.toggle('is-inactive', !active);
    });

    if (titleEl) titleEl.textContent = step.title;
    if (subtitleEl) subtitleEl.textContent = step.subtitle;
    if (badgeEl) badgeEl.textContent = step.badge;
    if (descEl) descEl.textContent = step.description;

    if (detailsEl) {
      detailsEl.innerHTML = step.details.map(d => `
        <li>
          <svg fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7"/></svg>
          <span>${d}</span>
        </li>
      `).join('');
    }
  }

  stepButtons.forEach(btn => {
    btn.onclick = () => {
      const id = parseInt(btn.getAttribute('data-step') || '1', 10);
      showStep(id);
    };
  });

  showStep(1);
}
