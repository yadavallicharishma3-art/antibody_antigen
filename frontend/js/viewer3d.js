/**
 * viewer3d.js - 3Dmol.js WebGL Macromolecular Structure Viewer
 * Optimized spatial voxel interface detection, batched CDR/chain styling,
 * WebGL context reuse, coalesced resize handling, and debounced hover raycasting.
 */

let viewer = null;
let currentData = null;
let currentUploadedFile = null;
let isSpinning = false;
let surfaceVisible = false;
let resizeObserver = null;
let resizeRafId = 0;
let lastWidth = 0;
let lastHeight = 0;
let initGeneration = 0;

function nextFrame() {
  return new Promise((resolve) => requestAnimationFrame(resolve));
}

/**
 * Computes cross-partner heavy-atom interface indices within `cutoff` Angstroms
 * using an O(N) spatial voxel grid instead of 3Dmol's O(N^2) `within` scan.
 */
function findInterfaceAtomIndices(model, partnerA, partnerB, cutoff) {
  if (!model || !partnerA.length || !partnerB.length) return [];

  const atomsA = model.selectedAtoms({ chain: partnerA });
  const atomsB = model.selectedAtoms({ chain: partnerB });
  if (!atomsA.length || !atomsB.length) return [];

  const cellSize = Math.max(cutoff, 0.5);
  const invCell = 1.0 / cellSize;
  const cutoffSq = cutoff * cutoff;
  const grid = new Map();

  for (let i = 0; i < atomsA.length; i++) {
    const a = atomsA[i];
    const gx = (Math.floor(a.x * invCell) + 512) | 0;
    const gy = (Math.floor(a.y * invCell) + 512) | 0;
    const gz = (Math.floor(a.z * invCell) + 512) | 0;
    const key = (gx * 1048576) + (gy * 1024) + gz;
    let bucket = grid.get(key);
    if (!bucket) {
      bucket = [];
      grid.set(key, bucket);
    }
    bucket.push(a);
  }

  const ifaceIndices = new Set();
  for (let j = 0; j < atomsB.length; j++) {
    const b = atomsB[j];
    const gx = (Math.floor(b.x * invCell) + 512) | 0;
    const gy = (Math.floor(b.y * invCell) + 512) | 0;
    const gz = (Math.floor(b.z * invCell) + 512) | 0;

    for (let dx = -1; dx <= 1; dx++) {
      const nx = (gx + dx) * 1048576;
      for (let dy = -1; dy <= 1; dy++) {
        const nxy = nx + (gy + dy) * 1024;
        for (let dz = -1; dz <= 1; dz++) {
          const bucket = grid.get(nxy + gz + dz);
          if (!bucket) continue;
          for (let k = 0; k < bucket.length; k++) {
            const a = bucket[k];
            const ddx = a.x - b.x;
            const ddy = a.y - b.y;
            const ddz = a.z - b.z;
            if (ddx * ddx + ddy * ddy + ddz * ddz <= cutoffSq) {
              ifaceIndices.add(a.index);
              ifaceIndices.add(b.index);
            }
          }
        }
      }
    }
  }

  return Array.from(ifaceIndices);
}

/**
 * Collects unique IMGT CDR residue numbers per chain so each chain's CDR loops
 * can be styled in a single batched `setStyle` call instead of per-residue loops.
 */
function groupCdrResiduesByChain(cdrAnalysis) {
  const byChain = new Map();
  const domains = cdrAnalysis?.antibody_domains;
  if (!Array.isArray(domains)) return byChain;

  for (let d = 0; d < domains.length; d++) {
    const dom = domains[d];
    const chainId = dom.chain_id;
    const regions = dom.cdr_regions;
    if (!chainId || !Array.isArray(regions)) continue;

    let resSet = byChain.get(chainId);
    if (!resSet) {
      resSet = new Set();
      byChain.set(chainId, resSet);
    }
    for (let r = 0; r < regions.length; r++) {
      const residues = regions[r].residues;
      if (!Array.isArray(residues)) continue;
      for (let i = 0; i < residues.length; i++) {
        const resNum = residues[i].pdb_residue_number;
        if (resNum !== undefined && resNum !== null) {
          resSet.add(resNum);
        }
      }
    }
  }
  return byChain;
}

function createViewerInstance(container) {
  container.innerHTML = '';
  const instance = window.$3Dmol.createViewer(container, {
    backgroundColor: '#0c1018',
    id: 'gl_canvas',
    cartoonQuality: 6,
  });
  if (typeof instance.setHoverDuration === 'function') {
    instance.setHoverDuration(65);
  }
  return instance;
}

/**
 * Pre-initializes the WebGL context during network wait or idle time so opening
 * the 3D viewer avoids shader/context startup spikes.
 */
export function prewarmMolecularViewer() {
  const container = document.getElementById('mol-viewer-container');
  if (!container || !window.$3Dmol) return;
  const existingCanvas = container.querySelector('canvas');
  if (viewer && existingCanvas && container.contains(existingCanvas)) return;
  try {
    viewer = createViewerInstance(container);
    lastWidth = container.clientWidth || 0;
    lastHeight = container.clientHeight || 0;
  } catch {
    viewer = null;
  }
}

export async function initMolecularViewer(data, uploadedFile) {
  const container = document.getElementById('mol-viewer-container');
  if (!container) return;

  const gen = ++initGeneration;
  currentData = data;
  currentUploadedFile = uploadedFile;
  isSpinning = false;
  surfaceVisible = false;
  document.getElementById('btn-viewer-spin')?.classList.remove('is-active');
  document.getElementById('btn-viewer-surface')?.classList.remove('is-active');

  const loadingEl = document.getElementById('mol-viewer-loading');
  if (loadingEl) loadingEl.classList.remove('hidden');

  if (!window.$3Dmol) {
    console.warn('3Dmol.js not yet loaded');
    if (loadingEl) loadingEl.classList.add('hidden');
    return;
  }

  // Let loading spinner and executive verdict banner paint smoothly before WebGL setup
  await nextFrame();
  if (gen !== initGeneration) return;

  const existingCanvas = container.querySelector('canvas');
  if (viewer && existingCanvas && container.contains(existingCanvas)) {
    try {
      viewer.spin(false);
      viewer.removeAllSurfaces();
      viewer.clear();
    } catch (e) {
      console.warn('Viewer reuse warning, creating fresh context:', e);
      viewer = null;
    }
  } else {
    viewer = null;
  }

  if (!viewer) {
    viewer = createViewerInstance(container);
  }

  lastWidth = container.clientWidth || 0;
  lastHeight = container.clientHeight || 0;
  if (lastWidth > 0 && lastHeight > 0 && (viewer.WIDTH !== lastWidth || viewer.HEIGHT !== lastHeight)) {
    viewer.resize();
  }

  const partnerA = data.prediction?.partner_a_chains || [];
  const partnerB = data.prediction?.partner_b_chains || [];
  const cutoff = data.feature_metadata?.cutoff_angstrom ?? 5.0;

  try {
    let structureData = '';
    let format = 'cif';

    if (uploadedFile) {
      structureData = await uploadedFile.text();
      format = uploadedFile.name.toLowerCase().endsWith('.pdb') || uploadedFile.name.toLowerCase().endsWith('.ent') ? 'pdb' : 'cif';
    } else {
      const cleanId = data.pdb_id.toLowerCase().replace(/^pdb_/, '');
      try {
        const res = await fetch(`https://files.rcsb.org/download/${cleanId}.cif`);
        if (res.ok) {
          structureData = await res.text();
          format = 'cif';
        } else {
          const pdbRes = await fetch(`https://files.rcsb.org/download/${cleanId}.pdb`);
          structureData = await pdbRes.text();
          format = 'pdb';
        }
      } catch {
        const pdbRes = await fetch(`https://files.rcsb.org/download/${cleanId}.pdb`);
        structureData = await pdbRes.text();
        format = 'pdb';
      }
    }

    if (gen !== initGeneration) return;
    await nextFrame();
    if (gen !== initGeneration) return;

    const model = viewer.addModel(structureData, format);

    await nextFrame();
    if (gen !== initGeneration) return;

    // Default style: unselected chains in muted slate
    viewer.setStyle({}, { cartoon: { color: '#475569', opacity: 0.5 } });

    // Batched Partner A (Royal Indigo) & Partner B (Cerulean) cartoons
    if (partnerA.length > 0) {
      viewer.setStyle({ chain: partnerA }, { cartoon: { color: '#4f46e5', opacity: 0.95 } });
    }
    if (partnerB.length > 0) {
      viewer.setStyle({ chain: partnerB }, { cartoon: { color: '#06b6d4', opacity: 0.95 } });
    }

    // Batched IMGT CDRs in Amber if available
    const cdrByChain = groupCdrResiduesByChain(data.cdr_analysis);
    cdrByChain.forEach((resSet, chainId) => {
      if (resSet.size > 0) {
        viewer.setStyle(
          { chain: chainId, resi: Array.from(resSet) },
          { cartoon: { color: '#f59e0b', thickness: 0.7 } }
        );
      }
    });

    // Fast spatial voxel lookup highlights only true cross-partner interface atoms
    const contactCount = data.feature_metadata?.cross_partner_residue_contacts || data.feature_metadata?.contact_pairs || 0;
    if (contactCount > 0) {
      const interfaceIndices = findInterfaceAtomIndices(model, partnerA, partnerB, cutoff);
      if (interfaceIndices.length > 0) {
        viewer.addStyle(
          { index: interfaceIndices },
          { stick: { color: '#10b981', radius: 0.15 } }
        );
      }
    }

    // Tooltip hover callback with viewport edge clamping
    const tooltipEl = document.getElementById('mol-tooltip');
    viewer.setHoverable(
      {},
      true,
      (atom, v, event) => {
        if (!atom || !tooltipEl) return;
        const partner = partnerA.includes(atom.chain)
          ? 'Partner A (Ab)'
          : partnerB.includes(atom.chain)
            ? 'Partner B (Ag)'
            : 'Other Chain';

        tooltipEl.innerHTML = `
          <div style="font-weight:700;color:#38bdf8;">${atom.resn || ''} ${atom.resi || ''}</div>
          <div style="font-size:11px;color:#e2e8f0;margin-top:2px;">Chain: <strong style="color:#fff;">${atom.chain || ''}</strong> (${partner})</div>
          <div style="font-size:10px;color:#94a3b8;margin-top:2px;">Atom: ${atom.atom || ''} (ID: ${atom.serial || ''})</div>
        `;
        const maxLeft = Math.max(8, window.innerWidth - 260);
        const maxTop = Math.max(8, window.innerHeight - 100);
        tooltipEl.style.left = `${Math.min(event.clientX + 12, maxLeft)}px`;
        tooltipEl.style.top = `${Math.min(event.clientY + 12, maxTop)}px`;
        tooltipEl.classList.remove('hidden');
      },
      () => {
        if (tooltipEl) tooltipEl.classList.add('hidden');
      }
    );

    await nextFrame();
    if (gen !== initGeneration) return;

    viewer.zoomTo();

    await nextFrame();
    if (gen !== initGeneration) return;

    viewer.render();

    lastWidth = container.clientWidth || 0;
    lastHeight = container.clientHeight || 0;

    if (resizeObserver) resizeObserver.disconnect();
    resizeObserver = new ResizeObserver(() => {
      if (resizeRafId) return;
      resizeRafId = requestAnimationFrame(() => {
        resizeRafId = 0;
        resizeViewer();
      });
    });
    resizeObserver.observe(container);
  } catch (err) {
    console.error('Failed to render 3D structure:', err);
  } finally {
    if (gen === initGeneration && loadingEl) {
      loadingEl.classList.add('hidden');
    }
  }

  setupControls();
}

export function resizeViewer() {
  const container = document.getElementById('mol-viewer-container');
  if (!viewer || !container) return;

  const w = container.clientWidth;
  const h = container.clientHeight;
  if (w <= 0 || h <= 0) return;

  // Skip costly WebGL framebuffer reallocation & synchronous re-render when dimensions didn't change
  if (w === lastWidth && h === lastHeight) return;

  lastWidth = w;
  lastHeight = h;
  viewer.resize();
  viewer.render();
}

function setupControls() {
  const btnFit = document.getElementById('btn-viewer-fit');
  const btnReset = document.getElementById('btn-viewer-reset');
  const btnSpin = document.getElementById('btn-viewer-spin');
  const btnSurface = document.getElementById('btn-viewer-surface');
  const btnSnapshot = document.getElementById('btn-viewer-snapshot');

  if (btnFit) {
    btnFit.onclick = () => {
      if (!viewer) return;
      viewer.zoomTo();
      viewer.render();
    };
  }

  if (btnReset) {
    btnReset.onclick = () => {
      if (!viewer) return;
      viewer.setCameraParameters({
        position: { x: 0, y: 0, z: 100 },
        rotation: { x: 0, y: 0, z: 0, w: 1 },
      });
      viewer.zoomTo();
      viewer.render();
    };
  }

  if (btnSpin) {
    btnSpin.onclick = () => {
      if (!viewer) return;
      isSpinning = !isSpinning;
      viewer.spin(isSpinning ? 'y' : false, 1.2);
      btnSpin.classList.toggle('is-active', isSpinning);
    };
  }

  if (btnSurface) {
    btnSurface.onclick = () => {
      if (!viewer) return;
      surfaceVisible = !surfaceVisible;
      if (surfaceVisible) {
        viewer.addSurface(window.$3Dmol.SurfaceType.VDW, {
          opacity: 0.35,
          color: '#06b6d4',
        });
      } else {
        viewer.removeAllSurfaces();
      }
      viewer.render();
      btnSurface.classList.toggle('is-active', surfaceVisible);
    };
  }

  if (btnSnapshot) {
    btnSnapshot.onclick = () => {
      if (!viewer) return;
      const pngUri = viewer.pngURI();
      const a = document.createElement('a');
      a.href = pngUri;
      a.download = `${currentData?.pdb_id || 'structure'}_3dmol_snapshot.png`;
      a.click();
    };
  }
}

export function highlightResiduePair(chainA, chainB) {
  if (!viewer) return;
  viewer.setStyle({}, { cartoon: { color: '#475569', opacity: 0.3 } });
  viewer.setStyle({ chain: chainA }, { cartoon: { color: '#4f46e5', opacity: 0.95 } });
  viewer.setStyle({ chain: chainB }, { cartoon: { color: '#06b6d4', opacity: 0.95 } });
  viewer.zoomTo({ chain: [chainA, chainB] });
  viewer.render();
}
