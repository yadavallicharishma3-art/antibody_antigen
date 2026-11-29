/**
 * heatmap.js - 20x20 Dual-Triangle Contact Matrix Heatmap
 * HTML5 Canvas implementation with dynamic scale legend, missing-data guard,
 * hover inspection tooltip, cross-filtering click callback, and CSV export.
 */

const DEFAULT_AA_ORDER = 'ACDEFGHIKLMNPQRSTVWY';

const AA_NAMES = {
  A: 'ALA (Alanine)', C: 'CYS (Cysteine)', D: 'ASP (Aspartate)', E: 'GLU (Glutamate)',
  F: 'PHE (Phenylalanine)', G: 'GLY (Glycine)', H: 'HIS (Histidine)', I: 'ILE (Isoleucine)',
  K: 'LYS (Lysine)', L: 'LEU (Leucine)', M: 'MET (Methionine)', N: 'ASN (Asparagine)',
  P: 'PRO (Proline)', Q: 'GLN (Glutamine)', R: 'ARG (Arginine)', S: 'SER (Serine)',
  T: 'THR (Threonine)', V: 'VAL (Valine)', W: 'TRP (Tryptophan)', Y: 'TYR (Tyrosine)'
};

let currentMatrix = null;
let currentAAOrder = DEFAULT_AA_ORDER;
let currentColorMap = 'cyan-indigo';
let onCellClickCallback = null;

export function renderContactHeatmap(matrix, aminoAcidOrder = DEFAULT_AA_ORDER, onCellClick = null) {
  currentMatrix = matrix;
  currentAAOrder = aminoAcidOrder || DEFAULT_AA_ORDER;
  onCellClickCallback = onCellClick;

  const contentArea = document.getElementById('heatmap-content-area');
  const missingMsg = document.getElementById('heatmap-missing-msg');
  const scaleMaxEl = document.getElementById('heatmap-scale-max');
  const scaleBarEl = document.getElementById('heatmap-scale-bar');

  if (!matrix || !Array.isArray(matrix) || matrix.length === 0) {
    if (contentArea) contentArea.classList.add('hidden');
    if (missingMsg) missingMsg.classList.remove('hidden');
    return;
  }

  if (contentArea) contentArea.classList.remove('hidden');
  if (missingMsg) missingMsg.classList.add('hidden');

  const canvas = document.getElementById('matrix-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const aaList = currentAAOrder.split('');
  const n = aaList.length;

  let maxVal = 0.001;
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      if (matrix[r] && matrix[r][c] > maxVal) {
        maxVal = matrix[r][c];
      }
    }
  }

  if (scaleMaxEl) {
    scaleMaxEl.textContent = `Max: ${maxVal.toFixed(4)}`;
  }
  if (scaleBarEl) {
    if (currentColorMap === 'viridis') {
      scaleBarEl.style.background = 'linear-gradient(to right, rgb(68,1,84), rgb(33,145,140), rgb(253,231,37))';
    } else if (currentColorMap === 'magma') {
      scaleBarEl.style.background = 'linear-gradient(to right, rgb(18,14,63), rgb(182,54,121), rgb(251,182,122))';
    } else {
      scaleBarEl.style.background = 'linear-gradient(to right, #0e1626, #4f46e5, #06b6d4)';
    }
  }

  function getColor(val, isDiag, isUpper) {
    if (isDiag) return '#090d16';
    if (val === 0) return '#0e1626';

    const norm = Math.min(val / maxVal, 1.0);

    if (currentColorMap === 'cyan-indigo') {
      if (isUpper) {
        const r = Math.round(6 + norm * 28);
        const g = Math.round(182 * norm + 20);
        const b = Math.round(212 * norm + 30);
        return `rgb(${r}, ${g}, ${b})`;
      } else {
        const r = Math.round(79 * norm + 15);
        const g = Math.round(70 * norm + 15);
        const b = Math.round(229 * norm + 30);
        return `rgb(${r}, ${g}, ${b})`;
      }
    } else if (currentColorMap === 'viridis') {
      const r = Math.round(68 + norm * (253 - 68));
      const g = Math.round(1 + norm * (231 - 1));
      const b = Math.round(84 + norm * (37 - 84));
      return `rgb(${r}, ${g}, ${b})`;
    } else {
      const r = Math.round(18 + norm * (251 - 18));
      const g = Math.round(14 + norm * (182 - 14));
      const b = Math.round(63 + norm * (122 - 63));
      return `rgb(${r}, ${g}, ${b})`;
    }
  }

  const width = canvas.width;
  const height = canvas.height;
  const padding = 45;
  const gridSize = Math.min(width - padding, height - padding);
  const cellSize = gridSize / n;

  ctx.clearRect(0, 0, width, height);

  ctx.fillStyle = '#0c1018';
  ctx.fillRect(0, 0, width, height);

  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const val = matrix[r] ? matrix[r][c] || 0 : 0;
      const isDiag = r === c;
      const isUpper = c > r;

      ctx.fillStyle = getColor(val, isDiag, isUpper);
      ctx.fillRect(padding + c * cellSize, padding + r * cellSize, cellSize - 1, cellSize - 1);
    }
  }

  // Diagonal dividing line
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padding, padding);
  ctx.lineTo(padding + gridSize, padding + gridSize);
  ctx.stroke();

  // Axis Labels
  ctx.font = '10px "JetBrains Mono", monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  for (let i = 0; i < n; i++) {
    const aa = aaList[i];
    ctx.fillStyle = '#38bdf8';
    ctx.fillText(aa, padding + i * cellSize + cellSize / 2, padding / 2);

    ctx.fillStyle = '#818cf8';
    ctx.fillText(aa, padding / 2, padding + i * cellSize + cellSize / 2);
  }

  const tooltipEl = document.getElementById('heatmap-tooltip');

  canvas.onmousemove = (e) => {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const x = (e.clientX - rect.left) * scaleX - padding;
    const y = (e.clientY - rect.top) * scaleY - padding;

    if (x >= 0 && x < gridSize && y >= 0 && y < gridSize) {
      const col = Math.floor(x / cellSize);
      const row = Math.floor(y / cellSize);
      if (row >= 0 && row < n && col >= 0 && col < n) {
        const val = matrix[row] ? matrix[row][col] || 0 : 0;
        const aa1 = aaList[row];
        const aa2 = aaList[col];
        const isDiag = row === col;
        const region = isDiag
          ? 'Diagonal (Self-contact zeroed)'
          : col > row
            ? 'Upper Triangle: Partner B (Antigen)'
            : 'Lower Triangle: Partner A (Antibody)';

        if (tooltipEl) {
          tooltipEl.innerHTML = `
            <div style="font-weight:700;color:#fff;font-size:12px;">${aa1} · ${AA_NAMES[aa1] || aa1} × ${aa2} · ${AA_NAMES[aa2] || aa2}</div>
            <div style="font-size:11px;color:#38bdf8;margin-top:4px;">Normalized Contact: <strong style="color:#fff;">${val.toFixed(4)}</strong></div>
            <div style="font-size:10px;color:#94a3b8;margin-top:2px;">${region}</div>
          `;
          const maxLeft = Math.max(8, window.innerWidth - 280);
          const maxTop = Math.max(8, window.innerHeight - 110);
          tooltipEl.style.left = `${Math.min(e.clientX + 14, maxLeft)}px`;
          tooltipEl.style.top = `${Math.min(e.clientY + 14, maxTop)}px`;
          tooltipEl.classList.remove('hidden');
        }
      }
    } else {
      if (tooltipEl) tooltipEl.classList.add('hidden');
    }
  };

  canvas.onmouseleave = () => {
    if (tooltipEl) tooltipEl.classList.add('hidden');
  };

  canvas.onclick = (e) => {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const x = (e.clientX - rect.left) * scaleX - padding;
    const y = (e.clientY - rect.top) * scaleY - padding;

    if (x >= 0 && x < gridSize && y >= 0 && y < gridSize) {
      const col = Math.floor(x / cellSize);
      const row = Math.floor(y / cellSize);
      if (row >= 0 && row < n && col >= 0 && col < n) {
        if (onCellClickCallback) {
          onCellClickCallback([aaList[row], aaList[col]]);
        }
      }
    }
  };

  setupHeatmapControls();
}

function setupHeatmapControls() {
  const selectColormap = document.getElementById('select-colormap');
  const btnExportCsv = document.getElementById('btn-export-csv');

  if (selectColormap) {
    selectColormap.onchange = (e) => {
      currentColorMap = e.target.value;
      if (currentMatrix) renderContactHeatmap(currentMatrix, currentAAOrder, onCellClickCallback);
    };
  }

  if (btnExportCsv) {
    btnExportCsv.onclick = () => {
      if (!currentMatrix) return;
      const aaList = currentAAOrder.split('');
      let csv = 'AminoAcid,' + aaList.join(',') + '\n';
      for (let r = 0; r < aaList.length; r++) {
        const rowVals = currentMatrix[r] ? currentMatrix[r].map(v => v.toFixed(6)) : [];
        csv += aaList[r] + ',' + rowVals.join(',') + '\n';
      }
      const blob = new Blob([csv], { type: 'text/csv' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'antibody_antigen_contact_matrix_20x20.csv';
      a.click();
      URL.revokeObjectURL(url);
    };
  }
}
