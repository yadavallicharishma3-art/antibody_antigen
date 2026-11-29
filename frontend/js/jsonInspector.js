/**
 * jsonInspector.js - Authentic API JSON Viewer & Clipboard Copy
 */

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

export function renderJsonInspector(data) {
  const container = document.getElementById('json-container');
  if (!container) return;

  const jsonString = JSON.stringify(data, null, 2);

  container.innerHTML = `
    <div class="subview-card">
      <div class="panel-header-row">
        <div class="panel-eyebrow" style="display:flex;align-items:center;gap:8px;">
          <svg style="width:16px;height:16px;" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M10 20l4-16m4 4l4 4-4 4M6 16l-4-4 4-4"/></svg>
          <span>AUTHENTIC API JSON PAYLOAD</span>
        </div>
        <button type="button" id="btn-copy-json" class="viewer-ctrl-btn">
          <svg fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M8 16H6a2 2 0 01-2-2V6a2 2 0 012-2h8a2 2 0 012 2v2m-6 12h8a2 2 0 002-2v-8a2 2 0 00-2-2h-8a2 2 0 00-2 2v8a2 2 0 002 2z"/></svg>
          <span id="copy-json-text">COPY PAYLOAD</span>
        </button>
      </div>
      <pre class="json-code-block"><code>${escapeHtml(jsonString)}</code></pre>
    </div>
  `;

  const copyBtn = document.getElementById('btn-copy-json');
  const copyText = document.getElementById('copy-json-text');
  if (copyBtn && copyText) {
    copyBtn.onclick = async () => {
      let copied = false;
      try {
        if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
          await navigator.clipboard.writeText(jsonString);
          copied = true;
        }
      } catch {
        copied = false;
      }

      if (!copied) {
        try {
          const ta = document.createElement('textarea');
          ta.value = jsonString;
          ta.setAttribute('readonly', '');
          ta.style.position = 'fixed';
          ta.style.opacity = '0';
          ta.style.pointerEvents = 'none';
          document.body.appendChild(ta);
          ta.select();
          copied = document.execCommand('copy');
          document.body.removeChild(ta);
        } catch {
          copied = false;
        }
      }

      copyText.textContent = copied ? 'COPIED!' : 'COPY UNAVAILABLE';
      if (copied) copyBtn.classList.add('is-active');
      setTimeout(() => {
        copyText.textContent = 'COPY PAYLOAD';
        copyBtn.classList.remove('is-active');
      }, 2000);
    };
  }
}
