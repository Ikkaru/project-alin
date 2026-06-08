/**
 * HandScript AI — Frontend Logic (Light Theme)
 * Handles: file upload, drag & drop, predict API, result rendering, PDF download, toast
 */

/* =====================================================
   DOM References
   ===================================================== */
const dropZone    = document.getElementById('drop-zone');
const fileInput   = document.getElementById('file-input');
const browseBtn   = document.getElementById('browse-btn');
const previewImg  = document.getElementById('preview-img');
const dropPreview = document.getElementById('drop-preview');
const dropInner   = document.getElementById('drop-inner');
const removeBtn   = document.getElementById('remove-btn');
const predictBtn  = document.getElementById('predict-btn');
const btnText     = predictBtn.querySelector('.btn-text');
const btnSpinner  = predictBtn.querySelector('.btn-spinner');

const emptyState    = document.getElementById('empty-state');
const loadingState  = document.getElementById('loading-state');
const resultContent = document.getElementById('result-content');
const errorState    = document.getElementById('error-state');
const errorMsg      = document.getElementById('error-msg');
const errorResetBtn = document.getElementById('error-reset-btn');
const resetBtn      = document.getElementById('reset-btn');

const wordResult    = document.getElementById('word-result');
const charsGrid     = document.getElementById('chars-grid');
const processedImg  = document.getElementById('processed-img');
const processedSection = document.getElementById('processed-section');
const downloadBtn   = document.getElementById('download-btn');
const predictStatus = document.getElementById('predict-status');

/* =====================================================
   State
   ===================================================== */
let currentFile    = null;
let currentResults = [];

/* =====================================================
   Drag & Drop
   ===================================================== */
['dragenter', 'dragover', 'dragleave', 'drop'].forEach(evt => {
  dropZone.addEventListener(evt, e => { e.preventDefault(); e.stopPropagation(); });
  document.body.addEventListener(evt, e => e.preventDefault());
});

dropZone.addEventListener('dragenter', () => dropZone.classList.add('drag-over'));
dropZone.addEventListener('dragover',  () => dropZone.classList.add('drag-over'));
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));

dropZone.addEventListener('drop', e => {
  dropZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('image/')) {
    setFile(file);
  } else {
    showToast('Hanya file gambar yang diperbolehkan.', 'error');
  }
});

/* =====================================================
   Click / Keyboard to Browse
   ===================================================== */
browseBtn.addEventListener('click', e => {
  e.stopPropagation();
  fileInput.click();
});

dropZone.addEventListener('click', e => {
  if (e.target === dropZone || e.target.closest('.drop-inner, .drop-circle, .drop-title')) {
    fileInput.click();
  }
});

dropZone.addEventListener('keydown', e => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener('change', () => {
  const file = fileInput.files[0];
  if (file) setFile(file);
});

/* =====================================================
   Set File — show preview
   ===================================================== */
function setFile(file) {
  if (file.size > 10 * 1024 * 1024) {
    showToast('Ukuran file melebihi batas 10MB.', 'error');
    return;
  }

  currentFile = file;
  const url = URL.createObjectURL(file);
  previewImg.src = url;

  dropPreview.hidden    = false;
  dropInner.style.display = 'none';

  predictBtn.disabled     = false;
  predictBtn.ariaDisabled = 'false';
  showPanel('empty');
}

/* =====================================================
   Remove File
   ===================================================== */
removeBtn.addEventListener('click', e => {
  e.stopPropagation();
  resetFile();
});

function resetFile() {
  currentFile = null;
  currentResults = [];
  fileInput.value = '';
  previewImg.src  = '';

  dropPreview.hidden      = true;
  dropInner.style.display = '';
  processedSection.hidden = true;

  predictBtn.disabled     = true;
  predictBtn.ariaDisabled = 'true';
  showPanel('empty');
}

/* =====================================================
   Reset Buttons
   ===================================================== */
[resetBtn, errorResetBtn].forEach(btn => {
  btn.addEventListener('click', () => resetFile());
});

/* =====================================================
   Predict
   ===================================================== */
predictBtn.addEventListener('click', async () => {
  if (!currentFile) return;
  await runPrediction();
});

async function runPrediction() {
  setLoadingState(true);
  showPanel('loading');
  predictStatus.textContent = 'Menganalisis gambar, mohon tunggu...';

  const formData = new FormData();
  formData.append('image', currentFile);

  try {
    const response = await fetch('/predict', { method: 'POST', body: formData });
    const data = await response.json();

    if (!response.ok) throw new Error(data.error || `Server error: ${response.status}`);
    if (data.error) throw new Error(data.error);

    currentResults = data.results || [];
    renderResults(data);
    predictStatus.textContent = `Berhasil! Ditemukan ${currentResults.length} karakter.`;

  } catch (err) {
    showPanel('error');
    errorMsg.textContent = err.message || 'Terjadi kesalahan.';
    predictStatus.textContent = 'Analisis gagal.';
    showToast(err.message, 'error');
  } finally {
    setLoadingState(false);
  }
}

/* =====================================================
   Render Results
   ===================================================== */
function renderResults(data) {
  wordResult.textContent = data.word || '—';

  if (data.image) {
    processedImg.src = `data:image/png;base64,${data.image}`;
    processedSection.hidden = false;
  } else {
    processedSection.hidden = true;
  }

  charsGrid.innerHTML = '';

  if (!data.results || data.results.length === 0) {
    const msg = document.createElement('p');
    msg.style.cssText = 'font-size:0.8rem;color:var(--text-muted);text-align:center;padding:14px 0';
    msg.textContent = data.message || 'Tidak ada karakter yang terdeteksi.';
    charsGrid.appendChild(msg);
  } else {
    data.results.forEach((res, i) => {
      charsGrid.appendChild(createCharItem(res, i));
    });

    requestAnimationFrame(() => {
      document.querySelectorAll('.bar-fill').forEach(bar => {
        bar.style.width = bar.dataset.target + '%';
      });
    });
  }

  showPanel('result');
  showToast('Analisis selesai!', 'success');
}

/* =====================================================
   Create Char Item DOM
   ===================================================== */
function createCharItem(res, index) {
  const conf = res.confidence;
  const item = document.createElement('div');
  item.className = 'char-item';
  item.setAttribute('role', 'listitem');
  item.style.animationDelay = `${index * 50}ms`;
  item.innerHTML = `
    <div class="char-badge">${escHtml(res.char)}</div>
    <div class="char-bar-wrap">
      <span class="char-index">Karakter ke-${index + 1}</span>
      <div class="bar-track">
        <div class="bar-fill" data-target="${conf.toFixed(2)}" style="width:0%;background:${barColor(conf)};"></div>
      </div>
    </div>
    <span class="char-conf">${conf.toFixed(1)}%</span>
  `;
  return item;
}

function barColor(conf) {
  if (conf >= 80) return 'linear-gradient(90deg, #22b970, #17a05e)';
  if (conf >= 50) return 'linear-gradient(90deg, #3b8fef, #2170d9)';
  return 'linear-gradient(90deg, #f5a623, #e74c3c)';
}

/* =====================================================
   Download PDF
   ===================================================== */
downloadBtn.addEventListener('click', async () => {
  if (!currentResults.length) return;
  downloadBtn.disabled = true;
  downloadBtn.querySelector('span').textContent = 'Membuat PDF...';

  try {
    const response = await fetch('/download-pdf', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ results: currentResults }),
    });

    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.error || 'Gagal membuat PDF.');
    }

    const blob = await response.blob();
    const url  = URL.createObjectURL(blob);
    const a    = document.createElement('a');
    a.href = url;
    a.download = 'laporan_pengenalan_huruf.pdf';
    a.click();
    URL.revokeObjectURL(url);
    showToast('PDF berhasil diunduh!', 'success');
  } catch (err) {
    showToast(err.message, 'error');
  } finally {
    downloadBtn.disabled = false;
    downloadBtn.querySelector('span').textContent = 'Download Laporan PDF';
  }
});

/* =====================================================
   UI Helpers
   ===================================================== */
function showPanel(state) {
  emptyState.hidden    = state !== 'empty';
  loadingState.hidden  = state !== 'loading';
  resultContent.hidden = state !== 'result';
  errorState.hidden    = state !== 'error';
}

function setLoadingState(loading) {
  if (loading) {
    predictBtn.classList.add('loading');
    btnText.hidden    = true;
    btnSpinner.hidden = false;
  } else {
    predictBtn.classList.remove('loading');
    btnText.hidden    = false;
    btnSpinner.hidden = true;
  }
}

/* =====================================================
   Toast
   ===================================================== */
let toastTimeout = null;

function showToast(message, type = 'info') {
  const existing = document.querySelector('.toast');
  if (existing) existing.remove();
  if (toastTimeout) clearTimeout(toastTimeout);

  const icons = { success: '✅', error: '❌', info: 'ℹ️' };
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.setAttribute('role', 'alert');
  toast.innerHTML = `<span>${icons[type] || ''}</span><span>${escHtml(message)}</span>`;
  document.body.appendChild(toast);

  toastTimeout = setTimeout(() => {
    toast.classList.add('hide');
    toast.addEventListener('animationend', () => toast.remove(), { once: true });
  }, 3500);
}

/* =====================================================
   Utility
   ===================================================== */
function escHtml(str) {
  return String(str).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
