/* ==========================================================================
   WeatherVision — frontend logic (vanilla JS, tanpa dependensi eksternal)
   ========================================================================== */
(function () {
  'use strict';

  const $ = (selector, root) => (root || document).querySelector(selector);
  const $$ = (selector, root) => Array.from((root || document).querySelectorAll(selector));

  const MAX_BYTES = 10 * 1024 * 1024;
  const ALLOWED_EXTENSIONS = ['jpg', 'jpeg', 'png', 'webp'];
  const PRETTY_ARCH = {
    custom_cnn: 'Custom CNN',
    resnet50: 'ResNet50',
    vgg16: 'VGG16',
    inceptionv3: 'InceptionV3',
    mobilenetv2: 'MobileNetV2',
  };
  const CLASS_TITLES = {
    dew: 'Embun',
    fogsmog: 'Kabut / Smog',
    frost: 'Embun Beku',
    glaze: 'Es Glasir',
    hail: 'Hujan Es',
    lightning: 'Petir',
    rain: 'Hujan',
    rainbow: 'Pelangi',
    rime: 'Embun Rime',
    sandstorm: 'Badai Pasir',
    snow: 'Salju',
  };
  const NUMERIC_SORT_KEYS = new Set([
    'input_size', 'epochs_run', 'fine_tuning_used', 'val_f1_macro', 'test_accuracy',
    'test_f1_macro', 'test_f1_weighted', 'test_loss', 'training_time_sec', 'model_size_mb',
  ]);

  const state = {
    view: 'predict',
    file: null,
    sample: null,
    previewUrl: null,
    requestSeq: 0,
    busy: false,
    hasResult: false,
    camData: null,
    metrics: null,
    metricsLoadingPromise: null,
    metricsSeq: 0,
    expFilter: 'all',
    sortKey: 'val_f1_macro',
    sortDir: 'desc',
    chartMetric: 'test_f1_macro',
    lastFocused: null,
  };

  /* ------------------------------------------------------------ helpers */
  function escapeHtml(value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, (ch) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    }[ch]));
  }

  function toNumber(value, fallback) {
    const num = Number(value);
    return Number.isFinite(num) ? num : (fallback === undefined ? NaN : fallback);
  }

  function fmtNum(value, digits) {
    const num = toNumber(value);
    if (!Number.isFinite(num)) return '—';
    return num.toLocaleString('id-ID', {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function fmtPct(value, digits) {
    const num = toNumber(value);
    if (!Number.isFinite(num)) return '—';
    return `${fmtNum(num, digits)}%`;
  }

  function fmtConfidence(value) {
    const num = toNumber(value);
    if (!Number.isFinite(num)) return '—';
    if (num >= 99.95) return '100%';
    if (num >= 9.95) return `${fmtNum(num, 1)}%`;
    if (num === 0) return '0%';
    if (num < 0.01) return '<0,01%';
    return `${fmtNum(num, 2)}%`;
  }

  function formatBytes(bytes) {
    const num = Number(bytes);
    if (!Number.isFinite(num) || num <= 0) return '0 KB';
    if (num < 1024) return `${num} B`;
    if (num < 1024 * 1024) return `${(num / 1024).toFixed(0)} KB`;
    return `${(num / (1024 * 1024)).toFixed(2)} MB`;
  }

  function prettyArch(arch) {
    return PRETTY_ARCH[arch] || String(arch || '—');
  }

  function prettyExperiment(row) {
    const arch = prettyArch(row.architecture);
    return row.augmentation === 'with_aug' ? `${arch} + Aug` : `${arch} · No-Aug`;
  }

  function prettyClass(label) {
    return CLASS_TITLES[label] || String(label || '—').replace(/^\w/, (c) => c.toUpperCase());
  }

  /* -------------------------------------------------------------- theme */
  function applyTheme(theme) {
    const resolved = theme === 'dark' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', resolved);
    const button = $('#theme-toggle');
    if (button) {
      button.setAttribute('aria-label', resolved === 'dark' ? 'Ganti ke tema terang' : 'Ganti ke tema gelap');
      button.setAttribute('title', resolved === 'dark' ? 'Ganti ke tema terang' : 'Ganti ke tema gelap');
    }
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute('content', resolved === 'dark' ? '#0d1628' : '#2563eb');
  }

  function toggleTheme() {
    const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem('weather-theme', next); } catch (e) { /* ignore */ }
    applyTheme(next);
  }

  /* --------------------------------------------------------------- tabs */
  function scrollToTop() {
    const reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    window.scrollTo({ top: 0, behavior: reduced ? 'auto' : 'smooth' });
  }

  function setView(view, options) {
    const opts = options || {};
    const target = view === 'analysis' ? 'analysis' : 'predict';
    state.view = target;

    $$('.view').forEach((panel) => {
      const active = panel.dataset.viewPanel === target;
      panel.classList.toggle('is-active', active);
      panel.hidden = !active;
    });
    $$('.tab-btn').forEach((button) => {
      const active = button.dataset.view === target;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-selected', String(active));
      button.tabIndex = active ? 0 : -1;
    });

    if (opts.updateHash !== false) {
      try {
        history.replaceState(null, '', target === 'analysis' ? '#analisis' : '#prediksi');
      } catch (e) { /* ignore */ }
    }
    if (target === 'analysis') loadMetrics();
    if (opts.scroll !== false) scrollToTop();
  }

  /* ---------------------------------------------------------------- lightbox */
  function openLightbox(src, caption) {
    if (!src) return;
    const box = $('#lightbox');
    const image = $('#lightbox-image');
    if (!box || !image) return;
    state.lastFocused = document.activeElement;
    image.src = src;
    image.alt = caption || 'Pratinjau gambar';
    $('#lightbox-caption').textContent = caption || '';
    box.hidden = false;
    box.classList.remove('hidden');
    document.body.style.overflow = 'hidden';
    const closeBtn = $('#lightbox-close');
    if (closeBtn) closeBtn.focus();
  }

  function closeLightbox() {
    const box = $('#lightbox');
    if (!box || box.hidden) return;
    box.hidden = true;
    box.classList.add('hidden');
    document.body.style.overflow = '';
    const image = $('#lightbox-image');
    if (image) image.removeAttribute('src');
    if (state.lastFocused && typeof state.lastFocused.focus === 'function') {
      state.lastFocused.focus();
    }
    state.lastFocused = null;
  }

  /* ----------------------------------------------------------- upload UX */
  function showUploadError(message) {
    const el = $('#upload-error');
    if (!el) return;
    el.textContent = message;
    el.classList.remove('hidden');
  }

  function hideUploadError() {
    const el = $('#upload-error');
    if (!el) return;
    el.classList.add('hidden');
    el.textContent = '';
  }

  function hasSelection() {
    return Boolean(state.file || state.sample);
  }

  function updatePredictButton() {
    const button = $('#predict-btn');
    if (!button) return;
    const label = $('.btn-label', button);
    button.disabled = state.busy || !hasSelection();
    button.classList.toggle('is-loading', state.busy);
    button.setAttribute('aria-busy', String(state.busy));
    if (label) {
      label.textContent = state.busy
        ? 'Menganalisis...'
        : (state.hasResult ? 'Analisis Ulang' : 'Analisis Gambar');
    }
  }

  function validateFile(file) {
    if (!file) return 'File tidak ditemukan. Silakan pilih gambar lain.';
    const name = String(file.name || '').toLowerCase();
    const extension = name.includes('.') ? name.split('.').pop() : '';
    if (!ALLOWED_EXTENSIONS.includes(extension)) {
      return 'Format file tidak didukung. Gunakan JPG, JPEG, PNG, atau WEBP.';
    }
    if (!file.size) return 'File gambar kosong. Silakan pilih gambar lain.';
    if (file.size > MAX_BYTES) return 'Ukuran file melebihi batas maksimal 10 MB.';
    return null;
  }

  function setPreview(payload) {
    const previewWrap = $('#preview-wrap');
    const dropzone = $('#dropzone');
    if (previewWrap) previewWrap.classList.remove('hidden');
    if (dropzone) dropzone.classList.add('hidden');
    const image = $('#preview-image');
    if (image) image.src = payload.src;
    const nameEl = $('#preview-name');
    if (nameEl) nameEl.textContent = payload.name;
    const subEl = $('#preview-sub');
    if (subEl) subEl.textContent = payload.sub;
    const sizeEl = $('#preview-size');
    if (sizeEl) sizeEl.textContent = payload.sizeLabel;
    hideUploadError();
    updatePredictButton();
  }

  function revokePreviewUrl() {
    if (state.previewUrl) {
      try { URL.revokeObjectURL(state.previewUrl); } catch (e) { /* ignore */ }
      state.previewUrl = null;
    }
  }

  function setResultState(name) {
    const mapping = {
      empty: '#result-empty',
      loading: '#result-loading',
      error: '#result-error',
      result: '#result-panel',
    };
    Object.entries(mapping).forEach(([key, selector]) => {
      const el = $(selector);
      if (el) el.classList.toggle('hidden', key !== name);
    });
  }

  function resetPreview() {
    revokePreviewUrl();
    state.file = null;
    state.sample = null;
    state.camData = null;
    state.hasResult = false;
    state.busy = false;
    state.requestSeq += 1;
    const image = $('#preview-image');
    if (image) image.removeAttribute('src');
    const wrap = $('#preview-wrap');
    if (wrap) wrap.classList.add('hidden');
    const dropzone = $('#dropzone');
    if (dropzone) dropzone.classList.remove('hidden');
    $$('.sample-chip').forEach((chip) => chip.classList.remove('is-active'));
    hideUploadError();
    setResultState('empty');
    updatePredictButton();
  }

  function handleFile(file) {
    if (!file) return;
    const error = validateFile(file);
    if (error) {
      showUploadError(error);
      return;
    }
    revokePreviewUrl();
    const url = URL.createObjectURL(file);
    state.previewUrl = url;
    state.file = file;
    state.sample = null;
    state.hasResult = false;
    $$('.sample-chip').forEach((chip) => chip.classList.remove('is-active'));
    setPreview({
      src: url,
      name: file.name || 'gambar',
      sub: `${file.type || 'Gambar'} · siap dianalisis`,
      sizeLabel: formatBytes(file.size),
    });
    runPrediction();
  }

  function selectSample(sample) {
    revokePreviewUrl();
    state.file = null;
    state.sample = sample.filename;
    state.hasResult = false;
    $$('.sample-chip').forEach((chip) => {
      chip.classList.toggle('is-active', chip.dataset.filename === sample.filename);
    });
    setPreview({
      src: sample.url,
      name: sample.filename,
      sub: `Contoh gambar · ${sample.title}`,
      sizeLabel: sample.label,
    });
    runPrediction();
  }

  async function loadSamples() {
    const grid = $('#sample-grid');
    if (!grid) return;
    try {
      const response = await fetch('/api/samples', { headers: { Accept: 'application/json' } });
      const data = await response.json().catch(() => null);
      if (!response.ok || !data || !Array.isArray(data.samples)) {
        throw new Error('Respons tidak valid');
      }
      grid.innerHTML = '';
      if (!data.samples.length) {
        grid.innerHTML = '<p class="sample-empty">Contoh gambar belum tersedia di server.</p>';
        return;
      }
      data.samples.forEach((sample) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'sample-chip';
        button.dataset.filename = sample.filename;
        button.dataset.label = sample.label;
        button.title = `Coba contoh: ${sample.title} (${sample.label})`;
        button.innerHTML =
          `<span class="sample-thumb"><img src="${escapeHtml(sample.url)}" alt="" loading="lazy"></span>` +
          `<span class="sample-label">${escapeHtml(sample.title)}</span>`;
        button.addEventListener('click', () => selectSample(sample));
        grid.appendChild(button);
      });
    } catch (error) {
      grid.innerHTML = '<p class="sample-empty">Gagal memuat contoh gambar. Unggah gambar secara manual.</p>';
    }
  }

  /* ------------------------------------------------------------ prediction */
  async function runPrediction() {
    if (!hasSelection()) return;
    const seq = ++state.requestSeq;
    state.busy = true;
    state.hasResult = false;
    updatePredictButton();
    hideUploadError();
    setResultState('loading');

    const form = new FormData();
    if (state.file) form.append('file', state.file, state.file.name || 'gambar.jpg');
    else form.append('sample', state.sample);

    const started = performance.now();
    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        body: form,
        headers: { Accept: 'application/json' },
      });
      let payload = null;
      try { payload = await response.json(); } catch (e) { payload = null; }
      if (!response.ok || !payload || payload.success === false) {
        const message = (payload && payload.error) || `Server mengembalikan status ${response.status}.`;
        throw new Error(message);
      }
      const elapsed = performance.now() - started;
      if (elapsed < 350) {
        await new Promise((resolve) => setTimeout(resolve, 350 - elapsed));
      }
      if (seq !== state.requestSeq) return;
      state.hasResult = true;
      renderResult(payload);
      setResultState('result');
    } catch (error) {
      if (seq !== state.requestSeq) return;
      state.hasResult = false;
      const text = $('#result-error-text');
      if (text) text.textContent = (error && error.message) || 'Terjadi kesalahan saat menghubungi server.';
      setResultState('error');
    } finally {
      if (seq === state.requestSeq) {
        state.busy = false;
        updatePredictButton();
      }
    }
  }

  function renderResult(data) {
    const prediction = data.prediction || {};
    const classInfo = data.class_info || {};
    const title = prediction.title || classInfo.title || prediction.label || '—';
    const label = prediction.label || '—';
    const confidence = Math.max(0, Math.min(100, toNumber(prediction.confidence, 0)));

    const titleEl = $('#prediction-title');
    if (titleEl) titleEl.textContent = title;
    const codeEl = $('#prediction-code');
    if (codeEl) codeEl.textContent = label;

    const ring = $('#confidence-ring');
    if (ring) {
      ring.style.setProperty('--value', String(confidence));
      ring.setAttribute('aria-label', `Tingkat keyakinan ${fmtConfidence(confidence)}`);
    }
    const confidenceValue = $('#confidence-value');
    if (confidenceValue) confidenceValue.textContent = fmtConfidence(confidence);

    const note = $('#prediction-note');
    if (note) {
      let noteText = 'Keyakinan rendah — periksa Top-3 prediksi';
      let noteClass = 'is-danger';
      if (confidence >= 80) {
        noteText = 'Keyakinan tinggi';
        noteClass = '';
      } else if (confidence >= 55) {
        noteText = 'Keyakinan sedang — periksa Top-3 prediksi';
        noteClass = 'is-warn';
      }
      note.textContent = noteText;
      note.classList.remove('is-warn', 'is-danger');
      if (noteClass) note.classList.add(noteClass);
    }

    const tagsEl = $('#prediction-tags');
    if (tagsEl) {
      tagsEl.innerHTML = '';
      const tags = Array.isArray(classInfo.tags) ? classInfo.tags : [];
      tags.forEach((tag) => {
        const span = document.createElement('span');
        span.className = 'tag';
        span.textContent = tag;
        tagsEl.appendChild(span);
      });
    }

    const descEl = $('#prediction-description');
    if (descEl) {
      descEl.textContent = data.description || classInfo.description || 'Deskripsi kelas belum tersedia.';
    }

    const gradcam = data.gradcam || {};
    const model = data.model || {};
    const layerName = gradcam.available ? (gradcam.layer || '—') : 'tidak tersedia';
    const metaEl = $('#prediction-meta');
    if (metaEl) {
      const inputSize = model.input_size || 224;
      metaEl.textContent =
        `Model ${model.experiment || 'resnet50_with_aug'} · input ${inputSize}×${inputSize} px` +
        ` · Grad-CAM ${layerName || '—'} · ${toNumber(data.elapsed_ms, 0)} ms`;
    }

    renderTop3(Array.isArray(data.top_k) ? data.top_k : []);
    renderGradcam(gradcam, title);
  }

  function renderTop3(items) {
    const list = $('#top3-list');
    if (!list) return;
    list.innerHTML = '';
    items.slice(0, 3).forEach((item, index) => {
      const confidence = Math.max(0, Math.min(100, toNumber(item.confidence, 0)));
      const visualWidth = confidence > 0 ? Math.max(confidence, 1.5) : 0;
      const li = document.createElement('li');
      li.className = `top3-item${index === 0 ? ' is-top' : ''}`;

      const head = document.createElement('div');
      head.className = 'top3-head';

      const name = document.createElement('span');
      name.className = 'top3-name';
      const rank = document.createElement('span');
      rank.className = 'top3-rank';
      rank.textContent = `#${index + 1}`;
      const strong = document.createElement('strong');
      strong.textContent = item.title || prettyClass(item.label);
      const code = document.createElement('code');
      code.textContent = item.label || '';
      name.append(rank, strong, code);

      const value = document.createElement('span');
      value.className = 'top3-value';
      value.textContent = fmtConfidence(confidence);

      head.append(name, value);

      const track = document.createElement('div');
      track.className = 'top3-track';
      track.title = `${item.title || item.label}: ${fmtConfidence(confidence)}`;
      const fill = document.createElement('div');
      fill.className = 'top3-fill';
      track.appendChild(fill);

      li.append(head, track);
      list.appendChild(li);

      requestAnimationFrame(() => requestAnimationFrame(() => {
        fill.style.width = `${visualWidth}%`;
      }));
    });
  }

  function renderGradcam(gradcam, title) {
    const grid = $('#gradcam-grid');
    const layerChip = $('#gradcam-layer');
    const unavailable = $('#gradcam-unavailable');
    const available = Boolean(
      gradcam && gradcam.available && gradcam.original && gradcam.heatmap && gradcam.overlay
    );
    if (available) {
      if (grid) grid.classList.remove('hidden');
      if (unavailable) unavailable.classList.add('hidden');
      if (layerChip) layerChip.textContent = gradcam.layer || 'conv5_block3_out';
      const original = $('#cam-original');
      const heatmap = $('#cam-heatmap');
      const overlay = $('#cam-overlay');
      if (original) { original.src = gradcam.original; original.alt = `Gambar asli: ${title}`; }
      if (heatmap) { heatmap.src = gradcam.heatmap; heatmap.alt = `Heatmap Grad-CAM untuk kelas ${title}`; }
      if (overlay) { overlay.src = gradcam.overlay; overlay.alt = `Overlay Grad-CAM untuk kelas ${title}`; }
      state.camData = {
        original: { src: gradcam.original, caption: `Gambar asli — ${title}` },
        heatmap: { src: gradcam.heatmap, caption: `Heatmap Grad-CAM — kelas ${title}` },
        overlay: { src: gradcam.overlay, caption: `Overlay Grad-CAM pada gambar asli — kelas ${title}` },
      };
    } else {
      if (grid) grid.classList.add('hidden');
      if (unavailable) {
        unavailable.textContent = (gradcam && gradcam.reason) || 'Grad-CAM tidak tersedia untuk prediksi ini.';
        unavailable.classList.remove('hidden');
      }
      if (layerChip) layerChip.textContent = 'tidak tersedia';
      state.camData = null;
    }
  }

  /* -------------------------------------------------------------- metrics */
  function showAnalysisState(name) {
    const map = {
      loading: '#analysis-loading',
      error: '#analysis-error',
      content: '#analysis-content',
    };
    Object.entries(map).forEach(([key, selector]) => {
      const el = $(selector);
      if (el) el.classList.toggle('hidden', key !== name);
    });
  }

  function loadMetrics(options) {
    const opts = options || {};
    if (state.metrics && !opts.force) {
      renderAnalysis(state.metrics);
      showAnalysisState('content');
      return Promise.resolve(state.metrics);
    }
    if (state.metricsLoadingPromise && !opts.force) {
      return state.metricsLoadingPromise;
    }

    const seq = ++state.metricsSeq;
    showAnalysisState('loading');
    const promise = (async () => {
      try {
        const response = await fetch('/api/metrics', { headers: { Accept: 'application/json' } });
        let payload = null;
        try { payload = await response.json(); } catch (e) { payload = null; }
        if (!response.ok || !payload || payload.success === false) {
          const message = (payload && payload.error) || `Server mengembalikan status ${response.status}.`;
          throw new Error(message);
        }
        if (seq !== state.metricsSeq) return null;
        state.metrics = payload;
        renderAnalysis(payload);
        showAnalysisState('content');
        return payload;
      } catch (error) {
        if (seq !== state.metricsSeq) return null;
        state.metrics = null;
        const text = $('#analysis-error-text');
        if (text) {
          text.textContent = `Tidak dapat memuat data analisis. ${(error && error.message) || 'Periksa koneksi ke server.'}`;
        }
        showAnalysisState('error');
        return null;
      } finally {
        if (seq === state.metricsSeq) state.metricsLoadingPromise = null;
      }
    })();
    state.metricsLoadingPromise = promise;
    return promise;
  }

  function renderAnalysis(data) {
    const best = data.best_model || {};
    const report = data.classification_report || {};
    const dataset = data.dataset_summary || {};
    const classNames = Array.isArray(data.class_names) ? data.class_names : [];

    /* hero stats */
    if (Number.isFinite(toNumber(best.test_accuracy))) {
      const el = $('#hero-accuracy');
      if (el) el.textContent = `${fmtNum(toNumber(best.test_accuracy) * 100, 2)}%`;
    }
    if (Number.isFinite(toNumber(best.test_f1_macro))) {
      const el = $('#hero-f1');
      if (el) el.textContent = `${fmtNum(toNumber(best.test_f1_macro) * 100, 2)}%`;
    }
    if (Number.isFinite(toNumber(dataset.total_valid))) {
      const el = $('#hero-dataset');
      if (el) el.textContent = toNumber(dataset.total_valid).toLocaleString('id-ID');
    }

    /* KPI */
    const kpiBest = $('#kpi-best');
    if (kpiBest) kpiBest.textContent = best.experiment ? prettyExperiment(best) : '—';
    const kpiBestSub = $('#kpi-best-sub');
    if (kpiBestSub) {
      kpiBestSub.textContent = best.experiment
        ? `${best.experiment} · dipilih via ${best.selected_on || 'val_f1_macro'}`
        : '—';
    }
    const kpiAccuracy = $('#kpi-accuracy');
    if (kpiAccuracy) {
      kpiAccuracy.textContent = Number.isFinite(toNumber(best.test_accuracy))
        ? fmtPct(toNumber(best.test_accuracy) * 100, 2)
        : '—';
    }
    const kpiAccuracySub = $('#kpi-accuracy-sub');
    if (kpiAccuracySub) {
      const testCount = dataset.split_counts && dataset.split_counts.test;
      kpiAccuracySub.textContent = testCount ? `${Number(testCount).toLocaleString('id-ID')} gambar test` : 'test set';
    }
    const kpiMacro = $('#kpi-macro-f1');
    if (kpiMacro) {
      kpiMacro.textContent = Number.isFinite(toNumber(best.test_f1_macro))
        ? fmtPct(toNumber(best.test_f1_macro) * 100, 2)
        : '—';
    }
    const kpiWeighted = $('#kpi-weighted-f1');
    if (kpiWeighted) {
      kpiWeighted.textContent = Number.isFinite(toNumber(best.test_f1_weighted))
        ? fmtPct(toNumber(best.test_f1_weighted) * 100, 2)
        : '—';
    }
    const kpiLoss = $('#kpi-loss');
    if (kpiLoss) kpiLoss.textContent = fmtNum(best.test_loss, 4);
    const kpiDataset = $('#kpi-dataset');
    if (kpiDataset) {
      kpiDataset.textContent = Number.isFinite(toNumber(dataset.total_valid))
        ? toNumber(dataset.total_valid).toLocaleString('id-ID')
        : '—';
    }
    const kpiDatasetSub = $('#kpi-dataset-sub');
    if (kpiDatasetSub) {
      kpiDatasetSub.textContent =
        `${dataset.num_classes || classNames.length || 11} kelas · split stratified 70/15/15`;
    }

    /* best model strip */
    const stripText = $('#best-strip-text');
    if (stripText) {
      const selectedOn = best.selected_on || 'val_f1_macro';
      const valF1 = Number.isFinite(toNumber(best.val_f1_macro)) ? fmtNum(best.val_f1_macro, 4) : '—';
      stripText.innerHTML =
        `Model <strong>${escapeHtml(best.experiment || '—')}</strong> dipilih berdasarkan ` +
        `<code>${escapeHtml(selectedOn)}</code> = <strong>${valF1}</strong> pada validation set — ` +
        'test set tetap menjadi evaluasi akhir yang jujur.';
    }
    const stripMeta = $('#best-strip-meta');
    if (stripMeta) {
      stripMeta.innerHTML = '';
      const items = [
        `Test Accuracy ${fmtPct(toNumber(best.test_accuracy) * 100, 2)}`,
        `Macro F1 ${fmtPct(toNumber(best.test_f1_macro) * 100, 2)}`,
        `${fmtNum(best.test_loss, 4)} loss`,
        `${fmtNum(best.model_size_mb, 2)} MB`,
        `${best.epochs_run || '—'} epoch`,
        `${fmtNum(toNumber(best.training_time_sec) / 60, 1)} menit training`,
      ];
      items.forEach((text) => {
        const span = document.createElement('span');
        span.className = 'strip-meta-item';
        span.textContent = text;
        stripMeta.appendChild(span);
      });
    }

    /* markdown analysis */
    const markdownEl = $('#analysis-markdown');
    if (markdownEl) markdownEl.innerHTML = renderMarkdown(data.analysis_markdown || '');

    renderExperimentsTable();
    renderComparisonChart(state.chartMetric);
    renderPerClassF1(report, classNames);
    renderConfusionMatrix(data.confusion_matrix || {});
    renderFigures(data.figures || []);
  }

  /* ---------------------------------------------------------- markdown->html */
  function renderMarkdown(markdown) {
    const lines = String(markdown || '').replace(/\r\n/g, '\n').split('\n');
    const html = [];
    let inList = false;
    let i = 0;

    const closeList = () => {
      if (inList) {
        html.push('</ul>');
        inList = false;
      }
    };
    const inline = (text) => escapeHtml(text)
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/`([^`]+)`/g, '<code>$1</code>');

    while (i < lines.length) {
      const rawLine = lines[i];
      const trimmed = rawLine.trim();
      if (!trimmed) {
        closeList();
        i += 1;
        continue;
      }

      const nextLine = i + 1 < lines.length ? lines[i + 1] : '';
      const isTableStart = trimmed.startsWith('|') && nextLine.includes('-') &&
        /^\s*\|?[\s:|-]+\|[\s:|-]*$/.test(nextLine);
      if (isTableStart) {
        closeList();
        const splitRow = (line) => line.trim()
          .replace(/^\|/, '')
          .replace(/\|$/, '')
          .split('|')
          .map((cell) => cell.trim());
        const headers = splitRow(trimmed);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().startsWith('|')) {
          rows.push(splitRow(lines[i].trim()));
          i += 1;
        }
        html.push('<div class="md-table-wrap"><table><thead><tr>');
        headers.forEach((header) => html.push(`<th>${inline(header)}</th>`));
        html.push('</tr></thead><tbody>');
        rows.forEach((row) => {
          html.push('<tr>');
          headers.forEach((header, index) => html.push(`<td>${inline(row[index] || '')}</td>`));
          html.push('</tr>');
        });
        html.push('</tbody></table></div>');
        continue;
      }

      if (/^#{1,6}\s+/.test(trimmed)) {
        closeList();
        const level = Math.min(trimmed.match(/^#+/)[0].length + 1, 6);
        const text = trimmed.replace(/^#{1,6}\s+/, '');
        html.push(`<h${level}>${inline(text)}</h${level}>`);
        i += 1;
        continue;
      }

      if (/^[-*]\s+/.test(trimmed)) {
        if (!inList) {
          html.push('<ul>');
          inList = true;
        }
        html.push(`<li>${inline(trimmed.replace(/^[-*]\s+/, ''))}</li>`);
        i += 1;
        continue;
      }

      if (/^\d+\.\s+/.test(trimmed) || /^>\s?/.test(trimmed)) {
        closeList();
        html.push(`<p>${inline(trimmed.replace(/^>\s?/, ''))}</p>`);
        i += 1;
        continue;
      }

      closeList();
      html.push(`<p>${inline(trimmed)}</p>`);
      i += 1;
    }
    closeList();
    return html.join('');
  }

  /* ------------------------------------------------------ experiments table */
  const EXP_COLUMNS = [
    {
      key: '_rank', label: '#', sortable: false, className: 'rank-cell',
      render: (row) => String(getRank(row)),
    },
    {
      key: 'experiment', label: 'Eksperimen', sortable: true, className: 'text-left',
      render: (row) => (
        `<div class="exp-name"><strong>${escapeHtml(prettyExperiment(row))}` +
        `${row.is_best ? ' <span class="best-badge">Terbaik</span>' : ''}</strong>` +
        `<small>${escapeHtml(row.experiment)}</small></div>`
      ),
    },
    {
      key: 'augmentation', label: 'Augmentasi', sortable: true, className: 'text-left',
      render: (row) => (
        `<span class="pill ${row.augmentation === 'with_aug' ? 'pill-withaug' : 'pill-noaug'}">` +
        `${escapeHtml(row.augmentation)}</span>`
      ),
    },
    {
      key: 'input_size', label: 'Input', sortable: true,
      render: (row) => `${escapeHtml(row.input_size)}×${escapeHtml(row.input_size)}`,
    },
    {
      key: 'epochs_run', label: 'Epoch', sortable: true,
      render: (row) => escapeHtml(row.epochs_run),
    },
    {
      key: 'fine_tuning_used', label: 'Fine-tune', sortable: true,
      render: (row) => (
        `<span class="pill ${row.fine_tuning_used ? 'pill-yes' : 'pill-no'}">` +
        `${row.fine_tuning_used ? 'Ya' : 'Tidak'}</span>`
      ),
    },
    {
      key: 'val_f1_macro', label: 'Val Macro F1', sortable: true,
      render: (row) => fmtNum(row.val_f1_macro, 4),
      cellClass: (row) => (row.is_best ? 'metric-strong' : ''),
    },
    {
      key: 'test_accuracy', label: 'Test Acc', sortable: true,
      render: (row) => fmtNum(row.test_accuracy, 4),
      cellClass: (row) => (row.is_best ? 'metric-strong' : ''),
    },
    {
      key: 'test_f1_macro', label: 'Test Macro F1', sortable: true,
      render: (row) => fmtNum(row.test_f1_macro, 4),
      cellClass: (row) => (row.is_best ? 'metric-strong metric-best' : ''),
    },
    {
      key: 'test_f1_weighted', label: 'Weighted F1', sortable: true,
      render: (row) => fmtNum(row.test_f1_weighted, 4),
      cellClass: (row) => (row.is_best ? 'metric-strong' : ''),
    },
    {
      key: 'test_loss', label: 'Test Loss', sortable: true,
      render: (row) => fmtNum(row.test_loss, 4),
    },
    {
      key: 'training_time_sec', label: 'Waktu (s)', sortable: true,
      render: (row) => fmtNum(row.training_time_sec, 1),
    },
    {
      key: 'model_size_mb', label: 'Ukuran (MB)', sortable: true,
      render: (row) => fmtNum(row.model_size_mb, 2),
    },
  ];

  function getRank(row) {
    const rows = state.metrics && Array.isArray(state.metrics.experiments) ? state.metrics.experiments : [];
    const index = rows.findIndex((item) => item.experiment === row.experiment);
    return index >= 0 ? index + 1 : '—';
  }

  function getFilteredSortedExperiments() {
    const rows = state.metrics && Array.isArray(state.metrics.experiments) ? state.metrics.experiments : [];
    const filtered = state.expFilter === 'all'
      ? rows.slice()
      : rows.filter((row) => row.augmentation === state.expFilter);
    const key = state.sortKey;
    const direction = state.sortDir === 'asc' ? 1 : -1;
    filtered.sort((a, b) => {
      const valueA = a[key];
      const valueB = b[key];
      if (NUMERIC_SORT_KEYS.has(key)) {
        return ((toNumber(valueA, 0) - toNumber(valueB, 0)) * direction);
      }
      return String(valueA).localeCompare(String(valueB)) * direction;
    });
    return filtered;
  }

  function setExperimentSort(key) {
    if (state.sortKey === key) {
      state.sortDir = state.sortDir === 'asc' ? 'desc' : 'asc';
    } else {
      state.sortKey = key;
      state.sortDir = NUMERIC_SORT_KEYS.has(key) ? 'desc' : 'asc';
    }
    renderExperimentsTable();
  }

  function renderExperimentsTable() {
    const thead = $('#experiments-thead');
    const tbody = $('#experiments-tbody');
    if (!thead || !tbody) return;

    thead.innerHTML = '';
    const headRow = document.createElement('tr');
    EXP_COLUMNS.forEach((column) => {
      const th = document.createElement('th');
      th.className = `${column.className || ''}${column.sortable ? ' sortable' : ''}`.trim();
      th.scope = 'col';
      if (column.className && column.className.includes('text-left')) th.classList.add('text-left');
      const isActive = state.sortKey === column.key;
      if (column.sortable) {
        th.dataset.key = column.key;
        th.tabIndex = 0;
        th.setAttribute('title', 'Klik untuk mengurutkan');
        th.setAttribute('aria-sort', isActive
          ? (state.sortDir === 'asc' ? 'ascending' : 'descending')
          : 'none');
      }
      th.textContent = column.label;
      if (column.sortable) {
        const indicator = document.createElement('span');
        indicator.className = 'sort-indicator';
        indicator.textContent = isActive ? (state.sortDir === 'asc' ? '▲' : '▼') : '↕';
        th.appendChild(indicator);
        th.addEventListener('click', () => setExperimentSort(column.key));
        th.addEventListener('keydown', (event) => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            setExperimentSort(column.key);
          }
        });
      }
      headRow.appendChild(th);
    });
    thead.appendChild(headRow);

    const rows = getFilteredSortedExperiments();
    tbody.innerHTML = '';
    rows.forEach((row) => {
      const tr = document.createElement('tr');
      if (row.is_best) tr.classList.add('is-best');
      EXP_COLUMNS.forEach((column) => {
        const td = document.createElement('td');
        const cls = [column.className || '', column.cellClass ? column.cellClass(row) : '']
          .filter(Boolean).join(' ');
        if (cls) td.className = cls;
        if (column.key === '_rank') td.textContent = column.render(row);
        else td.innerHTML = column.render(row);
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });

    const countEl = $('#experiments-count');
    if (countEl) {
      const total = state.metrics && Array.isArray(state.metrics.experiments)
        ? state.metrics.experiments.length : rows.length;
      const activeColumn = EXP_COLUMNS.find((column) => column.key === state.sortKey);
      const sortLabel = activeColumn ? activeColumn.label : state.sortKey;
      countEl.textContent =
        `Menampilkan ${rows.length} dari ${total} eksperimen · diurutkan berdasarkan ` +
        `${sortLabel} (${state.sortDir === 'asc' ? 'naik' : 'turun'}).`;
    }
  }

  /* ------------------------------------------------------ comparison chart */
  function renderComparisonChart(metric) {
    const container = $('#aug-comparison-chart');
    const insightEl = $('#aug-insight');
    if (!container) return;
    const rows = state.metrics && Array.isArray(state.metrics.experiments) ? state.metrics.experiments : [];
    const archs = ['custom_cnn', 'resnet50', 'vgg16', 'inceptionv3', 'mobilenetv2'];
    const byKey = {};
    rows.forEach((row) => { byKey[`${row.architecture}_${row.augmentation}`] = row; });

    const W = 720;
    const H = 336;
    const margin = { top: 28, right: 14, bottom: 56, left: 46 };
    const plotW = W - margin.left - margin.right;
    const plotH = H - margin.top - margin.bottom;
    const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1];
    const metricLabel = metric === 'test_accuracy' ? 'Accuracy' : 'Macro F1';

    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Grafik perbandingan no_aug dan with_aug berdasarkan ${metricLabel}">`;
    ticks.forEach((tick) => {
      const y = margin.top + plotH - tick * plotH;
      svg += `<line class="${tick === 0 ? 'chart-axis-line' : 'chart-grid-line'}" x1="${margin.left}" y1="${y}" x2="${W - margin.right}" y2="${y}"/>`;
      svg += `<text class="chart-axis-text" x="${margin.left - 9}" y="${y + 3.5}" text-anchor="end">${fmtNum(tick, 1)}</text>`;
    });

    const groupW = plotW / archs.length;
    const barW = 30;
    const barGap = 8;

    archs.forEach((arch, index) => {
      const centerX = margin.left + groupW * index + groupW / 2;
      const noAug = toNumber(byKey[`${arch}_no_aug`] && byKey[`${arch}_no_aug`][metric], 0);
      const withAug = toNumber(byKey[`${arch}_with_aug`] && byKey[`${arch}_with_aug`][metric], 0);
      const startX = centerX - (barW * 2 + barGap) / 2;
      const bars = [
        { value: noAug, cls: 'bar-noaug', aug: 'no_aug', offset: 0 },
        { value: withAug, cls: 'bar-withaug', aug: 'with_aug', offset: 1 },
      ];
      bars.forEach((bar) => {
        const value = Math.max(0, Math.min(1, Number.isFinite(bar.value) ? bar.value : 0));
        const height = Math.max(value * plotH, 1);
        const x = startX + bar.offset * (barW + barGap);
        const y = margin.top + plotH - height;
        svg += `<g><title>${escapeHtml(prettyArch(arch))} (${bar.aug}) — ${metricLabel}: ${fmtNum(bar.value, 4)}</title>` +
          `<rect class="${bar.cls}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW}" height="${height.toFixed(1)}" rx="5"/>` +
          `<text class="chart-bar-value" x="${(x + barW / 2).toFixed(1)}" y="${(y - 6).toFixed(1)}" text-anchor="middle">${fmtNum(bar.value, 3)}</text></g>`;
      });
      svg += `<text class="chart-bar-label" x="${centerX.toFixed(1)}" y="${margin.top + plotH + 23}" text-anchor="middle">${escapeHtml(prettyArch(arch))}</text>`;
    });
    svg += '</svg>';
    container.innerHTML = svg;

    let improved = 0;
    let best = { arch: null, value: -1 };
    archs.forEach((arch) => {
      const noAug = toNumber(byKey[`${arch}_no_aug`] && byKey[`${arch}_no_aug`][metric], 0);
      const withAug = toNumber(byKey[`${arch}_with_aug`] && byKey[`${arch}_with_aug`][metric], 0);
      if (withAug > noAug) improved += 1;
      if (withAug > best.value) best = { arch, value: withAug };
    });
    const resnetNo = toNumber(byKey.resnet50_no_aug && byKey.resnet50_no_aug[metric], 0);
    const resnetWith = toNumber(byKey.resnet50_with_aug && byKey.resnet50_with_aug[metric], 0);
    const resnetDelta = (resnetWith - resnetNo) * 100;

    if (insightEl) {
      const bestText = best.arch
        ? `<strong>${escapeHtml(prettyArch(best.arch))} + Aug</strong> (${fmtNum(best.value, 4)})`
        : '—';
      insightEl.innerHTML =
        `Augmentasi meningkatkan ${metricLabel} pada <strong>${improved} dari ${archs.length}</strong> arsitektur. ` +
        `Nilai terbaik: ${bestText}. ResNet50 ${resnetDelta >= 0 ? 'naik' : 'turun'} ` +
        `<strong>${resnetDelta >= 0 ? '+' : ''}${fmtNum(resnetDelta, 2)} poin persen</strong> dibanding no_aug.`;
    }
  }

  /* ------------------------------------------------------ per-class F1 bars */
  function renderPerClassF1(report, classNames) {
    const container = $('#per-class-f1');
    const insightEl = $('#f1-insight');
    if (!container) return;
    const names = Array.isArray(classNames) && classNames.length
      ? classNames
      : Object.keys(report).filter((key) => report[key] && typeof report[key] === 'object' && 'f1-score' in report[key]);
    const entries = names
      .map((label) => ({ label, data: report[label] }))
      .filter((entry) => entry.data && Number.isFinite(toNumber(entry.data['f1-score'])));
    entries.sort((a, b) => toNumber(b.data['f1-score']) - toNumber(a.data['f1-score']));

    container.innerHTML = '';
    entries.forEach((entry) => {
      const f1 = toNumber(entry.data['f1-score']);
      const precision = toNumber(entry.data.precision);
      const recall = toNumber(entry.data.recall);
      const support = toNumber(entry.data.support);
      const cls = f1 >= 0.9 ? 'good' : (f1 >= 0.8 ? 'mid' : 'low');
      const title = prettyClass(entry.label);

      const row = document.createElement('div');
      row.className = 'f1-row';
      row.title =
        `${title} (${entry.label}) — Precision ${fmtNum(precision, 3)} · ` +
        `Recall ${fmtNum(recall, 3)} · Support ${Number.isFinite(support) ? support : '—'}`;
      row.innerHTML =
        `<div class="f1-name"><strong>${escapeHtml(title)}</strong><code>${escapeHtml(entry.label)}</code></div>` +
        `<div class="f1-track"><div class="f1-fill ${cls}"></div></div>` +
        `<div class="f1-value">${fmtNum(f1, 3)}</div>`;
      container.appendChild(row);
      const fill = $('.f1-fill', row);
      requestAnimationFrame(() => requestAnimationFrame(() => {
        fill.style.width = `${Math.max(0, Math.min(100, f1 * 100))}%`;
      }));
    });

    if (insightEl) {
      if (!entries.length) {
        insightEl.textContent = 'Data F1 per kelas tidak tersedia.';
      } else {
        const easiest = entries[0];
        const hardest = entries[entries.length - 1];
        insightEl.innerHTML =
          `Termudah: <strong>${escapeHtml(prettyClass(easiest.label))}</strong> ` +
          `(F1 ${fmtNum(easiest.data['f1-score'], 3)}) · Tersulit: ` +
          `<strong>${escapeHtml(prettyClass(hardest.label))}</strong> ` +
          `(F1 ${fmtNum(hardest.data['f1-score'], 3)}, recall ${fmtNum(hardest.data.recall, 3)}).`;
      }
    }
  }

  /* ------------------------------------------------------- confusion matrix */
  function renderConfusionMatrix(confusion) {
    const wrap = $('#confusion-matrix-wrap');
    const errorsEl = $('#top-errors');
    if (!wrap) return;
    const labels = Array.isArray(confusion.labels) ? confusion.labels : [];
    const matrix = Array.isArray(confusion.matrix) ? confusion.matrix : [];
    if (!labels.length || !matrix.length) {
      wrap.innerHTML = '<p class="gallery-empty">Data confusion matrix tidak tersedia.</p>';
      if (errorsEl) errorsEl.innerHTML = '';
      return;
    }

    let maxOffDiagonal = 1;
    labels.forEach((_, i) => {
      labels.forEach((__, j) => {
        if (i !== j) {
          const value = toNumber(matrix[i] && matrix[i][j], 0);
          if (value > maxOffDiagonal) maxOffDiagonal = value;
        }
      });
    });

    const table = document.createElement('table');
    table.className = 'cm-table';

    const thead = document.createElement('thead');
    const headerRow = document.createElement('tr');
    const corner = document.createElement('th');
    corner.className = 'cm-corner';
    corner.textContent = 'Aktual ↓ / Prediksi →';
    headerRow.appendChild(corner);
    labels.forEach((label) => {
      const th = document.createElement('th');
      th.scope = 'col';
      th.textContent = label;
      headerRow.appendChild(th);
    });
    thead.appendChild(headerRow);
    table.appendChild(thead);

    const tbody = document.createElement('tbody');
    labels.forEach((actual, i) => {
      const row = matrix[i] || [];
      const rowTotal = row.reduce((sum, value) => sum + toNumber(value, 0), 0) || 0;
      const tr = document.createElement('tr');
      const rowHead = document.createElement('th');
      rowHead.scope = 'row';
      rowHead.className = 'cm-row-head';
      rowHead.textContent = actual;
      tr.appendChild(rowHead);

      labels.forEach((predicted, j) => {
        const value = toNumber(row[j], 0);
        const td = document.createElement('td');
        td.textContent = String(value);
        const percent = rowTotal ? fmtNum((value / rowTotal) * 100, 1) : '0,0';
        td.title = `Aktual: ${actual} → Prediksi: ${predicted}: ${value} gambar (${percent}% dari ${rowTotal})`;
        if (value === 0) {
          td.className = 'cm-zero';
        } else if (i === j) {
          const ratio = value / Math.max(1, rowTotal);
          const alpha = 0.18 + 0.68 * ratio;
          td.style.backgroundColor = `rgba(37, 99, 235, ${alpha.toFixed(3)})`;
          td.style.color = alpha > 0.5 ? '#ffffff' : 'var(--text)';
        } else {
          const ratio = value / maxOffDiagonal;
          const alpha = 0.16 + 0.72 * ratio;
          td.style.backgroundColor = `rgba(220, 38, 38, ${alpha.toFixed(3)})`;
          td.style.color = alpha > 0.5 ? '#ffffff' : 'var(--text)';
        }
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);

    wrap.innerHTML = '';
    wrap.appendChild(table);

    if (errorsEl) {
      errorsEl.innerHTML = '';
      const errors = Array.isArray(confusion.top_errors) ? confusion.top_errors : [];
      if (!errors.length) {
        errorsEl.innerHTML = '<span class="muted small">Tidak ada kesalahan prediksi.</span>';
      } else {
        errors.forEach((error) => {
          const chip = document.createElement('span');
          chip.className = 'error-chip';
          chip.innerHTML =
            `${escapeHtml(error.actual)} → ${escapeHtml(error.predicted)} ` +
            `<span class="count">${escapeHtml(error.count)}×</span>`;
          errorsEl.appendChild(chip);
        });
      }
    }
  }

  /* --------------------------------------------------------------- gallery */
  function renderFigures(figures) {
    const container = $('#figures-gallery');
    if (!container) return;
    container.innerHTML = '';
    const available = (Array.isArray(figures) ? figures : []).filter((figure) => figure.available !== false);
    if (!available.length) {
      container.innerHTML = '<p class="gallery-empty">Belum ada grafik di artifacts/figures.</p>';
      return;
    }
    available.forEach((figure) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'figure-card';
      button.title = 'Klik untuk memperbesar';
      button.innerHTML =
        `<span class="figure-thumb"><img src="${escapeHtml(figure.url)}" alt="${escapeHtml(figure.title)}" loading="lazy"></span>` +
        `<span class="figure-caption"><strong>${escapeHtml(figure.title)}</strong>` +
        `<small>${escapeHtml(figure.description)}</small></span>`;
      const img = $('img', button);
      if (img) {
        img.addEventListener('error', () => {
          button.remove();
          if (!container.querySelector('.figure-card')) {
            container.innerHTML = '<p class="gallery-empty">Grafik tidak dapat dimuat dari server.</p>';
          }
        });
      }
      button.addEventListener('click', () => {
        openLightbox(figure.url, `${figure.title} — ${figure.description}`);
      });
      container.appendChild(button);
    });
  }

  /* ---------------------------------------------------------------- init */
  function initUpload() {
    const uploadArea = $('#upload-area');
    const dropzone = $('#dropzone');
    const fileInput = $('#file-input');
    if (!uploadArea || !dropzone || !fileInput) return;

    dropzone.addEventListener('click', (event) => {
      if (event.target === fileInput) return;
      fileInput.click();
    });
    dropzone.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener('change', () => {
      const files = fileInput.files;
      if (files && files.length) handleFile(files[0]);
      fileInput.value = '';
    });

    ['dragenter', 'dragover'].forEach((eventName) => {
      uploadArea.addEventListener(eventName, (event) => {
        event.preventDefault();
        event.stopPropagation();
        uploadArea.classList.add('is-dragover');
      });
    });
    ['dragleave', 'dragend'].forEach((eventName) => {
      uploadArea.addEventListener(eventName, (event) => {
        if (eventName === 'dragleave' && uploadArea.contains(event.relatedTarget)) return;
        uploadArea.classList.remove('is-dragover');
      });
    });
    uploadArea.addEventListener('drop', (event) => {
      event.preventDefault();
      event.stopPropagation();
      uploadArea.classList.remove('is-dragover');
      const files = event.dataTransfer && event.dataTransfer.files;
      if (files && files.length) handleFile(files[0]);
    });
    ['dragover', 'drop'].forEach((eventName) => {
      window.addEventListener(eventName, (event) => {
        const target = event.target;
        if (target && typeof target.closest === 'function' && target.closest('#upload-area')) return;
        event.preventDefault();
      });
    });

    const btnChange = $('#btn-change');
    if (btnChange) btnChange.addEventListener('click', () => fileInput.click());
    const btnRemove = $('#btn-remove');
    if (btnRemove) btnRemove.addEventListener('click', resetPreview);
    const predictBtn = $('#predict-btn');
    if (predictBtn) predictBtn.addEventListener('click', runPrediction);
    const retryBtn = $('#retry-btn');
    if (retryBtn) retryBtn.addEventListener('click', runPrediction);
  }

  function initTabs() {
    $$('.tab-btn').forEach((button) => {
      button.addEventListener('click', () => setView(button.dataset.view));
      button.addEventListener('keydown', (event) => {
        if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') return;
        event.preventDefault();
        const tabs = $$('.tab-btn');
        const currentIndex = tabs.indexOf(button);
        const nextIndex = (currentIndex + (event.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length;
        tabs[nextIndex].focus();
        setView(tabs[nextIndex].dataset.view);
      });
    });
    const brand = $('#brand-home');
    if (brand) {
      brand.addEventListener('click', (event) => {
        event.preventDefault();
        setView('predict');
      });
    }
    window.addEventListener('hashchange', () => {
      const target = (location.hash === '#analisis' || location.hash === '#analysis') ? 'analysis' : 'predict';
      if (target !== state.view) setView(target, { updateHash: false });
    });
  }

  function initMetricsControls() {
    const filter = $('#experiment-filter');
    if (filter) {
      filter.addEventListener('click', (event) => {
        const button = event.target.closest ? event.target.closest('.seg-btn') : null;
        if (!button) return;
        state.expFilter = button.dataset.filter || 'all';
        $$('.seg-btn', filter).forEach((btn) => btn.classList.toggle('is-active', btn === button));
        renderExperimentsTable();
      });
    }
    const metricSwitch = $('#metric-switch');
    if (metricSwitch) {
      metricSwitch.addEventListener('click', (event) => {
        const button = event.target.closest ? event.target.closest('.seg-btn') : null;
        if (!button) return;
        state.chartMetric = button.dataset.metric || 'test_f1_macro';
        $$('.seg-btn', metricSwitch).forEach((btn) => btn.classList.toggle('is-active', btn === button));
        renderComparisonChart(state.chartMetric);
      });
    }
    const refreshBtn = $('#metrics-refresh');
    if (refreshBtn) refreshBtn.addEventListener('click', () => loadMetrics({ force: true }));
    const retryBtn = $('#analysis-retry-btn');
    if (retryBtn) retryBtn.addEventListener('click', () => loadMetrics({ force: true }));
  }

  function initLightbox() {
    const closeBtn = $('#lightbox-close');
    if (closeBtn) closeBtn.addEventListener('click', closeLightbox);
    const box = $('#lightbox');
    if (box) {
      box.addEventListener('click', (event) => {
        if (event.target === box) closeLightbox();
      });
    }
    $$('.cam-button').forEach((button) => {
      button.addEventListener('click', () => {
        const key = button.dataset.cam;
        const entry = state.camData && state.camData[key];
        if (entry) openLightbox(entry.src, entry.caption);
      });
    });
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') closeLightbox();
    });
  }

  function initPaste() {
    document.addEventListener('paste', (event) => {
      if (state.view !== 'predict') return;
      const clipboard = event.clipboardData;
      if (!clipboard || !clipboard.items) return;
      const items = Array.from(clipboard.items);
      const imageItem = items.find((item) => item.kind === 'file' && String(item.type).startsWith('image/'));
      if (!imageItem) return;
      event.preventDefault();
      const pasted = imageItem.getAsFile();
      if (!pasted) return;
      let file = pasted;
      const hasAllowedName = /\.(jpe?g|png|webp)$/i.test(pasted.name || '');
      if (!hasAllowedName) {
        const subtype = String(pasted.type || 'image/png').split('/')[1] || 'png';
        const extension = subtype === 'jpeg' ? 'jpg' : subtype.replace(/[^a-z0-9]/gi, '') || 'png';
        try {
          file = new File([pasted], `tempel-${Date.now()}.${extension}`, { type: pasted.type || 'image/png' });
        } catch (e) {
          file = pasted;
        }
      }
      handleFile(file);
    });
  }

  function init() {
    applyTheme(document.documentElement.getAttribute('data-theme') || 'light');
    const themeToggle = $('#theme-toggle');
    if (themeToggle) themeToggle.addEventListener('click', toggleTheme);

    initTabs();
    initUpload();
    initLightbox();
    initMetricsControls();
    initPaste();

    const initialView = (location.hash === '#analisis' || location.hash === '#analysis') ? 'analysis' : 'predict';
    setView(initialView, { updateHash: false, scroll: false });

    loadSamples();
    loadMetrics(); // prefetch metrik untuk hero & dashboard
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
