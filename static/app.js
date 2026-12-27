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
  const MODE_DESCRIPTIONS = {
    single:
      'Jalankan satu arsitektur dengan skenario augmentasi pilihanmu. Hasil menampilkan Top-3 ' +
      'prediksi, deskripsi kelas, dan visualisasi Grad-CAM.',
    side:
      'Bandingkan dua konfigurasi model pada gambar yang sama. Setiap kartu menampilkan ' +
      'prediksi, confidence, Top-3, waktu inferensi, Grad-CAM, dan konsensusnya.',
    all:
      'Jalankan seluruh model terpilih secara berurutan. Hasil menampilkan tabel perbandingan ' +
      'lengkap, model terbaik, dan konsensus prediksi antar model.',
  };
  const NUMERIC_SORT_KEYS = new Set([
    'input_size', 'epochs_run', 'fine_tuning_used', 'val_f1_macro', 'test_accuracy',
    'test_f1_macro', 'test_f1_weighted', 'test_loss', 'training_time_sec', 'model_size_mb',
  ]);
  const WEATHER_CLASSES = [
    'dew', 'fogsmog', 'frost', 'glaze', 'hail', 'lightning',
    'rain', 'rainbow', 'rime', 'sandstorm', 'snow',
  ];
  const WEATHER_META = {
    dew: { icon: '💧', temp: '19°', label: 'Dew', wind: '6 km/h', hum: '88 %', fx: 'dew' },
    fogsmog: { icon: '🌫️', temp: '21°', label: 'Fogsmog', wind: '4 km/h', hum: '92 %', fx: 'fog' },
    frost: { icon: '🧊', temp: '2°', label: 'Frost', wind: '11 km/h', hum: '65 %', fx: 'snow' },
    glaze: { icon: '✨', temp: '0°', label: 'Glaze', wind: '14 km/h', hum: '78 %', fx: 'dew' },
    hail: { icon: '🌨️', temp: '8°', label: 'Hail', wind: '28 km/h', hum: '82 %', fx: 'hail' },
    lightning: { icon: '⚡', temp: '22°', label: 'Lightning', wind: '35 km/h', hum: '90 %', fx: 'rain' },
    rain: { icon: '🌧️', temp: '23°', label: 'Rain', wind: '22 km/h', hum: '94 %', fx: 'rain' },
    rainbow: { icon: '🌈', temp: '26°', label: 'Rainbow', wind: '12 km/h', hum: '68 %', fx: 'none' },
    rime: { icon: '🌬️', temp: '-2°', label: 'Rime', wind: '18 km/h', hum: '74 %', fx: 'snow' },
    sandstorm: { icon: '🏜️', temp: '38°', label: 'Sandstorm', wind: '44 km/h', hum: '18 %', fx: 'sand' },
    snow: { icon: '❄️', temp: '-1°', label: 'Snow', wind: '10 km/h', hum: '80 %', fx: 'snow' },
  };
  const THEME_STORAGE_KEY = 'weatherTheme';
  const LEGACY_THEME_KEY = 'weather-theme';
  const WEATHER_STORAGE_KEY = 'lastWeatherCondition';
  const REFERENCE_STORAGE_KEY = 'weatherReferenceModel';
  const REFERENCE_PRIORITY = ['resnet50_with_aug', 'resnet50_no_aug'];
  const DEFAULT_WEATHER = 'rainbow';
  const DEFAULT_REFERENCE = REFERENCE_PRIORITY[0];
  const EXPERIMENT_PATTERN = /^(custom_cnn|resnet50|vgg16|inceptionv3|mobilenetv2)_(no|with)_aug$/;

  const state = {
    page: 'landing',
    catalog: null,
    catalogError: false,
    catalogPromise: null,
    mode: 'single',
    theme: 'light',
    weather: DEFAULT_WEATHER,
    referenceExperiment: DEFAULT_REFERENCE,
    currentFx: 'none',
    particles: [],
    fxFrame: null,
    fxResizeBound: false,
    clockTimer: null,
    file: null,
    sample: null,
    previewUrl: null,
    requestSeq: 0,
    busy: false,
    hasResult: false,
    loadingTimer: null,
    loadingStarted: 0,
    camData: {},
    lastFocused: null,
    metrics: null,
    metricsLoadingPromise: null,
    metricsSeq: 0,
    expFilter: 'all',
    sortKey: 'val_f1_macro',
    sortDir: 'desc',
    chartMetric: 'test_f1_macro',
  };

  function escapeHtml(value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, (ch) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    }[ch]));
  }

  function toNumber(value, fallback) {
    const num = Number(value);
    return Number.isFinite(num) ? num : (fallback === undefined ? NaN : fallback);
  }

  function clamp(value, min, max) {
    return Math.max(min, Math.min(max, value));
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

  function readStorage(key) {
    try {
      return localStorage.getItem(key);
    } catch (error) {
      return null;
    }
  }

  function writeStorage(key, value) {
    try {
      localStorage.setItem(key, value);
      return true;
    } catch (error) {
      return false;
    }
  }

  function updateClockAndGreeting() {
    const now = new Date();
    const hours = String(now.getHours()).padStart(2, '0');
    const minutes = String(now.getMinutes()).padStart(2, '0');
    const clock = $('#clockDisplay');
    if (clock) clock.textContent = `${hours}:${minutes}`;
    const dateEl = $('#dateDisplay');
    if (dateEl) {
      dateEl.textContent = now.toLocaleDateString('id-ID', {
        weekday: 'long', day: 'numeric', month: 'long', year: 'numeric',
      });
    }
    const heroDate = $('#heroDate');
    if (heroDate) {
      heroDate.textContent = now.toLocaleDateString('id-ID', {
        weekday: 'long', day: 'numeric', month: 'long',
      });
    }
    const greeting = $('#greetingDisplay');
    if (greeting) {
      const hour = now.getHours();
      let words = 'Selamat malam';
      if (hour >= 4 && hour < 11) words = 'Selamat pagi';
      else if (hour >= 11 && hour < 15) words = 'Selamat siang';
      else if (hour >= 15 && hour < 18) words = 'Selamat sore';
      const icon = state.theme === 'dark' ? '🌙' : '☀️';
      greeting.textContent = `${icon} ${words}!`;
    }
  }

  function setTheme(mode, persist) {
    const resolved = mode === 'dark' ? 'dark' : 'light';
    state.theme = resolved;
    document.documentElement.setAttribute('data-theme', resolved);
    if (document.body) document.body.setAttribute('data-theme', resolved);
    $$('.theme-btn').forEach((button) => {
      const active = button.dataset.themeValue === resolved;
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    $$('.settings-theme-btn').forEach((btn) => {
      const isActive = btn.dataset.settingsTheme === resolved;
      btn.classList.toggle('is-active', isActive);
      btn.setAttribute('aria-pressed', isActive ? 'true' : 'false');
    });
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute('content', resolved === 'dark' ? '#0d1628' : '#2563eb');
    if (persist) {
      writeStorage(THEME_STORAGE_KEY, resolved);
      try { localStorage.removeItem(LEGACY_THEME_KEY); } catch (error) {}
    }
    updateClockAndGreeting();
    return resolved;
  }

  function initTheme() {
    let saved = readStorage(THEME_STORAGE_KEY);
    if (saved !== 'dark' && saved !== 'light') {
      const legacy = readStorage(LEGACY_THEME_KEY);
      if (legacy === 'dark' || legacy === 'light') {
        saved = legacy;
        writeStorage(THEME_STORAGE_KEY, legacy);
      }
    }
    if (saved !== 'dark' && saved !== 'light') {
      saved = document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
    }
    try { localStorage.removeItem(LEGACY_THEME_KEY); } catch (error) {}
    setTheme(saved, false);
    const lightBtn = $('#btnLight');
    if (lightBtn) lightBtn.addEventListener('click', () => setTheme('light', true));
    const darkBtn = $('#btnDark');
    if (darkBtn) darkBtn.addEventListener('click', () => setTheme('dark', true));
    if (state.clockTimer) clearInterval(state.clockTimer);
    state.clockTimer = setInterval(updateClockAndGreeting, 1000);
  }

  function isWeatherClass(name) {
    return Boolean(name && Object.prototype.hasOwnProperty.call(WEATHER_META, name));
  }

  function prefersReducedMotion() {
    return Boolean(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  }

  function initStars() {
    const layer = $('#starsLayer');
    if (!layer || layer.childElementCount) return;
    const fragment = document.createDocumentFragment();
    for (let i = 0; i < 65; i += 1) {
      const star = document.createElement('span');
      star.className = 'star';
      const size = Math.random() * 2.6 + 1;
      star.style.width = `${size}px`;
      star.style.height = `${size}px`;
      star.style.top = `${Math.random() * 75}%`;
      star.style.left = `${Math.random() * 100}%`;
      star.style.setProperty('--dur', `${(Math.random() * 3 + 2).toFixed(1)}s`);
      star.style.animationDelay = `${(Math.random() * 4).toFixed(1)}s`;
      fragment.appendChild(star);
    }
    layer.appendChild(fragment);
  }

  function clearFxCanvas() {
    const canvas = $('#fxCanvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  function resizeFxCanvas() {
    const canvas = $('#fxCanvas');
    if (!canvas) return;
    canvas.width = Math.max(1, window.innerWidth);
    canvas.height = Math.max(1, window.innerHeight);
  }

  function drawFx() {
    state.fxFrame = null;
    const canvas = $('#fxCanvas');
    if (!canvas || !state.particles.length || prefersReducedMotion()) {
      clearFxCanvas();
      return;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const width = canvas.width;
    const height = canvas.height;
    ctx.clearRect(0, 0, width, height);
    state.particles.forEach((particle) => {
      particle.x += particle.vx;
      particle.y += particle.vy;
      const margin = state.currentFx === 'fog' ? 40 : 10;
      if (particle.y > height + margin) {
        particle.y = -margin;
        particle.x = Math.random() * width;
      } else if (particle.y < -margin) {
        particle.y = height + margin;
        particle.x = Math.random() * width;
      }
      if (particle.x > width + margin) particle.x = -margin;
      else if (particle.x < -margin) particle.x = width + margin;

      ctx.beginPath();
      if (state.currentFx === 'rain') {
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.45)';
        ctx.lineWidth = 1.5;
        ctx.moveTo(particle.x, particle.y);
        ctx.lineTo(particle.x + particle.vx * 1.2, particle.y + 14);
        ctx.stroke();
      } else if (state.currentFx === 'sand') {
        ctx.fillStyle = 'rgba(180, 120, 50, 0.35)';
        ctx.arc(particle.x, particle.y, particle.s * 0.8, 0, Math.PI * 2);
        ctx.fill();
      } else if (state.currentFx === 'dew') {
        ctx.fillStyle = 'rgba(255, 255, 255, 0.55)';
        ctx.arc(particle.x, particle.y, particle.s * 1.1, 0, Math.PI * 2);
        ctx.fill();
      } else if (state.currentFx === 'fog') {
        ctx.fillStyle = 'rgba(255, 255, 255, 0.09)';
        ctx.arc(particle.x, particle.y, particle.s * 7, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.fillStyle = 'rgba(255, 255, 255, 0.78)';
        ctx.arc(particle.x, particle.y, particle.s, 0, Math.PI * 2);
        ctx.fill();
      }
    });
    state.fxFrame = requestAnimationFrame(drawFx);
  }

  function startFxLoop() {
    if (state.fxFrame !== null || !state.particles.length || prefersReducedMotion()) return;
    state.fxFrame = requestAnimationFrame(drawFx);
  }

  function spawnParticles(fx) {
    const canvas = $('#fxCanvas');
    const normalized = fx || 'none';
    state.currentFx = normalized;
    state.particles = [];
    if (!canvas || normalized === 'none' || prefersReducedMotion()) {
      clearFxCanvas();
      return;
    }
    const width = canvas.width || window.innerWidth;
    const height = canvas.height || window.innerHeight;
    let count = 48;
    if (normalized === 'rain') count = 90;
    else if (normalized === 'sand') count = 75;
    else if (normalized === 'fog') count = 28;
    for (let i = 0; i < count; i += 1) {
      let vx = (Math.random() - 0.5) * 0.8;
      let vy = Math.random() * 1.5 + 0.5;
      if (normalized === 'sand') {
        vx = Math.random() * 6 + 3;
        vy = (Math.random() - 0.2) * 1.5;
      } else if (normalized === 'rain') {
        vx = -1.5;
        vy = Math.random() * 10 + 10;
      } else if (normalized === 'hail') {
        vy = Math.random() * 8 + 6;
      } else if (normalized === 'fog') {
        vx = (Math.random() - 0.5) * 0.5;
        vy = (Math.random() - 0.5) * 0.25;
      }
      state.particles.push({
        x: Math.random() * width,
        y: Math.random() * height,
        s: Math.random() * 3 + 1.5,
        vx,
        vy,
      });
    }
    startFxLoop();
  }

  function initFxCanvas() {
    if (!$('#fxCanvas')) return;
    resizeFxCanvas();
    if (state.fxResizeBound) return;
    state.fxResizeBound = true;
    window.addEventListener('resize', () => {
      resizeFxCanvas();
      spawnParticles(state.currentFx);
    });
  }

  function setWeatherCondition(name, options) {
    const key = isWeatherClass(name) ? name : DEFAULT_WEATHER;
    const meta = WEATHER_META[key];
    state.weather = key;
    if (document.body) document.body.setAttribute('data-weather', key);
    const iconEl = $('#heroIcon');
    if (iconEl) iconEl.textContent = meta.icon;
    const tempEl = $('#heroTemp');
    if (tempEl) tempEl.textContent = meta.temp;
    const condEl = $('#heroCond');
    if (condEl) condEl.textContent = meta.label;
    const windEl = $('#heroWind');
    if (windEl) windEl.textContent = `Wind | ${meta.wind}`;
    const humEl = $('#heroHum');
    if (humEl) humEl.textContent = `Hum | ${meta.hum}`;
    const contextIcon = $('#weather-context-icon');
    if (contextIcon) contextIcon.textContent = meta.icon;
    const contextLabel = $('#weather-context-label');
    if (contextLabel) contextLabel.textContent = meta.label;
    spawnParticles(meta.fx);
    if (!options || options.persist !== false) writeStorage(WEATHER_STORAGE_KEY, key);
    return key;
  }

  function initWeather() {
    let stored = readStorage(WEATHER_STORAGE_KEY);
    if (!isWeatherClass(stored)) {
      stored = WEATHER_CLASSES[Math.floor(Math.random() * WEATHER_CLASSES.length)];
    }
    setWeatherCondition(stored, { persist: true });
  }

  function randomWeatherExcluding(current) {
    const candidates = WEATHER_CLASSES.filter((name) => name !== current);
    const pool = candidates.length ? candidates : WEATHER_CLASSES.slice();
    return pool[Math.floor(Math.random() * pool.length)];
  }

  function resetWeatherBackground() {
    const nextWeather = randomWeatherExcluding(state.weather);
    setReferenceExperiment(defaultReferenceModel(), { persist: true });
    setWeatherCondition(nextWeather, { persist: true });
  }

  function openLightbox(src, caption) {
    if (!src) return;
    const box = $('#lightbox');
    const image = $('#lightbox-image');
    if (!box || !image) return;
    state.lastFocused = document.activeElement;
    image.src = src;
    image.alt = caption || 'Pratinjau gambar';
    const captionEl = $('#lightbox-caption');
    if (captionEl) captionEl.textContent = caption || '';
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

  function initLightbox() {
    const closeBtn = $('#lightbox-close');
    if (closeBtn) closeBtn.addEventListener('click', closeLightbox);
    const box = $('#lightbox');
    if (box) {
      box.addEventListener('click', (event) => {
        if (event.target === box) closeLightbox();
      });
    }
    document.addEventListener('click', (event) => {
      const target = event.target;
      const customBtn = target && typeof target.closest === 'function' ? target.closest('[data-lightbox-src]') : null;
      if (customBtn) {
        event.preventDefault();
        openLightbox(customBtn.dataset.lightboxSrc, customBtn.dataset.lightboxCaption || '');
        return;
      }
      const button = target && typeof target.closest === 'function' ? target.closest('.cam-button') : null;
      if (!button) return;
      const key = button.dataset.cam;
      const entry = key && state.camData[key];
      if (!entry) return;
      event.preventDefault();
      openLightbox(entry.src, entry.caption);
    });
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') closeLightbox();
    });
  }

  function experimentKey(arch, useAug) {
    return `${arch}_${useAug ? 'with_aug' : 'no_aug'}`;
  }

  function findModelOption(arch, useAug) {
    if (!state.catalog || !Array.isArray(state.catalog.models)) return null;
    const key = experimentKey(arch, useAug);
    return state.catalog.models.find((model) => model.experiment === key) || null;
  }

  function findArchitecture(arch) {
    if (!state.catalog || !Array.isArray(state.catalog.architectures)) return null;
    return state.catalog.architectures.find((item) => item.id === arch) || null;
  }

  function displayNameFor(arch, useAug) {
    const option = findModelOption(arch, useAug);
    if (option && option.display_name) return option.display_name;
    const architecture = findArchitecture(arch);
    const name = architecture && architecture.name ? architecture.name : prettyArch(arch);
    return useAug ? `${name} + Aug` : `${name} · No-Aug`;
  }

  function architectureName(arch) {
    const architecture = findArchitecture(arch);
    if (architecture && architecture.name) return architecture.name;
    return prettyArch(arch);
  }

  function findModelByExperiment(experiment) {
    if (!state.catalog || !Array.isArray(state.catalog.models)) return null;
    return state.catalog.models.find((model) => model.experiment === experiment) || null;
  }

  function parseExperiment(experiment) {
    const match = EXPERIMENT_PATTERN.exec(String(experiment || ''));
    if (!match) return null;
    return { arch: match[1], useAug: match[2] === 'with' };
  }

  function isValidExperiment(experiment) {
    return Boolean(parseExperiment(experiment));
  }

  function displayNameForExperiment(experiment) {
    const option = findModelByExperiment(experiment);
    if (option && option.display_name) return option.display_name;
    const parsed = parseExperiment(experiment);
    if (!parsed) return String(experiment || '—');
    return displayNameFor(parsed.arch, parsed.useAug);
  }

  function referenceScore(option) {
    if (!option) return -Infinity;
    const val = toNumber(option.val_f1_macro);
    if (Number.isFinite(val)) return val;
    const test = toNumber(option.test_f1_macro);
    return Number.isFinite(test) ? test : -Infinity;
  }

  function bestScoringExperiment(models) {
    let best = null;
    let bestScore = -Infinity;
    (Array.isArray(models) ? models : []).forEach((model) => {
      if (!model || model.available === false) return;
      const score = referenceScore(model);
      if (score > bestScore) {
        best = model;
        bestScore = score;
      }
    });
    return best ? best.experiment : null;
  }

  function defaultReferenceModel() {
    if (state.catalog && Array.isArray(state.catalog.models)) {
      for (const experiment of REFERENCE_PRIORITY) {
        const option = findModelByExperiment(experiment);
        if (option && option.available !== false) return experiment;
      }
      const best = bestScoringExperiment(state.catalog.models);
      if (best) return best;
    }
    return DEFAULT_REFERENCE;
  }

  function renderReferenceModel() {
    const experiment = state.referenceExperiment;
    const option = findModelByExperiment(experiment);
    const nameEl = $('#reference-model-name');
    if (nameEl) nameEl.textContent = option && option.display_name
      ? option.display_name
      : displayNameForExperiment(experiment);
    const metaEl = $('#reference-model-meta');
    if (metaEl) {
      let meta = 'Model latar aktif';
      if (option) {
        const val = toNumber(option.val_f1_macro);
        const test = toNumber(option.test_f1_macro);
        if (Number.isFinite(val)) meta = `Val F1 ${fmtNum(val, 4)}`;
        else if (Number.isFinite(test)) meta = `Test F1 ${fmtNum(test, 4)}`;
      } else if (experiment === DEFAULT_REFERENCE) {
        meta = 'Val F1 0,9069';
      }
      metaEl.textContent = meta;
      metaEl.title = experiment;
    }
    const badgeEl = $('#reference-model-score');
    if (badgeEl) {
      const priorityIndex = REFERENCE_PRIORITY.indexOf(experiment);
      badgeEl.textContent = priorityIndex >= 0 ? `Prioritas ${priorityIndex + 1}` : 'Skor Tertinggi';
    }
    const contextModel = $('#weather-context-model');
    if (contextModel) {
      contextModel.textContent = option && option.display_name
        ? option.display_name
        : displayNameForExperiment(experiment);
    }
  }

  function setReferenceExperiment(experiment, options) {
    let resolved = isValidExperiment(experiment) ? experiment : defaultReferenceModel();
    if (state.catalog) {
      const option = findModelByExperiment(resolved);
      if (!option || option.available === false) resolved = defaultReferenceModel();
    }
    state.referenceExperiment = resolved;
    if (options && options.persist) writeStorage(REFERENCE_STORAGE_KEY, resolved);
    renderReferenceModel();
    return resolved;
  }

  function syncReferenceWithCatalog() {
    if (!state.catalog) {
      renderReferenceModel();
      return;
    }
    const option = findModelByExperiment(state.referenceExperiment);
    if (!option || option.available === false) {
      state.referenceExperiment = defaultReferenceModel();
      writeStorage(REFERENCE_STORAGE_KEY, state.referenceExperiment);
    }
    renderReferenceModel();
  }

  function initReference() {
    const stored = readStorage(REFERENCE_STORAGE_KEY);
    state.referenceExperiment = isValidExperiment(stored) ? stored : DEFAULT_REFERENCE;
    if (state.referenceExperiment !== stored) {
      writeStorage(REFERENCE_STORAGE_KEY, state.referenceExperiment);
    }
    renderReferenceModel();
  }

  function resultSuccess(result) {
    return Boolean(
      result && result.success !== false && result.prediction && result.prediction.label
    );
  }

  function experimentForResult(result) {
    if (!result) return '';
    const meta = result.model || {};
    if (result.experiment) return result.experiment;
    if (meta.experiment) return meta.experiment;
    const arch = result.architecture || meta.architecture || '';
    const useAug = result.use_aug !== undefined ? Boolean(result.use_aug) : Boolean(meta.use_aug);
    return arch ? experimentKey(arch, useAug) : '';
  }

  function pickReferenceResult(results) {
    const successful = (Array.isArray(results) ? results : [])
      .filter(resultSuccess)
      .map((result) => {
        const experiment = experimentForResult(result);
        return { result, experiment, option: findModelByExperiment(experiment) };
      })
      .filter((entry) => entry.experiment);
    if (!successful.length) return null;
    for (const experiment of REFERENCE_PRIORITY) {
      const preferred = successful.find((entry) => entry.experiment === experiment);
      if (preferred) return preferred;
    }
    let best = successful[0];
    let bestScore = referenceScore(best.option);
    for (let i = 1; i < successful.length; i += 1) {
      const candidate = successful[i];
      const score = referenceScore(candidate.option);
      if (score > bestScore) {
        best = candidate;
        bestScore = score;
      }
    }
    return best;
  }

  function updateBackgroundFromPrediction(payload) {
    const results = payload && Array.isArray(payload.results) ? payload.results : [payload];
    const reference = pickReferenceResult(results);
    if (!reference) return;
    setReferenceExperiment(reference.experiment, { persist: true });
    const prediction = reference.result.prediction || {};
    if (isWeatherClass(prediction.label)) {
      setWeatherCondition(prediction.label, { persist: true });
    }
  }

  function isConfigAvailable(arch, useAug) {
    if (!state.catalog) return true;
    const option = findModelOption(arch, useAug);
    return Boolean(option && option.available);
  }

  function applyCatalogAvailability() {
    if (!state.catalog) return;
    $$('.all-model-check').forEach((input) => {
      const option = state.catalog.models && state.catalog.models.find(
        (model) => model.experiment === input.value
      );
      if (!option) return;
      const available = Boolean(option.available);
      input.dataset.available = available ? 'true' : 'false';
      if (!available) input.checked = false;
      const label = input.closest ? input.closest('.check-pill') : null;
      if (label) label.classList.toggle('is-unavailable', !available);
    });
  }

  function applyLandingAvailability() {
    if (!state.catalog || !Array.isArray(state.catalog.architectures)) return;
    state.catalog.architectures.forEach((arch) => {
      const statusEl = document.querySelector(`[data-arch-status="${arch.id}"]`);
      if (!statusEl) return;
      const total = toNumber(arch.total_count, 2);
      const available = toNumber(arch.available_count, 0);
      statusEl.textContent = `${available}/${total} tersedia`;
      statusEl.classList.remove('chip-success', 'chip-warning', 'chip-danger');
      if (available === total && total > 0) statusEl.classList.add('chip-success');
      else if (available === 0) statusEl.classList.add('chip-danger');
      else statusEl.classList.add('chip-warning');
    });
  }

  function applyCatalogUpdates() {
    if (!state.catalog) return;
    applyCatalogAvailability();
    applyLandingAvailability();
    syncReferenceWithCatalog();
    refreshPredictConfig();
  }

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

  function revokePreviewUrl() {
    if (state.previewUrl) {
      try { URL.revokeObjectURL(state.previewUrl); } catch (error) {}
      state.previewUrl = null;
    }
  }

  function stopLoadingTimer() {
    if (state.loadingTimer) {
      clearInterval(state.loadingTimer);
      state.loadingTimer = null;
    }
  }

  function startLoadingTimer() {
    stopLoadingTimer();
    state.loadingStarted = performance.now();
    const elapsedEl = $('#loading-elapsed');
    if (elapsedEl) elapsedEl.textContent = '0 dtk';
    state.loadingTimer = setInterval(() => {
      const seconds = (performance.now() - state.loadingStarted) / 1000;
      const target = $('#loading-elapsed');
      if (target) target.textContent = `${fmtNum(seconds, seconds < 10 ? 1 : 0)} dtk`;
    }, 100);
  }

  function setLoadingCopy(mode, configs) {
    const titleEl = $('#loading-title');
    const textEl = $('#loading-text');
    let title = 'Menganalisis gambar...';
    let text = 'Menjalankan inferensi model dan menyiapkan hasil prediksi.';
    if (mode === 'side' && configs.length === 2) {
      title = 'Membandingkan dua model...';
      text =
        `Menjalankan ${displayNameFor(configs[0].arch, configs[0].useAug)} dan ` +
        `${displayNameFor(configs[1].arch, configs[1].useAug)} secara berurutan, lalu menyusun konsensus.`;
    } else if (mode === 'all') {
      title = `Menjalankan ${configs.length} model...`;
      text = `Memproses ${configs.length} model terpilih secara berurutan dan menghitung konsensus prediksi.`;
    } else if (configs.length === 1) {
      text = `Menjalankan inferensi ${displayNameFor(configs[0].arch, configs[0].useAug)} dan menyiapkan Grad-CAM.`;
    }
    if (titleEl) titleEl.textContent = title;
    if (textEl) textEl.textContent = text;
  }

  function clearCurrentResult() {
    if (state.busy) return;
    state.requestSeq += 1;
    state.hasResult = false;
    state.camData = {};
    const panel = $('#result-panel');
    if (panel) panel.innerHTML = '';
    setResultState('empty');
    stopLoadingTimer();
  }

  function validateFile(file) {
    if (!file) return 'File tidak ditemukan. Silakan pilih gambar lain.';
    const name = String(file.name || '').toLowerCase();
    const extension = name.includes('.') ? name.split('.').pop() : '';
    if (!ALLOWED_EXTENSIONS.includes(extension)) {
      return 'Format file tidak didukung. Gunakan gambar JPG, JPEG, PNG, atau WEBP.';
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
    if (image) {
      image.src = payload.src;
      image.alt = `Pratinjau gambar ${payload.name}`;
    }
    const nameEl = $('#preview-name');
    if (nameEl) nameEl.textContent = payload.name;
    const subEl = $('#preview-sub');
    if (subEl) subEl.textContent = payload.sub;
    const sizeEl = $('#preview-size');
    if (sizeEl) sizeEl.textContent = payload.sizeLabel;
    hideUploadError();
  }

  function resetPreview() {
    if (state.busy) return;
    revokePreviewUrl();
    state.file = null;
    state.sample = null;
    const image = $('#preview-image');
    if (image) image.removeAttribute('src');
    const wrap = $('#preview-wrap');
    if (wrap) wrap.classList.add('hidden');
    const dropzone = $('#dropzone');
    if (dropzone) dropzone.classList.remove('hidden');
    $$('.sample-chip').forEach((chip) => {
      chip.classList.remove('is-active');
      chip.setAttribute('aria-pressed', 'false');
    });
    hideUploadError();
    clearCurrentResult();
    refreshPredictConfig();
  }

  function handleFile(file) {
    if (!file || state.busy) return;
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
    $$('.sample-chip').forEach((chip) => {
      chip.classList.remove('is-active');
      chip.setAttribute('aria-pressed', 'false');
    });
    clearCurrentResult();
    setPreview({
      src: url,
      name: file.name || 'gambar',
      sub: `${file.type || 'Gambar'} · siap dianalisis`,
      sizeLabel: formatBytes(file.size),
    });
    refreshPredictConfig();
  }

  function selectSample(sample) {
    if (!sample || state.busy) return;
    revokePreviewUrl();
    state.file = null;
    state.sample = sample.filename;
    $$('.sample-chip').forEach((chip) => {
      const active = chip.dataset.filename === sample.filename;
      chip.classList.toggle('is-active', active);
      chip.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    clearCurrentResult();
    setPreview({
      src: sample.url,
      name: sample.filename,
      sub: `Contoh gambar · ${sample.title}`,
      sizeLabel: sample.label || 'contoh',
    });
    refreshPredictConfig();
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
        button.setAttribute('aria-pressed', 'false');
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

  function getSingleConfig() {
    return {
      arch: ($('#single-arch') && $('#single-arch').value) || 'resnet50',
      useAug: Boolean($('#single-aug') && $('#single-aug').checked),
    };
  }

  function getSideConfig() {
    return [
      {
        arch: ($('#side-a-select') && $('#side-a-select').value) || 'resnet50',
        useAug: Boolean($('#side-a-aug') && $('#side-a-aug').checked),
      },
      {
        arch: ($('#side-b-select') && $('#side-b-select').value) || 'vgg16',
        useAug: Boolean($('#side-b-aug') && $('#side-b-aug').checked),
      },
    ];
  }

  function scenarioFilterEnabled(scenario) {
    if (scenario === 'no_aug') {
      const filter = $('#all-filter-no-aug');
      return filter ? filter.checked : true;
    }
    const filter = $('#all-filter-with-aug');
    return filter ? filter.checked : true;
  }

  function getSelectedAllConfigs() {
    const configs = [];
    $$('.all-model-check').forEach((input) => {
      const scenario = input.dataset.scenario || (input.dataset.useAug === 'true' ? 'with_aug' : 'no_aug');
      const available = input.dataset.available !== 'false';
      if (!input.checked || !available || !scenarioFilterEnabled(scenario)) return;
      configs.push({
        arch: input.dataset.arch || input.value.replace(/_(no|with)_aug$/, ''),
        useAug: input.dataset.useAug === 'true',
      });
    });
    return configs;
  }

  function evaluateConfig() {
    if (state.mode === 'single') {
      const config = getSingleConfig();
      const available = isConfigAvailable(config.arch, config.useAug);
      const display = displayNameFor(config.arch, config.useAug);
      return {
        valid: available,
        summary: `Single Model · ${display}`,
        note: available
          ? null
          : `Model ${display} (${experimentKey(config.arch, config.useAug)}) tidak tersedia di server. Pilih konfigurasi lain.`,
        severity: 'error',
      };
    }

    if (state.mode === 'side') {
      const [configA, configB] = getSideConfig();
      const availableA = isConfigAvailable(configA.arch, configA.useAug);
      const availableB = isConfigAvailable(configB.arch, configB.useAug);
      const displayA = displayNameFor(configA.arch, configA.useAug);
      const displayB = displayNameFor(configB.arch, configB.useAug);
      const same = configA.arch === configB.arch && configA.useAug === configB.useAug;
      let valid = true;
      let note = null;
      let severity = 'warning';
      if (same) {
        valid = false;
        note = 'Model A dan Model B memakai konfigurasi yang sama. Pilih arsitektur atau skenario augmentasi yang berbeda.';
      } else if (!availableA) {
        valid = false;
        severity = 'error';
        note = `Model A (${displayA}) tidak tersedia di server. Pilih konfigurasi lain.`;
      } else if (!availableB) {
        valid = false;
        severity = 'error';
        note = `Model B (${displayB}) tidak tersedia di server. Pilih konfigurasi lain.`;
      }
      return { valid, summary: 'Side-by-Side · 2 Model', note, severity };
    }

    const configs = getSelectedAllConfigs();
    return {
      valid: configs.length > 0,
      summary: `Compare All · ${configs.length} Model`,
      note: configs.length
        ? null
        : 'Pilih minimal satu model yang tersedia dan aktifkan filter skenarionya sebelum menjalankan Compare All.',
      severity: 'warning',
    };
  }

  function updateAvailabilityNote(selector, config) {
    const el = $(selector);
    if (!el) return;
    const available = isConfigAvailable(config.arch, config.useAug);
    const display = displayNameFor(config.arch, config.useAug);
    const option = findModelOption(config.arch, config.useAug);
    el.className = `availability-note ${available ? 'is-ok' : 'is-error'}`;
    if (available) {
      el.textContent = option && option.filename
        ? `${display} tersedia (${option.filename})`
        : `${display} tersedia`;
    } else {
      el.textContent = `${display} (${experimentKey(config.arch, config.useAug)}) tidak tersedia di server.`;
    }
  }

  function setNote(element, text, severity) {
    if (!element) return;
    element.classList.remove('is-warning', 'is-error');
    if (!text) {
      element.classList.add('hidden');
      element.textContent = '';
      return;
    }
    element.textContent = text;
    element.classList.add(severity === 'error' ? 'is-error' : 'is-warning');
    element.classList.remove('hidden');
  }

  function refreshPredictConfig() {
    if (state.page !== 'predict') return;

    $$('.mode-btn').forEach((button) => {
      button.disabled = state.busy;
      const active = button.dataset.mode === state.mode;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-selected', active ? 'true' : 'false');
      button.tabIndex = active ? 0 : -1;
    });
    $$('[data-mode-panel]').forEach((panel) => {
      const active = panel.dataset.modePanel === state.mode;
      panel.classList.toggle('hidden', !active);
      panel.hidden = !active;
    });

    const modeDesc = $('#mode-desc');
    if (modeDesc) modeDesc.textContent = MODE_DESCRIPTIONS[state.mode] || '';

    ['#single-arch', '#side-a-select', '#side-b-select'].forEach((selector) => {
      const el = $(selector);
      if (el) el.disabled = state.busy;
    });
    ['#single-aug', '#side-a-aug', '#side-b-aug', '#all-filter-no-aug', '#all-filter-with-aug',
      '#btn-change', '#btn-remove'].forEach((selector) => {
      const el = $(selector);
      if (el) el.disabled = state.busy;
    });

    const filterNoAug = $('#all-filter-no-aug');
    const filterWithAug = $('#all-filter-with-aug');
    const filterNo = filterNoAug ? filterNoAug.checked : true;
    const filterWith = filterWithAug ? filterWithAug.checked : true;

    let selectedCount = 0;
    const allChecks = $$('.all-model-check');
    allChecks.forEach((input) => {
      const scenario = input.dataset.scenario || (input.dataset.useAug === 'true' ? 'with_aug' : 'no_aug');
      const filterOn = scenario === 'with_aug' ? filterWith : filterNo;
      const available = input.dataset.available !== 'false';
      const eligible = filterOn && available;
      if (eligible && input.checked) selectedCount += 1;
      input.disabled = state.busy || !eligible;
      const label = input.closest ? input.closest('.check-pill') : null;
      if (label) label.classList.toggle('is-unavailable', !eligible);
    });

    const selectedEl = $('#all-selected-count');
    if (selectedEl) {
      selectedEl.textContent = `${selectedCount}/${allChecks.length} model dipilih`;
    }

    updateAvailabilityNote('#single-availability', getSingleConfig());
    const [sideA, sideB] = getSideConfig();
    updateAvailabilityNote('#side-a-availability', sideA);
    updateAvailabilityNote('#side-b-availability', sideB);

    const evaluation = evaluateConfig();
    const summaryEl = $('#config-summary');
    if (summaryEl) summaryEl.textContent = evaluation.summary;

    const noteEl = $('#config-note');
    let noteText = evaluation.note;
    let noteSeverity = evaluation.severity;
    if (!noteText && state.catalogError) {
      noteText = 'Katalog model gagal dimuat. Ketersediaan model akan diperiksa saat analisis dijalankan.';
      noteSeverity = 'warning';
    }
    setNote(noteEl, noteText, noteSeverity);

    const button = $('#predict-btn');
    if (button) {
      button.disabled = state.busy || !hasSelection() || !evaluation.valid;
      button.classList.toggle('is-loading', state.busy);
      button.setAttribute('aria-busy', state.busy ? 'true' : 'false');
      const label = $('.btn-label', button);
      if (label) {
        label.textContent = state.busy
          ? 'Menganalisis...'
          : (state.hasResult ? 'Analisis Ulang' : 'Analisis Gambar');
      }
    }
  }

  function setBusy(busy) {
    state.busy = Boolean(busy);
    refreshPredictConfig();
  }

  function setMode(mode) {
    if (state.busy || !MODE_DESCRIPTIONS[mode] || state.mode === mode) return;
    state.mode = mode;
    clearCurrentResult();
    refreshPredictConfig();
  }

  function loadModelCatalog() {
    if (state.catalog) return Promise.resolve(state.catalog);
    if (state.catalogPromise) return state.catalogPromise;
    state.catalogPromise = (async () => {
      try {
        const response = await fetch('/api/models', { headers: { Accept: 'application/json' } });
        const data = await response.json().catch(() => null);
        if (
          !response.ok || !data || data.success === false ||
          !Array.isArray(data.architectures) || !Array.isArray(data.models)
        ) {
          throw new Error((data && data.error) || 'Katalog model tidak valid.');
        }
        state.catalog = data;
        state.catalogError = false;
        applyCatalogUpdates();
        return state.catalog;
      } catch (error) {
        state.catalogError = true;
        refreshPredictConfig();
        return null;
      } finally {
        state.catalogPromise = null;
      }
    })();
    return state.catalogPromise;
  }

  function friendlyError(error) {
    const message = String((error && error.message) || '').trim();
    if (!message || /failed to fetch|networkerror|load failed/i.test(message)) {
      return 'Tidak dapat terhubung ke server. Periksa koneksi lalu coba lagi.';
    }
    return message;
  }

  function prepareGradcam(gradcam, title, prefix) {
    const available = Boolean(
      gradcam && gradcam.available && gradcam.original && gradcam.heatmap && gradcam.overlay
    );
    if (!available) {
      return {
        available: false,
        layer: (gradcam && gradcam.layer) || 'tidak tersedia',
        figures: '',
        reason: (gradcam && gradcam.reason) || 'Grad-CAM tidak tersedia untuk prediksi ini.',
      };
    }
    const specs = [
      {
        kind: 'original',
        src: gradcam.original,
        caption: 'Gambar asli',
        zoomLabel: 'Perbesar gambar asli',
        imgAlt: `Gambar asli — ${title}`,
        captionFull: `Gambar asli — ${title}`,
      },
      {
        kind: 'heatmap',
        src: gradcam.heatmap,
        caption: 'Heatmap',
        zoomLabel: 'Perbesar heatmap Grad-CAM',
        imgAlt: `Heatmap Grad-CAM — ${title}`,
        captionFull: `Heatmap Grad-CAM — ${title}`,
      },
      {
        kind: 'overlay',
        src: gradcam.overlay,
        caption: 'Overlay',
        zoomLabel: 'Perbesar overlay Grad-CAM',
        imgAlt: `Overlay Grad-CAM — ${title}`,
        captionFull: `Overlay Grad-CAM pada gambar asli — ${title}`,
      },
    ];
    const figures = specs.map((spec) => {
      const key = `${prefix}-${spec.kind}`;
      state.camData[key] = { src: spec.src, caption: spec.captionFull };
      return (
        '<figure class="cam-figure">' +
          `<button class="cam-button" type="button" data-cam="${escapeHtml(key)}" aria-label="${escapeHtml(spec.zoomLabel)}">` +
            `<img src="${escapeHtml(spec.src)}" alt="${escapeHtml(spec.imgAlt)}">` +
            '<span class="zoom-badge" aria-hidden="true"><svg class="icon"><use href="#i-zoom"></use></svg></span>' +
          '</button>' +
          `<figcaption>${escapeHtml(spec.caption)}</figcaption>` +
        '</figure>'
      );
    }).join('');
    return {
      available: true,
      layer: gradcam.layer || '—',
      figures,
      reason: '',
    };
  }

  function renderTop3(items) {
    const list = $('#top3-list');
    if (!list) return;
    list.innerHTML = '';
    items.slice(0, 3).forEach((item, index) => {
      const confidence = clamp(toNumber(item.confidence, 0), 0, 100);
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

  function renderSingleResult(data) {
    const panel = $('#result-panel');
    if (!panel) return;
    const prediction = data.prediction || {};
    const classInfo = data.class_info || {};
    const model = data.model || {};
    const title = prediction.title || classInfo.title || prediction.label || '—';
    const label = prediction.label || '—';
    const confidence = clamp(toNumber(prediction.confidence, 0), 0, 100);
    const description = data.description || classInfo.description || 'Deskripsi kelas belum tersedia.';
    const tags = Array.isArray(classInfo.tags) ? classInfo.tags : [];
    const isBest = Boolean(data.is_best_model || model.is_best_model);
    const experiment = data.experiment || model.experiment || 'resnet50_with_aug';
    const inputSize = toNumber(data.input_size || model.input_size, 224);
    const inferenceMs = Math.round(toNumber(
      data.inference_ms !== undefined ? data.inference_ms : data.elapsed_ms,
      0
    ));
    const gradcam = prepareGradcam(data.gradcam || {}, title, 'single');

    let noteText = 'Keyakinan rendah — periksa Top-3 prediksi';
    let noteClass = 'is-danger';
    if (confidence >= 80) {
      noteText = 'Keyakinan tinggi';
      noteClass = '';
    } else if (confidence >= 55) {
      noteText = 'Keyakinan sedang — periksa Top-3 prediksi';
      noteClass = 'is-warn';
    }

    const tagHtml = tags.map((tag) => `<span class="tag">${escapeHtml(tag)}</span>`).join('');
    const gradcamSection = gradcam.available
      ? `<div class="gradcam-grid" id="gradcam-grid">${gradcam.figures}</div>` +
        '<p class="inline-note hidden" id="gradcam-unavailable"></p>'
      : '<div class="gradcam-grid hidden" id="gradcam-grid"></div>' +
        `<p class="inline-note" id="gradcam-unavailable">${escapeHtml(gradcam.reason)}</p>`;

    panel.innerHTML =
      '<div class="single-result-stack">' +
        '<section class="card prediction-card" aria-labelledby="prediction-title">' +
          '<div class="prediction-main">' +
            '<div class="prediction-copy">' +
              `<p class="card-kicker">Kelas terdeteksi${isBest ? ' · <span class="badge badge-best">Model Terbaik</span>' : ''}</p>` +
              '<div class="prediction-title-row">' +
                `<h2 id="prediction-title">${escapeHtml(title)}</h2>` +
                `<span class="code-pill" id="prediction-code">${escapeHtml(label)}</span>` +
              '</div>' +
              `<p class="prediction-note${noteClass ? ` ${noteClass}` : ''}" id="prediction-note">${escapeHtml(noteText)}</p>` +
              `<div class="tag-row" id="prediction-tags">${tagHtml}</div>` +
            '</div>' +
            `<div class="confidence-ring" id="confidence-ring" style="--value:${confidence}" role="img" aria-label="Tingkat keyakinan ${escapeHtml(fmtConfidence(confidence))}">` +
              '<div class="confidence-ring-inner">' +
                `<strong id="confidence-value">${escapeHtml(fmtConfidence(confidence))}</strong>` +
                '<span>keyakinan</span>' +
              '</div>' +
            '</div>' +
          '</div>' +
          `<p class="prediction-meta" id="prediction-meta">Model ${escapeHtml(experiment)} · input ${escapeHtml(inputSize)}×${escapeHtml(inputSize)} px · Grad-CAM ${escapeHtml(gradcam.available ? gradcam.layer : 'tidak tersedia')} · ${escapeHtml(fmtNum(inferenceMs, 0))} ms</p>` +
        '</section>' +
        '<section class="card description-card" aria-labelledby="desc-title">' +
          '<div class="card-head compact"><h3 id="desc-title">Tentang fenomena ini</h3></div>' +
          `<p id="prediction-description">${escapeHtml(description)}</p>` +
        '</section>' +
        '<section class="card top3-card" aria-labelledby="top3-title">' +
          '<div class="card-head compact">' +
            '<div><p class="card-kicker">Probabilitas softmax</p><h3 id="top3-title">Top-3 prediksi</h3></div>' +
            '<span class="chip chip-soft">11 kelas</span>' +
          '</div>' +
          '<ol class="top3-list" id="top3-list"></ol>' +
        '</section>' +
        '<section class="card gradcam-card" aria-labelledby="gradcam-title">' +
          '<div class="card-head compact">' +
            '<div><p class="card-kicker">Explainable AI</p><h3 id="gradcam-title">Grad-CAM</h3></div>' +
            `<span class="chip chip-mono" id="gradcam-layer">${escapeHtml(gradcam.layer)}</span>` +
          '</div>' +
          '<p class="gradcam-help">Area <span class="hl-warm">merah/kuning</span> paling memengaruhi keputusan model, sedangkan area <span class="hl-cool">biru</span> paling sedikit berkontribusi. Klik gambar untuk memperbesar.</p>' +
          gradcamSection +
        '</section>' +
      '</div>';

    renderTop3(Array.isArray(data.top_k) ? data.top_k : []);
  }

  function consensusClass(consensus) {
    if (!consensus || !consensus.label) return 'is-differ';
    if (consensus.unanimous) return 'is-agree';
    if (consensus.has_majority) return 'is-warn';
    return 'is-differ';
  }

  function consensusIcon(consensus) {
    if (consensus && consensus.unanimous) return 'i-check';
    if (consensus && consensus.has_majority) return 'i-info';
    return 'i-compare';
  }

  function buildConsensusBanner(consensus) {
    const safeConsensus = consensus || {};
    const cls = consensusClass(safeConsensus);
    const summary = safeConsensus.display_summary || safeConsensus.summary || 'Belum ada konsensus prediksi.';
    const title = safeConsensus.title || (safeConsensus.label ? prettyClass(safeConsensus.label) : '—');
    const label = safeConsensus.label || '';
    const distribution = Array.isArray(safeConsensus.distribution) ? safeConsensus.distribution : [];
    const distHtml = distribution.map((item, index) => (
      `<span class="dist-chip${index === 0 ? ' is-top' : ''}">` +
        `<span>${escapeHtml(item.title || prettyClass(item.label))}</span>` +
        `<code>${escapeHtml(item.label)}</code>` +
        `<strong>${escapeHtml(item.count)}×</strong>` +
      '</span>'
    )).join('');
    const titleHtml = label
      ? `${escapeHtml(title)} <code>${escapeHtml(label)}</code>`
      : escapeHtml(title);
    return (
      `<div class="consensus-banner ${cls}">` +
        `<span class="consensus-icon" aria-hidden="true"><svg class="icon"><use href="#${consensusIcon(safeConsensus)}"></use></svg></span>` +
        '<div class="consensus-copy">' +
          `<p class="consensus-kicker">Konsensus ${escapeHtml(safeConsensus.count || 0)}/${escapeHtml(safeConsensus.total || 0)} model</p>` +
          `<div class="consensus-title">${titleHtml}</div>` +
          `<p class="consensus-sub">${escapeHtml(summary)}</p>` +
        '</div>' +
        (distHtml ? `<div class="consensus-distribution">${distHtml}</div>` : '') +
      '</div>'
    );
  }

  function buildCompactTop3(items) {
    if (!Array.isArray(items) || !items.length) {
      return '<p class="gradcam-na">Top-3 prediksi tidak tersedia.</p>';
    }
    return (
      '<ol class="compact-top3">' +
        items.slice(0, 3).map((item, index) => {
          const confidence = clamp(toNumber(item.confidence, 0), 0, 100);
          const width = confidence > 0 ? Math.max(confidence, 1.5) : 0;
          const title = item.title || prettyClass(item.label);
          return (
            '<li>' +
              `<span class="ct-rank">#${index + 1}</span>` +
              `<span class="ct-name">${escapeHtml(title)}</span>` +
              `<span class="ct-track"><span class="ct-fill" style="display:block;width:${width.toFixed(2)}%"></span></span>` +
              `<span class="ct-val">${escapeHtml(fmtConfidence(confidence))}</span>` +
            '</li>'
          );
        }).join('') +
      '</ol>'
    );
  }

  function buildCompareCard(result, index, consensus) {
    const meta = result.model || {};
    const arch = result.architecture || meta.architecture || '';
    const useAug = Boolean(result.use_aug !== undefined ? result.use_aug : meta.use_aug);
    const experiment = result.experiment || meta.experiment || experimentKey(arch, useAug);
    const display = result.display_name || meta.display_name || displayNameFor(arch, useAug);
    const augLabel = result.augmentation_label || meta.augmentation_label || (useAug ? 'With-Aug' : 'No-Aug');
    const inputSize = toNumber(result.input_size || meta.input_size, 224);
    const isBest = Boolean(result.is_best_model || meta.is_best_model);
    const success = result.success !== false && Boolean(result.prediction);
    const prediction = result.prediction || {};
    const predictionLabel = success ? prediction.label || '' : '';
    const isConsensus = success && consensus && consensus.label && consensus.label === predictionLabel;
    const cardClass = `card compare-model-card${isConsensus ? ' is-consensus' : ''}${success ? '' : ' is-error'}`;
    const modelLetter = String.fromCharCode(65 + (index % 26));
    const headBadges = [
      isBest ? '<span class="badge badge-best">Model Terbaik</span>' : '',
      isConsensus ? '<span class="badge badge-success">Konsensus</span>' : '',
    ].join('');
    const head =
      '<div class="compare-card-head">' +
        `<div><p class="card-kicker">Model ${modelLetter}</p><h3 class="compare-model-name">${escapeHtml(display)}</h3></div>` +
        `<div class="compare-card-badges">${headBadges}</div>` +
      '</div>';

    if (!success) {
      return (
        `<section class="${cardClass}">` +
          head +
          '<div class="compare-error-copy">' +
            '<span class="state-icon state-icon-danger" aria-hidden="true"><svg class="icon"><use href="#i-alert"></use></svg></span>' +
            '<h3>Model gagal dijalankan</h3>' +
            `<p>${escapeHtml(result.error || 'Model tidak tersedia atau gagal memproses gambar.')}</p>` +
          '</div>' +
        '</section>'
      );
    }

    const title = prediction.title || prettyClass(prediction.label);
    const label = prediction.label || '—';
    const confidence = clamp(toNumber(prediction.confidence, 0), 0, 100);
    const inferenceMs = Math.round(toNumber(result.inference_ms, 0));
    const description = result.description || '';
    const gradcam = prepareGradcam(result.gradcam || {}, title, `side-${index}`);
    const gradcamSection = gradcam.available
      ? `<div class="gradcam-grid compact">${gradcam.figures}</div>`
      : `<p class="gradcam-na">${escapeHtml(gradcam.reason)}</p>`;

    return (
      `<section class="${cardClass}">` +
        head +
        '<div class="compare-meta-row">' +
          `<span class="badge ${useAug ? 'badge-aug' : 'badge-noaug'}">${escapeHtml(augLabel)}</span>` +
          `<span class="badge badge-noaug">${escapeHtml(experiment)}</span>` +
        '</div>' +
        '<div class="compare-prediction">' +
          '<div class="compare-prediction-copy">' +
            '<div class="compare-label">Prediksi utama</div>' +
            `<div class="compare-class">${escapeHtml(title)}</div>` +
            `<code class="compare-code">${escapeHtml(label)}</code>` +
          '</div>' +
          '<div class="compare-confidence">' +
            `<strong>${escapeHtml(fmtConfidence(confidence))}</strong>` +
            '<span>confidence</span>' +
          '</div>' +
        '</div>' +
        (description ? `<p class="compare-description">${escapeHtml(description)}</p>` : '') +
        '<div class="compare-meta-row">' +
          `<span class="meta-pill"><svg class="icon" aria-hidden="true"><use href="#i-layers"></use></svg>${escapeHtml(inputSize)}×${escapeHtml(inputSize)} px</span>` +
          `<span class="meta-pill"><svg class="icon" aria-hidden="true"><use href="#i-clock"></use></svg>${escapeHtml(fmtNum(inferenceMs, 0))} ms inferensi</span>` +
        '</div>' +
        '<div class="compare-top3">' +
          '<div class="compare-subhead"><span>Top-3 prediksi</span><span>11 kelas</span></div>' +
          buildCompactTop3(result.top_k) +
        '</div>' +
        '<div class="compare-gradcam">' +
          '<div class="compare-gradcam-head">' +
            '<h4>Grad-CAM</h4>' +
            `<code>${escapeHtml(gradcam.available ? gradcam.layer : 'tidak tersedia')}</code>` +
          '</div>' +
          gradcamSection +
        '</div>' +
      '</section>'
    );
  }

  function buildCompareRow(result, consensus) {
    const meta = result.model || {};
    const arch = result.architecture || meta.architecture || '';
    const useAug = Boolean(result.use_aug !== undefined ? result.use_aug : meta.use_aug);
    const experiment = result.experiment || meta.experiment || experimentKey(arch, useAug);
    const display = result.display_name || meta.display_name || displayNameFor(arch, useAug);
    const archName = result.architecture_name || meta.architecture_name || architectureName(arch);
    const augLabel = result.augmentation_label || meta.augmentation_label || (useAug ? 'With-Aug' : 'No-Aug');
    const inputSize = toNumber(result.input_size || meta.input_size, 224);
    const isBest = Boolean(result.is_best_model || meta.is_best_model);
    const success = result.success !== false && Boolean(result.prediction);
    const prediction = result.prediction || {};
    const predictionLabel = success ? prediction.label || '' : '';
    const isConsensus = success && consensus && consensus.label && consensus.label === predictionLabel;
    const gradcam = result.gradcam || {};
    const rowClasses = [];
    if (isConsensus) rowClasses.push('is-consensus');
    if (isBest) rowClasses.push('is-best-row');

    const badges = [
      isBest ? '<span class="badge badge-best">Model Terbaik</span>' : '',
      isConsensus ? '<span class="badge badge-success">Konsensus</span>' : '',
    ].join('');

    let predictionCell = '';
    if (success) {
      const title = prediction.title || prettyClass(prediction.label);
      predictionCell =
        '<div class="cell-pred">' +
          `<strong>${escapeHtml(title)}</strong>` +
          `<code>${escapeHtml(prediction.label || '—')}</code>` +
        '</div>';
    } else {
      predictionCell = `<span class="row-error">${escapeHtml(result.error || 'Model gagal dijalankan.')}</span>`;
    }

    let gradcamCell = '';
    if (gradcam.available) {
      gradcamCell = '<span class="badge badge-success">Tersedia</span>';
    } else if (gradcam.skipped) {
      gradcamCell = '<span class="badge badge-noaug">Nonaktif</span>';
    } else {
      gradcamCell = '<span class="badge badge-noaug">Tidak tersedia</span>';
    }

    return (
      `<tr class="${rowClasses.join(' ')}">` +
        '<td>' +
          '<div class="cell-model">' +
            `<strong>${escapeHtml(display)}</strong>` +
            `<small>${escapeHtml(experiment)}</small>` +
            (badges ? `<div class="row-badges">${badges}</div>` : '') +
          '</div>' +
        '</td>' +
        '<td>' +
          '<div class="cell-arch">' +
            `<strong>${escapeHtml(archName)}</strong>` +
            `<small>${escapeHtml(inputSize)}×${escapeHtml(inputSize)} px</small>` +
          '</div>' +
        '</td>' +
        `<td><span class="badge ${useAug ? 'badge-aug' : 'badge-noaug'}">${escapeHtml(augLabel)}</span></td>` +
        `<td>${predictionCell}</td>` +
        `<td class="num cell-conf">${success ? escapeHtml(fmtConfidence(prediction.confidence)) : '—'}</td>` +
        `<td class="num cell-time">${success ? `${escapeHtml(fmtNum(Math.round(toNumber(result.inference_ms, 0)), 0))} ms` : '—'}</td>` +
        `<td>${gradcamCell}</td>` +
      '</tr>'
    );
  }

  function renderCompareAll(panel, payload) {
    const consensus = payload.consensus || {};
    const results = Array.isArray(payload.results) ? payload.results : [];
    const completed = toNumber(payload.completed_models, results.filter((item) => item.success !== false).length);
    const requested = toNumber(payload.requested_models, results.length);
    const failed = toNumber(payload.failed_models, Math.max(0, results.length - completed));
    const totalInference = toNumber(payload.total_inference_ms, 0);
    const totalElapsed = toNumber(payload.elapsed_ms, 0);
    const rowsHtml = results.map((item) => buildCompareRow(item, consensus)).join('');
    const metaHtml =
      '<div class="all-summary-meta">' +
        `<span class="meta-pill"><svg class="icon" aria-hidden="true"><use href="#i-check"></use></svg>${escapeHtml(completed)}/${escapeHtml(requested)} model berhasil</span>` +
        (failed > 0 ? `<span class="meta-pill"><svg class="icon" aria-hidden="true"><use href="#i-alert"></use></svg>${escapeHtml(failed)} model gagal</span>` : '') +
        `<span class="meta-pill"><svg class="icon" aria-hidden="true"><use href="#i-clock"></use></svg>${escapeHtml(fmtNum(totalInference, 0))} ms total inferensi</span>` +
        `<span class="meta-pill"><svg class="icon" aria-hidden="true"><use href="#i-clock"></use></svg>${escapeHtml(fmtNum(totalElapsed, 0))} ms waktu total</span>` +
        (payload.include_gradcam === false
          ? '<span class="meta-pill"><svg class="icon" aria-hidden="true"><use href="#i-info"></use></svg>Grad-CAM nonaktif</span>'
          : '') +
      '</div>';
    const noteHtml =
      `<strong>${escapeHtml(completed)}</strong> dari <strong>${escapeHtml(requested)}</strong> model berhasil dijalankan. ` +
      (failed > 0 ? `<strong>${escapeHtml(failed)}</strong> model gagal dan ditandai pada tabel. ` : '') +
      'Konsensus dihitung dari model yang berhasil. Grad-CAM dinonaktifkan pada Compare All agar proses lebih cepat.';

    panel.innerHTML =
      '<div class="single-result-stack">' +
        '<section class="card all-summary-card">' +
          buildConsensusBanner(consensus) +
          metaHtml +
        '</section>' +
        '<section class="card compare-table-card">' +
          '<div class="all-table-head">' +
            '<div>' +
              '<p class="card-kicker">Compare All</p>' +
              '<h2>Perbandingan Hasil Model</h2>' +
              `<p>${escapeHtml(requested)} model diminta · ${escapeHtml(completed)} berhasil · ${escapeHtml(failed)} gagal</p>` +
            '</div>' +
          '</div>' +
          '<div class="all-table-wrap">' +
            '<table class="compare-table">' +
              '<thead><tr>' +
                '<th>Model</th>' +
                '<th>Arsitektur</th>' +
                '<th>Augmentasi</th>' +
                '<th>Prediksi</th>' +
                '<th class="num">Confidence</th>' +
                '<th class="num">Inferensi</th>' +
                '<th>Grad-CAM</th>' +
              '</tr></thead>' +
              `<tbody>${rowsHtml}</tbody>` +
            '</table>' +
          '</div>' +
          `<p class="all-table-note">${noteHtml}</p>` +
        '</section>' +
      '</div>';
  }

  function renderCompareResult(payload) {
    const panel = $('#result-panel');
    if (!panel) return;
    if (payload.mode === 'all') {
      renderCompareAll(panel, payload);
      return;
    }
    const consensus = payload.consensus || {};
    const results = Array.isArray(payload.results) ? payload.results : [];
    const cardsHtml = results.map((item, index) => buildCompareCard(item, index, consensus)).join('');
    panel.innerHTML =
      '<div class="single-result-stack">' +
        buildConsensusBanner(consensus) +
        `<div class="compare-grid">${cardsHtml}</div>` +
      '</div>';
  }

  function renderResult(payload) {
    state.camData = {};
    if (payload && (payload.mode === 'side' || payload.mode === 'all')) {
      renderCompareResult(payload);
    } else {
      renderSingleResult(payload || {});
    }
  }

  async function runCurrentPrediction() {
    if (state.page !== 'predict' || state.busy || !hasSelection()) return;
    if (!state.catalog && !state.catalogError) await loadModelCatalog();
    const evaluation = evaluateConfig();
    if (!evaluation.valid) {
      refreshPredictConfig();
      return;
    }

    const mode = state.mode;
    let configs = [];
    if (mode === 'single') {
      configs = [getSingleConfig()];
    } else if (mode === 'side') {
      configs = getSideConfig();
    } else {
      configs = getSelectedAllConfigs();
    }
    if (!configs.length) return;

    const seq = ++state.requestSeq;
    const panel = $('#result-panel');
    if (panel) panel.innerHTML = '';
    state.hasResult = false;
    state.camData = {};
    hideUploadError();

    const form = new FormData();
    if (state.file) form.append('file', state.file, state.file.name || 'gambar.jpg');
    else form.append('sample', state.sample);

    let url = '/api/predict';
    if (mode === 'single') {
      form.append('architecture', configs[0].arch);
      form.append('use_aug', configs[0].useAug ? 'true' : 'false');
    } else {
      url = '/api/predict/compare';
      form.append('mode', mode === 'all' ? 'all' : 'side');
      form.append('include_gradcam', mode === 'all' ? 'false' : 'true');
      form.append('models', JSON.stringify(configs.map((config) => ({
        arch: config.arch,
        use_aug: config.useAug,
      }))));
    }

    setBusy(true);
    setLoadingCopy(mode, configs);
    startLoadingTimer();
    setResultState('loading');

    try {
      const started = performance.now();
      const response = await fetch(url, {
        method: 'POST',
        body: form,
        headers: { Accept: 'application/json' },
      });
      const payload = await response.json().catch(() => null);
      if (seq !== state.requestSeq) return;
      if (!response.ok || !payload || payload.success === false) {
        const message = (payload && payload.error) || `Server mengembalikan status ${response.status}.`;
        throw new Error(message);
      }
      const elapsed = performance.now() - started;
      if (elapsed < 260) {
        await new Promise((resolve) => setTimeout(resolve, 260 - elapsed));
      }
      if (seq !== state.requestSeq) return;
      stopLoadingTimer();
      state.hasResult = true;
      renderResult(payload);
      updateBackgroundFromPrediction(payload);
      setResultState('result');
    } catch (error) {
      if (seq !== state.requestSeq) return;
      stopLoadingTimer();
      state.hasResult = false;
      const text = $('#result-error-text');
      if (text) text.textContent = friendlyError(error);
      setResultState('error');
    } finally {
      if (seq === state.requestSeq) {
        stopLoadingTimer();
        setBusy(false);
      }
    }
  }

  function onPredictConfigChange() {
    if (state.busy) return;
    clearCurrentResult();
    refreshPredictConfig();
  }

  function bindPredictEvents() {
    const modeButtons = $$('.mode-btn');
    modeButtons.forEach((button, index) => {
      button.addEventListener('click', () => setMode(button.dataset.mode));
      button.addEventListener('keydown', (event) => {
        if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
        event.preventDefault();
        if (state.busy) return;
        let nextIndex = index;
        if (event.key === 'Home') nextIndex = 0;
        else if (event.key === 'End') nextIndex = modeButtons.length - 1;
        else nextIndex = (index + (event.key === 'ArrowRight' ? 1 : -1) + modeButtons.length) % modeButtons.length;
        const next = modeButtons[nextIndex];
        if (!next) return;
        next.focus();
        setMode(next.dataset.mode);
      });
    });

    ['#single-arch', '#single-aug', '#side-a-select', '#side-a-aug', '#side-b-select', '#side-b-aug',
      '#all-filter-no-aug', '#all-filter-with-aug'].forEach((selector) => {
      const el = $(selector);
      if (el) el.addEventListener('change', onPredictConfigChange);
    });
    $$('.all-model-check').forEach((input) => {
      input.addEventListener('change', onPredictConfigChange);
    });

    const predictBtn = $('#predict-btn');
    if (predictBtn) predictBtn.addEventListener('click', runCurrentPrediction);
    const retryBtn = $('#retry-btn');
    if (retryBtn) retryBtn.addEventListener('click', runCurrentPrediction);
  }

  function initPredictUpload() {
    const uploadArea = $('#upload-area');
    const dropzone = $('#dropzone');
    const fileInput = $('#file-input');
    if (!uploadArea || !dropzone || !fileInput) return;

    dropzone.addEventListener('click', (event) => {
      if (state.busy) return;
      if (event.target === fileInput) return;
      fileInput.click();
    });
    dropzone.addEventListener('keydown', (event) => {
      if (state.busy) return;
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
        if (state.busy) return;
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
      if (state.busy) return;
      const files = event.dataTransfer && event.dataTransfer.files;
      if (files && files.length) handleFile(files[0]);
    });

    window.addEventListener('dragover', (event) => {
      const types = event.dataTransfer && Array.from(event.dataTransfer.types || []);
      if (types && types.includes('Files')) event.preventDefault();
    });
    window.addEventListener('drop', (event) => {
      const target = event.target;
      if (target && typeof target.closest === 'function' && target.closest('#upload-area')) return;
      const files = event.dataTransfer && event.dataTransfer.files;
      if (files && files.length) event.preventDefault();
    });

    const changeBtn = $('#btn-change');
    if (changeBtn) changeBtn.addEventListener('click', () => {
      if (!state.busy) fileInput.click();
    });
    const removeBtn = $('#btn-remove');
    if (removeBtn) removeBtn.addEventListener('click', resetPreview);
  }

  function initPaste() {
    document.addEventListener('paste', (event) => {
      if (state.page !== 'predict' || state.busy) return;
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
        const extension = subtype === 'jpeg' ? 'jpg' : (subtype.replace(/[^a-z0-9]/gi, '') || 'png');
        try {
          file = new File([pasted], `tempel-${Date.now()}.${extension}`, {
            type: pasted.type || 'image/png',
          });
        } catch (error) {
          file = pasted;
        }
      }
      handleFile(file);
    });
  }

  function applyInitialArchitecture() {
    let requested = '';
    try {
      requested = new URLSearchParams(window.location.search).get('arch') || '';
    } catch (error) {
      requested = '';
    }
    if (!requested) return;
    const select = $('#single-arch');
    if (!select) return;
    const valid = Array.from(select.options).some((option) => option.value === requested);
    if (valid) select.value = requested;
  }

  function bindSharedEvents() {
    $$('.weather-reset').forEach((button) => {
      button.addEventListener('click', resetWeatherBackground);
    });
  }

  function initPredictPage() {
    state.mode = 'single';
    applyInitialArchitecture();
    bindPredictEvents();
    initPredictUpload();
    initPaste();
    refreshPredictConfig();
    loadSamples();
  }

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
        try { payload = await response.json(); } catch (error) { payload = null; }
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
          text.textContent =
            `Tidak dapat memuat data analisis. ${(error && error.message) || 'Periksa koneksi ke server.'}`;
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
      kpiAccuracySub.textContent = testCount
        ? `${Number(testCount).toLocaleString('id-ID')} gambar test`
        : 'test set';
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

    const markdownEl = $('#analysis-markdown');
    if (markdownEl) markdownEl.innerHTML = renderMarkdown(data.analysis_markdown || '');

    renderExperimentsTable();
    renderComparisonChart(state.chartMetric);
    renderPerClassF1(report, classNames);
    renderConfusionMatrix(data.confusion_matrix || {});
    renderFigures(data.figures || []);
  }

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
      const trimmed = lines[i].trim();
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

  const EXP_COLUMNS = [
    {
      key: '_rank',
      label: '#',
      sortable: false,
      className: 'rank-cell',
      render: (row) => String(getRank(row)),
    },
    {
      key: 'experiment',
      label: 'Eksperimen',
      sortable: true,
      className: 'text-left',
      render: (row) => (
        `<div class="exp-name"><strong>${escapeHtml(prettyExperiment(row))}` +
        `${row.is_best ? ' <span class="best-badge">Terbaik</span>' : ''}</strong>` +
        `<small>${escapeHtml(row.experiment)}</small></div>`
      ),
    },
    {
      key: 'augmentation',
      label: 'Augmentasi',
      sortable: true,
      className: 'text-left',
      render: (row) => (
        `<span class="pill ${row.augmentation === 'with_aug' ? 'pill-withaug' : 'pill-noaug'}">` +
        `${escapeHtml(row.augmentation)}</span>`
      ),
    },
    {
      key: 'input_size',
      label: 'Input',
      sortable: true,
      render: (row) => `${escapeHtml(row.input_size)}×${escapeHtml(row.input_size)}`,
    },
    {
      key: 'epochs_run',
      label: 'Epoch',
      sortable: true,
      render: (row) => escapeHtml(row.epochs_run),
    },
    {
      key: 'fine_tuning_used',
      label: 'Fine-tune',
      sortable: true,
      render: (row) => (
        `<span class="pill ${row.fine_tuning_used ? 'pill-yes' : 'pill-no'}">` +
        `${row.fine_tuning_used ? 'Ya' : 'Tidak'}</span>`
      ),
    },
    {
      key: 'val_f1_macro',
      label: 'Val Macro F1',
      sortable: true,
      render: (row) => fmtNum(row.val_f1_macro, 4),
      cellClass: (row) => (row.is_best ? 'metric-strong' : ''),
    },
    {
      key: 'test_accuracy',
      label: 'Test Acc',
      sortable: true,
      render: (row) => fmtNum(row.test_accuracy, 4),
      cellClass: (row) => (row.is_best ? 'metric-strong' : ''),
    },
    {
      key: 'test_f1_macro',
      label: 'Test Macro F1',
      sortable: true,
      render: (row) => fmtNum(row.test_f1_macro, 4),
      cellClass: (row) => (row.is_best ? 'metric-strong metric-best' : ''),
    },
    {
      key: 'test_f1_weighted',
      label: 'Weighted F1',
      sortable: true,
      render: (row) => fmtNum(row.test_f1_weighted, 4),
      cellClass: (row) => (row.is_best ? 'metric-strong' : ''),
    },
    {
      key: 'test_loss',
      label: 'Test Loss',
      sortable: true,
      render: (row) => fmtNum(row.test_loss, 4),
    },
    {
      key: 'training_time_sec',
      label: 'Waktu (s)',
      sortable: true,
      render: (row) => fmtNum(row.training_time_sec, 1),
    },
    {
      key: 'model_size_mb',
      label: 'Ukuran (MB)',
      sortable: true,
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
        return (toNumber(valueA, 0) - toNumber(valueB, 0)) * direction;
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
        ? state.metrics.experiments.length
        : rows.length;
      const activeColumn = EXP_COLUMNS.find((column) => column.key === state.sortKey);
      const sortLabel = activeColumn ? activeColumn.label : state.sortKey;
      countEl.textContent =
        `Menampilkan ${rows.length} dari ${total} eksperimen · diurutkan berdasarkan ` +
        `${sortLabel} (${state.sortDir === 'asc' ? 'naik' : 'turun'}).`;
    }
  }

  function renderComparisonChart(metric) {
    const container = $('#aug-comparison-chart');
    const insightEl = $('#aug-insight');
    if (!container) return;
    const rows = state.metrics && Array.isArray(state.metrics.experiments) ? state.metrics.experiments : [];
    const archs = ['custom_cnn', 'resnet50', 'vgg16', 'inceptionv3', 'mobilenetv2'];
    const byKey = {};
    rows.forEach((row) => { byKey[`${row.architecture}_${row.augmentation}`] = row; });

    const width = 720;
    const height = 336;
    const margin = { top: 28, right: 14, bottom: 56, left: 46 };
    const plotW = width - margin.left - margin.right;
    const plotH = height - margin.top - margin.bottom;
    const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1];
    const metricLabel = metric === 'test_accuracy' ? 'Accuracy' : 'Macro F1';

    let svg = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Grafik perbandingan no_aug dan with_aug berdasarkan ${metricLabel}">`;
    ticks.forEach((tick) => {
      const y = margin.top + plotH - tick * plotH;
      svg += `<line class="${tick === 0 ? 'chart-axis-line' : 'chart-grid-line'}" x1="${margin.left}" y1="${y}" x2="${width - margin.right}" y2="${y}"/>`;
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
        const value = clamp(bar.value, 0, 1);
        const heightPx = Math.max(value * plotH, 1);
        const x = startX + bar.offset * (barW + barGap);
        const y = margin.top + plotH - heightPx;
        svg += `<g><title>${escapeHtml(prettyArch(arch))} (${bar.aug}) — ${metricLabel}: ${fmtNum(bar.value, 4)}</title>` +
          `<rect class="${bar.cls}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW}" height="${heightPx.toFixed(1)}" rx="5"/>` +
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

  function renderPerClassF1(report, classNames) {
    const container = $('#per-class-f1');
    const insightEl = $('#f1-insight');
    if (!container) return;
    const names = Array.isArray(classNames) && classNames.length
      ? classNames
      : Object.keys(report).filter((key) => (
        report[key] && typeof report[key] === 'object' && 'f1-score' in report[key]
      ));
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
        fill.style.width = `${clamp(f1 * 100, 0, 100)}%`;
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
    labels.forEach((label, i) => {
      labels.forEach((other, j) => {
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

  function detectPage() {
    const body = document.body;
    if (!body) return 'landing';
    if (body.classList.contains('page-predict')) return 'predict';
    if (body.classList.contains('page-analytics')) return 'analytics';
    return 'landing';
  }

  function renderLandingComparisonChart(metricsData, metricKey) {
    const host = $('#landing-aug-chart');
    if (!host || !metricsData) return;
    const aug = metricsData.augmentation_comparison || {};
    const order = ['custom_cnn', 'resnet50', 'vgg16', 'inceptionv3', 'mobilenetv2'];
    const shortNames = {
      custom_cnn: 'Custom',
      resnet50: 'ResNet50',
      vgg16: 'VGG16',
      inceptionv3: 'Inception',
      mobilenetv2: 'MobileNet',
    };
    const items = order
      .filter((id) => aug[id])
      .map((id) => ({
        id,
        label: shortNames[id] || id,
        noAug: toNumber(aug[id].no_aug && aug[id].no_aug[metricKey]) || 0,
        withAug: toNumber(aug[id].with_aug && aug[id].with_aug[metricKey]) || 0,
      }));
    if (!items.length) return;

    const width = 460;
    const height = 250;
    const pad = { top: 26, right: 10, bottom: 36, left: 36 };
    const innerW = width - pad.left - pad.right;
    const innerH = height - pad.top - pad.bottom;
    const yMin = 0.5;
    const yMax = 1.0;
    const yScale = (v) => pad.top + innerH - ((Math.max(yMin, Math.min(yMax, v)) - yMin) / (yMax - yMin)) * innerH;
    const groupW = innerW / items.length;
    const barW = Math.min(26, Math.max(16, groupW * 0.3));
    const gap = 5;

    const grid = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0].map((tick) => {
      const y = yScale(tick);
      return `<line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" class="chart-grid-line" />` +
        `<text x="${pad.left - 6}" y="${y + 3}" text-anchor="end" class="chart-axis-text">${Math.round(tick * 100)}%</text>`;
    }).join('');

    const bars = items.map((item, idx) => {
      const cx = pad.left + groupW * idx + groupW / 2;
      const x1 = cx - barW - gap / 2;
      const x2 = cx + gap / 2;
      const y1 = yScale(item.noAug);
      const y2 = yScale(item.withAug);
      const h1 = Math.max(2, pad.top + innerH - y1);
      const h2 = Math.max(2, pad.top + innerH - y2);
      const v1 = `${(item.noAug * 100).toFixed(0)}`;
      const v2 = `${(item.withAug * 100).toFixed(0)}`;
      return `<g>` +
        `<rect x="${x1}" y="${y1}" width="${barW}" height="${h1}" rx="5" class="bar-noaug" />` +
        `<text x="${x1 + barW / 2}" y="${y1 - 5}" text-anchor="middle" class="landing-bar-val">${v1}</text>` +
        `<rect x="${x2}" y="${y2}" width="${barW}" height="${h2}" rx="5" fill="#2563eb" />` +
        `<text x="${x2 + barW / 2}" y="${y2 - 5}" text-anchor="middle" class="landing-bar-val is-accent">${v2}</text>` +
        `<text x="${cx}" y="${height - 12}" text-anchor="middle" class="chart-bar-label">${escapeHtml(item.label)}</text>` +
        `</g>`;
    }).join('');

    host.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Perbandingan No-Aug dan With-Aug">` +
      `<defs><linearGradient id="wvBarGrad" x1="0" y1="0" x2="0" y2="1">` +
      `<stop offset="0%" stop-color="#74a8ff"/><stop offset="100%" stop-color="#528bff"/></linearGradient></defs>` +
      `${grid}<line x1="${pad.left}" y1="${pad.top + innerH}" x2="${width - pad.right}" y2="${pad.top + innerH}" class="chart-axis-line" />` +
      `${bars}</svg>`;
  }

  function renderLandingEdaChart(metricsData) {
    const host = $('#landing-eda-chart');
    if (!host || !metricsData || !metricsData.dataset_summary) return;
    const counts = metricsData.dataset_summary.class_counts || {};
    const entries = Object.entries(counts)
      .map(([name, value]) => ({ name, count: Number(value) || 0 }))
      .sort((a, b) => b.count - a.count);
    if (!entries.length) return;
    const maxCount = Math.max(1, entries[0].count);
    host.innerHTML = entries.map((item, idx) => {
      const pct = Math.max(6, (item.count / maxCount) * 100);
      const tone = idx === 0 ? ' is-max' : (idx === entries.length - 1 ? ' is-min' : '');
      const label = item.name.charAt(0).toUpperCase() + item.name.slice(1);
      return `<div class="eda-bar-row">` +
        `<span class="eda-bar-label">${escapeHtml(label)}</span>` +
        `<div class="eda-bar-track"><i class="eda-bar-fill${tone}" style="width:${pct.toFixed(1)}%"></i></div>` +
        `<span class="eda-bar-val">${item.count.toLocaleString('id-ID')}</span>` +
        `</div>`;
    }).join('');
  }

  function renderRightPanelInsights(metricsData) {
    if (!metricsData) return;
    const topHost = $('#right-top3-list');
    if (topHost && Array.isArray(metricsData.experiments) && metricsData.experiments.length) {
      const sorted = metricsData.experiments
        .slice()
        .sort((a, b) => (toNumber(b.test_f1_macro) || 0) - (toNumber(a.test_f1_macro) || 0))
        .slice(0, 3);
      const classes = ['', 'is-mid', 'is-pink'];
      topHost.innerHTML = sorted.map((exp, idx) => {
        const f1 = (toNumber(exp.test_f1_macro) || 0) * 100;
        const name = exp.display_name || displayNameForExperiment(exp.experiment || '');
        return `<div class="top3-mini-row">` +
          `<div class="top3-mini-meta"><span>${idx + 1}. ${escapeHtml(name)}</span><strong>${f1.toFixed(2).replace('.', ',')}%</strong></div>` +
          `<div class="top3-mini-track"><i class="${classes[idx] || ''}" style="width:${f1.toFixed(2)}%;"></i></div>` +
          `</div>`;
      }).join('');
    }
    const edaHost = $('#right-eda-highlights');
    if (edaHost && metricsData.dataset_summary && metricsData.dataset_summary.class_counts) {
      const entries = Object.entries(metricsData.dataset_summary.class_counts)
        .map(([k, v]) => ({ name: k, count: Number(v) || 0 }))
        .sort((a, b) => b.count - a.count);
      const maxC = entries[0];
      const minC = entries[entries.length - 1];
      const report = metricsData.classification_report || {};
      const classF1 = entries
        .map((e) => ({ name: e.name, f1: toNumber(report[e.name] && report[e.name]['f1-score']) }))
        .filter((e) => Number.isFinite(e.f1))
        .sort((a, b) => b.f1 - a.f1);
      const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
      const bestC = classF1[0];
      const worstC = classF1[classF1.length - 1];
      const rows = [];
      if (maxC) rows.push(`<li><span>Terbanyak</span><strong>${escapeHtml(cap(maxC.name))} · ${maxC.count.toLocaleString('id-ID')}</strong></li>`);
      if (minC) rows.push(`<li><span>Tersedikit</span><strong>${escapeHtml(cap(minC.name))} · ${minC.count.toLocaleString('id-ID')}</strong></li>`);
      if (bestC && worstC) rows.push(`<li><span>F1 Tinggi / Rendah</span><strong>${escapeHtml(cap(bestC.name))} ${bestC.f1.toFixed(3).replace('.', ',')} · ${escapeHtml(cap(worstC.name))} ${worstC.f1.toFixed(3).replace('.', ',')}</strong></li>`);
      if (rows.length) edaHost.innerHTML = rows.join('');
    }
  }

  function syncRightPanelInsights() {
    fetch('/api/metrics', { cache: 'no-store' })
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!data || data.success === false) return;
        renderRightPanelInsights(data);
        if (state.page === 'landing') {
          state.landingMetrics = data;
          renderLandingComparisonChart(data, state.landingMetric || 'test_f1_macro');
          renderLandingEdaChart(data);
        }
      })
      .catch(() => {});
  }

  function initLandingPage() {
    state.page = 'landing';
    state.landingMetric = 'test_f1_macro';
    const switcher = $('#landing-metric-switch');
    if (switcher) {
      switcher.addEventListener('click', (event) => {
        const button = event.target.closest ? event.target.closest('.seg-btn') : null;
        if (!button) return;
        state.landingMetric = button.dataset.metric || 'test_f1_macro';
        $$('.seg-btn', switcher).forEach((btn) => btn.classList.toggle('is-active', btn === button));
        if (state.landingMetrics) renderLandingComparisonChart(state.landingMetrics, state.landingMetric);
      });
    }
  }

  function initAnalyticsTabs() {
    const tablist = $('#analytics-tabs');
    if (!tablist) return;
    const tabs = $$('[role="tab"]', tablist);
    const panels = $$('[data-tab-panel]');
    if (!tabs.length || !panels.length) return;

    const activate = (targetTab, focusTab) => {
      const tabId = targetTab.dataset.tab;
      tabs.forEach((btn) => {
        const active = btn === targetTab;
        btn.classList.toggle('is-active', active);
        btn.setAttribute('aria-selected', active ? 'true' : 'false');
        btn.setAttribute('tabindex', active ? '0' : '-1');
      });
      panels.forEach((panel) => {
        const active = panel.dataset.tabPanel === tabId;
        panel.classList.toggle('is-active', active);
        panel.hidden = !active;
      });
      const modelsBtn = $('#dock-models-btn');
      const analyticsBtn = $('.side-dock a[aria-label="Analitik"]');
      if (modelsBtn && analyticsBtn) {
        const isModels = tabId === 'experiments';
        modelsBtn.classList.toggle('active', isModels);
        analyticsBtn.classList.toggle('active', !isModels);
      }
      if (focusTab) targetTab.focus();
    };

    const syncFromHash = () => {
      if (window.location.hash === '#tab-table') {
        const expTab = $('#tab-experiments');
        if (expTab) activate(expTab, false);
      }
    };

    tabs.forEach((btn, idx) => {
      btn.addEventListener('click', () => activate(btn, false));
      btn.addEventListener('keydown', (event) => {
        if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
          event.preventDefault();
          const dir = event.key === 'ArrowRight' ? 1 : -1;
          const next = tabs[(idx + dir + tabs.length) % tabs.length];
          activate(next, true);
        }
      });
    });

    window.addEventListener('hashchange', syncFromHash);
    syncFromHash();
  }

  function populateSettingsModels() {
    const select = $('#settings-ref-model');
    if (!select) return;
    const current = state.referenceExperiment || DEFAULT_REFERENCE;
    select.innerHTML = '';
    const autoOpt = document.createElement('option');
    autoOpt.value = 'auto';
    autoOpt.textContent = 'Otomatis (ResNet50 + Aug → ResNet50 No-Aug → Skor Tertinggi)';
    select.appendChild(autoOpt);
    const list = state.catalog && Array.isArray(state.catalog.models) ? state.catalog.models : [];
    list.forEach((model) => {
      if (!model || !model.experiment) return;
      const opt = document.createElement('option');
      opt.value = model.experiment;
      opt.textContent = model.display_name || model.experiment;
      if (model.available === false) opt.disabled = true;
      select.appendChild(opt);
    });
    select.value = list.some((m) => m.experiment === current && m.available !== false) ? current : 'auto';
  }

  function refreshSettingsHealth() {
    const statusEl = $('#settings-health-status');
    if (!statusEl) return;
    statusEl.textContent = 'Memeriksa server...';
    fetch('/health', { cache: 'no-store' })
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
      .then((data) => {
        const cache = data.cache || {};
        const loaded = Number.isFinite(cache.loaded) ? cache.loaded : 0;
        const limit = Number.isFinite(cache.limit) ? cache.limit : 0;
        const cam = data.gradcam_available ? 'Aktif' : 'Nonaktif';
        statusEl.textContent = `Status: ${(data.status || 'ok').toUpperCase()} · Cache model: ${loaded}/${limit} · Grad-CAM: ${cam}`;
      })
      .catch(() => {
        statusEl.textContent = 'Gagal membaca status server.';
      });
  }

  function initSettingsModal() {
    const modal = $('#settings-modal');
    const openBtn = $('#open-settings-btn');
    if (!modal || !openBtn) return;

    const closeModal = () => {
      modal.classList.add('hidden');
      modal.hidden = true;
      openBtn.focus();
    };

    const openModal = () => {
      populateSettingsModels();
      refreshSettingsHealth();
      setTheme(state.theme || 'light', false);
      modal.hidden = false;
      modal.classList.remove('hidden');
      const closeBtn = $('#close-settings-btn');
      if (closeBtn) closeBtn.focus();
    };

    openBtn.addEventListener('click', openModal);
    $$('[data-close-settings]', modal).forEach((el) => el.addEventListener('click', closeModal));
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && !modal.hidden) closeModal();
    });

    $$('.settings-theme-btn', modal).forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.settingsTheme;
        if (mode === 'light' || mode === 'dark') setTheme(mode, true);
      });
    });

    const refSelect = $('#settings-ref-model');
    if (refSelect) {
      refSelect.addEventListener('change', () => {
        const value = refSelect.value;
        if (value === 'auto') {
          setReferenceExperiment(defaultReferenceModel(), { persist: true });
        } else {
          setReferenceExperiment(value, { persist: true });
        }
      });
    }
  }

  function initAnalyticsPage() {
    state.page = 'analytics';
    initAnalyticsTabs();
    initMetricsControls();
    loadMetrics();
  }

  function init() {
    state.page = detectPage();
    window.setTheme = (mode) => setTheme(mode, true);
    window.setWeatherCondition = (name) => setWeatherCondition(name, { persist: true });
    initTheme();
    initStars();
    initFxCanvas();
    initWeather();
    initReference();
    bindSharedEvents();
    initSettingsModal();
    initLightbox();
    if (state.page === 'predict') {
      initPredictPage();
    } else if (state.page === 'analytics') {
      initAnalyticsPage();
    } else {
      initLandingPage();
    }
    loadModelCatalog();
    syncRightPanelInsights();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
