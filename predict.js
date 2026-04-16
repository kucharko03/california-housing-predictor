/**
 * predict.js – California Housing Price Predictor
 * Phase 1: MLOps Project · HTL Wiener Neustadt
 *
 * Implements LinearRegression inference in pure JS using
 * coefficients + StandardScaler parameters exported from sklearn.
 * (ML.js is not used here because sklearn models are not directly portable
 * to ML.js's MultivariateLinearRegression; instead we replicate the
 * exact same math: scale inputs → dot product → add intercept.)
 */

let MODEL = null;  // Loaded from model.json

// ── Load model.json and initialise UI ──────────────────────────────────────
async function loadModel() {
  try {
    const res = await fetch('model.json');
    MODEL = await res.json();
    document.getElementById('loading').style.display = 'none';
    document.getElementById('app').style.display  = 'grid';
    initMetrics();
    initSliders();
    initInfoGrid();
    predict(); // run once with default values
  } catch (err) {
    document.getElementById('loading').innerHTML =
      `<p style="color:#f9844a">⚠ Failed to load model.json<br><small>${err.message}</small></p>`;
  }
}

// ── Display training metrics in header ────────────────────────────────────
function initMetrics() {
  document.getElementById('m-mae').textContent  = MODEL.metrics.MAE.toFixed(4);
  document.getElementById('m-rmse').textContent = MODEL.metrics.RMSE.toFixed(4);
  document.getElementById('m-r2').textContent   = MODEL.metrics.R2.toFixed(4);
}

// ── Build slider rows for each feature ────────────────────────────────────
function initSliders() {
  const container = document.getElementById('sliders-container');

  MODEL.feature_names.forEach((name, i) => {
    const displayName = MODEL.feature_display_names[i];
    const min   = parseFloat(MODEL.feature_min[i].toFixed(2));
    const max   = parseFloat(MODEL.feature_max[i].toFixed(2));
    const step  = MODEL.feature_step[i];
    const def   = parseFloat(MODEL.scaler_mean[i].toFixed(2));
    const val   = Math.min(Math.max(def, min), max);

    const row = document.createElement('div');
    row.className = 'slider-row';

    const label = document.createElement('label');
    label.className = 'slider-label';
    label.setAttribute('for', `sl-${name}`);
    label.textContent = displayName;

    const slider = document.createElement('input');
    slider.type  = 'range';
    slider.id    = `sl-${name}`;
    slider.min   = min;
    slider.max   = max;
    slider.step  = step;
    slider.value = val;
    slider.dataset.index = i;

    const valBox = document.createElement('div');
    valBox.className = 'slider-val-box';
    valBox.id = `val-${name}`;
    valBox.textContent = val.toFixed(name === 'Longitude' || name === 'Latitude' ? 2 : 1);

    slider.addEventListener('input', () => {
      const v = parseFloat(slider.value);
      valBox.textContent = v.toFixed(name === 'Longitude' || name === 'Latitude' ? 2 : 1);
      predict();
    });

    row.appendChild(label);
    row.appendChild(slider);
    row.appendChild(valBox);
    container.appendChild(row);
  });
}

// ── Model info panel ──────────────────────────────────────────────────────
function initInfoGrid() {
  const grid = document.getElementById('info-grid');
  const items = [
    ['Algorithm',   'LinearRegression'],
    ['Features',    MODEL.feature_names.length],
    ['Dataset',     'California Housing'],
    ['Train split', '80% / 20%'],
    ['Scaler',      'StandardScaler'],
    ['Target unit', MODEL.target_unit],
  ];
  items.forEach(([label, val]) => {
    const div = document.createElement('div');
    div.className = 'info-item';
    div.innerHTML = `<div class="info-item-label">${label}</div>
                     <div class="info-item-val">${val}</div>`;
    grid.appendChild(div);
  });
}

// ── Core prediction function ──────────────────────────────────────────────
function predict() {
  if (!MODEL) return;

  // 1. Read raw feature values from sliders
  const rawInputs = MODEL.feature_names.map(name =>
    parseFloat(document.getElementById(`sl-${name}`).value)
  );

  // 2. Standard-scale: z = (x - mean) / std
  const scaledInputs = rawInputs.map((x, i) =>
    (x - MODEL.scaler_mean[i]) / MODEL.scaler_scale[i]
  );

  // 3. Linear prediction: ŷ = coef · x_scaled + intercept
  const predRaw = MODEL.coef.reduce(
    (sum, c, i) => sum + c * scaledInputs[i], 0
  ) + MODEL.intercept;

  // 4. Convert to USD (target unit is × $100,000)
  const predUSD = predRaw * 100_000;
  const predUSDclamped = Math.max(0, predUSD);

  // ── Update prediction display ──
  document.getElementById('pred-display').textContent =
    '$' + Math.round(predUSDclamped).toLocaleString('en-US');

  // ── Progress bar (capped at $500k) ──
  const pct = Math.min(100, (predUSDclamped / 500_000) * 100);
  document.getElementById('pred-bar').style.width = pct + '%';

  // ── Range label (below main prediction) ──
  const lo = Math.round(Math.max(0, predUSDclamped - 73_000));
  const hi = Math.round(predUSDclamped + 73_000);
  document.getElementById('pred-range').textContent =
    `Approx. range: $${lo.toLocaleString()} – $${hi.toLocaleString()}`;

  // ── Feature contribution chart ──
  updateContribChart(scaledInputs);
}

// ── Contribution bar chart ────────────────────────────────────────────────
function updateContribChart(scaledInputs) {
  const contributions = MODEL.coef.map((c, i) => ({
    name:  MODEL.feature_display_names[i].split(' (')[0], // short name
    value: c * scaledInputs[i]
  }));

  const maxAbs = Math.max(...contributions.map(c => Math.abs(c.value)), 0.01);
  const container = document.getElementById('contrib-chart');
  container.innerHTML = '';

  contributions.forEach(({ name, value }) => {
    const row = document.createElement('div');
    row.className = 'contrib-row';

    const nameEl = document.createElement('div');
    nameEl.className = 'contrib-name';
    nameEl.textContent = name;
    nameEl.title = name;

    const track = document.createElement('div');
    track.className = 'contrib-bar-track';

    const centerLine = document.createElement('div');
    centerLine.className = 'contrib-center-line';

    const pct = (Math.abs(value) / maxAbs) * 48; // max 48% either side
    const bar = document.createElement('div');
    bar.className = value >= 0 ? 'contrib-bar-pos' : 'contrib-bar-neg';
    bar.style.width = pct + '%';

    track.appendChild(centerLine);
    track.appendChild(bar);

    const valEl = document.createElement('div');
    const sign  = value >= 0 ? '+' : '';
    valEl.className = `contrib-val ${value >= 0 ? 'pos' : 'neg'}`;
    valEl.textContent = sign + (value * 100_000 / 1000).toFixed(1) + 'k';

    row.appendChild(nameEl);
    row.appendChild(track);
    row.appendChild(valEl);
    container.appendChild(row);
  });
}

// ── Bootstrap ─────────────────────────────────────────────────────────────
window.addEventListener('DOMContentLoaded', loadModel);
