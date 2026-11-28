/* Turbofan RUL Predictor - pure browser inference, no dependencies. */

function predict(readings) {
  const x = MODEL.feature_names.map((name, i) =>
    (readings[name] - MODEL.scaler_mean[i]) / MODEL.scaler_std[i]);
  let score = MODEL.init;
  for (const tree of MODEL.trees) {
    let node = 0;
    while (tree.children_left[node] !== -1) {
      node = x[tree.feature[node]] <= tree.threshold[node]
        ? tree.children_left[node]
        : tree.children_right[node];
    }
    score += MODEL.learning_rate * tree.value[node];
  }
  return Math.max(0, score);
}

const inputsEl = document.getElementById('inputs');
const examplesEl = document.getElementById('examples');
const rulEl = document.getElementById('rul');
const barEl = document.getElementById('bar-fill');
const verdictEl = document.getElementById('verdict');
const truthEl = document.getElementById('truth');
let currentExample = null;

document.getElementById('cap').textContent = MODEL.metadata.rul_cap;
document.getElementById('rmse').textContent = MODEL.metadata.test_rmse_cycles;
document.getElementById('mae').textContent = MODEL.metadata.test_mae_cycles;

// Build example buttons
MODEL.examples.forEach((ex, i) => {
  const btn = document.createElement('button');
  btn.className = 'ex-btn';
  btn.innerHTML = `<strong>Engine ${ex.engine}</strong><span>${ex.stage} degradation - cycle ${ex.cycle}</span>`;
  btn.addEventListener('click', () => {
    document.querySelectorAll('.ex-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    loadExample(ex);
  });
  examplesEl.appendChild(btn);
  if (i === 0) btn.classList.add('active');
});

// Build input fields
const fields = {};
MODEL.feature_names.forEach(name => {
  const label = document.createElement('label');
  label.className = 'field';
  const span = document.createElement('span');
  span.textContent = name.replace('_', ' ');
  const input = document.createElement('input');
  input.type = 'number';
  input.step = 'any';
  input.addEventListener('input', run);
  label.appendChild(span);
  label.appendChild(input);
  inputsEl.appendChild(label);
  fields[name] = input;
});

function loadExample(ex) {
  currentExample = ex;
  MODEL.feature_names.forEach(name => { fields[name].value = ex.readings[name]; });
  run();
}

function run() {
  const readings = {};
  let ok = true;
  MODEL.feature_names.forEach(name => {
    const v = parseFloat(fields[name].value);
    if (Number.isNaN(v)) ok = false;
    readings[name] = v;
  });
  if (!ok) { rulEl.textContent = '--'; return; }
  const rul = predict(readings);
  rulEl.textContent = rul.toFixed(0);
  const pct = Math.min(100, (rul / MODEL.metadata.rul_cap) * 100);
  barEl.style.width = pct + '%';
  barEl.className = rul < 25 ? 'danger' : rul < 60 ? 'warn' : 'ok';
  verdictEl.textContent =
    (rul < 25 ? 'Simulated status: severe degradation.' :
    rul < 60 ? 'Simulated status: moderate wear.' :
               'Simulated status: healthy range.') +
    ' Benchmark demo on research data, not a maintenance recommendation.';
  if (currentExample) {
    truthEl.textContent =
      `Ground truth for engine ${currentExample.engine}: ` +
      `${currentExample.true_rul} cycles actually remained.`;
  }
}

loadExample(MODEL.examples[0]);
