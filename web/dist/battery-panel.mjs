import { HISTORY_MINUTES, POWER_STATES, voltageSparkline } from './battery.mjs?v=20261130-1';

export function mountBatteryPanel(root, model) {
  const get = id => root.querySelector(`#${id}`);
  const level = get('battery-level');
  const voltage = get('battery-voltage');
  const stateLabel = get('battery-state');
  const fill = get('battery-fill');
  const path = get('battery-path');
  const dot = get('battery-dot');
  const chart = get('battery-chart');
  const title = get('battery-chart-title');
  const range = get('battery-range');
  const rangeLabel = get('battery-range-label');
  const text = (element, value) => { if (element.textContent !== value) element.textContent = value; };
  let timer;
  let rangeIndex = 0;

  function render() {
    const { state, sample, age, message, history, now } = model.snapshot;
    const status = state === 'live' ? POWER_STATES[sample.power] || 'Live' :
      ({ disconnected: 'Disconnected', waiting: 'Waiting', unavailable: 'Unavailable', stale: 'Stale' })[state];
    root.dataset.state = state;
    root.dataset.power = state === 'live' ? String(sample.power) : '';
    text(level, sample ? `~${sample.level}%` : '—%');
    text(voltage, sample ? `${sample.voltage.toFixed(2)} V` : '— V');
    text(stateLabel, status);
    fill.setAttribute('width', sample ? (sample.level / 100 * 17).toFixed(2) : '0');
    const details = [`Battery: ${status}.`, sample ? `Estimated charge ${sample.level}%, ${sample.voltage.toFixed(2)} volts.` : message,
      age === null ? '' : `Last sample ${(age / 1000).toFixed(1)} seconds ago.`, 'Charge is estimated from voltage.'].filter(Boolean).join(' ');
    root.setAttribute('aria-label', details);
    root.title = details;
    const minutes = HISTORY_MINUTES[rangeIndex];
    const nextMinutes = HISTORY_MINUTES[(rangeIndex + 1) % HISTORY_MINUTES.length];
    text(rangeLabel, `VOLTAGE · ${minutes} MIN`);
    range.title = `Showing the last ${minutes} minutes. Click to show ${nextMinutes} minutes.`;
    range.setAttribute('aria-label', `Battery voltage history: ${minutes} minutes. Activate to show ${nextMinutes} minutes.`);
    const line = voltageSparkline(history, now, minutes * 60000);
    path.setAttribute('d', line.path);
    dot.setAttribute('visibility', line.last ? 'visible' : 'hidden');
    if (line.last) {
      dot.setAttribute('cx', line.last.x.toFixed(2));
      dot.setAttribute('cy', line.last.y.toFixed(2));
    }
    const chartText = line.min === null ? `Battery voltage over the last ${minutes} minutes: no samples.` :
      `Battery voltage over the last ${minutes} minutes, ${line.min.toFixed(2)} to ${line.max.toFixed(2)} volts. Gaps indicate missing samples.`;
    text(title, chartText);
    chart.setAttribute('aria-label', chartText);
  }
  range.addEventListener('click', () => {
    rangeIndex = (rangeIndex + 1) % HISTORY_MINUTES.length;
    render();
  });
  const start = () => { clearInterval(timer); timer = setInterval(render, 250); };
  window.addEventListener('pagehide', () => clearInterval(timer));
  window.addEventListener('pageshow', event => { if (event.persisted) start(); });
  start();
  render();
  return render;
}
