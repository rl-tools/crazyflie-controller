import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { BatteryHistory } from '../dist/battery.mjs';
import { mountBatteryPanel } from '../dist/battery-panel.mjs';
import { radio } from './helpers/radio.mjs';

class Element extends EventTarget {
  constructor(id = '') { super(); this.id = id; this.dataset = {}; this.attributes = new Map(); this.textContent = ''; this.value = ''; this.hidden = false; }
  setAttribute(name, value) { this.attributes.set(name, String(value)); }
  getAttribute(name) { return this.attributes.get(name); }
  querySelector(selector) { return document.getElementById(selector.slice(1)); }
  closest() { return document.getElementById('journal'); }
  getContext() { return { measureText: () => ({ width: 8 }) }; }
}
const storage = () => {
  const values = new Map();
  return { getItem: key => values.get(key) ?? null, setItem: (key, value) => values.set(key, value) };
};
function globals(t, values) {
  const previous = Object.fromEntries(Object.keys(values).map(key => [key, Object.getOwnPropertyDescriptor(globalThis, key)]));
  for (const [key, value] of Object.entries(values)) Object.defineProperty(globalThis, key, { value, configurable: true, writable: true });
  t.after(() => {
    values.window?.dispatchEvent(new Event('pagehide'));
    for (const [key, descriptor] of Object.entries(previous)) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor);
      else delete globalThis[key];
    }
  });
}

const panelElements = () => new Map(['battery', 'battery-level', 'battery-voltage', 'battery-state', 'battery-fill', 'battery-path',
  'battery-dot', 'battery-chart', 'battery-chart-title', 'battery-range', 'battery-range-label'].map(id => [id, new Element(id)]));

test('battery display renders voltage, charging/low-power states, stale age, gaps and accessible labels', t => {
  const elements = panelElements();
  globals(t, { window: new EventTarget(), document: { getElementById: id => elements.get(id) } });
  let now = 0;
  let render;
  const model = new BatteryHistory({ now: () => now, onChange: () => render?.() });
  render = mountBatteryPanel(elements.get('battery'), model);
  const value = id => elements.get(id).textContent;
  assert.equal(value('battery-state'), 'Disconnected');
  model.connect();
  assert.equal(value('battery-state'), 'Waiting');
  model.add({ voltage: 3.92, level: 50, power: 1, timestamp: 1000 });
  assert.equal(value('battery-state'), 'Charging');
  assert.equal(value('battery-level'), '~50%');
  assert.equal(value('battery-voltage'), '3.92 V');
  assert.equal(elements.get('battery-dot').getAttribute('visibility'), 'visible');
  assert.match(elements.get('battery').getAttribute('aria-label'), /Estimated charge 50%/);
  now = 4000;
  render();
  assert.equal(value('battery-state'), 'Stale');
  assert.match(elements.get('battery').title, /4.0 seconds ago/);
  model.add({ voltage: 3.6, level: 10, power: 3, timestamp: 5000 });
  assert.equal(value('battery-state'), 'Low power');
  assert.equal(elements.get('battery').dataset.power, '3');
  assert.equal((elements.get('battery-path').getAttribute('d').match(/M/g) || []).length, 2);
  model.connect();
  assert.equal(value('battery-level'), '—%');
  assert.equal(elements.get('battery-path').getAttribute('d'), '');
  model.unavailable('No logging support.');
  assert.equal(value('battery-state'), 'Unavailable');
  assert.match(elements.get('battery').title, /No logging support/);
});

test('clicking the sparkline cycles through 2, 5 and 15 minutes without discarding history', t => {
  const elements = panelElements();
  globals(t, { window: new EventTarget(), document: { getElementById: id => elements.get(id) } });
  let now = 0;
  let render;
  const model = new BatteryHistory({ now: () => now, onChange: () => render?.() });
  render = mountBatteryPanel(elements.get('battery'), model);
  const button = elements.get('battery-range');
  const label = () => elements.get('battery-range-label').textContent;
  assert.equal(label(), 'VOLTAGE · 2 MIN');
  model.connect();
  for (let i = 0; i < 900; ++i) {
    now = i * 1000;
    model.add({ voltage: i < 300 ? 3.6 : i < 750 ? 3.8 : 4.0, level: 50, power: 0, timestamp: now });
  }
  const path = () => elements.get('battery-path').getAttribute('d');
  const twoMinutePath = path();
  assert.match(elements.get('battery-chart-title').textContent, /4.00 to 4.00/);
  button.dispatchEvent(new Event('click'));
  assert.equal(label(), 'VOLTAGE · 5 MIN');
  assert.match(button.getAttribute('aria-label'), /5 minutes.*show 15 minutes/);
  assert.match(elements.get('battery-chart-title').textContent, /3.80 to 4.00/);
  assert.notEqual(path(), twoMinutePath);
  button.dispatchEvent(new Event('click'));
  assert.equal(label(), 'VOLTAGE · 15 MIN');
  assert.match(button.title, /Click to show 2 minutes/);
  assert.match(elements.get('battery-chart-title').textContent, /3.60 to 4.00/);
  button.dispatchEvent(new Event('click'));
  assert.equal(label(), 'VOLTAGE · 2 MIN');
  assert.equal(path(), twoMinutePath);
  assert.equal(model.history.length, 900);
  button.dispatchEvent(new Event('click'));
  model.connect();
  assert.equal(label(), 'VOLTAGE · 5 MIN');
  assert.equal(path(), '');
  assert.match(elements.get('battery-chart-title').textContent, /last 5 minutes: no samples/);
});

test('full app starts battery logging, displays samples, writes commented defaults and disconnects cleanly', async t => {
  const html = readFileSync(new URL('../dist/index.html', import.meta.url), 'utf8');
  const elements = new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(match => [match[1], new Element(match[1])]));
  elements.set('journal', new Element('journal'));
  elements.get('configuration').value = html.match(/<textarea\b[^>]*>([\s\S]*?)<\/textarea>/)[1];
  elements.get('console-page').hidden = true;
  const document = new EventTarget();
  document.getElementById = id => elements.get(id);
  document.createElement = () => new Element();
  document.querySelectorAll = () => [];
  document.hidden = false;
  const window = new EventTarget();
  window.isSecureContext = true;
  const fake = radio();
  globals(t, { document, window, navigator: { bluetooth: fake.bluetooth }, localStorage: storage(), sessionStorage: storage(),
    ResizeObserver: class { observe() {} },
    requestAnimationFrame: fn => setTimeout(fn, 0), cancelAnimationFrame: timer => clearTimeout(timer),
    getComputedStyle: () => ({ font: '12px monospace', paddingLeft: '7', paddingRight: '7', paddingTop: '7', paddingBottom: '7', lineHeight: '18' }) });
  const until = async condition => {
    const deadline = Date.now() + 1500;
    while (!condition()) {
      assert.ok(Date.now() < deadline, 'UI operation did not complete');
      await new Promise(resolve => setImmediate(resolve));
    }
  };
  await import(`../dist/app.mjs?battery-ui-test=${Date.now()}`);
  assert.equal(elements.get('battery-state').textContent, 'Disconnected');
  assert.equal(elements.get('line-count').textContent, '7 parameters');
  elements.get('connect').dispatchEvent(new Event('click'));
  await until(() => fake.writes.some(packet => (packet[0] & 0xf3) === 0x51 && packet[1] === 8));
  await new Promise(resolve => setImmediate(resolve));
  const block = [...fake.blocks.keys()][0];
  fake.sample(block, 1000, 3.96, 2);
  assert.equal(elements.get('battery-state').textContent, 'Charged');
  assert.equal(elements.get('battery-voltage').textContent, '3.96 V');
  assert.equal(elements.get('apply').disabled, false);
  elements.get('apply').dispatchEvent(new Event('click'));
  await until(() => elements.get('write-status').textContent === '7 / 7 acknowledged');
  assert.equal(fake.writes.filter(packet => (packet[0] & 0xf3) === 0x23).length, 7);
  elements.get('connect').dispatchEvent(new Event('click'));
  assert.equal(elements.get('connect').disabled, true);
  assert.equal(elements.get('hold').disabled, true);
  await until(() => !fake.device.gatt.connected);
  assert.equal(fake.blocks.size, 0);
  assert.equal(elements.get('battery-state').textContent, 'Disconnected');
  assert.equal(elements.get('hold').disabled, true);
});
