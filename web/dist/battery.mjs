// Logging types and the charge curve match the bundled STM32 firmware.
export const BATTERY_TYPES = { 'pm.vbat': 7, 'pm.vbatMV': 2, 'pm.batteryLevel': 1, 'pm.state': 4 };
const sizes = { 1: 1, 2: 2, 4: 1, 7: 4 };
const curve = Float32Array.of(3.00, 3.78, 3.83, 3.87, 3.89, 3.92, 3.96, 4.00, 4.04, 4.10);
export const POWER_STATES = ['Battery', 'Charging', 'Charged', 'Low power', 'Shutdown'];
export const HISTORY_MINUTES = [2, 5, 15];
export const HISTORY_MS = HISTORY_MINUTES.at(-1) * 60000;
export const STALE_MS = 3000;

export function estimateCharge(voltage) {
  const batteryVoltage = Math.fround(voltage);
  let step = 0;
  while (step < curve.length - 1 && batteryVoltage > curve[step]) ++step;
  return step * 10;
}

export function logInfo(packet) {
  if (packet.length !== 10 || (packet[0] & 0xf3) !== 0x50 || packet[1] !== 3) throw new Error('Invalid log information reply.');
  const view = new DataView(packet.buffer, packet.byteOffset, packet.byteLength);
  return { count: view.getUint16(2, true), crc: view.getUint32(4, true) };
}

export function logEntry(packet, id) {
  if (packet.length < 9 || (packet[0] & 0xf3) !== 0x50 || packet[1] !== 2 ||
      (packet[2] | packet[3] << 8) !== id) throw new Error('Invalid log variable reply.');
  const groupEnd = packet.indexOf(0, 5);
  const nameEnd = packet.indexOf(0, groupEnd + 1);
  if (groupEnd <= 5 || nameEnd <= groupEnd + 1 || nameEnd !== packet.length - 1) throw new Error('Incomplete log variable name.');
  const decode = bytes => String.fromCharCode(...bytes);
  const group = decode(packet.slice(5, groupEnd));
  const name = decode(packet.slice(groupEnd + 1, nameEnd));
  if (!/^[A-Za-z0-9_]+$/.test(group) || !/^[A-Za-z0-9_]+$/.test(name)) throw new Error('Invalid log variable name.');
  return { id, name: `${group}.${name}`, type: packet[4] & 15 };
}

export function selectBatteryFields(entries) {
  const find = name => entries.find(entry => entry.name === name && entry.type === BATTERY_TYPES[name]);
  const voltage = find('pm.vbat') || find('pm.vbatMV');
  if (!voltage) throw new Error('Battery voltage is unavailable in this firmware.');
  return [voltage, find('pm.batteryLevel'), find('pm.state')].filter(Boolean);
}

export function decodeBatterySample(packet, block, fields) {
  const length = 5 + fields.reduce((total, field) => total + (sizes[field.type] || 0), 0);
  if ((packet[0] & 0xf3) !== 0x52 || packet[1] !== block || packet.length !== length) return null;
  const view = new DataView(packet.buffer, packet.byteOffset, packet.byteLength);
  const values = {};
  let offset = 5;
  for (const field of fields) {
    const size = sizes[field.type];
    if (!size || field.type !== BATTERY_TYPES[field.name]) return null;
    values[field.name] = field.type === 7 ? view.getFloat32(offset, true) : field.type === 2
      ? view.getUint16(offset, true) : field.type === 4 ? view.getInt8(offset) : view.getUint8(offset);
    offset += size;
  }
  const voltage = values['pm.vbat'] ?? values['pm.vbatMV'] / 1000;
  const level = values['pm.batteryLevel'] ?? estimateCharge(voltage);
  const power = values['pm.state'] ?? null;
  if (!Number.isFinite(voltage) || voltage <= 0 || voltage > 6 || level < 0 || level > 100 ||
      (power !== null && (power < 0 || power >= POWER_STATES.length))) return null;
  return { voltage, level, power, timestamp: packet[2] | packet[3] << 8 | packet[4] << 16 };
}

export class BatteryHistory {
  constructor({ now = () => performance.now(), onChange = () => {} } = {}) {
    Object.assign(this, { now, onChange });
    this.state = 'disconnected';
    this.history = [];
    this.sample = null;
    this.message = '';
  }
  connect() {
    this.state = 'waiting';
    this.history = [];
    this.sample = null;
    this.message = 'Waiting for battery telemetry.';
    this.onChange();
  }
  disconnect() { this.state = 'disconnected'; this.message = ''; this.onChange(); }
  unavailable(message) { this.state = 'unavailable'; this.message = message; this.onChange(); }
  add(sample) {
    if (!['waiting', 'live'].includes(this.state)) return;
    const receivedAt = this.now();
    const delta = this.sample ? (sample.timestamp - this.sample.timestamp + 0x1000000) % 0x1000000 : 0;
    // Duplicate/late samples cannot refresh the age; unwrap the 24-bit clock.
    if (this.sample && (delta === 0 || delta >= 0x800000)) return;
    let time = this.sample ? this.sample.time + delta : receivedAt;
    // A burst of queued samples can advance the device clock faster than their
    // delivery. Re-anchor to the newest receipt while preserving sample spacing.
    if (time > receivedAt) {
      const shift = time - receivedAt;
      this.history = this.history.map(point => ({ ...point, time: point.time - shift }));
      time = receivedAt;
    }
    this.sample = { ...sample, time };
    this.history.push(this.sample);
    this.history = this.history.filter(point => point.time >= time - HISTORY_MS).slice(-(HISTORY_MS / 1000));
    this.state = 'live';
    this.message = '';
    this.onChange();
  }
  get snapshot() {
    const now = this.now();
    const age = this.sample ? Math.max(0, now - this.sample.time) : null;
    return { state: this.state === 'live' && age >= STALE_MS ? 'stale' : this.state,
      sample: this.sample, age, message: this.message, now,
      history: this.history.filter(point => point.time >= now - HISTORY_MS) };
  }
}

export function voltageSparkline(history, now, historyMs = HISTORY_MINUTES[0] * 60000, width = 150, height = 28) {
  const points = history.filter(point => point.time >= now - historyMs && point.time <= now + 1000);
  if (!points.length) return { path: '', last: null, min: null, max: null };
  const min = Math.min(...points.map(point => point.voltage));
  const max = Math.max(...points.map(point => point.voltage));
  const span = Math.max(0.10, max - min);
  const bottom = (min + max - span) / 2 - 0.02;
  let previous;
  let last;
  const path = points.map(point => {
    const x = Math.min(width - 2, Math.max(2, 2 + (point.time - (now - historyMs)) / historyMs * (width - 4)));
    const y = height - 2 - (point.voltage - bottom) / (span + 0.04) * (height - 4);
    const command = !previous || point.time - previous.time > 1500 ? 'M' : 'L';
    previous = point;
    last = { x, y };
    return `${command}${x.toFixed(2)},${y.toFixed(2)}`;
  }).join(' ');
  return { path, last, min, max };
}
