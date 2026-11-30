import test from 'node:test';
import assert from 'node:assert/strict';
import { BATTERY_TYPES, BatteryHistory, decodeBatterySample, estimateCharge, logEntry, logInfo, selectBatteryFields, voltageSparkline } from '../dist/battery.mjs';

const fields = [{ name: 'pm.vbat', id: 1, type: 7 }, { name: 'pm.batteryLevel', id: 2, type: 1 }, { name: 'pm.state', id: 3, type: 4 }];
function samplePacket({ voltage = 3.95, level = 60, power = 0, timestamp = 1234, block = 9 } = {}) {
  const packet = Uint8Array.of(0x52, block, timestamp & 255, timestamp >> 8 & 255, timestamp >> 16 & 255, 0, 0, 0, 0, level, power);
  new DataView(packet.buffer).setFloat32(5, voltage, true);
  return packet;
}

test('battery log information and complete names use the firmware V2 wire format', () => {
  const info = logInfo(Uint8Array.of(0x5c, 3, 0x23, 1, 0x78, 0x56, 0x34, 0x12, 16, 128));
  assert.deepEqual(info, { count: 291, crc: 0x12345678 });
  const entry = Uint8Array.of(0x5c, 2, 1, 1, 7, ...new TextEncoder().encode('pm\0vbat\0'));
  assert.deepEqual(logEntry(entry, 257), { id: 257, name: 'pm.vbat', type: 7 });
  assert.throws(() => logEntry(entry.slice(0, -1), 257), /Incomplete/);
  assert.throws(() => logEntry(entry, 1), /Invalid/);
  assert.throws(() => logInfo(new Uint8Array(9)), /Invalid/);
  assert.deepEqual(selectBatteryFields(fields), fields);
  assert.throws(() => selectBatteryFields([{ name: 'pm.vbat', type: 1, id: 1 }]), /unavailable/);
});

test('battery samples validate block, size, values and log types', () => {
  const sample = decodeBatterySample(samplePacket(), 9, fields);
  assert.ok(Math.abs(sample.voltage - 3.95) < 1e-6);
  assert.deepEqual({ ...sample, voltage: 3.95 }, { voltage: 3.95, level: 60, power: 0, timestamp: 1234 });
  for (const packet of [samplePacket({ block: 8 }), samplePacket().slice(0, -1), samplePacket({ voltage: NaN }),
    samplePacket({ voltage: Infinity }), samplePacket({ voltage: 0 }), samplePacket({ level: 101 }), samplePacket({ power: 5 })]) {
    assert.equal(decodeBatterySample(packet, 9, fields), null);
  }
  assert.equal(decodeBatterySample(samplePacket(), 9, [{ ...fields[0], type: 2 }, ...fields.slice(1)]), null);
});

test('legacy voltage estimates match the firmware curve, including its 90 percent ceiling', () => {
  for (const [voltage, expected] of [[2.9, 0], [3.00, 0], [3.78, 10], [3.79, 20], [3.92, 50], [4.10, 90], [4.20, 90]]) {
    assert.equal(estimateCharge(voltage), expected);
  }
  const mvField = { name: 'pm.vbatMV', type: BATTERY_TYPES['pm.vbatMV'], id: 1 };
  for (const [step, mv] of [3000, 3780, 3830, 3870, 3890, 3920, 3960, 4000, 4040, 4100].entries()) {
    const voltage = mv / 1000;
    const floatPacket = samplePacket({ voltage }).slice(0, 9);
    const mvPacket = Uint8Array.of(0x52, 9, 0, 0, 0, mv & 255, mv >> 8);
    const mvSample = decodeBatterySample(mvPacket, 9, [mvField]);
    assert.equal(mvSample.voltage, voltage);
    assert.equal(mvSample.level, step * 10);
    assert.equal(decodeBatterySample(floatPacket, 9, [fields[0]]).level, step * 10);
  }
});

test('history marks stale samples, rejects duplicate/late timestamps, unwraps time, and resets on reconnect', () => {
  let now = 100;
  const history = new BatteryHistory({ now: () => now });
  assert.equal(history.snapshot.state, 'disconnected');
  history.connect();
  assert.equal(history.snapshot.state, 'waiting');
  const sample = { voltage: 3.9, level: 50, power: 0, timestamp: 0xffffff - 499 };
  history.add(sample);
  now += 1000;
  history.add({ ...sample, timestamp: 500 });
  assert.equal(history.sample.time, 1100);
  now += 3000;
  assert.equal(history.snapshot.state, 'stale');
  history.add({ ...sample, timestamp: 500 });
  history.add({ ...sample, timestamp: 499 });
  assert.equal(history.snapshot.state, 'stale');
  history.add({ ...sample, timestamp: 3500 });
  assert.equal(history.snapshot.state, 'live');
  history.disconnect();
  assert.equal(history.snapshot.state, 'disconnected');
  history.add({ ...sample, timestamp: 4500 });
  assert.equal(history.history.length, 3);
  history.connect();
  assert.equal(history.sample, null);
  assert.deepEqual(history.history, []);
  history.unavailable('No battery log variable.');
  assert.equal(history.snapshot.state, 'unavailable');
});

test('voltage history is bounded and the sparkline uses time, preserves gaps and handles flat/empty data', () => {
  let now = 0;
  const model = new BatteryHistory({ now: () => now });
  model.connect();
  for (let i = 0; i < 1000; ++i) {
    now = i * 1000;
    model.add({ voltage: 3.9, level: 50, power: 0, timestamp: now });
  }
  assert.equal(model.history.length, 900);
  assert.equal(model.history[0].time, 100000);
  const flat = voltageSparkline(model.snapshot.history, now);
  assert.ok(flat.path.includes('L'));
  assert.ok(!flat.path.includes('NaN'));
  assert.equal(flat.last.x, 148);
  const gaps = voltageSparkline([{ time: 1000, voltage: 3.8 }, { time: 2000, voltage: 3.9 }, { time: 8000, voltage: 3.85 }], 8000);
  assert.equal((gaps.path.match(/M/g) || []).length, 2);
  assert.equal((gaps.path.match(/L/g) || []).length, 1);
  assert.deepEqual(voltageSparkline([], now), { path: '', last: null, min: null, max: null });
  now += 901000;
  assert.equal(model.snapshot.history.length, 0);
});

test('sparkline history ranges select older samples and scale their actual times', () => {
  const history = [{ time: 1000, voltage: 3.6 }, { time: 620000, voltage: 3.8 },
    { time: 850000, voltage: 4.0 }, { time: 899000, voltage: 3.9 }];
  const two = voltageSparkline(history, 900000);
  const five = voltageSparkline(history, 900000, 300000);
  const fifteen = voltageSparkline(history, 900000, 900000);
  assert.equal(two.min, 3.9);
  assert.equal(five.min, 3.8);
  assert.equal(fifteen.min, 3.6);
  assert.match(two.path, /^M87\.17,/);
  assert.match(five.path, /^M11\.73,/);
  assert.match(fifteen.path, /^M2\.16,/);
  assert.equal((two.path.match(/M/g) || []).length, 2);
  assert.equal((five.path.match(/M/g) || []).length, 3);
  assert.equal((fifteen.path.match(/M/g) || []).length, 4);
});

test('queued samples are re-anchored to receipt time without losing their spacing', () => {
  const model = new BatteryHistory({ now: () => 10000 });
  model.connect();
  for (let i = 0; i < 4; ++i) model.add({ voltage: 3.9, level: 50, power: 0, timestamp: i * 1000 });
  assert.deepEqual(model.history.map(point => point.time), [7000, 8000, 9000, 10000]);
  const line = voltageSparkline(model.history, 10000);
  assert.equal((line.path.match(/L/g) || []).length, 3);
  assert.equal(line.last.x, 148);
});

test('a delayed sample stays stale until device timestamps catch up', () => {
  let now = 0;
  const model = new BatteryHistory({ now: () => now });
  const sample = { voltage: 3.92, level: 50, power: 1, timestamp: 1000 };
  model.connect();
  model.add(sample);
  now = 10000;
  model.add({ ...sample, timestamp: 2000 });
  assert.equal(model.snapshot.age, 9000);
  assert.equal(model.snapshot.state, 'stale');
  model.add({ ...sample, timestamp: 11000 });
  assert.equal(model.snapshot.age, 0);
  assert.equal(model.snapshot.state, 'live');
});
