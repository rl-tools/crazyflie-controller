import test from 'node:test';
import assert from 'node:assert/strict';
import { CrazyflieBluetooth, PolicyStream, parameterCommand } from '../dist/crazyflie.mjs';
import { BatteryTelemetry } from '../dist/battery-telemetry.mjs';
import { radio } from './helpers/radio.mjs';

const settle = () => new Promise(resolve => setImmediate(resolve));
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
async function connected(options = {}) {
  const fake = radio(options);
  let battery;
  const client = new CrazyflieBluetooth({ bluetooth: fake.bluetooth, onPacket: packet => battery?.receive(packet) });
  battery = new BatteryTelemetry(client, { timeout: 50, pauseDelay: 5 });
  await client.connect();
  return { fake, client, battery };
}

test('standard battery subscription discovers fragmented names and cleans up only its owned block', async () => {
  const { fake, client, battery } = await connected({ occupied: true });
  try {
    await battery.start();
    assert.equal(battery.session.block, 1);
    fake.sample(1, 1000, 3.92, 1);
    assert.equal(battery.model.snapshot.state, 'live');
    assert.equal(battery.model.sample.level, 50);
    assert.equal(battery.model.sample.power, 1);
    assert.equal(battery.session.fields.length, 3);
    await battery.stop();
    assert.deepEqual([...fake.blocks.keys()], [0]);
    assert.equal(client.ready, true);
  } finally { client.disconnect(); battery.disconnect(); }
});

test('legacy discovery skips corrupt long replies and subscribes to voltage/state without disconnecting', async () => {
  const { fake, client, battery } = await connected({ legacy: true });
  try {
    await battery.start();
    assert.equal(battery.model.snapshot.state, 'waiting');
    assert.deepEqual(battery.session.fields.map(field => field.name), ['pm.vbat', 'pm.state']);
    fake.sample(battery.session.block, 1000, 3.92, 3);
    assert.equal(battery.model.sample.power, 3);
    assert.equal(battery.model.sample.level, 50);
    assert.equal(client.ready, true);
    await client.writeParameter(parameterCommand('rlt.wn', 'uint8', '4'));
    await battery.stop();
  } finally { client.disconnect(); battery.disconnect(); }
});

test('missing telemetry and setup timeout leave configuration and controller commands usable', async () => {
  for (const options of [{ ignoreInfo: true }, { missingVoltage: true }]) {
    const { client, battery } = await connected(options);
    try {
      await battery.start();
      assert.equal(battery.model.snapshot.state, 'unavailable');
      assert.equal(client.ready, true);
      await client.writeParameter(parameterCommand('rlt.wn', 'uint8', '4'));
      assert.equal(await client.send(Uint8Array.of(0x7d, 1)), true);
    } finally { client.disconnect(); battery.disconnect(); }
  }
});

test('parameter writes preempt discovery; late TOC replies cannot acknowledge a parameter write', async () => {
  const { fake, client, battery } = await connected({ holdEntry: true });
  try {
    const setup = battery.start();
    while (!fake.writes.some(packet => (packet[0] & 0xf3) === 0x50 && packet[1] === 2)) await settle();
    battery.setPaused(true);
    await battery.waitForIdle();
    const write = client.writeParameter(parameterCommand('rlt.wn', 'uint8', '4'));
    fake.releaseEntry();
    await write;
    assert.equal(client.ready, true);
    battery.setPaused(false);
    await setup;
    assert.equal(battery.session.started, true);
    await battery.stop();
  } finally { client.disconnect(); battery.disconnect(); }
});

test('telemetry continues during a 20 Hz hold without background discovery or competing polls', async () => {
  const { fake, client, battery } = await connected();
  const stream = new PolicyStream((packet, allowed) => client.send(packet, allowed), { onChange: active => battery.setPaused(active) });
  try {
    await battery.start();
    const count = fake.writes.length;
    stream.start();
    fake.sample(battery.session.block, 1000);
    await sleep(180);
    stream.stop();
    assert.ok(stream.count >= 3);
    assert.equal(battery.model.snapshot.state, 'live');
    assert.ok(fake.writes.slice(count).every(packet => packet[0] === 0x7d));
    await battery.stop();
  } finally { stream.stop(); client.disconnect(); battery.disconnect(); }
});

test('reconnect verifies cached log IDs and clears sample history', async () => {
  const { fake, client, battery } = await connected();
  try {
    await battery.start();
    fake.sample(battery.session.block);
    assert.equal(battery.model.history.length, 1);
    await battery.stop();
    client.disconnect();
    battery.disconnect();
    await client.connect();
    const before = fake.writes.length;
    await battery.start();
    assert.equal(battery.model.sample, null);
    assert.equal(battery.model.history.length, 0);
    const ids = fake.writes.slice(before).filter(packet => (packet[0] & 0xf3) === 0x50 && packet[1] === 2).map(packet => packet[2]);
    assert.deepEqual(ids, [0, 2, 3]);
    await battery.stop();
  } finally { client.disconnect(); battery.disconnect(); }
});

test('reconnect discovers power state after a missed table reply', async () => {
  const { fake, client, battery } = await connected({ dropEntryOnce: 'pm.state' });
  try {
    await battery.start();
    fake.sample(battery.session.block, 1000, 3.92, 1);
    assert.equal(battery.model.sample.power, null);
    await battery.stop();
    client.disconnect();
    await client.connect();
    await battery.start();
    fake.sample(battery.session.block, 1000, 3.92, 1);
    assert.equal(battery.model.sample.power, 1);
    await battery.stop();
  } finally { client.disconnect(); battery.disconnect(); }
});

test('field allocation failure releases the partially configured block and preserves other blocks', async () => {
  const { fake, client, battery } = await connected({ occupied: true, failAppendAt: 1 });
  try {
    await battery.start();
    assert.equal(battery.model.snapshot.state, 'unavailable');
    assert.deepEqual([...fake.blocks.entries()], [[0, []]]);
    assert.equal(client.ready, true);
  } finally { client.disconnect(); battery.disconnect(); }
});

test('disconnect cancels discovery and startup errors release acknowledged blocks', async () => {
  const { fake, client, battery } = await connected({ holdEntry: true });
  const setup = battery.start();
  while (!fake.writes.some(packet => (packet[0] & 0xf3) === 0x50 && packet[1] === 2)) await settle();
  client.disconnect();
  battery.disconnect();
  fake.releaseEntry();
  await setup;
  assert.equal(battery.model.snapshot.state, 'disconnected');
  assert.equal(fake.blocks.size, 0);
  const other = await connected({ startStatus: 12 });
  try {
    await other.battery.start();
    assert.equal(other.battery.model.snapshot.state, 'unavailable');
    assert.equal(other.fake.blocks.size, 0);
    assert.equal(other.client.ready, true);
  } finally { other.client.disconnect(); other.battery.disconnect(); }
});

test('malformed optional cache does not prevent fresh discovery', async () => {
  const { client, battery } = await connected();
  battery.storage = { getItem: () => '[null]', setItem: () => {} };
  try {
    await battery.start();
    assert.equal(battery.session.started, true);
    await battery.stop();
  } finally { client.disconnect(); battery.disconnect(); }
});

test('graceful stop drains a queued create acknowledgement before removing the new block', async () => {
  const { fake, client, battery } = await connected({ polling: true });
  battery.timeout = 250;
  try {
    const setup = battery.start();
    while (!fake.writes.some(packet => (packet[0] & 0xf3) === 0x51 && packet[1] === 6)) await sleep(5);
    assert.equal(fake.blocks.size, 1);
    await battery.stop();
    await setup;
    assert.equal(fake.blocks.size, 0);
    assert.equal(client.ready, true);
    assert.equal(battery.model.snapshot.state, 'disconnected');
  } finally { client.disconnect(); battery.disconnect(); }
});

test('parameter writes drain an in-flight log-control acknowledgement before taking the reply slot', async () => {
  const { fake, client, battery } = await connected({ polling: true });
  battery.timeout = 250;
  try {
    const setup = battery.start();
    while (!fake.writes.some(packet => (packet[0] & 0xf3) === 0x51 && packet[1] === 6)) await sleep(5);
    battery.setPaused(true);
    await battery.waitForIdle();
    await client.writeParameter(parameterCommand('rlt.wn', 'uint8', '4'));
    assert.equal(battery.session.block, 0);
    assert.equal(client.ready, true);
    battery.setPaused(false);
    await setup;
    assert.equal(battery.session.started, true);
    await battery.stop();
    assert.equal(fake.blocks.size, 0);
  } finally { battery.setPaused(false); client.disconnect(); battery.disconnect(); }
});
