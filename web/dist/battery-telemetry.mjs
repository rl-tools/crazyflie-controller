import { BATTERY_TYPES, BatteryHistory, decodeBatterySample, logEntry, logInfo, selectBatteryFields } from './battery.mjs?v=20261130-1';

const cache = new Map();
const abortError = () => new DOMException('Battery setup paused or disconnected.', 'AbortError');
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));

export class BatteryTelemetry {
  constructor(client, { onChange = () => {}, now = () => performance.now(), storage = null,
    timeout = 750, discoveryTimeout = 30000, pauseDelay = 50 } = {}) {
    Object.assign(this, { client, now, storage, timeout, discoveryTimeout, pauseDelay });
    this.model = new BatteryHistory({ now, onChange });
    this.paused = false;
    this.session = null;
  }
  active(session) {
    return this.session === session && !session.stopped && this.client.ready && session.generation === this.client.generation;
  }
  start() {
    this.disconnect();
    const session = { generation: this.client.generation, deferred: 0, stopped: false, block: null, fields: null, started: false };
    this.session = session;
    this.model.connect();
    session.task = this.setup(session).catch(async error => {
      if (this.active(session)) this.model.unavailable(error.message);
      await this.cleanup(session);
    });
    return session.task;
  }
  setPaused(paused) {
    this.paused = paused;
    // Reads can be cancelled safely. A log-control command already sent must
    // finish so ownership is known before another request uses the reply slot.
    if (paused && this.session?.kind === 'read') this.session.abort?.abort();
  }
  async waitForIdle() {
    const session = this.session;
    if (!session?.pending) return;
    // Parameter writes wait here before taking the reply slot. Drain an
    // already-sent log-control acknowledgement even while setup is paused.
    session.draining = true;
    try { await session.pending.catch(() => {}); }
    finally { session.draining = false; }
  }
  disconnect() {
    if (this.session) {
      this.session.stopped = true;
      this.session.abort?.abort();
    }
    this.session = null;
    this.model.disconnect();
  }
  async stop() {
    const session = this.session;
    if (!session) return;
    session.stopped = true;
    if (session.kind === 'read') session.abort?.abort();
    await session.task;
    await this.cleanup(session);
    if (this.session === session) this.disconnect();
  }
  async wait(session) {
    const started = this.now();
    while (this.active(session) && (this.paused || this.client.waiter)) await delay(this.pauseDelay);
    session.deferred += this.now() - started;
    if (!this.active(session)) throw abortError();
  }
  async request(session, packet, matches, kind = 'read', rejectsFrame = null) {
    for (;;) {
      await this.wait(session);
      const controller = new AbortController();
      session.abort = controller;
      session.kind = kind;
      const pending = this.client.request(packet, matches, this.timeout, 'Battery telemetry did not answer.', {
        disconnectOnError: false, signal: controller.signal, rejectsFrame,
        allowed: () => this.active(session) && !this.paused,
        // A graceful stop still drains the acknowledgement of a log-control
        // command already sent, so its block can be identified and removed.
        pollAllowed: () => this.session === session && this.client.ready && session.generation === this.client.generation &&
          (!session.stopped || kind === 'control') && (!this.paused || session.draining),
      });
      session.pending = pending;
      try { return await pending; }
      catch (error) {
        if (error.name !== 'AbortError' || !this.active(session)) throw error;
      } finally {
        if (session.abort === controller) {
          session.abort = null;
          session.pending = null;
          session.kind = null;
        }
      }
    }
  }
  async entry(session, id) {
    const matches = packet => (packet[0] & 0xf3) === 0x50 && packet[1] === 2 &&
      packet.length >= 5 && (packet[2] | packet[3] << 8) === id;
    // Reject a corrupt long TOC reply immediately; never use truncated names.
    const rejectsFrame = this.client.decoder.mode === 'legacy' ? frame =>
      Boolean(frame[0] & 0x80) && (frame[0] & 31) > 19 && matches(frame.slice(1)) : null;
    return logEntry(await this.request(session, Uint8Array.of(0x5c, 2, id & 255, id >> 8), matches, 'read', rejectsFrame), id);
  }
  async discover(session) {
    const info = logInfo(await this.request(session, Uint8Array.of(0x5c, 3),
      packet => (packet[0] & 0xf3) === 0x50 && packet[1] === 3 && packet.length === 10));
    const key = `crazyflie.batteryToc.v2.${info.crc}.${info.count}.${this.client.decoder.mode}`;
    let cached = cache.get(key);
    try { cached ??= JSON.parse(this.storage?.getItem(key) || 'null'); } catch { /* Optional cache. */ }
    if (Array.isArray(cached) && cached.length >= 1 && cached.length <= 3 &&
        cached.every(entry => entry && Number.isInteger(entry.id) && entry.id >= 0 && entry.id < info.count &&
          Object.hasOwn(BATTERY_TYPES, entry.name) && entry.type === BATTERY_TYPES[entry.name])) {
      try {
        const verified = [];
        for (const expected of cached) {
          const actual = await this.entry(session, expected.id);
          if (actual.name !== expected.name || actual.type !== expected.type) throw new Error('Battery log table changed.');
          verified.push(actual);
        }
        return selectBatteryFields(verified);
      } catch (error) { if (!this.active(session)) throw error; }
    }
    const entries = [];
    const missing = new Set(['pm.vbat', 'pm.state']);
    if (this.client.decoder.mode !== 'legacy') missing.add('pm.batteryLevel');
    let skippedEntries = false;
    const started = this.now();
    const deferred = session.deferred;
    for (let id = 0; id < info.count && missing.size; ++id) {
      if (this.now() - started - (session.deferred - deferred) > this.discoveryTimeout) {
        skippedEntries = true;
        break;
      }
      try {
        const entry = await this.entry(session, id);
        if (entry.type === BATTERY_TYPES[entry.name]) {
          entries.push(entry);
          missing.delete(entry.name);
        }
      } catch (error) {
        if (!this.active(session)) throw error;
        skippedEntries = true;
      }
    }
    const fields = selectBatteryFields(entries);
    // Use partial readings now, then look for the missing fields on reconnect.
    if (skippedEntries && missing.size) return fields;
    cache.set(key, fields);
    // Keep reconnects fast without retaining unbounded tables in memory.
    if (cache.size > 8) cache.delete(cache.keys().next().value);
    try { this.storage?.setItem(key, JSON.stringify(fields)); } catch { /* Optional cache. */ }
    return fields;
  }
  async control(session, command, block, data = []) {
    const reply = await this.request(session, Uint8Array.of(0x5d, command, block, ...data), packet =>
      (packet[0] & 0xf3) === 0x51 && packet.length === 4 && packet[1] === command && packet[2] === block, 'control');
    return reply[3];
  }
  async setup(session) {
    session.fields = await this.discover(session);
    // An append can fail after allocating fields. Acquire the empty block first so cleanup owns it.
    for (let block = 0; block < 16; ++block) {
      const status = await this.control(session, 6, block);
      if (status === 17) continue; // EEXIST: leave another client's block alone.
      if (status !== 0) throw new Error(`Battery logging could not start (firmware error ${status}).`);
      session.block = block;
      break;
    }
    if (session.block === null) throw new Error('No free log block for battery telemetry.');
    const settings = session.fields.flatMap(field => [field.type, field.id & 255, field.id >> 8]);
    const appendStatus = await this.control(session, 7, session.block, settings);
    if (appendStatus !== 0) throw new Error(`Could not add battery log fields (firmware error ${appendStatus}).`);
    const status = await this.control(session, 8, session.block, [0xe8, 0x03]); // 1000 ms.
    if (status !== 0) throw new Error(`Battery logging could not start (firmware error ${status}).`);
    session.started = true;
  }
  receive(packet) {
    const session = this.session;
    if (!session || !this.active(session) || !session.started) return;
    const sample = decodeBatterySample(packet, session.block, session.fields);
    if (sample) this.model.add(sample);
  }
  async cleanup(session) {
    if (session.block === null || session.cleaning || !this.client.ready || session.generation !== this.client.generation) return;
    session.cleaning = true;
    const block = session.block;
    // A graceful disconnect stops/deletes only a positively acknowledged block.
    // Lost links are handled locally; the firmware resets logging on link loss.
    for (const command of [4, 2]) {
      while (this.client.ready && session.generation === this.client.generation && (this.paused || this.client.waiter)) await delay(this.pauseDelay);
      if (!this.client.ready || session.generation !== this.client.generation) break;
      try {
        session.kind = 'control';
        session.pending = this.client.request(Uint8Array.of(0x5d, command, block), packet =>
          (packet[0] & 0xf3) === 0x51 && packet.length === 4 && packet[1] === command && packet[2] === block,
        Math.min(300, this.timeout), 'Battery log cleanup did not answer.', { disconnectOnError: false });
        await session.pending;
      } catch { /* Disconnect is still possible if telemetry cleanup fails. */ }
      finally { session.pending = null; session.kind = null; }
    }
    session.block = null;
  }
}
