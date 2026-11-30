import assert from 'node:assert/strict';
import { CRTP, CRTP_DOWN } from '../../dist/crazyflie.mjs';
const settle = () => new Promise(resolve => setImmediate(resolve));

let crc = 100;
export function radio({ legacy = false, ignoreInfo = false, holdEntry = false, missingVoltage = false,
  dropEntryOnce = null, occupied = false, failAppendAt = null, startStatus = 0, polling = false } = {}) {
  const entries = [{ name: missingVoltage ? 'pm.other' : 'pm.vbat', type: 7 },
    { name: 'other.long_variable_name', type: 7 }, { name: 'pm.batteryLevel', type: 1 }, { name: 'pm.state', type: 4 }];
  const writes = [];
  const blocks = new Map(occupied ? [[0, []]] : []);
  const down = new EventTarget();
  down.startNotifications = async () => down;
  const notify = packet => {
    const header = 0x80 | (legacy ? packet.length : packet.length - 1);
    const frames = packet.length <= 19 ? [Uint8Array.of(header, ...packet)] : [Uint8Array.of(header, ...packet.slice(0, 19)),
      legacy ? Uint8Array.of(header, ...packet.slice(20), 0x58) : Uint8Array.of(0, ...packet.slice(19))];
    for (const bytes of frames) {
      down.value = new DataView(bytes.buffer);
      down.dispatchEvent(new Event('characteristicvaluechanged'));
    }
  };
  const tocCrc = ++crc;
  const pending = [];
  const respond = packet => polling ? pending.push(packet) : notify(packet);
  const info = () => respond(Uint8Array.of(0x50, 3, entries.length, 0, tocCrc & 255, tocCrc >> 8, 0, 0, 16, 128));
  let holding = holdEntry;
  let heldId;
  const entryReply = id => respond(Uint8Array.of(0x50, 2, id & 255, id >> 8, entries[id].type,
    ...new TextEncoder().encode(entries[id].name.replace('.', '\0') + '\0')));
  const handle = packet => {
    writes.push(packet.slice());
    if (polling && pending.length) notify(pending.shift());
    const header = packet[0] & 0xf3;
    if (header === 0x20 && packet[1] === 3) respond(Uint8Array.of(0x20, 3, 4, 0, 0, 0, 0, 0));
    else if (header === 0x23 && packet[1] === 0) {
      const nameEnd = packet.indexOf(0, packet.indexOf(0, 2) + 1);
      respond(Uint8Array.of(0x23, ...packet.slice(1, nameEnd + 1), 0));
    } else if (header === 0x50 && packet[1] === 3) { if (!ignoreInfo) info(); }
    else if (header === 0x50 && packet[1] === 2) {
      const id = packet[2] | packet[3] << 8;
      if (entries[id].name === dropEntryOnce) dropEntryOnce = null;
      else if (holding) heldId = id;
      else entryReply(id);
    } else if (header === 0x51) {
      const [command, block] = packet.slice(1);
      let status = 0;
      if (command === 6) {
        if (blocks.has(block)) status = 17;
        else blocks.set(block, []);
      }
      // Firmware allocates the block before appending fields and retains it on failure.
      if ((command === 6 || command === 7) && status === 0) {
        const fields = blocks.get(block);
        assert.ok(fields, 'appending fields requires an allocated block');
        for (let offset = 3; offset < packet.length; offset += 3) {
          if (fields.length === failAppendAt) {
            status = 12; // ENOMEM
            break;
          }
          const id = packet[offset + 1] | packet[offset + 2] << 8;
          assert.equal(packet[offset], entries[id].type);
          fields.push(entries[id]);
        }
      } else if (command === 8) {
        assert.deepEqual([...packet.slice(3)], [0xe8, 0x03]);
        status = startStatus;
      } else if (command === 2) blocks.delete(block);
      assert.notEqual(command, 5, 'never reset another client\'s logs');
      respond(Uint8Array.of(0x51, command, block, status));
    }
  };
  let busy = false;
  let prefix;
  const characteristic = uuid => ({ async writeValueWithResponse(frame) {
    assert.equal(busy, false, 'one GATT operation at a time');
    busy = true;
    await settle();
    if (uuid === CRTP) handle(frame);
    else if (frame[0] & 0x80) prefix = frame.slice(1);
    else handle(Uint8Array.of(...prefix, ...frame.slice(1)));
    busy = false;
  } });
  const device = new EventTarget();
  device.name = 'Crazyflie-test';
  device.gatt = { connected: false, async connect() { this.connected = true; return this; },
    async getPrimaryService() { return { getCharacteristic: async uuid => uuid === CRTP_DOWN ? down : characteristic(uuid) }; },
    disconnect() { this.connected = false; device.dispatchEvent(new Event('gattserverdisconnected')); } };
  const bluetooth = { async requestDevice() { return device; } };
  return { bluetooth, writes, blocks, notify, device,
    releaseEntry() { holding = false; if (heldId !== undefined) entryReply(heldId); },
    sample(block, timestamp = 1000, voltage = 3.92, power = 0) {
      const fields = blocks.get(block);
      const values = fields.flatMap(field => {
        if (field.name === 'pm.vbat') {
          const data = new Uint8Array(4); new DataView(data.buffer).setFloat32(0, voltage, true); return [...data];
        }
        return [field.name === 'pm.state' ? power : 50];
      });
      notify(Uint8Array.of(0x52, block, timestamp & 255, timestamp >> 8 & 255, timestamp >> 16 & 255, ...values));
    },
  };
}
