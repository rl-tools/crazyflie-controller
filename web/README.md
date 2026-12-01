# Web Bluetooth

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory web/dist
```

Open <http://localhost:8000> in Chrome. Linux: enable `chrome://flags/#enable-experimental-web-platform-features`.

Connect, enter `group.name type value`, then **Write configuration**. Send the learned-controller packet once or hold for 20 Hz. Releasing stops transmission; it does not land.

The editor starts with a figure-eight configuration. Add `# comments` after parameter values or on their own lines; comments and blank lines are ignored.

With legacy nRF firmware, the app blocks long names such as `rlt.motor_warmup`. The pinned nRF firmware includes the BLE framing fix; flash its nRF image to use reliable long replies.

**Battery** starts a 1 Hz log subscription after connecting. It shows voltage, estimated charge, and the firmware's charging/low-power state. Click the voltage sparkline to cycle through **2, 5, and 15 minutes** (default: 2 minutes); the label shows the selected range. The sparkline also supports Enter/Space when focused. History retains up to 900 samples, leaves gaps when samples are missing, and resets on reconnect. Readings are marked **Stale** when the latest sample is at least three seconds old, using the same timestamp as the voltage chart. The firmware's voltage-based charge estimate uses 10% steps and tops out at 90%; **Charged** is reported separately.

Setup shares the Bluetooth queue, pauses for parameter writes or controller transmission, and caches battery log IDs against the log-table CRC while verifying names/types on reconnect. If discovery misses a reply or times out, the panel uses the available readings and checks for missing fields on reconnect. Unsupported telemetry shows **Unavailable** without preventing configuration or controller commands. Legacy BLE falls back to the firmware's voltage curve when the long `pm.batteryLevel` discovery reply cannot be received. A graceful disconnect stops/deletes only this page's acknowledged log block; a lost link cancels local telemetry work.

**Firmware console** shows the Crazyflie's CRTP console output, including startup messages still queued when connected. Capture continues while viewing Parameters or while paused. Use the arrows to page through the last 1,000 lines and **Live** to follow new output. Power-cycle and reconnect to capture a fresh boot; reconnecting alone does not replay messages already consumed.

**Pose** connects to the [local poseproxy server](../poseproxy/README.md), independently of Bluetooth. Start `uvx poseproxy --demo` (or the `poseproxy vicon` subcommand), enter `ws://127.0.0.1:8765/pose`, and click **Connect** in the Pose panel. Allow Chrome's local network permission if prompted. The panel shows the first subject in the stream and needs poseproxy 0.0.5 or newer (subject-keyed messages, W/X/Y/Z quaternions). Position is shown in meters. After one second without a sample, the display is marked **STALE**. **Disconnect** also cancels a pending connection.

The current legacy nRF BLE transmitter loses a byte in long packets and clears some early packets. The console marks missing data with `⟦…⟧`; it cannot recover the original text. This recovery is display-only and does not relax parameter acknowledgement validation. Idle null-packet polling keeps console output arriving without changing parameters or sending controller commands.

Tests: `node --test web/tests/*.test.mjs`.

The stylesheet, entry module, and changed module imports carry an asset revision (`v=20261130-1`) so cached files from an older page cannot break the battery layout. Bump those revisions together when publishing changes to these assets.
