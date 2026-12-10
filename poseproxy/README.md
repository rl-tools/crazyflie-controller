# poseproxy

Streams rigid-body poses from any mocap system to a browser. Requires Python 3.10+.

Run with uv (no manual installation):

```sh
uvx poseproxy --demo
```

For Vicon, the subcommand starts both the adapter and WebSocket server:

```sh
uvx --from 'poseproxy[vicon]' poseproxy vicon --host 192.154.4.124 --subject voxl2_1,voxl2_5
uvx --from 'poseproxy[vicon]' poseproxy vicon --host 192.154.4.124 --list
```

Alternatively, `pip install 'poseproxy[vicon]'`, then run `poseproxy vicon ...`.
`--host` selects Vicon. `--subject` takes comma-separated names (default: `crazyflie`); each message carries the visible ones, and unknown names fail with the available list. `--segment NAME` overrides the root segment of a single subject.
The WebSocket server defaults to `127.0.0.1:8765`; change with `--bind`/`--port`.
`--list` prints object names and exits. Stop streaming with Ctrl-C.

## Print or record poses

With the server running, use a second terminal to print one JSON object per line.
Each line is flushed as it arrives. Redirect stdout to record the stream.

```sh
poseproxy cat
poseproxy cat ws://127.0.0.1:9000/pose > poses.jsonl
```

The default URL is `ws://127.0.0.1:8765/pose`. Ctrl-C stops the client.

## Pose API

Connect to `ws://127.0.0.1:8765/pose`. Each text message maps subject names to poses:

```json
{"crazyflie":{"timestamp":1789600000.125,"frame":184223,"position":[0.1,-0.2,0.5],"quaternion":[1,0,0,0]}}
```

- Subject names are non-empty strings. The Vicon adapter uses the `--subject` names; the demo uses `demo`.
- `timestamp`: Unix seconds when the sample was captured, as estimated by the producer. Vicon: receipt time minus the SDK's reported total latency.
- `frame` (optional): non-negative integer frame counter of the mocap system, shared by all subjects of a message. Gaps reveal dropped frames; frame differences divided by the capture rate give jitter-free sample intervals.
- `position`: meters, right-handed world frame: X forward, Y left, Z up.
- `quaternion`: normalized `[w,x,y,z]`, rotating body-local vectors into world coordinates.

All values must be finite numbers. The Vicon adapter converts millimeters to meters
and preserves the SDK's quaternion order.

Version 0.0.5 nests each pose under its subject name on stdin and `/pose`; 0.0.3 changed the quaternion order from `[x,y,z,w]` to `[w,x,y,z]`. Update producers and consumers together. Both quaternion orders pass validation.

The stream is read-only. A message with any invalid pose is skipped whole. Producers leave occluded subjects out and send nothing when no subject is visible, so tracking loss means silence; clients should detect stale data per subject. Slow clients skip pending messages; new connections receive only new messages. Input EOF stops the server.

Other adapters must emit this format as flushed, newline-delimited JSON to
stdout, with diagnostics on stderr:

```sh
python -u my_mocap_adapter.py | poseproxy
```

## Browser

Run Python on the browser's computer. From a Connect button handler:

```js
const response = await fetch("http://127.0.0.1:8765/health");
if (!response.ok) throw new Error("Pose server unavailable");
const socket = new WebSocket("ws://127.0.0.1:8765/pose");
socket.onmessage = ({data}) => console.log(JSON.parse(data));
```

Grant Chrome's local/loopback permission. Allowed origins: `https://rc.rl.tools`,
`http://localhost:8000`, `http://127.0.0.1:8000`; extend with `--allow-origin URL`.
`/health` returns `last_pose_age_s` (`null` before any sample).

From the repository root: `pip install ./poseproxy`.
Tests: `python -B -m unittest discover -s poseproxy/tests -v`.
