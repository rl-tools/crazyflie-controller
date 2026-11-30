# poseproxy

Streams one rigid body from any mocap system to a browser. Requires Python 3.10+.

Run with uv (no manual installation):

```sh
uvx poseproxy --demo
```

For Vicon, the subcommand starts both the adapter and WebSocket server:

```sh
uvx --from 'poseproxy[vicon]' poseproxy vicon --host 192.154.4.124 --subject crazyflie
uvx --from 'poseproxy[vicon]' poseproxy vicon --host 192.154.4.124 --list
```

Alternatively, `pip install 'poseproxy[vicon]'`, then run `poseproxy vicon ...`.
`--host` selects Vicon; `--segment NAME` overrides the body's root segment.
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

Connect to `ws://127.0.0.1:8765/pose`. Each text message contains:

```json
{"timestamp":1789600000.125,"position":[0.1,-0.2,0.5],"quaternion":[1,0,0,0]}
```

- `timestamp`: Unix seconds when the producer received the sample.
- `position`: meters, right-handed world frame: X forward, Y left, Z up.
- `quaternion`: normalized `[w,x,y,z]`, rotating body-local vectors into world coordinates.

All values must be finite numbers. The Vicon adapter converts millimeters to meters
and preserves the SDK's quaternion order.

Version 0.1.0 changes the quaternion order on stdin and `/pose` from `[x,y,z,w]`
to `[w,x,y,z]`. Update producers and consumers together. Both orders pass validation.

The stream is read-only. Invalid/occluded poses are skipped; tracking loss means
silence. Clients should detect stale data. Slow clients skip pending samples;
new connections receive only new samples. Input EOF stops the server.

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
