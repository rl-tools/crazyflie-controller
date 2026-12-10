import asyncio
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from itertools import count
import json
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
import textwrap
import time
import unittest
from unittest.mock import Mock, patch

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed, InvalidStatus

POSE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POSE_DIR))
from pose_server import PoseServer, encode_poses
from vicon_poses import main as vicon_main, poses


POSE = {"timestamp": 1789600000.125, "position": [1, 2, 3], "quaternion": [1, 0, 0, 0]}
SUBJECT = "crazyflie"


def message(**changes):
    return {SUBJECT: {**POSE, **changes}}
ORIGIN = "https://rc.rl.tools"


class FormatTests(unittest.TestCase):
    def test_normalizes_quaternion_and_preserves_pose(self):
        encoded = json.loads(encode_poses({**message(quaternion=[2, 0, 0, 2]), "wand": POSE}))
        self.assertEqual(list(encoded), [SUBJECT, "wand"])
        self.assertEqual(encoded["wand"], POSE)
        result = encoded[SUBJECT]
        self.assertEqual(result["position"], POSE["position"])
        self.assertEqual(result["timestamp"], POSE["timestamp"])
        self.assertAlmostEqual(result["quaternion"][0], 2 ** -0.5)
        self.assertEqual(result["quaternion"][1:3], [0, 0])
        self.assertAlmostEqual(result["quaternion"][3], 2 ** -0.5)

    def test_preserves_optional_frame(self):
        self.assertEqual(json.loads(encode_poses(message(frame=7))), message(frame=7))
        self.assertNotIn("frame", json.loads(encode_poses(message()))[SUBJECT])

    def test_rejects_invalid_messages(self):
        invalid = [
            None, [], {}, POSE, {"": POSE}, {1: POSE}, {SUBJECT: None},
            {**message(), "wand": {**POSE, "position": [1, 2]}},
            message(position=[1, float("nan"), 3]),
            message(quaternion=[0, 0, 0, 0]),
            message(quaternion=[0, 0, 0, float("inf")]),
            message(timestamp=True), message(timestamp="123"),
            message(frame=True), message(frame=-1), message(frame=1.0), message(frame="1"), message(frame=None),
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                encode_poses(value)
        with self.assertRaisesRegex(ValueError, "^wand: position must be"):
            encode_poses({**message(), "wand": {**POSE, "position": [1, 2]}})


class ViconTests(unittest.TestCase):
    def make_sdk(self):
        sdk = Mock()
        client = sdk.PyViconDatastream.return_value
        for method in ("connect", "enable_segment_data", "set_stream_mode", "set_axis_mapping", "get_frame"):
            getattr(client, method).return_value = sdk.Result.Success
        client.get_subject_count.return_value = 2
        client.get_subject_name.side_effect = ["drone", "wand"].__getitem__
        client.get_subject_root_segment_name.return_value = "root"
        client.get_frame_number.side_effect = count(100)
        client.get_latency_total.return_value = 0.004
        client.get_segment_global_translation.side_effect = [None, [1000, -2000, 500]]
        client.get_segment_global_quaternion.return_value = [0.5, 0.5, -0.5, 0.5]
        return sdk, client

    def test_occlusion_units_order_and_cleanup(self):
        sdk, client = self.make_sdk()
        stream = poses(sdk, "vicon:801", ["drone"])
        before = time.time()
        frame = next(stream)
        after = time.time()
        self.assertEqual(list(frame), ["drone"])
        pose = frame["drone"]
        self.assertEqual(pose["position"], [1, -2, 0.5])
        self.assertEqual(pose["quaternion"], client.get_segment_global_quaternion.return_value)
        # The occluded first frame is 100; the timestamp is receipt minus SDK latency.
        self.assertEqual(pose["frame"], 101)
        self.assertLessEqual(before - 0.004, pose["timestamp"])
        self.assertLessEqual(pose["timestamp"], after - 0.004)
        self.assertEqual(client.get_frame.call_count, 2)
        client.set_buffer_size.assert_called_once_with(1)
        client.set_axis_mapping.assert_called_once_with(
            sdk.Direction.Forward, sdk.Direction.Left, sdk.Direction.Up)
        client.get_segment_global_translation.assert_called_with("drone", "root")
        stream.close()
        client.disconnect.assert_called_once()

    def test_frames_carry_every_visible_subject(self):
        sdk, client = self.make_sdk()
        client.get_segment_global_translation.side_effect = [None, [0, 0, 1000], [1000, 0, 0], [0, 1000, 0]]
        stream = poses(sdk, "vicon", ["drone", "wand"])
        first, second = next(stream), next(stream)
        self.assertEqual(list(first), ["wand"])
        self.assertEqual(first["wand"]["position"], [0, 0, 1])
        self.assertEqual(list(second), ["drone", "wand"])
        self.assertEqual((first["wand"]["frame"], second["drone"]["frame"], second["wand"]["frame"]), (100, 101, 101))
        self.assertEqual(second["drone"]["timestamp"], second["wand"]["timestamp"])
        self.assertEqual(second["drone"]["position"], [1, 0, 0])
        self.assertEqual(second["wand"]["position"], [0, 1, 0])
        self.assertEqual(client.get_subject_root_segment_name.call_count, 2)
        stream.close()

    def test_segment_override_skips_root_lookup(self):
        sdk, client = self.make_sdk()
        stream = poses(sdk, "vicon", ["drone"], "body")
        next(stream)
        client.get_segment_global_translation.assert_called_with("drone", "body")
        client.get_subject_root_segment_name.assert_not_called()
        stream.close()

    def test_missing_subjects_are_reported_with_available_names(self):
        sdk, client = self.make_sdk()
        with self.assertRaisesRegex(RuntimeError, "not found: crazyflie, cf2. Available: drone, wand$"):
            next(poses(sdk, "vicon", ["drone", "crazyflie", "cf2"]))
        client.get_segment_global_translation.assert_not_called()
        client.disconnect.assert_called_once()

    def test_source_failure_is_reported_and_disconnected(self):
        sdk, client = self.make_sdk()
        client.get_frame.return_value = sdk.Result.NotConnected
        with self.assertRaisesRegex(RuntimeError, "get frame failed"):
            next(poses(sdk, "vicon", ["drone"]))
        client.disconnect.assert_called_once()

    def run_list_command(self, sdk):
        stdout, stderr = StringIO(), StringIO()
        with patch.dict(sys.modules, {"pyvicon_datastream": sdk}), \
                patch.object(sys, "argv", ["vicon_poses.py", "--host", "vicon", "--list"]), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            vicon_main()
        return stdout.getvalue(), stderr.getvalue()

    def test_list_waits_for_frame_and_prints_names_without_streaming(self):
        sdk, client = self.make_sdk()
        client.get_frame.side_effect = [sdk.Result.NoFrame, sdk.Result.Success]
        client.get_subject_count.return_value = 2
        client.get_subject_name.side_effect = ["crazyflie", "Calibration Wand"]
        stdout, stderr = self.run_list_command(sdk)
        self.assertEqual(stdout, "crazyflie\nCalibration Wand\n")
        self.assertEqual(stderr, "")
        self.assertEqual(client.get_frame.call_count, 2)
        client.get_subject_root_segment_name.assert_not_called()
        client.get_segment_global_translation.assert_not_called()
        client.disconnect.assert_called_once()

    def test_list_handles_empty_frame(self):
        sdk, client = self.make_sdk()
        client.get_subject_count.return_value = 0
        stdout, stderr = self.run_list_command(sdk)
        self.assertEqual(stdout, "")
        self.assertEqual(stderr, "No objects found.\n")
        client.disconnect.assert_called_once()

    def test_list_connection_failure_exits_with_error_and_disconnects(self):
        sdk, client = self.make_sdk()
        client.connect.return_value = sdk.Result.ClientConnectionFailed
        with self.assertRaises(SystemExit) as caught:
            self.run_list_command(sdk)
        self.assertEqual(caught.exception.code, 1)
        client.get_subject_count.assert_not_called()
        client.disconnect.assert_called_once()


async def http_get(port, path="/health", origin=ORIGIN):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    origin_header = "" if origin is None else f"Origin: {origin}\r\n"
    writer.write((f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                  f"{origin_header}Connection: close\r\n\r\n").encode())
    await writer.drain()
    response = await asyncio.wait_for(reader.read(), 2)
    writer.close()
    await writer.wait_closed()
    header, body = response.decode().split("\r\n\r\n", 1)
    return header, body


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = PoseServer()
        self.listener = await self.server.listen(port=0)
        self.port = self.listener.sockets[0].getsockname()[1]
        self.url = f"ws://127.0.0.1:{self.port}/pose"

    async def asyncTearDown(self):
        self.listener.close()
        await self.listener.wait_closed()

    def connect(self, **kwargs):
        return connect(self.url, origin=ORIGIN, proxy=None, **kwargs)

    async def test_fanout_without_replaying_stale_poses(self):
        await self.server.publish(encode_poses(message()))
        async with self.connect() as first, self.connect() as second:
            with self.assertRaises(asyncio.TimeoutError):
                await asyncio.wait_for(first.recv(), 0.05)
            next_message = message(timestamp=POSE["timestamp"] + 1)
            await self.server.publish(encode_poses(next_message))
            for client in (first, second):
                received = json.loads(await asyncio.wait_for(client.recv(), 1))
                self.assertEqual(received, next_message)

    async def test_health_cors_and_origin_rejection(self):
        headers, body = await http_get(self.port)
        self.assertIn("200 OK", headers)
        self.assertIn(f"Access-Control-Allow-Origin: {ORIGIN}", headers)
        self.assertEqual(headers.lower().count("content-type:"), 1)
        self.assertEqual(json.loads(body), {"last_pose_age_s": None})
        await self.server.publish(encode_poses(message()))
        _, body = await http_get(self.port)
        self.assertGreaterEqual(json.loads(body)["last_pose_age_s"], 0)
        headers, _ = await http_get(self.port, origin="https://unapproved.example")
        self.assertIn("403 Forbidden", headers)
        self.assertNotIn("Access-Control-Allow-Origin", headers)
        with self.assertRaises(InvalidStatus) as caught:
            async with connect(self.url, origin="https://unapproved.example", proxy=None):
                pass
        self.assertEqual(caught.exception.response.status_code, 403)
        headers, _ = await http_get(self.port, path="/unknown")
        self.assertIn("404 Not Found", headers)

    async def test_client_cannot_inject_poses(self):
        async with self.connect() as client:
            await client.send(json.dumps(message()))
            with self.assertRaises(ConnectionClosed):
                await asyncio.wait_for(client.recv(), 1)
            self.assertEqual(client.close_code, 1008)

    async def test_slow_client_skips_pending_frames_without_blocking_others(self):
        blocked = asyncio.Event()
        release = asyncio.Event()
        received = asyncio.Queue()

        class SlowClient:
            async def send(self, message):
                blocked.set()
                await release.wait()
                await received.put(json.loads(message))

            def __aiter__(self):
                return self

            async def __anext__(self):
                await asyncio.Future()

        task = asyncio.create_task(self.server.handle(SlowClient()))
        try:
            async with self.connect() as fast:
                await self.server.publish(encode_poses(message()))
                await asyncio.wait_for(blocked.wait(), 1)
                await asyncio.wait_for(fast.recv(), 1)
                for timestamp in (2, 3, 4):
                    await self.server.publish(encode_poses(message(timestamp=timestamp)))
                self.assertEqual(json.loads(await asyncio.wait_for(fast.recv(), 1)), message(timestamp=4))
                release.set()
                self.assertEqual(await asyncio.wait_for(received.get(), 1), message())
                self.assertEqual(await asyncio.wait_for(received.get(), 1), message(timestamp=4))
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


class CommandTests(unittest.IsolatedAsyncioTestCase):
    async def start(self, *args, env=None):
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-B", str(POSE_DIR / "pose_server.py"), *args,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, env=env,
        )
        async def cleanup():
            if process.returncode is None:
                process.terminate()
            await asyncio.wait_for(process.communicate(), 5)
        self.addAsyncCleanup(cleanup)
        return process

    async def launch(self, *args, env=None):
        process = await self.start("--port", "0", *args, env=env)
        while line := await asyncio.wait_for(process.stderr.readline(), 5):
            if match := re.search(rb"Pose stream: ws://127.0.0.1:(\d+)/pose", line):
                return process, int(match[1])
        self.fail("server did not start")

    async def test_cat_flushes_one_json_object_per_line(self):
        samples = [message(), {**message(timestamp=POSE["timestamp"] + 1, quaternion=[0.8, 0, 0, 0.6]), "wand": POSE}]

        async def stream(websocket):
            for sample in samples:
                await websocket.send(json.dumps(sample, indent=2))
            await websocket.wait_closed()

        async with serve(stream, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            process = await self.start("cat", f"ws://127.0.0.1:{port}/pose")
            for sample in samples:
                line = await asyncio.wait_for(process.stdout.readline(), 3)
                self.assertEqual(json.loads(line), sample)
        stdout, stderr = await asyncio.wait_for(process.communicate(), 3)
        self.assertEqual(process.returncode, 0, stderr.decode())
        self.assertEqual(stdout, b"")

    async def test_cat_reports_connection_errors_on_stderr(self):
        _, port = await self.launch()
        process = await self.start("cat", f"ws://127.0.0.1:{port}/unknown")
        stdout, stderr = await asyncio.wait_for(process.communicate(), 3)
        self.assertEqual(process.returncode, 1)
        self.assertEqual(stdout, b"")
        self.assertIn(b"404", stderr)
        self.assertNotIn(b"Traceback", stderr)

    def fake_sdk(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        Path(directory.name, "pyvicon_datastream.py").write_text(textwrap.dedent('''
            import os
            import sys
            import time
            from pathlib import Path
            from types import SimpleNamespace
            Result = SimpleNamespace(Success=0, NotConnected=1, NoFrame=2)
            StreamMode = SimpleNamespace(ServerPush=0)
            Direction = SimpleNamespace(Forward=0, Left=1, Up=2)
            class PyViconDatastream:
                def connect(self, host):
                    self.host = host
                    self.invalid_rotations = iter(([float("nan"), 0, 0, 0], [0, 0, 0, 0]))
                    return Result.Success
                def enable_segment_data(self): return Result.Success
                def set_buffer_size(self, size): pass
                def set_stream_mode(self, mode): return Result.Success
                def set_axis_mapping(self, *axes): return Result.Success
                frame = 0
                def get_frame_number(self): return self.frame
                def get_latency_total(self): return 0.005
                def get_frame(self):
                    self.frame += 1
                    if Path(__file__).with_suffix(".stop").exists():
                        raise SystemExit(0)
                    if self.host == "blocked":
                        print(f"SDK waiting for frame {os.getpid()}", file=sys.stderr, flush=True)
                        time.sleep(60)
                    time.sleep(0.02)
                    return Result.NotConnected if self.host == "fail" else Result.Success
                def get_subject_count(self): return 2
                def get_subject_name(self, index): return ["crazyflie", "wand"][index]
                def get_subject_root_segment_name(self, subject): return "body"
                def get_segment_global_translation(self, subject, segment):
                    assert segment == "body"
                    return {"crazyflie": [1000, -2000, 500], "wand": [0, 0, 0]}[subject]
                def get_segment_global_quaternion(self, subject, segment):
                    if subject == "wand":
                        return [0, 0, 0, 1]
                    return next(self.invalid_rotations, [1, 0, 0, 0])
                def disconnect(self): pass
        '''))
        return {**os.environ, "PYTHONPATH": directory.name}

    async def test_vicon_subcommand_streams_subjects_after_invalid_frames(self):
        env = self.fake_sdk()
        process, port = await self.launch(
            "--allow-origin", "http://before.test", "vicon", "--host", "stream",
            "--subject", "crazyflie, wand", "--bind", "127.0.0.1",
            "--allow-origin", "http://after.test", env=env,
        )
        try:
            for origin in ("http://before.test", "http://after.test"):
                headers, _ = await http_get(port, origin=origin)
                self.assertIn("200 OK", headers)
            async with connect(f"ws://127.0.0.1:{port}/pose", origin=ORIGIN, proxy=None) as client:
                # Frames with an invalid crazyflie pose carry only the wand.
                for _ in range(10):
                    received = json.loads(await asyncio.wait_for(client.recv(), 2))
                    if "crazyflie" in received:
                        break
                self.assertEqual(list(received), ["crazyflie", "wand"])
                self.assertGreaterEqual(received["crazyflie"]["frame"], 3)
                self.assertEqual(received["crazyflie"]["frame"], received["wand"]["frame"])
                self.assertEqual(received["crazyflie"]["timestamp"], received["wand"]["timestamp"])
                self.assertEqual(received["crazyflie"]["position"], [1, -2, 0.5])
                self.assertEqual(received["crazyflie"]["quaternion"], [1, 0, 0, 0])
                self.assertEqual(received["wand"]["quaternion"], [0, 0, 0, 1])
        finally:
            # End the fake stream without a platform-specific signal.
            Path(env["PYTHONPATH"], "pyvicon_datastream.stop").touch()
            stdout, stderr = await asyncio.wait_for(process.communicate(), 4)
        self.assertEqual(process.returncode, 0, stderr.decode())
        self.assertEqual(stdout, b"")
        self.assertIn(b"Skipping invalid pose: crazyflie: pose values must be finite", stderr)
        self.assertIn(b"Skipping invalid pose: crazyflie: quaternion must have a finite, nonzero norm", stderr)

    async def test_vicon_list_exits_without_starting_a_websocket_server(self):
        process = await self.start("vicon", "--host", "stream", "--list", env=self.fake_sdk())
        stdout, stderr = await asyncio.wait_for(process.communicate(), 3)
        self.assertEqual(process.returncode, 0, stderr.decode())
        self.assertEqual(stdout.splitlines(), [b"crazyflie", b"wand"])
        self.assertNotIn(b"Pose stream", stderr)

    async def test_vicon_failure_stops_the_server_with_nonzero_status(self):
        process, _ = await self.launch("vicon", "--host", "fail", env=self.fake_sdk())
        _, stderr = await asyncio.wait_for(process.communicate(), 3)
        self.assertEqual(process.returncode, 1)
        self.assertIn(b"Vicon get frame failed", stderr)
        self.assertIn(b"Vicon adapter exited with status 1", stderr)

    @unittest.skipUnless(os.name == "posix", "requires POSIX signal delivery")
    async def test_blocked_vicon_does_not_block_health_or_leave_a_child_on_shutdown(self):
        for shutdown in (signal.SIGTERM, signal.SIGINT):
            process, port = await self.launch("vicon", "--host", "blocked", env=self.fake_sdk())
            while line := await asyncio.wait_for(process.stderr.readline(), 3):
                if b"SDK waiting for frame" in line:
                    self.assertNotEqual(int(line.split()[-1]), process.pid)
                    break
            else:
                self.fail("SDK did not start")
            headers, _ = await asyncio.wait_for(http_get(port), 1)
            self.assertIn("200 OK", headers)
            process.send_signal(shutdown)
            # The SDK inherits stderr: communicate cannot finish if it is orphaned.
            _, stderr = await asyncio.wait_for(process.communicate(), 4)
            self.assertEqual(process.returncode, 0, stderr.decode())

    async def test_vicon_rejects_invalid_arguments_before_starting(self):
        for args in [("vicon",), ("--demo", "vicon", "--host", "unused"),
                     ("vicon", "--host", "unused", "--subject", "a,,b"),
                     ("vicon", "--host", "unused", "--subject", "a,b", "--segment", "body")]:
            process = await self.start(*args)
            _, stderr = await asyncio.wait_for(process.communicate(), 3)
            self.assertEqual(process.returncode, 2)
            self.assertNotIn(b"Pose stream", stderr)

    async def test_stdin_validation_streaming_and_eof(self):
        process, port = await self.launch()
        async with connect(f"ws://127.0.0.1:{port}/pose", origin=ORIGIN, proxy=None) as client:
            process.stdin.write(b"not json\n" + b"x" * 5000 + b"\n" + json.dumps(POSE).encode() + b"\n"
                                + json.dumps(message()).encode() + b"\n")
            await process.stdin.drain()
            self.assertEqual(json.loads(await asyncio.wait_for(client.recv(), 2)), message())
            process.stdin.close()
            await asyncio.wait_for(process.wait(), 3)
            self.assertEqual(process.returncode, 0)
            with self.assertRaises(ConnectionClosed):
                await asyncio.wait_for(client.recv(), 1)

    async def test_demo_and_shutdown_with_open_stdin(self):
        process, port = await self.launch("--demo", "--rate", "50")
        async with connect(f"ws://127.0.0.1:{port}/pose", origin=ORIGIN, proxy=None) as client:
            first = json.loads(await asyncio.wait_for(client.recv(), 2))["demo"]
            second = json.loads(await asyncio.wait_for(client.recv(), 2))["demo"]
            self.assertGreater(second["timestamp"], first["timestamp"])
            self.assertEqual(first["position"][2], 1)
            self.assertAlmostEqual(sum(q*q for q in first["quaternion"]), 1)
            w, x, y, z = first["quaternion"]
            self.assertEqual((x, y), (0, 0))
            # The demo's yaw points along the radius of its 0.5 m circle.
            self.assertAlmostEqual(first["position"][0], 0.5 * (w*w - z*z))
            self.assertAlmostEqual(first["position"][1], w*z)
        if os.name == "posix":
            process.terminate()
            await asyncio.wait_for(process.wait(), 3)
            self.assertEqual(process.returncode, 0)

    @unittest.skipUnless(os.name == "posix", "requires POSIX SIGTERM")
    async def test_shutdown_while_waiting_for_stdin(self):
        process, _ = await self.launch()
        process.terminate()
        await asyncio.wait_for(process.wait(), 3)
        self.assertEqual(process.returncode, 0)

    @unittest.skipIf(sys.platform == "win32", "POSIX Ctrl-C signal")
    async def test_ctrl_c_while_waiting_for_stdin(self):
        process, _ = await self.launch()
        process.send_signal(signal.SIGINT)
        await asyncio.wait_for(process.wait(), 3)
        self.assertEqual(process.returncode, 0)


if __name__ == "__main__":
    unittest.main()
