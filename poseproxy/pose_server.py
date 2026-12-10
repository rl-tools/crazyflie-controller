#!/usr/bin/env python3
"""Serve poses from stdin, a demo, or Vicon, or print a running pose stream as JSONL."""

import argparse
import asyncio
import concurrent.futures
import json
import logging
import math
from pathlib import Path
import signal
import sys
import threading
import time

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed, WebSocketException
from vicon_poses import add_arguments as add_vicon_arguments, check_arguments as check_vicon_arguments


LOG = logging.getLogger("pose_server")
DEFAULT_ORIGINS = (
    "https://rc.rl.tools",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
)


def normalize_pose(pose):
    """Validate one pose and normalize its wxyz quaternion."""
    def number(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("pose values must be numbers")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("pose values must be finite")
        return value

    def vector(name, size):
        value = pose.get(name)
        if not isinstance(value, list) or len(value) != size:
            raise ValueError(f"{name} must be an array of {size} numbers")
        return [number(item) for item in value]

    if not isinstance(pose, dict):
        raise ValueError("pose must be a JSON object")
    normalized = {"timestamp": number(pose.get("timestamp"))}
    if "frame" in pose:
        frame = pose["frame"]
        if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
            raise ValueError("frame must be a non-negative integer")
        normalized["frame"] = frame
    normalized["position"] = vector("position", 3)
    quaternion = vector("quaternion", 4)
    norm = math.hypot(*quaternion)
    if norm == 0 or not math.isfinite(norm):
        raise ValueError("quaternion must have a finite, nonzero norm")
    normalized["quaternion"] = [value / norm for value in quaternion]
    return normalized


def encode_poses(poses):
    """Validate and encode a {subject: pose} message."""
    if not isinstance(poses, dict) or not poses:
        raise ValueError("message must be a non-empty JSON object of subject poses")
    normalized = {}
    for subject, pose in poses.items():
        if not isinstance(subject, str) or not subject:
            raise ValueError("subject names must be non-empty strings")
        try:
            normalized[subject] = normalize_pose(pose)
        except ValueError as error:
            raise ValueError(f"{subject}: {error}") from None
    return json.dumps(normalized, separators=(",", ":"), allow_nan=False)


class PoseServer:
    def __init__(self, origins=DEFAULT_ORIGINS):
        self.origins = set(origins)
        self.clients = set()
        self.last_received = None

    async def publish(self, message):
        """Publish an encoded message on the event loop; retain one pending message/client."""
        self.last_received = time.monotonic()
        for queue in self.clients:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(message)

    def process_request(self, connection, request):
        origins = request.headers.get_all("Origin")
        if len(origins) > 1 or (origins and origins[0] not in self.origins):
            return connection.respond(403, "Origin not allowed\n")
        if request.path == "/health":
            age = (None if self.last_received is None else
                   time.monotonic() - self.last_received)
            response = connection.respond(200, json.dumps({
                "last_pose_age_s": age,
            }) + "\n")
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "application/json"
            response.headers["Cache-Control"] = "no-store"
            response.headers["Vary"] = "Origin"
            if origins:
                response.headers["Access-Control-Allow-Origin"] = origins[0]
            return response
        if request.path != "/pose":
            return connection.respond(404, "Use /pose or /health\n")
        return None

    async def handle(self, websocket):
        queue = asyncio.Queue(maxsize=1)
        self.clients.add(queue)

        async def send_poses():
            while True:
                message = await queue.get()
                try:
                    await asyncio.wait_for(websocket.send(message), timeout=1)
                except asyncio.TimeoutError:
                    await websocket.close(code=1013, reason="Client is too slow")
                    return

        async def receive():
            # Reading also detects disconnects when the mocap source is silent.
            async for _ in websocket:
                await websocket.close(code=1008, reason="Pose stream is read-only")
                return

        tasks = [asyncio.create_task(send_poses()), asyncio.create_task(receive())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except ConnectionClosed:
            pass
        finally:
            self.clients.discard(queue)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def listen(self, host="127.0.0.1", port=8765):
        return serve(
            self.handle, host, port, process_request=self.process_request,
            origins=[None, *self.origins], compression=None,
            max_size=1024, max_queue=1, write_limit=4096, close_timeout=1,
        )


def parse_pose_line(line):
    try:
        return encode_poses(json.loads(line))
    except (ValueError, OverflowError, RecursionError) as error:
        LOG.warning("Skipping invalid pose: %s", error)
        return None


def read_stdin(fd, loop, server, finished):
    """A daemon reader keeps stdin blocking and SDK work out of the event loop."""
    try:
        # Unbuffered IO avoids a blocked buffered-reader lock during Ctrl-C exit.
        with open(fd, "rb", buffering=0, closefd=False) as stream:
            while line := stream.readline(4097):
                if len(line) > 4096:
                    LOG.warning("Skipping input line longer than 4096 bytes")
                    while line and not line.endswith(b"\n"):
                        line = stream.readline(4097)
                    continue
                if not line.strip():
                    continue
                message = parse_pose_line(line)
                if message is None:
                    continue
                # At most one callback is outstanding, even for a fast producer.
                publication = server.publish(message)
                try:
                    future = asyncio.run_coroutine_threadsafe(publication, loop)
                except RuntimeError:
                    publication.close()
                    return
                future.result()
    except (RuntimeError, concurrent.futures.CancelledError):
        pass  # Event loop shut down while stdin was still open.
    except OSError as error:
        LOG.error("Reading poses failed: %s", error)
    finally:
        try:
            loop.call_soon_threadsafe(finished.set)
        except RuntimeError:
            pass


async def demo(server, rate):
    start = time.monotonic()
    while True:
        angle = (time.monotonic() - start) * 0.5
        await server.publish(encode_poses({"demo": {
            "timestamp": time.time(),
            "position": [0.5 * math.cos(angle), 0.5 * math.sin(angle), 1.0],
            "quaternion": [math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)],
        }}))
        await asyncio.sleep(1 / rate)


async def cat(url):
    async with connect(url, proxy=None) as websocket:
        async for message in websocket:
            if not isinstance(message, str):
                raise ValueError("Expected a JSON text message from the pose stream")
            poses = json.loads(message)
            if not isinstance(poses, dict):
                raise ValueError("Expected a JSON object from the pose stream")
            line = json.dumps(poses, separators=(",", ":"), allow_nan=False)
            try:
                print(line, flush=True)
            except BrokenPipeError:
                # A reader such as head closed stdout. Avoid another flush at exit.
                sys.stdout = None
                return


async def vicon(args, server=None):
    # The native SDK can hold the GIL while waiting for frames. Keep it in a
    # separate process so HTTP/WebSocket requests and shutdown stay responsive.
    command = [sys.executable, "-u", str(Path(__file__).with_name("vicon_poses.py")),
               "--host", args.host, "--subject", ",".join(args.subjects)]
    if args.segment is not None:
        command.extend(["--segment", args.segment])
    if args.list_objects:
        command.append("--list")
    process = await asyncio.create_subprocess_exec(
        *command, stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE if server is not None else None,
        limit=4097,
    )
    try:
        if server is not None:
            while line := await process.stdout.readline():
                message = parse_pose_line(line)
                if message is not None:
                    await server.publish(message)
        code = await process.wait()
        if code:
            raise RuntimeError(f"Vicon adapter exited with status {code}.")
    finally:
        if process.returncode is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(process.wait(), 2)
            except asyncio.TimeoutError:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await process.wait()


async def wait_for_source(source, finished):
    tasks = [asyncio.create_task(finished.wait())]
    if source is not None:
        tasks.append(asyncio.create_task(source))
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def run(args):
    loop = asyncio.get_running_loop()
    finished = asyncio.Event()
    # asyncio.run handles Ctrl-C; also shut down cleanly on POSIX SIGTERM.
    try:
        loop.add_signal_handler(signal.SIGTERM, finished.set)
    except NotImplementedError:
        pass
    if args.source == "cat":
        await wait_for_source(cat(args.url), finished)
        return
    if args.source == "vicon" and args.list_objects:
        await wait_for_source(vicon(args), finished)
        return
    server = PoseServer((*DEFAULT_ORIGINS, *args.allow_origin))
    async with server.listen(args.bind, args.port) as listener:
        port = listener.sockets[0].getsockname()[1]
        LOG.info("Pose stream: ws://%s:%s/pose", args.bind, port)
        if args.source == "vicon":
            producer = vicon(args, server)
        elif args.demo:
            producer = demo(server, args.rate)
        else:
            producer = None
            threading.Thread(
                target=read_stdin,
                args=(sys.stdin.fileno(), loop, server, finished), daemon=True,
            ).start()
        await wait_for_source(producer, finished)


def server_arguments(parser, *, subcommand=False):
    # Suppressed defaults let server options work before or after the verb.
    bind_flags = ["--bind"] if subcommand else ["--bind", "--host"]
    parser.add_argument(*bind_flags, default=argparse.SUPPRESS if subcommand else "127.0.0.1",
                        help="WebSocket bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=argparse.SUPPRESS if subcommand else 8765,
                        help="WebSocket port (default: 8765)")
    parser.add_argument("--allow-origin", action="append",
                        dest="source_origins" if subcommand else "allow_origin", default=[],
                        metavar="URL", help="Additional browser origin (repeatable)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    server_arguments(parser)
    parser.add_argument("--demo", action="store_true", help="Generate poses instead of reading stdin")
    parser.add_argument("--rate", type=float, default=100, help="Demo rate in Hz (default: 100)")
    sources = parser.add_subparsers(dest="source")
    cat_parser = sources.add_parser("cat", help="Write a running pose stream to stdout as JSONL")
    cat_parser.add_argument("url", nargs="?", default="ws://127.0.0.1:8765/pose",
                            help="Pose WebSocket URL (default: %(default)s)")
    vicon_parser = sources.add_parser("vicon", help="Stream Vicon subjects, or list available objects")
    add_vicon_arguments(vicon_parser)
    server_arguments(vicon_parser, subcommand=True)
    args = parser.parse_args()
    args.allow_origin.extend(getattr(args, "source_origins", []))
    if args.source is not None and args.demo:
        parser.error("--demo cannot be combined with a subcommand")
    if args.source == "vicon":
        check_vicon_arguments(vicon_parser, args)
    if not 0 <= args.port <= 65535:
        parser.error("port must be between 0 and 65535")
    if not math.isfinite(args.rate) or args.rate <= 0:
        parser.error("rate must be finite and positive")
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError, WebSocketException, asyncio.TimeoutError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
