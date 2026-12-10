#!/usr/bin/env python3
"""Emit Vicon subjects' poses as newline-delimited {subject: pose} JSON for pose_server.py."""

import argparse
from contextlib import closing
import json
import math
import sys
import time


def frames(sdk, host):
    client = sdk.PyViconDatastream()

    def check(result, action):
        if result != sdk.Result.Success:
            raise RuntimeError(f"Vicon {action} failed: {result}")

    try:
        check(client.connect(host), f"connection to {host}")
        check(client.enable_segment_data(), "enable segment data")
        client.set_buffer_size(1)
        check(client.set_stream_mode(sdk.StreamMode.ServerPush), "set stream mode")
        check(client.set_axis_mapping(
            sdk.Direction.Forward, sdk.Direction.Left, sdk.Direction.Up,
        ), "set axis mapping")
        while True:
            result = client.get_frame()
            if result == sdk.Result.NoFrame:
                time.sleep(0.001)
                continue
            received = time.time()
            check(result, "get frame")
            yield client, {"timestamp": received - client.get_latency_total(),
                           "frame": client.get_frame_number()}
    finally:
        client.disconnect()


def subject_names(client):
    return [client.get_subject_name(index) for index in range(client.get_subject_count())]


def list_objects(sdk, host):
    with closing(frames(sdk, host)) as stream:
        client, _ = next(stream)
        return subject_names(client)


def resolve_segments(client, subjects, segment):
    available = subject_names(client)
    missing = [subject for subject in subjects if subject not in available]
    if missing:
        raise RuntimeError(f"Vicon subjects not found: {', '.join(missing)}. "
                           f"Available: {', '.join(available) or 'none'}")
    segments = {}
    for subject in subjects:
        segments[subject] = segment or client.get_subject_root_segment_name(subject)
        if not segments[subject]:
            raise RuntimeError(f"Vicon subject {subject!r} has no root segment")
    return segments


def read_pose(client, subject, segment, stamp):
    position = client.get_segment_global_translation(subject, segment)
    rotation = client.get_segment_global_quaternion(subject, segment)
    # The wrapper returns None for occluded or unavailable segment data.
    if position is None or rotation is None:
        return None
    try:
        tx, ty, tz = map(float, position)
        w, x, y, z = map(float, rotation)
        if not all(map(math.isfinite, (tx, ty, tz, w, x, y, z))):
            raise ValueError("pose values must be finite")
    except (TypeError, ValueError, OverflowError) as error:
        print(f"Skipping invalid pose: {subject}: {error}", file=sys.stderr)
        return None
    return {
        **stamp,
        "position": [tx * 0.001, ty * 0.001, tz * 0.001],
        "quaternion": [w, x, y, z],
    }


def poses(sdk, host, subjects, segment=None):
    """Yield one {subject: pose} message per frame with every visible subject."""
    with closing(frames(sdk, host)) as stream:
        segments = None
        for client, stamp in stream:
            if segments is None:
                segments = resolve_segments(client, subjects, segment)
            message = {}
            for subject, subject_segment in segments.items():
                pose = read_pose(client, subject, subject_segment, stamp)
                if pose is not None:
                    message[subject] = pose
            if message:
                yield message


def parse_subjects(value):
    subjects = [subject.strip() for subject in value.split(",")]
    if not all(subjects):
        raise argparse.ArgumentTypeError("subject names must be non-empty")
    return list(dict.fromkeys(subjects))


def add_arguments(parser):
    parser.add_argument("--host", required=True, help="Vicon host[:port] (default port: 801)")
    parser.add_argument("--subject", dest="subjects", type=parse_subjects, default="crazyflie",
                        metavar="NAMES", help="Comma-separated subject names (default: crazyflie)")
    parser.add_argument("--segment", help="Default: subject's root segment (single subject only)")
    parser.add_argument("--list", action="store_true", dest="list_objects",
                        help="List current object (subject) names and exit")


def check_arguments(parser, args):
    if args.segment is not None and len(args.subjects) > 1:
        parser.error("--segment requires a single --subject")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    check_arguments(parser, args)
    try:
        import pyvicon_datastream as sdk
    except ImportError:
        parser.exit(1, "Vicon requires poseproxy[vicon]. Install that extra with pip, "
                       "or use uvx --from 'poseproxy[vicon]' poseproxy vicon ...\n")
    stream = None
    try:
        if args.list_objects:
            names = list_objects(sdk, args.host)
            for name in names:
                print(name)
            if not names:
                print("No objects found.", file=sys.stderr)
            return
        stream = poses(sdk, args.host, args.subjects, args.segment)
        for message in stream:
            print(json.dumps(message, allow_nan=False), flush=True)
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    except (RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    finally:
        if stream is not None:
            stream.close()
        # Avoid retrying a failed stdout flush during interpreter shutdown.
        if sys.stdout is not None:
            try:
                sys.stdout.flush()
            except BrokenPipeError:
                sys.stdout = None


if __name__ == "__main__":
    main()
