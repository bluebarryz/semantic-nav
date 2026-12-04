"""Loader for ScanNet++ iPhone captures (https://scannetpp.mlsg.cit.tum.de/scannetpp/).

A scene folder holds `iphone/` (rgb.mkv, depth.bin, pose_intrinsic_imu.json) and `scans/`
(the laser scan mesh used as ground truth). Poses are ARKit's, scaled and transformed into the
laser scan's frame, so a map built from them can be compared with the mesh directly.
"""

import json
import zlib
from collections.abc import Iterator
from pathlib import Path

import cv2
import lz4.block
import numpy as np

from semantic_nav.stray import MIN_CONFIDENCE, Frame

RGB_SHAPE = (1440, 1920)
DEPTH_SHAPE = (192, 256)


def decode_depth(data: bytes) -> np.ndarray:
    """(N, 192, 256) uint16 millimetres from depth.bin, in any of its encodings.

    Some scenes deflate the whole file as float32 metres. Others store each frame as a 4-byte
    little-endian size and a block that is lz4 uint16 millimetres or deflated float32 metres.
    """
    try:
        metres = np.frombuffer(zlib.decompress(data, wbits=-zlib.MAX_WBITS), np.float32)
        return (metres.reshape(-1, *DEPTH_SHAPE) * 1000).astype(np.uint16)
    except zlib.error:
        pass

    frames, offset = [], 0
    while offset < len(data):
        size = int.from_bytes(data[offset : offset + 4], "little")
        block = data[offset + 4 : offset + 4 + size]
        offset += 4 + size
        try:
            raw = lz4.block.decompress(block, uncompressed_size=DEPTH_SHAPE[0] * DEPTH_SHAPE[1] * 2)
            frames.append(np.frombuffer(raw, np.uint16))
        except lz4.block.LZ4BlockError:
            metres = np.frombuffer(zlib.decompress(block, wbits=-zlib.MAX_WBITS), np.float32)
            frames.append((metres * 1000).astype(np.uint16))
    return np.stack(frames).reshape(-1, *DEPTH_SHAPE)


def read_cameras(scene: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per frame: timestamps (N,), world_from_camera (N, 4, 4) and RGB intrinsics (N, 3, 3)."""
    metadata = json.loads((scene / "iphone" / "pose_intrinsic_imu.json").read_text())
    frames = [metadata[name] for name in sorted(metadata)]  # names are frame_000000, ...
    assert {"timestamp", "aligned_pose", "intrinsic"} <= frames[0].keys(), frames[0].keys()
    return (
        np.array([frame["timestamp"] for frame in frames]),
        np.array([frame["aligned_pose"] for frame in frames]),
        np.array([frame["intrinsic"] for frame in frames]),
    )


def read_frames(scene: Path) -> Iterator[Frame]:
    timestamps, poses, intrinsics = read_cameras(scene)
    depths = decode_depth((scene / "iphone" / "depth.bin").read_bytes())
    assert len(depths) == len(poses), f"{len(poses)} poses but {len(depths)} depth frames"
    # ScanNet++ has no lidar confidence, so every depth pixel counts as confident.
    confidence = np.full(DEPTH_SHAPE, MIN_CONFIDENCE, np.uint8)

    video = cv2.VideoCapture(str(scene / "iphone" / "rgb.mkv"))
    assert video.isOpened(), "cannot open rgb.mkv"
    for i in range(len(poses)):
        ok, rgb = video.read()
        assert ok, f"rgb.mkv ended at frame {i} of {len(poses)}"
        assert rgb.shape[:2] == RGB_SHAPE, rgb.shape
        yield Frame(timestamps[i], rgb, depths[i], confidence, poses[i], intrinsics[i])
