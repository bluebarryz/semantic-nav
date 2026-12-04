"""Build an object-centric, open-vocabulary 3D map from a capture."""

import argparse
import pickle
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from semantic_nav import scannetpp, stray
from semantic_nav.perception import Perception, padded_box
from semantic_nav.stray import Frame

VOXEL_SIZE = 0.05
DISPLAY_VOXEL_SIZE = 0.02  # a finer cloud kept only for viewing
DISPLAY_POOL_FRAMES = 20  # keyframes of display points gathered before merging duplicates
IMAGE_WIDTH = 960  # segmentation and crops run at this resolution
CROP_PADDING = 0.2  # context around a mask in the crop CLIP sees
VIEW_PADDING = 0.5  # context around a mask in the stored view
KEYFRAME_TRANSLATION = 0.15  # metres
KEYFRAME_ROTATION = np.radians(15)
MIN_MASK_VOXELS = 8
MERGE_THRESHOLD = 1.2  # on geometric overlap + CLIP cosine similarity, each in [0, 1]
MIN_OBSERVATIONS = 3


@dataclass
class Object:
    points: np.ndarray  # (K, 3) voxel centres
    feature: np.ndarray  # (D,) unit-norm mean CLIP embedding
    observations: int
    view: bytes  # JPEG of the largest view of the object, outlined in red


@dataclass
class SemanticMap:
    points: np.ndarray  # (M, 3) voxel centres of the whole scene
    colors: np.ndarray  # (M, 3) uint8 BGR
    objects: list[Object]
    trajectory: np.ndarray  # (N, 3) camera positions
    display_points: np.ndarray  # (D, 3) centres of DISPLAY_VOXEL_SIZE voxels, for viewing only
    display_colors: np.ndarray  # (D, 3) uint8 BGR, the mean colour seen in each


def voxel_keys(points: np.ndarray, size: float) -> np.ndarray:
    """Pack each point's voxel coordinate into one int64."""
    x, y, z = (np.floor(points / size).astype(np.int64) + (1 << 20)).T
    return x << 42 | y << 21 | z


def voxel_centres(keys: np.ndarray, size: float) -> np.ndarray:
    coords = np.stack([keys >> 42, keys >> 21 & 0x1FFFFF, keys & 0x1FFFFF], axis=1) - (1 << 20)
    return (coords + 0.5) * size


def pool_colors(
    keys: list[np.ndarray], sums: list[np.ndarray], counts: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge repeated voxel keys, adding up their colour sums and counts."""
    unique, inverse = np.unique(np.concatenate(keys), return_inverse=True)
    total = np.concatenate(sums)
    merged = np.stack([np.bincount(inverse, total[:, c]) for c in range(3)], axis=1)
    return unique, merged, np.bincount(inverse, np.concatenate(counts))


def is_keyframe(frame: Frame, last: Frame) -> bool:
    relative = np.linalg.inv(last.world_from_camera) @ frame.world_from_camera
    angle = np.arccos(np.clip((np.trace(relative[:3, :3]) - 1) / 2, -1, 1))
    return np.linalg.norm(relative[:3, 3]) > KEYFRAME_TRANSLATION or angle > KEYFRAME_ROTATION


def render_view(image: np.ndarray, mask: np.ndarray) -> bytes:
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    outlined = cv2.drawContours(image.copy(), contours, -1, (0, 0, 255), 2)
    ok, jpeg = cv2.imencode(".jpg", outlined[padded_box(mask, VIEW_PADDING)])
    assert ok
    return jpeg.tobytes()


def read_capture(path: Path) -> Iterator[Frame]:
    """Frames from a Stray Scanner capture or a ScanNet++ scene."""
    if (path / "odometry.csv").exists():
        return stray.read_frames(stray.load_capture(path))
    assert (path / "iphone").is_dir(), f"{path} is neither a Stray Scanner capture nor ScanNet++"
    return scannetpp.read_frames(path)


def build(frames: Iterable[Frame]) -> SemanticMap:
    perception = Perception()

    scene_keys, scene_colors = [], []
    display_keys, display_sums, display_counts = [], [], []
    object_keys: list[set[int]] = []
    feature_sums: list[np.ndarray] = []
    observations: list[int] = []
    views: list[bytes] = []
    view_areas: list[int] = []
    owners: dict[int, list[int]] = defaultdict(list)  # voxel key -> objects containing it

    trajectory = []
    last = None
    for frame in frames:
        trajectory.append(frame.world_from_camera[:3, 3])
        if last is not None and not is_keyframe(frame, last):
            continue
        last = frame

        height, width = frame.depth.shape
        valid = frame.valid()
        points = frame.backproject(valid)
        colors = cv2.resize(frame.rgb, (width, height))[valid]
        scene_keys.append(voxel_keys(points, VOXEL_SIZE))
        scene_colors.append(colors)
        display_keys.append(voxel_keys(points, DISPLAY_VOXEL_SIZE))
        display_sums.append(colors.astype(float))
        display_counts.append(np.ones(len(colors)))
        if len(display_keys) >= DISPLAY_POOL_FRAMES:
            merged = pool_colors(display_keys, display_sums, display_counts)
            display_keys, display_sums, display_counts = ([part] for part in merged)

        image = cv2.resize(
            frame.rgb, (IMAGE_WIDTH, IMAGE_WIDTH * frame.rgb.shape[0] // frame.rgb.shape[1])
        )
        masks = perception.segment(image)
        features = perception.embed_images(
            [image[padded_box(mask, CROP_PADDING)] for mask in masks]
        )
        for mask, feature in zip(masks, features, strict=True):
            # Erode at depth resolution so depth bleeding at object edges is not fused in.
            depth_mask = cv2.resize(
                mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
            )
            depth_mask = cv2.erode(depth_mask, np.ones((3, 3), np.uint8)).astype(bool) & valid
            keys = set(voxel_keys(frame.backproject(depth_mask), VOXEL_SIZE).tolist())
            if len(keys) < MIN_MASK_VOXELS:
                continue

            overlap = Counter(j for key in keys for j in owners.get(key, ()))
            scores = {
                j: n / len(keys) + feature @ feature_sums[j] / observations[j]
                for j, n in overlap.items()
            }
            best = max(scores, key=scores.get, default=None)
            if best is None or scores[best] < MERGE_THRESHOLD:
                best = len(object_keys)
                object_keys.append(set())
                feature_sums.append(np.zeros_like(feature))
                observations.append(0)
                views.append(b"")
                view_areas.append(0)

            for key in keys - object_keys[best]:
                owners[key].append(best)
            object_keys[best] |= keys
            feature_sums[best] += feature
            observations[best] += 1
            if mask.sum() > view_areas[best]:
                view_areas[best] = mask.sum()
                views[best] = render_view(image, mask)

    keys, first = np.unique(np.concatenate(scene_keys), return_index=True)
    objects = [
        Object(voxel_centres(np.array(sorted(k)), VOXEL_SIZE), f / np.linalg.norm(f), n, view)
        for k, f, n, view in zip(object_keys, feature_sums, observations, views, strict=True)
        if n >= MIN_OBSERVATIONS
    ]
    display, sums, counts = pool_colors(display_keys, display_sums, display_counts)
    return SemanticMap(
        voxel_centres(keys, VOXEL_SIZE),
        np.concatenate(scene_colors)[first],
        objects,
        np.array(trajectory),
        voxel_centres(display, DISPLAY_VOXEL_SIZE),
        (sums / counts[:, None]).round().astype(np.uint8),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", type=Path, help="Stray Scanner capture or ScanNet++ scene")
    parser.add_argument("output", type=Path, help="map file to write (.pkl)")
    args = parser.parse_args()
    start = time.perf_counter()
    semantic_map = build(read_capture(args.capture_dir))
    seconds = time.perf_counter() - start
    args.output.write_bytes(pickle.dumps(semantic_map))
    print(
        f"{len(semantic_map.points)} voxels, {len(semantic_map.objects)} objects -> {args.output}"
        f" in {seconds:.0f} s ({len(semantic_map.trajectory) / seconds:.1f} frames/s)"
    )


if __name__ == "__main__":
    main()
