import json
import zlib

import lz4.block
import numpy as np
import pytest

from semantic_nav import scannetpp
from semantic_nav.evaluate import score, visible


def plane(x_max: float, z: float = 0.0, spacing: float = 0.01) -> np.ndarray:
    """Points on a grid over [0, x_max] by [0, 1] at height z."""
    x, y = np.meshgrid(np.arange(0, x_max, spacing), np.arange(0, 1, spacing))
    return np.stack([x.ravel(), y.ravel(), np.full(x.size, z)], axis=1)


def test_score_shifted_surface_is_accurate_and_complete() -> None:
    result = score(plane(1, z=0.01), plane(1))
    assert result.accuracy == pytest.approx(0.01, abs=1e-6)
    assert result.precision == result.recall == result.f_score == 1


def test_score_counts_missing_half_as_holes() -> None:
    result = score(plane(0.5), plane(1))
    assert result.precision == 1
    assert result.recall == pytest.approx(0.5, abs=0.06)


def test_score_counts_far_points_as_wrong() -> None:
    result = score(np.concatenate([plane(1), plane(1, z=1)]), plane(1))
    assert result.precision == pytest.approx(0.5)
    assert result.recall == 1


def test_visible_hides_points_behind_a_wall_and_behind_the_camera() -> None:
    # Camera at the origin looking down +z, with the OpenCV convention (y down).
    pose = np.eye(4)
    K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
    x, y = np.meshgrid(np.linspace(-0.8, 0.8, 200), np.linspace(-0.8, 0.8, 200))
    wall = np.stack([x.ravel(), y.ravel(), np.full(x.size, 2.0)], axis=1)
    behind_wall = wall + [0, 0, 1]
    behind_camera = wall * [1, 1, -1]

    seen = visible(
        np.concatenate([wall, behind_wall, behind_camera]), pose[None], K[None], (480, 640)
    )

    wall_seen, behind_wall_seen, behind_camera_seen = np.split(seen, 3)
    assert wall_seen.mean() > 0.99
    assert not behind_wall_seen.any()
    assert not behind_camera_seen.any()


@pytest.fixture
def depth() -> np.ndarray:
    return np.random.default_rng(0).integers(1, 5000, (3, *scannetpp.DEPTH_SHAPE), dtype=np.uint16)


def deflate(data: bytes) -> bytes:
    compressor = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    return compressor.compress(data) + compressor.flush()


def framed(blocks: list[bytes]) -> bytes:
    return b"".join(len(block).to_bytes(4, "little") + block for block in blocks)


def test_decode_depth_whole_file(depth: np.ndarray) -> None:
    data = deflate((depth / 1000).astype(np.float32).tobytes())
    np.testing.assert_allclose(scannetpp.decode_depth(data), depth, atol=1)


def test_decode_depth_lz4_frames(depth: np.ndarray) -> None:
    data = framed([lz4.block.compress(frame.tobytes(), store_size=False) for frame in depth])
    np.testing.assert_array_equal(scannetpp.decode_depth(data), depth)


def test_decode_depth_deflated_frames(depth: np.ndarray) -> None:
    data = framed([deflate((frame / 1000).astype(np.float32).tobytes()) for frame in depth])
    np.testing.assert_allclose(scannetpp.decode_depth(data), depth, atol=1)


def test_read_cameras_orders_frames_by_name(tmp_path) -> None:
    metadata = {
        f"frame_{i:06d}": {
            "timestamp": float(i),
            "pose": np.eye(4).tolist(),
            "aligned_pose": (np.eye(4) + np.eye(4, k=3) * i).tolist(),
            "intrinsic": np.eye(3).tolist(),
        }
        for i in [2, 0, 1]
    }
    (tmp_path / "iphone").mkdir()
    (tmp_path / "iphone" / "pose_intrinsic_imu.json").write_text(json.dumps(metadata))

    timestamps, poses, intrinsics = scannetpp.read_cameras(tmp_path)

    np.testing.assert_array_equal(timestamps, [0, 1, 2])
    np.testing.assert_array_equal(poses[:, 0, 3], [0, 1, 2])
    assert intrinsics.shape == (3, 3, 3)
