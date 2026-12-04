"""Loader for Stray Scanner captures (https://github.com/strayrobots/scanner)."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

MIN_CONFIDENCE = 2
Z_UP_FROM_ARKIT = Rotation.from_euler("x", 90, degrees=True)  # ARKit's world is y up
YAW_FRAME_STRIDE = 30  # depth frames sampled to find the direction of the walls
MAX_WALL_NORMAL_Z = 0.3  # surfaces with normals this close to horizontal count as walls


@dataclass(frozen=True)
class Capture:
    path: Path
    # (N, 12) per frame: timestamp, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy
    # poses are ARKit's, rotated into a z-up world whose x and y axes run along the walls;
    # the camera is rolled in quarter turns so that its images are upright
    odometry: np.ndarray
    turns: int  # clockwise quarter turns from the recorded images to the upright ones
    imu: np.ndarray  # (M, 7): timestamp, accel xyz (m/s^2), gyro xyz (rad/s)


@dataclass(frozen=True)
class Frame:
    timestamp: float  # seconds
    rgb: np.ndarray  # (H, W, 3) uint8, BGR, upright
    depth: np.ndarray  # (h, w) uint16, millimetres
    confidence: np.ndarray  # (h, w) uint8: 0 low, 1 medium, 2 high
    world_from_camera: np.ndarray  # (4, 4); camera is x right, y down, z forward
    intrinsics: np.ndarray  # (3, 3), for the full-resolution RGB image

    def valid(self) -> np.ndarray:
        """(h, w) bool mask of depth pixels worth using."""
        return (self.confidence >= MIN_CONFIDENCE) & (self.depth > 0)

    def backproject(self, mask: np.ndarray) -> np.ndarray:
        """World points (N, 3) for the depth pixels selected by an (h, w) bool mask."""
        K = self.intrinsics * (self.depth.shape[1] / self.rgb.shape[1])
        v, u = np.nonzero(mask)
        z = self.depth[v, u] / 1000
        points = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=1)
        return points @ self.world_from_camera[:3, :3].T + self.world_from_camera[:3, 3]


def wall_yaw(path: Path, odometry: np.ndarray, rgb_width: int) -> float:
    """Yaw (rad, within ±45°) of the walls in the z-up world, from ARKit-frame odometry.

    Walls, shelves and aisles mostly meet at right angles, so the horizontal directions of
    their normals are averaged modulo 90°.
    """
    angles = []
    for i in range(0, len(odometry) - 1, YAW_FRAME_STRIDE):
        depth = cv2.imread(str(path / "depth" / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)
        confidence = cv2.imread(str(path / "confidence" / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)
        fx, fy, cx, cy = odometry[i, 8:12] * (depth.shape[1] / rgb_width)
        v, u = np.indices(depth.shape)
        z = depth / 1000
        points = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=2)
        normals = np.cross(points[:-1, 1:] - points[:-1, :-1], points[1:, :-1] - points[:-1, :-1])
        valid = (confidence >= MIN_CONFIDENCE) & (depth > 0)
        normals = normals[valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1]]
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        normals = (Z_UP_FROM_ARKIT * Rotation.from_quat(odometry[i, 4:8])).apply(normals)
        normals = normals[np.abs(normals[:, 2]) < MAX_WALL_NORMAL_Z]
        angles.append(np.arctan2(normals[:, 1], normals[:, 0]))
    return np.angle(np.exp(4j * np.concatenate(angles)).mean()) / 4


def load_capture(path: Path) -> Capture:
    # Trailing distortion_center columns are empty, so only the first 13 are read.
    header = (path / "odometry.csv").open().readline().replace(" ", "").strip().split(",")
    assert header[:13] == "timestamp,frame,x,y,z,qx,qy,qz,qw,fx,fy,cx,cy".split(","), header
    odometry = np.loadtxt(path / "odometry.csv", delimiter=",", skiprows=1, usecols=range(13))
    assert np.array_equal(odometry[:, 1], np.arange(len(odometry))), "frame indices not contiguous"
    odometry = np.delete(odometry, 1, axis=1)

    video = cv2.VideoCapture(str(path / "rgb.mp4"))
    assert video.isOpened(), "cannot open rgb.mp4"
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    yaw = wall_yaw(path, odometry, width)
    world_from_arkit = Rotation.from_euler("z", -yaw) * Z_UP_FROM_ARKIT
    odometry[:, 1:4] = world_from_arkit.apply(odometry[:, 1:4])
    orientation = world_from_arkit * Rotation.from_quat(odometry[:, 4:8])

    # Stray Scanner records the sensor's landscape image however the phone is held, so roll
    # the camera until the image direction that points at the floor is +y (image down).
    down_x, down_y = -orientation.as_matrix()[:, 2, :2].mean(axis=0)
    turns = round(np.arctan2(down_x, down_y) / (np.pi / 2)) % 4
    orientation = orientation * Rotation.from_euler("z", -90 * turns, degrees=True)
    odometry[:, 4:8] = orientation.as_quat()
    for _ in range(turns):
        fx, fy, cx, cy = odometry[:, 8:12].T
        odometry[:, 8:12] = np.stack([fy, fx, height - 1 - cy, cx], axis=1)
        width, height = height, width

    imu = np.loadtxt(path / "imu.csv", delimiter=",", skiprows=1)
    assert imu.shape[1] == 7, imu.shape
    imu[:, 1:4] *= 9.80665  # accelerometer is recorded in g

    return Capture(path, odometry, turns, imu)


def read_frames(capture: Capture) -> Iterator[Frame]:
    video = cv2.VideoCapture(str(capture.path / "rgb.mp4"))
    assert video.isOpened(), "cannot open rgb.mp4"

    for i, (timestamp, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy) in enumerate(capture.odometry):
        ok, rgb = video.read()
        # The video holds one frame fewer than odometry.csv; the last pose has no image.
        assert ok or i == len(capture.odometry) - 1, (
            f"rgb.mp4 ended at frame {i} of {len(capture.odometry)}"
        )
        if not ok:
            return
        depth = cv2.imread(str(capture.path / "depth" / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)
        confidence = cv2.imread(
            str(capture.path / "confidence" / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED
        )
        assert depth is not None and depth.dtype == np.uint16, f"bad depth frame {i}"
        assert confidence is not None and confidence.shape == depth.shape, (
            f"bad confidence frame {i}"
        )

        rgb, depth, confidence = (
            np.ascontiguousarray(np.rot90(image, -capture.turns))
            for image in (rgb, depth, confidence)
        )

        world_from_camera = np.eye(4)
        world_from_camera[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        world_from_camera[:3, 3] = x, y, z
        intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        yield Frame(timestamp, rgb, depth, confidence, world_from_camera, intrinsics)
