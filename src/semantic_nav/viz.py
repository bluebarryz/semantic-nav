"""Foxglove message helpers."""

import foxglove
import numpy as np
from foxglove.messages import (
    Color,
    CubePrimitive,
    PackedElementField,
    PackedElementFieldNumericType,
    PointCloud,
    Pose,
    Quaternion,
    SceneEntity,
    SceneUpdate,
    TextPrimitive,
    Timestamp,
    Vector3,
)

POINT_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
        ("alpha", "u1"),
    ]
)
POINT_FIELDS = [
    PackedElementField(
        name=name,
        offset=POINT_DTYPE.fields[name][1],
        type=PackedElementFieldNumericType.Float32
        if name in "xyz"
        else PackedElementFieldNumericType.Uint8,
    )
    for name in POINT_DTYPE.names
]


def vector(position: np.ndarray) -> Vector3:
    x, y, z = position
    return Vector3(x=x, y=y, z=z)


def quaternion(orientation: np.ndarray) -> Quaternion:
    x, y, z, w = orientation
    return Quaternion(x=x, y=y, z=z, w=w)


def pose(position: np.ndarray, orientation: np.ndarray) -> Pose:
    return Pose(position=vector(position), orientation=quaternion(orientation))


IDENTITY = np.array([0, 0, 0, 1])
IDENTITY_POSE = pose(np.zeros(3), IDENTITY)


def point_cloud(timestamp: float, points: np.ndarray, colors_bgr: np.ndarray) -> PointCloud:
    """World-frame cloud from (N, 3) points and (N, 3) uint8 BGR colours."""
    data = np.empty(len(points), POINT_DTYPE)
    data["x"], data["y"], data["z"] = points.T
    data["blue"], data["green"], data["red"] = colors_bgr.T
    data["alpha"] = 255
    return PointCloud(
        timestamp=Timestamp.from_epoch_secs(timestamp),
        frame_id="world",
        pose=IDENTITY_POSE,
        point_stride=POINT_DTYPE.itemsize,
        fields=POINT_FIELDS,
        data=data.tobytes(),
    )


def log_map(
    points: np.ndarray, colors_bgr: np.ndarray, free_cells: np.ndarray, time: float
) -> None:
    """Log the map's points and the free cells of the occupancy grid."""
    foxglove.log("/map/points", point_cloud(time, points, colors_bgr), log_time=int(time * 1e9))
    foxglove.log(
        "/map/free_space",
        point_cloud(time, free_cells, np.full((len(free_cells), 3), 200, np.uint8)),
        log_time=int(time * 1e9),
    )


def log_highlight(text: str, points: np.ndarray, voxel_size: float, time: float) -> None:
    """Log a labelled box around an object's (K, 3) voxel centres."""
    lower, upper = points.min(axis=0) - voxel_size / 2, points.max(axis=0) + voxel_size / 2
    centre = (lower + upper) / 2
    foxglove.log(
        "/target",
        SceneUpdate(
            entities=[
                SceneEntity(
                    timestamp=Timestamp.from_epoch_secs(time),
                    frame_id="world",
                    id="target",
                    cubes=[
                        CubePrimitive(
                            pose=pose(centre, IDENTITY),
                            size=vector(upper - lower),
                            color=Color(r=1, g=0.2, b=0.2, a=0.4),
                        )
                    ],
                    texts=[
                        TextPrimitive(
                            pose=pose([centre[0], centre[1], upper[2] + 0.15], IDENTITY),
                            billboard=True,
                            font_size=16,
                            scale_invariant=True,
                            color=Color(r=1, g=1, b=1, a=1),
                            text=text,
                        )
                    ],
                )
            ]
        ),
        log_time=int(time * 1e9),
    )
