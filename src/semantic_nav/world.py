"""Collision geometry for the physics simulation, built from the voxel map."""

import numpy as np

from semantic_nav.navigation import FLOOR_TOLERANCE, ROBOT_HEIGHT
from semantic_nav.semantic_map import VOXEL_SIZE


def obstacle_boxes(points: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Greedily merge the voxels at robot height, extended down to the floor, into boxes.

    Returns (N, 3) box centres and (N, 3) half sizes, in world coordinates.
    """
    height = points[:, 2] - floor
    coords = np.floor(
        points[(height > FLOOR_TOLERANCE) & (height < ROBOT_HEIGHT)] / VOXEL_SIZE
    ).astype(int)
    origin = np.append(coords[:, :2].min(axis=0), np.floor(floor / VOXEL_SIZE).astype(int))
    occupied = np.zeros(coords.max(axis=0) - origin + 1, bool)
    occupied[tuple((coords - origin).T)] = True
    # The scan rarely sees underneath things, so treat everything as resting on the floor:
    # fill each column from its highest voxel down.
    occupied = np.logical_or.accumulate(occupied[:, :, ::-1], axis=2)[:, :, ::-1]
    size_x, size_y, size_z = occupied.shape

    lower, upper = [], []
    for x, y, z in np.argwhere(occupied):
        if not occupied[x, y, z]:
            continue  # already absorbed into an earlier box
        x1, y1, z1 = x + 1, y + 1, z + 1
        while x1 < size_x and occupied[x1, y, z]:
            x1 += 1
        while y1 < size_y and occupied[x:x1, y1, z].all():
            y1 += 1
        while z1 < size_z and occupied[x:x1, y:y1, z1].all():
            z1 += 1
        occupied[x:x1, y:y1, z:z1] = False
        lower.append((x, y, z))
        upper.append((x1, y1, z1))

    lower, upper = (np.array(lower) + origin) * VOXEL_SIZE, (np.array(upper) + origin) * VOXEL_SIZE
    return (lower + upper) / 2, (upper - lower) / 2
