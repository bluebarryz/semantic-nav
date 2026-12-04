"""2D occupancy grid from the voxel map, and A* path planning on it."""

import heapq
from dataclasses import dataclass

import cv2
import numpy as np

from semantic_nav.semantic_map import VOXEL_SIZE, SemanticMap

CLEARANCE = 0.25  # metres from robot centre to obstacles: its radius plus slack for path tracking
ROBOT_HEIGHT = 1.0
MIN_FRONTIER = 0.3  # metres, shorter ones are noise
FLOOR_TOLERANCE = 0.1
CAMERA_MIN_HEIGHT = 0.8  # the floor is at least this far below the camera

NEIGHBOURS = [
    (di, dj, np.hypot(di, dj)) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)
]


@dataclass
class Grid:
    free: np.ndarray  # (X, Y) bool
    obstacles: np.ndarray  # (X, Y) bool: cells with something at robot height, before clearance
    known: np.ndarray  # (X, Y) bool: floor or an obstacle was observed here
    origin: np.ndarray  # (2,) world xy of cell (0, 0)'s corner
    floor: float  # world z of the floor

    def cell(self, xy: np.ndarray) -> tuple[int, int]:
        i, j = np.floor((xy - self.origin) / VOXEL_SIZE).astype(int)
        return int(i), int(j)

    def position(self, cells: np.ndarray) -> np.ndarray:
        """World xyz at floor height for (N, 2) cells."""
        xy = (cells + 0.5) * VOXEL_SIZE + self.origin
        return np.column_stack([xy, np.full(len(xy), self.floor)])


def build_grid(semantic_map: SemanticMap) -> Grid:
    points, trajectory = semantic_map.points, semantic_map.trajectory

    # floor = most populated height well below the camera
    low = points[points[:, 2] < trajectory[:, 2].mean() - CAMERA_MIN_HEIGHT, 2]
    heights, counts = np.unique(np.round(low / VOXEL_SIZE), return_counts=True)
    floor = heights[counts.argmax()] * VOXEL_SIZE

    origin = points[:, :2].min(axis=0) - VOXEL_SIZE / 2  # points are voxel centres
    shape = tuple(np.floor((points[:, :2].max(axis=0) - origin) / VOXEL_SIZE).astype(int) + 1)

    def rasterise(xy: np.ndarray) -> np.ndarray:
        grid = np.zeros(shape, np.uint8)
        grid[tuple(np.floor((xy - origin) / VOXEL_SIZE).astype(int).T)] = 1
        return grid

    height = points[:, 2] - floor
    seen_floor = rasterise(points[np.abs(height) <= FLOOR_TOLERANCE, :2])
    obstacles = rasterise(points[(height > FLOOR_TOLERANCE) & (height < ROBOT_HEIGHT), :2])

    radius = round(CLEARANCE / VOXEL_SIZE)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    seen_floor = cv2.morphologyEx(seen_floor, cv2.MORPH_CLOSE, disc)  # fill small unobserved gaps
    # There is floor wherever the phone was carried, but the robot doesn't necessarily fit there:
    # the phone often passes over the edge of a counter or table.
    walked = rasterise(trajectory[:, :2])
    free = (seen_floor | walked) & ~cv2.dilate(obstacles, disc)
    known = seen_floor | obstacles | walked
    return Grid(free.astype(bool), obstacles.astype(bool), known.astype(bool), origin, floor)


def open_floor_near(grid: Grid, xy: np.ndarray) -> np.ndarray:
    """World xy of the cell nearest xy in the largest connected region of free space.

    The scan's starting point is often hemmed in, e.g. by whoever was holding the phone.
    """
    _, labels = cv2.connectedComponents(grid.free.astype(np.uint8), connectivity=8)
    largest = np.bincount(labels[grid.free]).argmax()
    cells = np.argwhere(labels == largest)
    nearest = cells[
        np.linalg.norm(cells - ((xy - grid.origin) / VOXEL_SIZE - 0.5), axis=1).argmin()
    ]
    return grid.position(nearest[None])[0, :2]


def frontiers(grid: Grid) -> list[tuple[np.ndarray, float]]:
    """Boundaries between free and unobserved space, as (world xy centre, length in metres)."""
    unknown = cv2.dilate((~grid.known).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    count, labels = cv2.connectedComponents((grid.free & unknown).astype(np.uint8), connectivity=8)
    clusters = [np.argwhere(labels == label) for label in range(1, count)]
    return [
        (grid.position(cells.mean(axis=0, keepdims=True))[0, :2], len(cells) * VOXEL_SIZE)
        for cells in clusters
        if len(cells) * VOXEL_SIZE >= MIN_FRONTIER
    ]


def plan(grid: Grid, start_xy: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
    """A* from the free cell nearest the start to the reachable free cell nearest the target.

    Returns (N, 3) world points.
    """

    def nearest(cells: np.ndarray, xy: np.ndarray) -> tuple[int, int]:
        cell = cells[
            np.linalg.norm(cells - ((xy - grid.origin) / VOXEL_SIZE - 0.5), axis=1).argmin()
        ]
        return int(cell[0]), int(cell[1])

    # the robot can stop slightly inside the clearance margin, so snap the start to free space
    start = nearest(np.argwhere(grid.free), start_xy)
    _, labels = cv2.connectedComponents(grid.free.astype(np.uint8), connectivity=8)
    goal = nearest(np.argwhere(labels == labels[start]), target_xy)

    cost = {start: 0.0}
    parent = {}
    queue = [(0.0, start)]
    while queue:
        _, cell = heapq.heappop(queue)
        if cell == goal:
            break
        for di, dj, step in NEIGHBOURS:
            neighbour = (cell[0] + di, cell[1] + dj)
            if not (
                0 <= neighbour[0] < grid.free.shape[0] and 0 <= neighbour[1] < grid.free.shape[1]
            ):
                continue
            if not grid.free[neighbour] or cost[cell] + step >= cost.get(neighbour, np.inf):
                continue
            cost[neighbour] = cost[cell] + step
            parent[neighbour] = cell
            heapq.heappush(
                queue,
                (
                    cost[neighbour] + np.hypot(goal[0] - neighbour[0], goal[1] - neighbour[1]),
                    neighbour,
                ),
            )

    path = [goal]
    while path[-1] != start:
        path.append(parent[path[-1]])
    return grid.position(np.array(path[::-1]))
