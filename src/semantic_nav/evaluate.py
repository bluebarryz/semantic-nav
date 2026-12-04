"""Score a reconstruction of a ScanNet++ scene against its laser scan.

Only the part of the laser scan the iPhone camera actually looked at is used as ground truth,
so a hole counts against the reconstruction only if the scan had a chance to fill it.
"""

import argparse
import json
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from semantic_nav import scannetpp

THRESHOLD = 0.05  # metres; a point within this of the other surface counts as correct
SAMPLE_SPACING = 0.01  # metres between points sampled on a mesh surface
VISIBILITY_STRIDE = 10  # every 10th camera is enough to find what the scan looked at
VISIBILITY_WIDTH = 128  # z-buffer resolution, coarse so sampled points leave no gaps in walls
OCCLUSION_MARGIN = 0.05  # metres behind the nearest surface that still counts as visible


@dataclass(frozen=True)
class GeometryScore:
    accuracy: float  # mean distance, reconstruction to truth (metres)
    completion: float  # mean distance, truth to reconstruction (metres)
    chamfer: float  # mean of the two
    precision: float  # fraction of reconstruction within THRESHOLD of truth
    recall: float  # fraction of truth within THRESHOLD of reconstruction: 1 - holes
    f_score: float


def sample_surface(mesh: trimesh.Trimesh) -> np.ndarray:
    """Points spread evenly over the mesh surface, SAMPLE_SPACING apart on average."""
    count = int(mesh.area / SAMPLE_SPACING**2)
    return trimesh.sample.sample_surface(mesh, count, seed=0)[0]


def visible(
    points: np.ndarray, world_from_camera: np.ndarray, intrinsics: np.ndarray, shape: tuple
) -> np.ndarray:
    """(N,) bool: points that are the nearest surface along their ray in at least one camera.

    Each camera renders the points into a coarse z-buffer, and a point is visible if it lies
    within OCCLUSION_MARGIN of the nearest depth at its pixel.
    """
    scale = VISIBILITY_WIDTH / shape[1]
    height = round(shape[0] * scale)
    seen = np.zeros(len(points), bool)
    for pose, K in zip(world_from_camera, intrinsics * [[scale], [scale], [1]], strict=True):
        camera = (points - pose[:3, 3]) @ pose[:3, :3]
        z = camera[:, 2]
        front = np.flatnonzero(z > 0.1)
        u = np.floor(K[0, 0] * camera[front, 0] / z[front] + K[0, 2]).astype(int)
        v = np.floor(K[1, 1] * camera[front, 1] / z[front] + K[1, 2]).astype(int)
        inside = (u >= 0) & (u < VISIBILITY_WIDTH) & (v >= 0) & (v < height)
        front, pixel = front[inside], v[inside] * VISIBILITY_WIDTH + u[inside]
        nearest = np.full(height * VISIBILITY_WIDTH, np.inf)
        np.minimum.at(nearest, pixel, z[front])
        seen[front[z[front] <= nearest[pixel] + OCCLUSION_MARGIN]] = True
    return seen


def score(predicted: np.ndarray, truth: np.ndarray) -> GeometryScore:
    to_truth = cKDTree(truth).query(predicted)[0]
    to_predicted = cKDTree(predicted).query(truth)[0]
    precision = float((to_truth < THRESHOLD).mean())
    recall = float((to_predicted < THRESHOLD).mean())
    return GeometryScore(
        accuracy=float(to_truth.mean()),
        completion=float(to_predicted.mean()),
        chamfer=float(to_truth.mean() + to_predicted.mean()) / 2,
        precision=precision,
        recall=recall,
        f_score=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    )


def load_reconstruction(path: Path) -> np.ndarray:
    """(N, 3) points from a semantic map (.pkl) or a mesh (.ply)."""
    if path.suffix == ".pkl":
        return pickle.loads(path.read_bytes()).display_points
    assert path.suffix == ".ply", f"unknown reconstruction format: {path}"
    return sample_surface(trimesh.load(path, force="mesh"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="ScanNet++ scene folder")
    parser.add_argument("reconstruction", type=Path, help="semantic map (.pkl) or mesh (.ply)")
    args = parser.parse_args()

    truth = sample_surface(trimesh.load(args.scene / "scans" / "mesh_aligned_0.05.ply"))
    _, poses, intrinsics = scannetpp.read_cameras(args.scene)
    seen = visible(
        truth, poses[::VISIBILITY_STRIDE], intrinsics[::VISIBILITY_STRIDE], scannetpp.RGB_SHAPE
    )
    result = asdict(score(load_reconstruction(args.reconstruction), truth[seen]))
    print(json.dumps({"seen_fraction": float(seen.mean()), **result}, indent=2))


if __name__ == "__main__":
    main()
