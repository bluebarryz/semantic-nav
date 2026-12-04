"""Tests for ParticleFilter, in the order the methods are best written.

Run one group at a time, e.g. `uv run pytest -k predict`.
"""

import numpy as np
import pytest

from semantic_nav.localization import (
    LikelihoodField,
    Localizer,
    Motion,
    ParticleFilter,
    Scan,
    particles_anywhere,
    particles_near,
)
from semantic_nav.semantic_map import VOXEL_SIZE

ANGLES = np.linspace(0, 2 * np.pi, 360, endpoint=False)
ORIGIN = np.zeros(2)


def room() -> np.ndarray:
    """A 6 m by 4 m room with enough furniture that no two places look alike."""
    obstacles = np.zeros((120, 80), bool)
    obstacles[[0, -1], :] = obstacles[:, [0, -1]] = True
    obstacles[80:100, 50:79] = True  # cupboard in the far corner
    obstacles[30:32, 45:79] = True  # partition sticking out from one wall
    obstacles[100:112, 8:20] = True  # box
    return obstacles


def scan_from(obstacles: np.ndarray, pose: np.ndarray) -> Scan:
    """What a perfect lidar at pose would see: march along each ray until it enters an obstacle."""
    x, y, heading = pose
    ranges = np.full(len(ANGLES), np.inf)
    for distance in np.arange(0.02, 8, 0.02)[::-1]:
        ends = np.stack(
            [x + distance * np.cos(heading + ANGLES), y + distance * np.sin(heading + ANGLES)], 1
        )
        cells = np.floor(ends / VOXEL_SIZE).astype(int)
        inside = ((cells >= 0) & (cells < obstacles.shape)).all(axis=1)
        hit = np.zeros(len(ANGLES), bool)
        hit[inside] = obstacles[cells[inside, 0], cells[inside, 1]]
        ranges[hit] = distance
    return Scan(ranges, ANGLES)


def make_filter(particles: np.ndarray, seed: int = 0) -> ParticleFilter:
    return ParticleFilter(
        LikelihoodField(room(), ORIGIN), particles.astype(float), np.random.default_rng(seed)
    )


def heading_difference(a: float, b: float) -> float:
    return abs((a - b + np.pi) % (2 * np.pi) - np.pi)


# --- step 1: predict -------------------------------------------------------------------------


def test_predict_moves_along_the_heading():
    filter = make_filter(np.tile([2.0, 2.0, 0.0], (2000, 1)))
    filter.predict(Motion(forward=1.0, turn=0.0))
    assert filter.particles[:, 0].mean() == pytest.approx(3.0, abs=0.05)
    assert filter.particles[:, 1].mean() == pytest.approx(2.0, abs=0.05)

    filter = make_filter(np.tile([2.0, 2.0, np.pi / 2], (2000, 1)))
    filter.predict(Motion(forward=1.0, turn=0.0))
    assert filter.particles[:, 0].mean() == pytest.approx(2.0, abs=0.05)
    assert filter.particles[:, 1].mean() == pytest.approx(3.0, abs=0.05)


def test_predict_turns():
    filter = make_filter(np.tile([2.0, 2.0, 0.0], (2000, 1)))
    filter.predict(Motion(forward=0.0, turn=0.5))
    assert filter.particles[:, 2].mean() == pytest.approx(0.5, abs=0.05)


def test_predict_adds_noise_that_grows_with_motion():
    small, large = (make_filter(np.tile([2.0, 2.0, 0.0], (2000, 1))) for _ in range(2))
    small.predict(Motion(forward=0.1, turn=0.0))
    large.predict(Motion(forward=1.0, turn=0.0))
    assert small.particles[:, 0].std() > 0, "every particle moved identically: no noise was added"
    assert large.particles[:, 0].std() > small.particles[:, 0].std()


def test_predict_keeps_headings_within_a_turn():
    filter = make_filter(np.tile([2.0, 2.0, 3.0], (100, 1)))
    filter.predict(Motion(forward=0.0, turn=1.0))
    assert (np.abs(filter.particles[:, 2]) <= np.pi + 1e-9).all(), "wrap headings into [-pi, pi]"


# --- step 2: update --------------------------------------------------------------------------


def test_update_favours_the_true_pose():
    truth = np.array([2.0, 1.5, 0.3])
    wrong = truth + [[0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [-0.4, 0.3, -0.3], [1.5, 1.0, 2.0]]
    filter = make_filter(np.vstack([truth, wrong]))
    filter.update(scan_from(room(), truth))
    assert filter.weights.argmax() == 0
    assert filter.weights.sum() == pytest.approx(1.0)


def test_update_ignores_rays_that_hit_nothing():
    filter = make_filter(np.array([[2.0, 1.5, 0.3], [4.0, 2.0, 1.0]]))
    filter.update(Scan(np.full(360, np.inf), ANGLES))
    assert filter.weights == pytest.approx([0.5, 0.5])


def test_update_accumulates_over_scans():
    truth = np.array([2.0, 1.5, 0.3])
    filter = make_filter(np.vstack([truth, truth + [0.15, 0, 0]]))
    filter.update(scan_from(room(), truth))
    after_one = filter.weights[0]
    filter.update(scan_from(room(), truth))
    assert filter.weights[0] > after_one, "the new weight should multiply the old one"


# --- step 3: effective_count and resample ----------------------------------------------------


def test_effective_count():
    filter = make_filter(np.zeros((100, 3)))
    assert filter.effective_count() == pytest.approx(100)
    filter.weights = np.eye(100)[0]
    assert filter.effective_count() == pytest.approx(1)


def test_resample_copies_heavy_particles():
    particles = np.column_stack([np.arange(100.0), np.zeros(100), np.zeros(100)])
    filter = make_filter(particles)
    filter.weights = np.eye(100)[7]
    filter.resample()
    assert filter.particles.shape == (100, 3)
    assert (filter.particles[:, 0] == 7).all()
    assert filter.weights == pytest.approx(np.full(100, 0.01))


def test_resample_is_proportional_to_weight():
    particles = np.column_stack([np.arange(4.0), np.zeros(4), np.zeros(4)]).repeat(1000, axis=0)
    filter = make_filter(particles)
    filter.weights = np.array([0.1, 0.2, 0.3, 0.4]).repeat(1000) / 1000
    filter.resample()
    shares = np.bincount(filter.particles[:, 0].astype(int), minlength=4) / 4000
    assert shares == pytest.approx([0.1, 0.2, 0.3, 0.4], abs=0.02)


# --- step 4: estimate ------------------------------------------------------------------------


def test_estimate_is_the_weighted_mean():
    filter = make_filter(np.array([[0.0, 0.0, 0.0], [4.0, 2.0, 0.0]]))
    filter.weights = np.array([0.75, 0.25])
    assert filter.estimate() == pytest.approx([1.0, 0.5, 0.0])


def test_estimate_averages_headings_around_the_circle():
    filter = make_filter(np.array([[0.0, 0.0, np.radians(179)], [0.0, 0.0, np.radians(-179)]]))
    heading = filter.estimate()[2]
    assert heading_difference(heading, np.pi) < 0.01, "179° and -179° average to 180°, not 0°"


# --- step 5: the whole filter ----------------------------------------------------------------


# (forward, turn) per step: along one wall, up the middle, round to the far side, and back down
ROUTE = (
    [(0.05, 0.0)] * 50 + [(0.0, 0.05)] * 31 + [(0.05, 0.0)] * 30 + [(0.03, 0.03)] * 60
    + [(0.0, 0.05)] * 27 + [(0.05, 0.0)] * 45 + [(0.0, 0.05)] * 31 + [(0.05, 0.0)] * 30
)  # fmt: skip


def drive(localizer: Localizer, pose: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Drive around the room, feeding the localizer noisy odometry and perfect scans."""
    for forward, turn in ROUTE:
        heading = pose[2] + turn / 2
        pose = pose + [forward * np.cos(heading), forward * np.sin(heading), turn]
        measured = Motion(forward * rng.normal(1, 0.05), turn * rng.normal(1, 0.05))
        localizer.step(measured, scan_from(room(), pose))
    return pose


def test_tracks_from_a_rough_start():
    rng = np.random.default_rng(1)
    start = np.array([1.0, 1.0, 0.0])
    filter = make_filter(particles_near(start, 1000, rng))
    pose = drive(Localizer(filter, ~room(), ORIGIN), start, rng)
    estimate = filter.estimate()
    assert np.linalg.norm(estimate[:2] - pose[:2]) < 0.1
    assert heading_difference(estimate[2], pose[2]) < np.radians(5)


def test_localizes_when_lost():
    rng = np.random.default_rng(2)
    free = ~room()
    filter = make_filter(particles_anywhere(free, ORIGIN, 3000, rng))
    localizer = Localizer(filter, free, ORIGIN)
    pose = drive(localizer, np.array([1.0, 1.0, 0.0]), rng)
    estimate = filter.estimate()
    assert localizer.localized()
    assert np.linalg.norm(estimate[:2] - pose[:2]) < 0.15
    assert heading_difference(estimate[2], pose[2]) < np.radians(8)
