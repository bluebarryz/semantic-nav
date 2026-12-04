"""Monte Carlo localization: estimate the robot's pose in the map from wheel odometry and lidar."""

from dataclasses import dataclass

import cv2
import numpy as np

from semantic_nav.semantic_map import VOXEL_SIZE

PARTICLES = 3000
MAX_DISTANCE = 1.0  # metres; the likelihood field is clamped here, and is this outside the map

# the filter only looks at a new scan after the robot has moved this far, so that standing
# still doesn't count the same evidence over and over
UPDATE_DISTANCE = 0.05  # metres
UPDATE_ANGLE = np.radians(3)

LOCALIZED_POSITION = 0.15  # metres; the particle cloud must be tighter than this
LOCALIZED_HEADING = np.radians(10)
FIT_DISTANCE = 0.1  # metres; a ray fits the map if it ends this close to a mapped obstacle
MIN_FIT = 0.7  # fraction of rays that must fit for the estimate to be believed
SCATTER = 0.1  # fraction of particles thrown back across the map when the estimate doesn't fit

ROUGH_START_POSITION = 0.3  # metres, standard deviation of the initial cloud
ROUGH_START_HEADING = np.radians(20)


@dataclass(frozen=True)
class Motion:
    """How far the wheel encoders say the robot moved during one control tick."""

    forward: float  # metres along the robot's heading
    turn: float  # radians, anticlockwise


@dataclass(frozen=True)
class Scan:
    ranges: np.ndarray  # (R,) metres; inf where the ray hit nothing
    angles: np.ndarray  # (R,) radians from the robot's heading, anticlockwise


class LikelihoodField:
    """Distance from any point in the world to the nearest obstacle in the map."""

    def __init__(self, obstacles: np.ndarray, origin: np.ndarray) -> None:
        """obstacles is an (X, Y) bool grid of VOXEL_SIZE cells; origin is the corner of cell (0, 0)."""
        cells = cv2.distanceTransform((~obstacles).astype(np.uint8), cv2.DIST_L2, 5)
        self.distances = np.minimum(cells * VOXEL_SIZE, MAX_DISTANCE)
        self.origin = origin

    def distance(self, points: np.ndarray) -> np.ndarray:
        """Metres to the nearest mapped obstacle for (..., 2) world points; returns shape (...)."""
        cells = np.floor((points - self.origin) / VOXEL_SIZE).astype(int)
        inside = ((cells >= 0) & (cells < self.distances.shape)).all(axis=-1)
        result = np.full(points.shape[:-1], MAX_DISTANCE)
        result[inside] = self.distances[cells[inside, 0], cells[inside, 1]]
        return result


def particles_near(pose: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """(count, 3) particles scattered around a roughly known (x, y, heading)."""
    spread = [ROUGH_START_POSITION, ROUGH_START_POSITION, ROUGH_START_HEADING]
    return pose + rng.normal(0, spread, (count, 3))


def particles_anywhere(
    free: np.ndarray, origin: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    """(count, 3) particles spread evenly over the free cells of a grid, facing any direction."""
    cells = np.argwhere(free)[rng.integers(0, free.sum(), count)]
    xy = (cells + rng.random((count, 2))) * VOXEL_SIZE + origin
    return np.column_stack([xy, rng.uniform(-np.pi, np.pi, count)])


class ParticleFilter:
    """The estimator. Each particle is one guess at the robot's pose, with a weight for how
    well that guess explains what the lidar has seen."""

    def __init__(
        self, field: LikelihoodField, particles: np.ndarray, rng: np.random.Generator
    ) -> None:
        self.field = field
        self.particles = particles  # (N, 3): x, y, heading
        self.weights = np.full(len(particles), 1 / len(particles))  # (N,), sums to 1
        self.rng = rng

    def predict(self, motion: Motion) -> None:
        """Move every particle by the odometry reading, each with its own random error."""
        raise NotImplementedError("ParticleFilter.predict is not written yet")

    def update(self, scan: Scan) -> None:
        """Reweight every particle by how well the scan fits the map from that particle's pose."""
        raise NotImplementedError("ParticleFilter.update is not written yet")

    def effective_count(self) -> float:
        """How many particles are carrying the weight: N when all are equal, 1 when one has it all."""
        raise NotImplementedError("ParticleFilter.effective_count is not written yet")

    def resample(self) -> None:
        """Replace the particles with N drawn in proportion to weight, and reset the weights."""
        raise NotImplementedError("ParticleFilter.resample is not written yet")

    def estimate(self) -> np.ndarray:
        """(3,) the single best guess of (x, y, heading)."""
        raise NotImplementedError("ParticleFilter.estimate is not written yet")


class Localizer:
    """Feeds the filter odometry and scans at the right moments, judges how far to trust its
    estimate, and scatters some particles afresh when the estimate stops fitting the scans."""

    def __init__(self, filter: ParticleFilter, free: np.ndarray, origin: np.ndarray) -> None:
        """free is the (X, Y) bool grid of cells the robot could be in; origin its corner."""
        self.filter = filter
        self.free = free
        self.origin = origin
        self.fit = 0.0  # fraction of the last scan's rays that end on a mapped obstacle
        self.moved = np.inf  # since the last scan was used; inf so that the first scan is
        self.turned = np.inf

    def step(self, motion: Motion, scan: Scan | None) -> None:
        self.filter.predict(motion)
        self.moved += abs(motion.forward)
        self.turned += abs(motion.turn)
        if scan is None or (self.moved < UPDATE_DISTANCE and self.turned < UPDATE_ANGLE):
            return
        self.moved = self.turned = 0.0
        self.filter.update(scan)

        x, y, heading = self.filter.estimate()
        hit = np.isfinite(scan.ranges)
        directions = heading + scan.angles[hit]
        ends = np.stack(
            [x + scan.ranges[hit] * np.cos(directions), y + scan.ranges[hit] * np.sin(directions)],
            axis=1,
        )
        self.fit = (self.filter.field.distance(ends) < FIT_DISTANCE).mean() if hit.any() else 0.0

        count = len(self.filter.particles)
        if self.fit < MIN_FIT:
            # The estimate doesn't explain the scan, so the true pose may be somewhere no particle
            # is. Give random poses a chance; the ones that fit will multiply at the next resample.
            self.filter.resample()
            fresh = self.filter.rng.choice(count, int(SCATTER * count), replace=False)
            self.filter.particles[fresh] = particles_anywhere(
                self.free, self.origin, len(fresh), self.filter.rng
            )
        elif self.filter.effective_count() < count / 2:
            self.filter.resample()

    def spread(self) -> tuple[float, float]:
        """How scattered the particles are: (metres, radians)."""
        particles, weights = self.filter.particles, self.filter.weights
        offsets = particles[:, :2] - weights @ particles[:, :2]
        position = np.sqrt(weights @ (offsets**2).sum(axis=1))
        # circular spread: 0 when every heading agrees
        agreement = np.hypot(weights @ np.cos(particles[:, 2]), weights @ np.sin(particles[:, 2]))
        return position, np.sqrt(-2 * np.log(np.clip(agreement, 1e-12, 1)))

    def localized(self) -> bool:
        """Whether the particles agree on one place and that place fits what the lidar sees."""
        position, heading = self.spread()
        return position < LOCALIZED_POSITION and heading < LOCALIZED_HEADING and self.fit >= MIN_FIT
