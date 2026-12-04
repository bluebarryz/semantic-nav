"""Run the particle filter alongside a drive and compare its estimate with the true pose.

The robot steers with its true pose here, so the drive is the same however good the filter is.
"""

import argparse
import pickle
from pathlib import Path

import foxglove
import numpy as np
from foxglove.messages import ArrowPrimitive, Color, SceneEntity, SceneUpdate
from scipy.spatial.transform import Rotation

from semantic_nav import viz
from semantic_nav.localization import (
    PARTICLES,
    LikelihoodField,
    Localizer,
    ParticleFilter,
    Scan,
    particles_anywhere,
    particles_near,
)
from semantic_nav.navigation import build_grid, plan
from semantic_nav.robot import LIDAR_ANGLES, Robot
from semantic_nav.semantic_map import SemanticMap

LEGS = 6  # drives between random free cells
SHOWN_PARTICLES = 1000
PARTICLE_TICKS = 4  # control ticks per particle cloud logged: 5 Hz
ESTIMATE = Color(r=1, g=0.6, b=0, a=1)
DEAD_RECKONING = Color(r=0.6, g=0.6, b=0.6, a=1)


def arrow(entity_id: str, pose: np.ndarray, floor: float, color: Color) -> SceneEntity:
    x, y, heading = pose
    return SceneEntity(
        frame_id="world",
        id=entity_id,
        arrows=[
            ArrowPrimitive(
                pose=viz.pose([x, y, floor + 0.25], Rotation.from_euler("z", heading).as_quat()),
                shaft_length=0.25,
                shaft_diameter=0.04,
                head_length=0.1,
                head_diameter=0.1,
                color=color,
            )
        ],
    )


class ShadowRobot(Robot):
    """A robot that runs a localizer on its sensor readings without acting on the result."""

    def start(self, localizer: Localizer, floor: float) -> None:
        self.localizer = localizer
        self.floor = floor
        self.dead_reckoning = np.array([*self.position, self.heading])
        self.errors = []  # per tick: time, position error, heading error, dead-reckoning error
        self.localized_at = None

    def step(self, speed: float, turn_rate: float) -> None:
        super().step(speed, turn_rate)
        motion = self.odometry()
        scan = None if self.ranges is None else Scan(self.ranges, LIDAR_ANGLES)
        self.localizer.step(motion, scan)
        estimate = self.localizer.filter.estimate()
        if self.localized_at is None and self.localizer.localized():
            self.localized_at = self.time

        # what the wheels alone would say, for comparison
        x, y, heading = self.dead_reckoning
        heading += motion.turn / 2
        x, y = x + motion.forward * np.cos(heading), y + motion.forward * np.sin(heading)
        self.dead_reckoning = np.array([x, y, heading + motion.turn / 2])

        position_error = np.linalg.norm(estimate[:2] - self.position)
        heading_error = abs((estimate[2] - self.heading + np.pi) % (2 * np.pi) - np.pi)
        dead_reckoning_error = np.linalg.norm(self.dead_reckoning[:2] - self.position)
        self.errors.append((self.time, position_error, heading_error, dead_reckoning_error))

        log_time = int(self.time * 1e9)
        foxglove.log(
            "/localization/error",
            {
                "position": position_error,
                "heading_degrees": np.degrees(heading_error),
                "dead_reckoning_position": dead_reckoning_error,
            },
            log_time=log_time,
        )
        foxglove.log(
            "/localization/estimate",
            SceneUpdate(
                entities=[
                    arrow("estimate", estimate, self.floor, ESTIMATE),
                    arrow("dead_reckoning", self.dead_reckoning, self.floor, DEAD_RECKONING),
                ]
            ),
            log_time=log_time,
        )
        if self.ticks % PARTICLE_TICKS == 0:
            shown = self.localizer.filter.particles[:: PARTICLES // SHOWN_PARTICLES]
            points = np.column_stack([shown[:, :2], np.full(len(shown), self.floor + 0.03)])
            colors = np.tile(np.array([0, 150, 255], np.uint8), (len(shown), 1))
            foxglove.log(
                "/localization/particles",
                viz.point_cloud(self.time, points, colors),
                log_time=log_time,
            )


def run(map_path: Path, output: Path, start: str) -> None:
    semantic_map: SemanticMap = pickle.loads(map_path.read_bytes())
    grid = build_grid(semantic_map)
    robot = ShadowRobot(semantic_map, grid, realtime=False)
    rng = np.random.default_rng(0)

    if start == "rough":
        particles = particles_near(np.array([*robot.position, robot.heading]), PARTICLES, rng)
    else:
        particles = particles_anywhere(grid.free, grid.origin, PARTICLES, rng)
    field = LikelihoodField(grid.obstacles, grid.origin)
    robot.start(
        Localizer(ParticleFilter(field, particles, rng), grid.free, grid.origin), grid.floor
    )

    free_cells = np.argwhere(grid.free)
    with foxglove.open_mcap(output, allow_overwrite=True):
        viz.log_map(
            semantic_map.display_points,
            semantic_map.display_colors,
            grid.position(free_cells),
            robot.time,
        )
        robot.log_body()
        robot.log_state()
        for cell in free_cells[rng.integers(0, len(free_cells), LEGS)]:
            robot.drive(plan(grid, robot.position, grid.position(cell[None])[0, :2]))

    times, position, heading, dead_reckoning = np.array(robot.errors).T
    print(f"drove {times[-1]:.0f} s; wheels alone ended {dead_reckoning[-1]:.2f} m off")
    if robot.localized_at is None:
        print("never localized")
        return
    settled = times >= robot.localized_at
    print(f"localized after {robot.localized_at:.1f} s")
    print(
        f"position error since then: median {np.median(position[settled]) * 100:.1f} cm, "
        f"95% under {np.percentile(position[settled], 95) * 100:.1f} cm, "
        f"worst {position[settled].max() * 100:.1f} cm"
    )
    print(
        f"heading error since then: median {np.degrees(np.median(heading[settled])):.1f}°, "
        f"worst {np.degrees(heading[settled].max()):.1f}°"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path, help="map file from build-map")
    parser.add_argument("output", type=Path, help="MCAP file to write")
    parser.add_argument(
        "--start",
        choices=["rough", "lost"],
        default="rough",
        help="rough: particles start near the true pose; lost: spread over the whole map",
    )
    args = parser.parse_args()
    run(args.map, args.output, args.start)


if __name__ == "__main__":
    main()
