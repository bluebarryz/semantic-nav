"""Differential-drive robot in MuJoCo: follows planned paths and logs to Foxglove."""

import threading
import time
from typing import Literal

import foxglove
import mujoco
import numpy as np
from foxglove.messages import (
    ArrowPrimitive,
    Color,
    CylinderPrimitive,
    FrameTransform,
    LaserScan,
    LinePrimitive,
    LinePrimitiveLineType,
    Point3,
    SceneEntity,
    SceneUpdate,
    Timestamp,
)
from scipy.spatial.transform import Rotation

from semantic_nav import viz
from semantic_nav.localization import Motion
from semantic_nav.navigation import Grid, open_floor_near
from semantic_nav.semantic_map import SemanticMap
from semantic_nav.world import obstacle_boxes

# geometry in metres; base_link is on the floor under the chassis centre, x forward
CHASSIS_RADIUS = 0.15
CHASSIS_BOTTOM = 0.03
CHASSIS_HEIGHT = 0.15
WHEEL_RADIUS = 0.05
WHEEL_WIDTH = 0.02
TRACK = 0.24  # distance between the wheels
CASTER_RADIUS = 0.02
LIDAR_HEIGHT = 0.2

LIDAR_RAYS = 360
LIDAR_RANGE = 8.0
LIDAR_ANGLES = np.linspace(0, 2 * np.pi, LIDAR_RAYS, endpoint=False)  # from the robot's +x

# sensor imperfections; set all four to zero for perfect sensors
LIDAR_NOISE = 0.02  # metres, standard deviation of each range
LIDAR_DROPOUT = 0.05  # fraction of rays that return nothing
ENCODER_NOISE = 0.02  # standard deviation of each wheel's reading, as a fraction of its travel
ENCODER_BIAS = 0.015  # the left wheel reads this much further than it really went

PHYSICS_STEP = 0.002  # seconds
CONTROL_STEPS = 25  # physics steps per control tick: 20 Hz
LIDAR_TICKS = 2  # control ticks per scan: 10 Hz

MAX_SPEED = 0.5  # m/s
MAX_TURN_RATE = 1.5  # rad/s
TURN_GAIN = 3.0
PIVOT_ERROR = np.radians(45)  # heading error beyond which the robot turns on the spot
APPROACH_GAIN = 1.5  # 1/s; slows the robot as it nears the end of the path
LOOKAHEAD = 0.3
GOAL_TOLERANCE = 0.05
STUCK_DISTANCE = 0.05  # stuck = moved less than this
STUCK_TIME = 5.0  # in this many seconds

BODY = Color(r=0.2, g=0.5, b=1, a=1)
DARK = Color(r=0.1, g=0.1, b=0.1, a=1)
WHITE = Color(r=1, g=1, b=1, a=1)
PATH = Color(r=0.1, g=0.9, b=0.3, a=1)


def model_xml(
    box_centres: np.ndarray, box_half_sizes: np.ndarray, floor: float, start_xy: np.ndarray
) -> str:
    boxes = "\n".join(
        f'<geom type="box" pos="{x} {y} {z}" size="{a} {b} {c}"/>'
        for (x, y, z), (a, b, c) in zip(box_centres, box_half_sizes, strict=True)
    )
    wheels = "\n".join(
        f"""<body name="{side}_wheel" pos="0 {y} {WHEEL_RADIUS}">
          <joint name="{side}_wheel" type="hinge" axis="0 1 0" damping="0.01"/>
          <geom type="cylinder" size="{WHEEL_RADIUS} {WHEEL_WIDTH / 2}" euler="90 0 0" mass="0.2" friction="1.5"/>
        </body>"""
        for side, y in (("left", TRACK / 2), ("right", -TRACK / 2))
    )
    # frictionless casters front and back keep the chassis level
    casters = "\n".join(
        f'<geom type="sphere" pos="{x} 0 {CASTER_RADIUS + 0.001}" size="{CASTER_RADIUS}" condim="1" mass="0.05"/>'
        for x in (CHASSIS_RADIUS - 0.04, -CHASSIS_RADIUS + 0.04)
    )
    return f"""
    <mujoco>
      <option timestep="{PHYSICS_STEP}" integrator="implicitfast"/>
      <worldbody>
        <geom type="plane" pos="0 0 {floor}" size="0 0 1"/>
        {boxes}
        <body name="base_link" pos="{start_xy[0]} {start_xy[1]} {floor}">
          <freejoint/>
          <geom type="cylinder" pos="0 0 {CHASSIS_BOTTOM + CHASSIS_HEIGHT / 2}"
                size="{CHASSIS_RADIUS} {CHASSIS_HEIGHT / 2}" mass="3"/>
          {casters}
          {wheels}
        </body>
      </worldbody>
      <actuator>
        <velocity joint="left_wheel" kv="0.5" forcerange="-1 1"/>
        <velocity joint="right_wheel" kv="0.5" forcerange="-1 1"/>
      </actuator>
    </mujoco>
    """


class Robot:
    def __init__(self, semantic_map: SemanticMap, grid: Grid, realtime: bool) -> None:
        """Start on open floor near where the scan started, in a world built from the map's
        obstacle voxels.

        realtime paces the simulation to the wall clock for live viewing; otherwise the clock
        starts at zero and steps run as fast as they compute.
        """
        self.realtime = realtime
        self.start_time = time.time() if realtime else 0.0
        self.stop = threading.Event()  # set from another thread to end the current drive
        self.driving = threading.Event()
        self.lock = threading.Lock()  # held by whichever thread is stepping physics
        boxes = obstacle_boxes(semantic_map.points, grid.floor)
        start = open_floor_near(grid, semantic_map.trajectory[0, :2])
        xml = model_xml(*boxes, grid.floor, start)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.base = self.model.body("base_link").id
        self.ticks = 0
        self.rng = np.random.default_rng(0)
        self.wheel_angles = self.read_wheel_angles()
        self.ranges: np.ndarray | None = self.scan()  # the scan taken this tick, if there was one

    @property
    def time(self) -> float:
        """Seconds since the epoch if realtime, else since the start."""
        return self.start_time + self.data.time

    @property
    def position(self) -> np.ndarray:
        """(2,) world xy."""
        return self.data.xpos[self.base, :2].copy()

    @property
    def heading(self) -> float:
        """Radians, anticlockwise from world +x."""
        forward = self.data.xmat[self.base].reshape(3, 3)[:, 0]
        return np.arctan2(forward[1], forward[0])

    def scan(self) -> np.ndarray:
        """Ranges of a horizontal 360 degree scan starting at the robot's +x; inf for no hit."""
        rotation = self.data.xmat[self.base].reshape(3, 3)
        directions = (
            np.stack([np.cos(LIDAR_ANGLES), np.sin(LIDAR_ANGLES), np.zeros(LIDAR_RAYS)], axis=1)
            @ rotation.T
        )
        origin = self.data.xpos[self.base] + rotation @ [0, 0, LIDAR_HEIGHT]
        ranges = np.empty(LIDAR_RAYS)
        mujoco.mj_multiRay(
            self.model,
            self.data,
            origin,
            directions.flatten(),
            None,
            True,
            self.base,
            np.empty(LIDAR_RAYS, np.int32),
            ranges,
            None,
            LIDAR_RAYS,
            LIDAR_RANGE,
        )
        missed = (ranges < 0) | (self.rng.random(LIDAR_RAYS) < LIDAR_DROPOUT)
        return np.where(missed, np.inf, ranges + self.rng.normal(0, LIDAR_NOISE, LIDAR_RAYS))

    def read_wheel_angles(self) -> np.ndarray:
        return np.array([self.data.joint(f"{side}_wheel").qpos[0] for side in ("left", "right")])

    def odometry(self) -> Motion:
        """What the wheel encoders say the robot did since the last call."""
        angles = self.read_wheel_angles()
        travel = (angles - self.wheel_angles) * WHEEL_RADIUS
        self.wheel_angles = angles
        left, right = travel * [1 + ENCODER_BIAS, 1] * (1 + self.rng.normal(0, ENCODER_NOISE, 2))
        return Motion((left + right) / 2, (right - left) / TRACK)

    def log_state(self) -> None:
        stamp = Timestamp.from_epoch_secs(self.time)
        log_time = int(self.time * 1e9)
        w, x, y, z = self.data.xquat[self.base]
        foxglove.log(
            "/tf",
            FrameTransform(
                timestamp=stamp,
                parent_frame_id="world",
                child_frame_id="base_link",
                translation=viz.vector(self.data.xpos[self.base]),
                rotation=viz.quaternion([x, y, z, w]),
            ),
            log_time=log_time,
        )
        for side, offset in (("left", TRACK / 2), ("right", -TRACK / 2)):
            angle = self.data.joint(f"{side}_wheel").qpos[0]
            foxglove.log(
                "/tf",
                FrameTransform(
                    timestamp=stamp,
                    parent_frame_id="base_link",
                    child_frame_id=f"{side}_wheel",
                    translation=viz.vector([0, offset, WHEEL_RADIUS]),
                    rotation=viz.quaternion(Rotation.from_euler("y", angle).as_quat()),
                ),
                log_time=log_time,
            )
        if self.ranges is not None:
            foxglove.log(
                "/robot/scan",
                LaserScan(
                    timestamp=stamp,
                    frame_id="base_link",
                    pose=viz.pose([0, 0, LIDAR_HEIGHT], viz.IDENTITY),
                    start_angle=0,
                    end_angle=2 * np.pi * (LIDAR_RAYS - 1) / LIDAR_RAYS,
                    ranges=self.ranges.tolist(),
                    intensities=[],
                ),
                log_time=log_time,
            )

    def log_body(self) -> None:
        def cylinder(
            position: list[float], diameter: float, height: float, color: Color
        ) -> CylinderPrimitive:
            return CylinderPrimitive(
                pose=viz.pose(position, viz.IDENTITY),
                size=viz.vector([diameter, diameter, height]),
                bottom_scale=1,
                top_scale=1,
                color=color,
            )

        chassis = SceneEntity(
            frame_id="base_link",
            id="chassis",
            frame_locked=True,
            cylinders=[
                cylinder(
                    [0, 0, CHASSIS_BOTTOM + CHASSIS_HEIGHT / 2],
                    2 * CHASSIS_RADIUS,
                    CHASSIS_HEIGHT,
                    BODY,
                ),
                cylinder([0, 0, LIDAR_HEIGHT], 0.07, 0.04, DARK),
            ],
            arrows=[
                ArrowPrimitive(
                    pose=viz.pose([0, 0, CHASSIS_BOTTOM + CHASSIS_HEIGHT], viz.IDENTITY),
                    shaft_length=CHASSIS_RADIUS - 0.1,
                    shaft_diameter=0.03,
                    head_length=0.1,
                    head_diameter=0.08,
                    color=WHITE,
                )
            ],
        )
        # a cylinder's axis is z, the wheels turn about y
        sideways = Rotation.from_euler("x", 90, degrees=True).as_quat()
        wheels = [
            SceneEntity(
                frame_id=f"{side}_wheel",
                id=f"{side}_wheel",
                frame_locked=True,
                cylinders=[
                    CylinderPrimitive(
                        pose=viz.pose(np.zeros(3), sideways),
                        size=viz.vector([2 * WHEEL_RADIUS, 2 * WHEEL_RADIUS, WHEEL_WIDTH]),
                        bottom_scale=1,
                        top_scale=1,
                        color=DARK,
                    )
                ],
            )
            for side in ("left", "right")
        ]
        foxglove.log(
            "/robot/body", SceneUpdate(entities=[chassis, *wheels]), log_time=int(self.time * 1e9)
        )

    def step(self, speed: float, turn_rate: float) -> None:
        """Apply a forward speed and turn rate for one control tick, then log."""
        left = (speed - turn_rate * TRACK / 2) / WHEEL_RADIUS
        right = (speed + turn_rate * TRACK / 2) / WHEEL_RADIUS
        self.data.ctrl[:] = left, right
        mujoco.mj_step(self.model, self.data, CONTROL_STEPS)
        self.ticks += 1
        self.ranges = self.scan() if self.ticks % LIDAR_TICKS == 0 else None
        self.log_state()
        if self.realtime:
            time.sleep(max(self.time - time.time(), 0))

    def idle(self) -> None:
        """Hold still for one control tick, unless another thread is driving."""
        if self.driving.is_set() or not self.lock.acquire(blocking=False):
            time.sleep(PHYSICS_STEP * CONTROL_STEPS)
            return
        self.step(0, 0)
        self.lock.release()

    def drive(self, path: np.ndarray) -> Literal["arrived", "stuck", "stopped"]:
        """Follow (N, 3) world waypoints with pure pursuit."""
        self.driving.set()
        with self.lock:
            outcome = self.follow(path)
        self.driving.clear()
        return outcome

    def follow(self, path: np.ndarray) -> Literal["arrived", "stuck", "stopped"]:
        foxglove.log(
            "/robot/path",
            SceneUpdate(
                entities=[
                    SceneEntity(
                        frame_id="world",
                        id="path",
                        lines=[
                            LinePrimitive(
                                type=LinePrimitiveLineType.LineStrip,
                                pose=viz.IDENTITY_POSE,
                                thickness=0.03,
                                points=[Point3(x=x, y=y, z=z + 0.02) for x, y, z in path],
                                color=PATH,
                            )
                        ],
                    )
                ]
            ),
            log_time=int(self.time * 1e9),
        )

        waypoints = path[:, :2]
        target = 0
        progress_position, progress_time = self.position, self.time
        outcome = "arrived"
        while (remaining := np.linalg.norm(waypoints[-1] - self.position)) > GOAL_TOLERANCE:
            if np.linalg.norm(self.position - progress_position) > STUCK_DISTANCE:
                progress_position, progress_time = self.position, self.time
            if self.time - progress_time > STUCK_TIME:
                outcome = "stuck"
                break
            if self.stop.is_set():
                outcome = "stopped"
                break

            while (
                target < len(waypoints) - 1
                and np.linalg.norm(waypoints[target] - self.position) < LOOKAHEAD
            ):
                target += 1
            offset = waypoints[target] - self.position
            error = np.arctan2(offset[1], offset[0]) - self.heading
            error = (error + np.pi) % (2 * np.pi) - np.pi

            # Pivot until roughly facing the target. Driving forward while misaligned swings the
            # robot off the path and into whatever is next to it.
            aligned = abs(error) < PIVOT_ERROR
            speed = (
                min(MAX_SPEED * np.cos(error), APPROACH_GAIN * remaining + 0.05) if aligned else 0.0
            )
            self.step(speed, np.clip(TURN_GAIN * error, -MAX_TURN_RATE, MAX_TURN_RATE))

        for _ in range(10):  # brake
            self.step(0, 0)
        return outcome
