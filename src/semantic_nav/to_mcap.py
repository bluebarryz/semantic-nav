"""Convert a Stray Scanner capture to an MCAP file for Foxglove."""

import argparse
from pathlib import Path

import cv2
import foxglove
import numpy as np
from foxglove.messages import (
    CameraCalibration,
    CompressedImage,
    FrameTransform,
    PosesInFrame,
    RawImage,
    Timestamp,
)

from semantic_nav import viz
from semantic_nav.stray import Frame, load_capture, read_frames

FRAME_STRIDE = 6  # images and point clouds are logged every Nth frame; poses every frame
IMAGE_WIDTH = 640


def log_frame(frame: Frame, log_time: int) -> None:
    stamp = Timestamp.from_epoch_secs(frame.timestamp)
    rgb_height, rgb_width = frame.rgb.shape[:2]
    depth_height, depth_width = frame.depth.shape

    image = cv2.resize(frame.rgb, (IMAGE_WIDTH, IMAGE_WIDTH * rgb_height // rgb_width))
    ok, jpeg = cv2.imencode(".jpg", image)
    assert ok
    foxglove.log(
        "/camera/image",
        CompressedImage(timestamp=stamp, frame_id="camera", data=jpeg.tobytes(), format="jpeg"),
        log_time=log_time,
    )

    K = frame.intrinsics * (IMAGE_WIDTH / rgb_width)
    K[2, 2] = 1
    foxglove.log(
        "/camera/calibration",
        CameraCalibration(
            timestamp=stamp,
            frame_id="camera",
            width=image.shape[1],
            height=image.shape[0],
            distortion_model="plumb_bob",
            D=[0.0] * 5,
            K=K.flatten().tolist(),
            R=np.eye(3).flatten().tolist(),
            P=np.hstack([K, np.zeros((3, 1))]).flatten().tolist(),
        ),
        log_time=log_time,
    )

    foxglove.log(
        "/camera/depth",
        RawImage(
            timestamp=stamp,
            frame_id="camera",
            width=depth_width,
            height=depth_height,
            encoding="16UC1",
            step=depth_width * 2,
            data=frame.depth.astype("<u2").tobytes(),
        ),
        log_time=log_time,
    )

    valid = frame.valid()
    colors = cv2.resize(frame.rgb, (depth_width, depth_height))[valid]
    foxglove.log(
        "/camera/points",
        viz.point_cloud(frame.timestamp, frame.backproject(valid), colors),
        log_time=log_time,
    )


def convert(capture_dir: Path, output: Path) -> None:
    capture = load_capture(capture_dir)
    imu = iter(capture.imu)
    sample = next(imu, None)

    with foxglove.open_mcap(output, allow_overwrite=True):
        first_stamp = capture.odometry[0, 0]
        foxglove.log(
            "/arkit/trajectory",
            PosesInFrame(
                timestamp=Timestamp.from_epoch_secs(first_stamp),
                frame_id="world",
                poses=[viz.pose(row[1:4], row[4:8]) for row in capture.odometry],
            ),
            log_time=int(first_stamp * 1e9),
        )

        for i, frame in enumerate(read_frames(capture)):
            camera_pose = capture.odometry[i, 1:8]
            # Interleave IMU samples so the file stays in time order.
            while sample is not None and sample[0] <= frame.timestamp:
                t, ax, ay, az, gx, gy, gz = sample
                foxglove.log(
                    "/imu",
                    {"accel": {"x": ax, "y": ay, "z": az}, "gyro": {"x": gx, "y": gy, "z": gz}},
                    log_time=int(t * 1e9),
                )
                sample = next(imu, None)

            log_time = int(frame.timestamp * 1e9)
            foxglove.log(
                "/tf",
                FrameTransform(
                    timestamp=Timestamp.from_epoch_secs(frame.timestamp),
                    parent_frame_id="world",
                    child_frame_id="camera",
                    translation=viz.vector(camera_pose[:3]),
                    rotation=viz.quaternion(camera_pose[3:]),
                ),
                log_time=log_time,
            )
            if i % FRAME_STRIDE == 0:
                log_frame(frame, log_time)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", type=Path, help="Stray Scanner capture folder")
    parser.add_argument("output", type=Path, help="MCAP file to write")
    args = parser.parse_args()
    convert(args.capture_dir, args.output)


if __name__ == "__main__":
    main()
