"""Find an object in the map from a text query (CLIP only, no LLM) and drive the robot to it."""

import argparse
import pickle
from pathlib import Path

import foxglove
import numpy as np

from semantic_nav import viz
from semantic_nav.navigation import build_grid, plan
from semantic_nav.perception import Perception
from semantic_nav.robot import Robot
from semantic_nav.semantic_map import VOXEL_SIZE, SemanticMap


def run(map_path: Path, text: str, output: Path) -> None:
    semantic_map: SemanticMap = pickle.loads(map_path.read_bytes())
    features = np.stack([obj.feature for obj in semantic_map.objects])
    similarity = features @ Perception().embed_text(text)
    for j in np.argsort(-similarity)[:3]:
        centre = semantic_map.objects[j].points.mean(axis=0).round(2)
        print(f"object {j}: similarity {similarity[j]:.3f}, centre {centre}")
    target = semantic_map.objects[similarity.argmax()].points
    centre = target.mean(axis=0)

    grid = build_grid(semantic_map)
    robot = Robot(semantic_map, grid, realtime=False)
    path = plan(grid, robot.position, centre[:2])

    with foxglove.open_mcap(output, allow_overwrite=True):
        viz.log_map(
            semantic_map.display_points,
            semantic_map.display_colors,
            grid.position(np.argwhere(grid.free)),
            robot.time,
        )
        viz.log_highlight(text, target, VOXEL_SIZE, robot.time)
        robot.log_body()
        robot.log_state()
        outcome = robot.drive(path)
    distance = np.linalg.norm(robot.position - centre[:2])
    print(f"drove {robot.time:.1f} s, {outcome} {distance:.2f} m from the object")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path, help="map file from build-map")
    parser.add_argument("text", help='what to look for, e.g. "a clock"')
    parser.add_argument("output", type=Path, help="MCAP file to write")
    args = parser.parse_args()
    run(args.map, args.text, args.output)


if __name__ == "__main__":
    main()
