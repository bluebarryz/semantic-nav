"""Claude agent that uses the semantic map as memory and drives the simulated robot."""

import argparse
import base64
import json
import pickle
from pathlib import Path

import anthropic
import foxglove
import numpy as np
from anthropic import beta_tool
from dotenv import load_dotenv
from foxglove.messages import Log, LogLevel, Timestamp

from semantic_nav import viz
from semantic_nav.navigation import Grid, build_grid, frontiers, plan
from semantic_nav.perception import Perception
from semantic_nav.robot import Robot
from semantic_nav.semantic_map import VOXEL_SIZE, SemanticMap

load_dotenv()

MODEL = "claude-opus-5-5"
CANDIDATES = 5
STOPPED = "The operator pressed stop. Take no further actions and end your turn."
OUTCOMES = {
    "arrived": "arrived at the closest reachable point",
    "stuck": "got stuck on the way",
    "stopped": "stopped part-way: the operator pressed stop. Take no further actions and end your turn",
}

SYSTEM = """You control a small wheeled robot in an indoor space that was scanned earlier with a phone. \
The scan was turned into a 3D map of objects, which is your only memory of the space: you have no live camera.

Coordinates are in metres in a world frame with z up.

The map's objects have no names. search_objects ranks them by how well their appearance matches a text \
description, and it always returns its best candidates even when nothing in the map matches, so a returned \
candidate is not evidence that the thing exists. Before you rely on a candidate, call look_at_object and check \
the stored photo yourself. The object is the region outlined in red; the rest of the photo is context.

If no candidate is what the user asked for, say so plainly instead of settling for the closest thing. The scan \
only covered part of the space, so "not found" may mean "not scanned": unexplored_areas tells you where the map \
ends, which is worth reporting when something is missing.

go_to_object drives the robot. It can only travel over floor the scan observed, so it may stop short of an \
object, and it is a physical robot that can get stuck against furniture; the result says what happened and how \
close it got. Tell the user if you could not get close.

The user sends instructions one at a time in an ongoing session. The robot stays wherever the last instruction \
left it, and tool results always give distances from its current position.

Finish with a short answer to the user: what you found, where it is, and anything you could not do."""


class InstructionFailed(Exception):
    """The API call failed or the model stopped abnormally (not "object not found")."""


class Agent:
    """Runs instructions in one conversation, so later ones can refer to earlier ones."""

    def __init__(self, semantic_map: SemanticMap, grid: Grid, robot: Robot) -> None:
        objects = semantic_map.objects
        features = np.stack([obj.feature for obj in objects])
        centres = np.array([obj.points.mean(axis=0) for obj in objects])
        perception = Perception()
        self.robot = robot
        self.client = anthropic.Anthropic()
        self.messages: list[dict] = []

        @beta_tool
        def search_objects(description: str) -> str:
            """Rank the map's objects by visual similarity to a text description; return the best few.

            Always returns candidates, even when nothing in the map matches. Similarity scores
            are only meaningful relative to each other within one search.

            Args:
                description: A short noun phrase for the thing to find, e.g. "a microwave".
            """
            if robot.stop.is_set():
                return STOPPED
            similarity = features @ perception.embed_text(description)
            return json.dumps(
                [
                    {
                        "object_id": int(j),
                        "similarity": round(float(similarity[j]), 3),
                        "centre": centres[j].round(2).tolist(),
                        "size": (np.ptp(objects[j].points, axis=0) + VOXEL_SIZE).round(2).tolist(),
                        "times_seen": objects[j].observations,
                        "distance_from_robot": round(
                            float(np.linalg.norm(centres[j, :2] - robot.position)), 2
                        ),
                    }
                    for j in np.argsort(-similarity)[:CANDIDATES]
                ]
            )

        @beta_tool
        def look_at_object(object_id: int) -> list:
            """Return the stored photo of an object, with the object outlined in red.

            Args:
                object_id: An object_id from search_objects.
            """
            if robot.stop.is_set():
                return [{"type": "text", "text": STOPPED}]
            if not 0 <= object_id < len(objects):
                return [
                    {
                        "type": "text",
                        "text": f"Error: no object {object_id}; ids run from 0 to {len(objects) - 1}.",
                    }
                ]
            data = base64.standard_b64encode(objects[object_id].view).decode()
            return [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": data},
                }
            ]

        @beta_tool
        def go_to_object(object_id: int) -> str:
            """Drive the robot as close to an object as the known floor allows; report where it stopped.

            Args:
                object_id: An object_id from search_objects.
            """
            if robot.stop.is_set():
                return STOPPED
            if not 0 <= object_id < len(objects):
                return f"Error: no object {object_id}; ids run from 0 to {len(objects) - 1}."
            target = objects[object_id].points
            viz.log_highlight(f"object {object_id}", target, VOXEL_SIZE, robot.time)
            start_time = robot.time
            outcome = robot.drive(plan(grid, robot.position, centres[object_id, :2]))
            return json.dumps(
                {
                    "outcome": OUTCOMES[outcome],
                    "robot_position": robot.position.round(2).tolist(),
                    "distance_to_object": round(
                        float(np.linalg.norm(centres[object_id, :2] - robot.position)), 2
                    ),
                    "drive_seconds": round(robot.time - start_time, 1),
                }
            )

        @beta_tool
        def unexplored_areas() -> str:
            """List the places where known floor borders space the scan never observed."""
            if robot.stop.is_set():
                return STOPPED
            return json.dumps(
                [
                    {
                        "position": centre.round(2).tolist(),
                        "width": round(width, 2),
                        "distance_from_robot": round(
                            float(np.linalg.norm(centre - robot.position)), 2
                        ),
                    }
                    for centre, width in frontiers(grid)
                ]
            )

        self.tools = [search_objects, look_at_object, go_to_object, unexplored_areas]

    def log(self, speaker: str, message: str) -> None:
        print(f"[{speaker}] {message}")
        foxglove.log(
            "/agent/log",
            Log(
                timestamp=Timestamp.from_epoch_secs(self.robot.time),
                level=LogLevel.Info,
                name=speaker,
                message=message,
            ),
            log_time=int(self.robot.time * 1e9),
        )

    def instruct(self, instruction: str) -> None:
        """Run one instruction, logging tool calls and the answer.

        On failure the conversation is rolled back and a note that it was abandoned is added.
        """
        self.log("user", instruction)
        start = len(self.messages)
        self.messages.append({"role": "user", "content": instruction})
        try:
            runner = self.client.beta.messages.tool_runner(
                model=MODEL,
                max_tokens=16000,
                system=SYSTEM,
                thinking={"type": "adaptive"},
                output_config={"effort": "high"},
                cache_control={"type": "ephemeral"},
                # retried on a fallback model if a safety classifier declines the request
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                tools=self.tools,
                messages=self.messages,
            )
            for message in runner:
                for block in message.content:
                    if block.type == "text":
                        self.log("agent", block.text)
                    if block.type == "tool_use":
                        self.log("tool", f"{block.name}({json.dumps(block.input)})")
                # the runner keeps its own copy of the conversation; this call also runs the tools
                self.messages.append({"role": "assistant", "content": message.content})
                tool_results = runner.generate_tool_call_response()
                if tool_results is not None:
                    self.messages.append(tool_results)
            if message.stop_reason != "end_turn":
                raise InstructionFailed(f"the model stopped with {message.stop_reason}")
        except (anthropic.APIError, InstructionFailed) as error:
            del self.messages[start:]
            note = f'[My instruction "{instruction}" was abandoned after a technical error. The robot may have moved.]'
            self.messages.append({"role": "user", "content": note})
            raise InstructionFailed(str(error)) from error


def run(map_path: Path, instruction: str, output: Path) -> None:
    semantic_map: SemanticMap = pickle.loads(map_path.read_bytes())
    grid = build_grid(semantic_map)
    robot = Robot(semantic_map, grid, realtime=False)
    agent = Agent(semantic_map, grid, robot)
    with foxglove.open_mcap(output, allow_overwrite=True):
        viz.log_map(
            semantic_map.display_points,
            semantic_map.display_colors,
            grid.position(np.argwhere(grid.free)),
            robot.time,
        )
        robot.log_body()
        robot.log_state()
        agent.instruct(instruction)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path, help="map file from build-map")
    parser.add_argument("instruction", help='what to do, e.g. "go to where I can heat up food"')
    parser.add_argument("output", type=Path, help="MCAP file to write")
    args = parser.parse_args()
    run(args.map, args.instruction, args.output)


if __name__ == "__main__":
    main()
