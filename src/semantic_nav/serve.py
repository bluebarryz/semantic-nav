"""Live server: watch the map and robot in Foxglove and send instructions as service calls."""

import argparse
import json
import os
import pickle
import queue
import threading
from pathlib import Path

import foxglove
import numpy as np
from foxglove import Capability, Schema
from foxglove.messages import SceneUpdate
from foxglove.websocket import (
    ChannelView,
    Client,
    MessageSchema,
    ServerListener,
    Service,
    ServiceRequest,
    ServiceSchema,
)

from semantic_nav import viz
from semantic_nav.agent import Agent, InstructionFailed
from semantic_nav.navigation import build_grid
from semantic_nav.robot import Robot
from semantic_nav.semantic_map import SemanticMap

# only logged once, so re-logged whenever a Foxglove window subscribes
LATCHED_TOPICS = {"/map/points", "/map/free_space", "/robot/body"}


def json_schema(name: str, properties: dict) -> MessageSchema:
    schema = {"type": "object", "properties": properties}
    return MessageSchema(
        encoding="json",
        schema=Schema(name=name, encoding="jsonschema", data=json.dumps(schema).encode()),
    )


def drain(instructions: queue.Queue) -> int:
    """Empty the queue and return how many instructions were dropped."""
    dropped = 0
    while True:
        try:
            instructions.get_nowait()
        except queue.Empty:
            return dropped
        dropped += 1


def run(map_path: Path, output: Path | None) -> None:
    assert "ANTHROPIC_API_KEY" in os.environ, "ANTHROPIC_API_KEY is not set"
    semantic_map: SemanticMap = pickle.loads(map_path.read_bytes())
    grid = build_grid(semantic_map)
    robot = Robot(semantic_map, grid, realtime=True)
    agent = Agent(semantic_map, grid, robot)

    instructions: queue.Queue[str] = queue.Queue()
    busy = threading.Event()
    subscribed = threading.Event()

    def instruct(request: ServiceRequest) -> bytes:
        instruction = json.loads(request.payload)["instruction"]
        assert isinstance(instruction, str) and instruction.strip(), (
            "instruction must be non-empty text"
        )
        ahead = instructions.qsize() + busy.is_set()
        instructions.put(instruction)
        return json.dumps({"status": "accepted", "instructions_ahead": ahead}).encode()

    def stop(request: ServiceRequest) -> bytes:
        dropped = drain(instructions)
        robot.stop.set()
        return json.dumps({"status": "stopped", "queued_instructions_dropped": dropped}).encode()

    def work() -> None:
        while True:
            instruction = instructions.get()
            busy.set()
            robot.stop.clear()
            try:
                agent.instruct(instruction)
            except InstructionFailed as error:
                agent.log(
                    "error", f"instruction failed: {error}. Dropped {drain(instructions)} queued."
                )
            busy.clear()

    class Listener(ServerListener):
        def on_subscribe(self, client: Client, channel: ChannelView) -> None:
            if channel.topic in LATCHED_TOPICS:
                subscribed.set()

    count = {"type": "integer"}
    server = foxglove.start_server(
        name="semantic-nav",
        capabilities=[Capability.Services],
        supported_encodings=["json"],
        server_listener=Listener(),
        services=[
            Service(
                name="instruct",
                schema=ServiceSchema(
                    name="instruct",
                    request=json_schema("InstructRequest", {"instruction": {"type": "string"}}),
                    response=json_schema(
                        "InstructResponse",
                        {"status": {"type": "string"}, "instructions_ahead": count},
                    ),
                ),
                handler=instruct,
            ),
            Service(
                name="stop",
                schema=ServiceSchema(
                    name="stop",
                    request=json_schema("StopRequest", {}),
                    response=json_schema(
                        "StopResponse",
                        {"status": {"type": "string"}, "queued_instructions_dropped": count},
                    ),
                ),
                handler=stop,
            ),
        ],
    )
    recording = foxglove.open_mcap(output, allow_overwrite=True) if output else None
    # Foxglove can't subscribe to a topic until something is logged on it, and it misses that first
    # message, so open these topics now.
    agent.log("system", "session started")
    for topic in ("/target", "/robot/path"):
        foxglove.log(topic, SceneUpdate(), log_time=int(robot.time * 1e9))
    threading.Thread(target=work, daemon=True).start()
    print(f"Listening on ws://localhost:{server.port} (Foxglove WebSocket). Ctrl-C to quit.")

    free_cells = grid.position(np.argwhere(grid.free))
    subscribed.set()  # so the map is in the recording too
    try:
        while True:
            if subscribed.is_set():
                subscribed.clear()
                viz.log_map(
                    semantic_map.display_points, semantic_map.display_colors, free_cells, robot.time
                )
                robot.log_body()
            robot.idle()
    except KeyboardInterrupt:
        server.stop()
        if recording:
            recording.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path, help="map file from build-map")
    parser.add_argument("output", type=Path, nargs="?", help="record the session to this MCAP file")
    args = parser.parse_args()
    run(args.map, args.output)


if __name__ == "__main__":
    main()
