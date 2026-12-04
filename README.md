# semantic-nav

Scan a room with an iPhone, turn the scan into a 3D map of objects, then tell a simulated robot where to go in plain English ("go to where I can heat up food") and watch it drive there in Foxglove.

The pieces:

- **Map building.** FastSAM masks and CLIP embeddings on keyframes, fused into 3D objects using the lidar depth. The map is open-vocabulary: no fixed list of classes. The approach follows [ConceptGraphs](https://concept-graphs.github.io/).
- **Agent.** Claude gets four tools over the map (search, look at an object's photo, drive to an object, list unexplored areas). CLIP finds candidates and Claude checks the photos before committing, so it can say "that isn't here".
- **Robot.** A differential-drive robot in MuJoCo. The collision world is generated from the map's voxels. A* on an occupancy grid, pure pursuit for path following.
- **Live mode.** A Foxglove WebSocket server, so you can send instructions from Foxglove's Service Call panel and watch the robot move in the 3D panel.

Camera poses come from ARKit (via [Stray Scanner](https://apps.apple.com/us/app/stray-scanner/id1557051662)). This repo does the mapping and navigation, not the pose estimation.

[wiki/technical-overview.md](wiki/technical-overview.md) explains how each part works.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and an Apple Silicon Mac (the models run on `mps`; change `DEVICE` in `perception.py` for anything else). The agent and live mode need `ANTHROPIC_API_KEY`, set in a gitignored `.env` file (`ANTHROPIC_API_KEY=sk-ant-...`).

```bash
uv sync
```

Model weights download to `data/models/` on first use.

## Usage

Record a scan with Stray Scanner on a lidar iPhone and copy the capture folder into `data/`.

```bash
# look at the raw capture in Foxglove
uv run to-mcap data/<capture> data/<capture>.mcap

# build the object map (about 5 minutes for a 35 s scan on an M1)
uv run build-map data/<capture> data/<capture>.map.pkl

# CLIP-only lookup, no LLM: top match, then drive there
uv run query data/<capture>.map.pkl "a microwave" data/query.mcap

# one instruction through the agent, recorded to MCAP
uv run agent data/<capture>.map.pkl "go to where I can heat up food" data/agent.mcap

# live: connect Foxglove to ws://localhost:8765
uv run serve data/<capture>.map.pkl
```

## Evaluation

[ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/) has iPhone captures of rooms that were also laser scanned, so a map can be scored against the real geometry. Access needs a request on their site. For each scene, download only the iPhone video, depth and poses and the laser scan mesh, and put the scene folder in `data/scannetpp/`.

```bash
uv run build-map data/scannetpp/<scene> data/<scene>.map.pkl
uv run evaluate data/scannetpp/<scene> data/<scene>.map.pkl
```

`build-map` reports the build time. `evaluate` crops the laser scan to the surfaces the iPhone camera saw, then reports these scores at a 5 cm threshold:

- **Accuracy:** mean distance from the map to the true surface.
- **Completion:** mean distance from the true surface to the map.
- **Precision and recall:** recall is the share of seen surface that the map covers, so 1 − recall is the share in holes.
- **F-score:** combines precision and recall.

It also accepts a mesh (`.ply`).

In live mode, add a 3D panel (display frame `world`), a Log panel on `/agent/log`, and a Service Call panel:

| Service | Request | |
|---|---|---|
| `instruct` | `{"instruction": "navigate to the microwave"}` | Queued; returns immediately. Progress and the answer show up on `/agent/log`. |
| `stop` | `{}` | Stops the robot and clears the queue. |

Instructions run in order in one conversation, so "now go back" works. Pass a second path to `serve` to record the session.

## Topics

| Topic | |
|---|---|
| `/map/points` | voxel map |
| `/map/free_space` | free cells of the occupancy grid |
| `/tf`, `/robot/body` | robot pose (`world` → `base_link` → wheels) and its shape |
| `/robot/scan` | simulated lidar |
| `/robot/path`, `/target` | current path and the object being driven to |
| `/agent/log` | instruction, tool calls, answer |

## Limitations

- No evaluation yet. Retrieval quality is only spot-checked.
- The robot uses its true pose from the simulator. It doesn't localize, and its lidar isn't used for anything.
- The map is static, and the robot has no camera: the agent only ever sees photos from the original scan.
- Small objects sitting on big ones tend to get merged into them, and parts (a sofa cushion) show up as separate objects from the whole.
- Anything the scan didn't see is empty space in the simulation.
- Tested on one scan of one room.
