import viser
import viser.extras
from pathlib import Path
import numpy as np
import argparse
import json
import subprocess
from time import sleep, time
from os import path, makedirs


def quaternion_to_rotation_matrix(q):
    q0, q1, q2, q3 = q
    return np.array(
        [
            [
                2 * (q0**2 + q1**2) - 1,
                2 * (q1 * q2 - q0 * q3),
                2 * (q1 * q3 + q0 * q2),
            ],
            [
                2 * (q1 * q2 + q0 * q3),
                2 * (q0**2 + q2**2) - 1,
                2 * (q2 * q3 - q0 * q1),
            ],
            [
                2 * (q1 * q3 - q0 * q2),
                2 * (q2 * q3 + q0 * q1),
                2 * (q0**2 + q3**2) - 1,
            ],
        ]
    )


# Parse command-line arguments
def parse_args():
    parser = argparse.ArgumentParser(
        description="Trajectory visualizer via Viser"
    )
    parser.add_argument(
        "-u",
        "--urdf-path",
        type=str,
        required=True,
        help="Path to URDF robot description",
    )
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        required=True,
        help="Path to input trajectory file (.json)",
    )

    parser.add_argument(
        "-d",
        "--delay-factor",
        type=float,
        default=1.0,
        help="Factor to delay each time step by during visualization",
    )

    parser.add_argument(
        "-l",
        "--loop",
        action=argparse.BooleanOptionalAction,
        help="Whether to loop solution after ending",
    )

    parser.add_argument(
        "-r",
        "--record-path",
        type=str,
        help="Path to save recordings to, made with the Record button in the "
        "viewer; if not passed, the input's name is used, such as "
        "go2_jump.mp4 in the current directory",
    )

    parser.add_argument(
        "-g",
        "--no-ground",
        action=argparse.BooleanOptionalAction,
        help="Whether to skip drawing the ground",
    )

    parser.add_argument(
        "-f",
        "--forces",
        action=argparse.BooleanOptionalAction,
        help="Whether to visualize forces",
    )

    parser.add_argument(
        "--force-scale",
        type=float,
        default=0.005,
        help="Length of the force arrows per newton, in meters",
    )

    parser.add_argument(
        "--goal",
        nargs=3,
        type=float,
        help="A goal 3D point to visualize",
    )

    parser.add_argument(
        "--circle",
        nargs=4,
        type=float,
        help="A circle to visualize, on the yz-plane (cx cy cz radius)",
    )

    parser.add_argument(
        "--box-region",
        nargs=6,
        type=float,
        help="A feasible region box (xyzxyz, 3 lower followed by 3 upper)",
    )

    parser.add_argument(
        "--target",
        type=str,
        help="Path to a JSON file with a moving target's position at each "
        'stage, as {"positions": [[x, y, z], ...]}, drawn as a sphere that '
        "moves with the trajectory, along with its path",
    )

    parser.add_argument(
        "--shaded-model-base",
        nargs=7,
        type=float,
        help="Position (xyz) and quaternion (wxyz) for a shaded model of the "
        "provided robot; if not passed, the position (0, 0, 0) and quaternion"
        "(1 0 0 0) are used",
    )

    parser.add_argument(
        "--shaded-model-configuration",
        nargs="+",
        type=float,
        help="Configuration for the shaded model of the provided robot; if no "
        "configuration is passed, the robot's first actual configuration is used",
    )

    return parser.parse_args()


args = parse_args()

# Read robot trajectory
with open(args.input, "r") as f:
    data = json.loads(f.read())

# Create the server object
server = viser.ViserServer(port=8080)

TERRAIN_MARGIN = 1.0


def heightmap_heights(terrain, x, y):
    # Evaluates the bicubic Catmull-Rom surface of a heightmap terrain
    # Coordinates outside the grid are clamped to its edge
    heights = np.array(terrain["heights"])
    res = terrain["resolution"]
    nx, ny = heights.shape

    gx = np.clip((x - terrain["x0"]) / res, 0, nx - 1)
    gy = np.clip((y - terrain["y0"]) / res, 0, ny - 1)
    ci = np.minimum(np.floor(gx).astype(int), nx - 2)
    cj = np.minimum(np.floor(gy).astype(int), ny - 2)
    tx = gx - ci
    ty = gy - cj

    def weights(t):
        return 0.5 * np.stack(
            [
                -(t**3) + 2 * t**2 - t,
                3 * t**3 - 5 * t**2 + 2,
                -3 * t**3 + 4 * t**2 + t,
                t**3 - t**2,
            ]
        )

    wx = weights(tx)
    wy = weights(ty)

    z = np.zeros_like(x)
    for a in range(4):
        for b in range(4):
            z += (
                wx[a]
                * wy[b]
                * heights[
                    np.clip(ci - 1 + a, 0, nx - 1),
                    np.clip(cj - 1 + b, 0, ny - 1),
                ]
            )
    return z


def grid_mesh(x, y, z):
    # Triangulates a grid of vertices, with z of shape (len(x), len(y))
    gx, gy = np.meshgrid(x, y, indexing="ij")
    vertices = np.stack([gx, gy, z], axis=-1).reshape(-1, 3)

    idx = np.arange(len(x) * len(y)).reshape(len(x), len(y))
    a, b = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel()
    c, d = idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])

    return vertices, faces


def terrain_mesh(terrain, x_range, y_range):
    # Builds a mesh of the terrain over the given range
    kind = terrain["type"]
    x0, x1 = x_range
    y0, y1 = y_range

    if kind == "heightmap":
        step = terrain["resolution"] / 4
        x = np.linspace(x0, x1, max(2, int(np.ceil((x1 - x0) / step)) + 1))
        y = np.linspace(y0, y1, max(2, int(np.ceil((y1 - y0) / step)) + 1))
        gx, gy = np.meshgrid(x, y, indexing="ij")
        return grid_mesh(x, y, heightmap_heights(terrain, gx, gy))

    base = terrain.get("base_height", 0.0)
    if kind == "flat":
        return grid_mesh([x0, x1], [y0, y1], np.full((2, 2), base))
    if kind == "slope":
        gx, gy = np.meshgrid([x0, x1], [y0, y1], indexing="ij")
        return grid_mesh(
            [x0, x1],
            [y0, y1],
            base + terrain["slope_x"] * gx + terrain["slope_y"] * gy,
        )
    if kind == "step":
        # A flat tread per level, with a vertical wall at every step edge
        num_steps = terrain["num_steps"]
        edges = terrain["x_start"] + terrain["step_length"] * np.arange(
            num_steps
        )
        levels = base + terrain["step_height"] * np.arange(num_steps + 1)
        bounds = np.clip(np.concatenate([[x0], edges, [x1]]), x0, x1)

        parts = []
        for i, level in enumerate(levels):
            if bounds[i + 1] > bounds[i]:
                parts.append(
                    grid_mesh(
                        [bounds[i], bounds[i + 1]],
                        [y0, y1],
                        np.full((2, 2), level),
                    )
                )
        for i, edge in enumerate(edges):
            if x0 < edge < x1:
                parts.append(
                    grid_mesh(
                        [edge, edge],
                        [y0, y1],
                        np.array([[levels[i]] * 2, [levels[i + 1]] * 2]),
                    )
                )

        vertices, faces, offset = [], [], 0
        for v, f in parts:
            vertices.append(v)
            faces.append(f + offset)
            offset += len(v)
        return np.concatenate(vertices), np.concatenate(faces)

    return None


# Draw the terrain around the robot's trajectory
# Files without a terrain are drawn as flat ground
terrain = data["properties"].get(
    "terrain", {"type": "flat", "base_height": 0.0}
)

if not args.no_ground:
    if data["properties"]["floating_base"]:
        base_positions = np.array(
            [stage["position"] for stage in data["stage_data"]]
        )
        x_range = (
            base_positions[:, 0].min() - TERRAIN_MARGIN,
            base_positions[:, 0].max() + TERRAIN_MARGIN,
        )
        y_range = (
            base_positions[:, 1].min() - TERRAIN_MARGIN,
            base_positions[:, 1].max() + TERRAIN_MARGIN,
        )
    else:
        x_range = y_range = (-TERRAIN_MARGIN, TERRAIN_MARGIN)

    mesh = terrain_mesh(terrain, x_range, y_range)
    if mesh is None:
        print(f"Cannot draw terrain of type '{terrain['type']}'")
    else:
        server.scene.add_mesh_simple(
            "/ground",
            vertices=mesh[0],
            faces=mesh[1],
            color=(225, 225, 205),
            side="double",
        )

# Create a parent frame for the robot
robot_base = server.scene.add_frame("/robot", show_axes=False)

# Load given URDF
urdf = viser.extras.ViserUrdf(
    server,
    urdf_or_path=Path(args.urdf_path),
    root_node_name="/robot",
)

urdf.show_frames = True

if args.forces:
    forces = server.scene.add_line_segments(
        "/arrow_shaft",
        points=np.array([[np.zeros(3), np.zeros(3)]]),
        colors=np.array([225, 165, 60]),
        line_width=4.0,
    )

if args.goal:
    server.scene.add_point_cloud(
        name="/goal",
        points=np.array((args.goal,)),
        colors=(1.0, 0.0, 0.0),
        point_size=0.02,
    )

target_positions = None
if args.target:
    with open(args.target, "r") as f:
        target_positions = np.array(json.loads(f.read())["positions"])

    if len(target_positions) < data["properties"]["horizon"]:
        print(
            f"Target positions ({len(target_positions)}) fewer than the trajectory's stages ({data['properties']['horizon']})"
        )
        exit(14)

    server.scene.add_spline_catmull_rom(
        "/target_path",
        points=target_positions,
        color=(1.0, 0.5, 0.0),
    )
    target = server.scene.add_icosphere(
        "/target",
        radius=0.02,
        color=(255, 0, 0),
        position=target_positions[0],
    )

if args.circle:
    cx, cy, cz, cr = args.circle
    theta = np.linspace(0, 2 * np.pi, 64)
    server.scene.add_spline_catmull_rom(
        "/circle",
        points=np.stack(
            [
                np.full_like(theta, cx),
                cy + cr * np.cos(theta),
                cz + cr * np.sin(theta),
            ],
            axis=1,
        ),
        closed=True,
        color=(0.0, 1.0, 0.0),
    )

if args.box_region:
    lower = args.box_region[:3]
    upper = args.box_region[3:]

    # Create the 8 corners of the box
    corners = np.array(
        [
            [lower[0], lower[1], lower[2]],
            [upper[0], lower[1], lower[2]],
            [upper[0], upper[1], lower[2]],
            [lower[0], upper[1], lower[2]],
            [lower[0], lower[1], upper[2]],
            [upper[0], lower[1], upper[2]],
            [upper[0], upper[1], upper[2]],
            [lower[0], upper[1], upper[2]],
        ]
    )

    # Define the 12 edges of the cuboid
    edges = np.array(
        [
            [corners[0], corners[1]],
            [corners[1], corners[2]],
            [corners[2], corners[3]],
            [corners[3], corners[0]],  # bottom
            [corners[4], corners[5]],
            [corners[5], corners[6]],
            [corners[6], corners[7]],
            [corners[7], corners[4]],  # top
            [corners[0], corners[4]],
            [corners[1], corners[5]],
            [corners[2], corners[6]],
            [corners[3], corners[7]],  # verticals
        ]
    )

    server.scene.add_line_segments(
        name="/feasible_region",
        points=edges,
        colors=(1.0, 0.0, 0.0),  # red
        line_width=2.0,
    )

shaded_urdf = None
updated_cfg = False
if args.shaded_model_base or args.shaded_model_configuration:
    if args.shaded_model_base is None:
        args.shaded_model_base = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]

    shaded_base = server.scene.add_frame("/shaded-model", show_axes=False)

    shaded_urdf = viser.extras.ViserUrdf(
        server,
        urdf_or_path=Path(args.urdf_path),
        root_node_name="/shaded-model",
        mesh_color_override=(0.0, 0.0, 0.5, 0.3),
    )

    shaded_base.position = np.array(args.shaded_model_base[:3])
    shaded_base.wxyz = np.array(args.shaded_model_base[3:])

    if args.shaded_model_configuration:
        actuated_joints = shaded_urdf.get_actuated_joint_names()
        if len(args.shaded_model_configuration) != len(actuated_joints):
            print(
                f"Shaded model configuration size ({len(args.shaded_model_configuration)}) does not match the required ({len(actuated_joints)})"
            )
            exit(12)

        shaded_urdf.update_cfg(args.shaded_model_configuration)
        updated_cfg = True


JOINT_TYPE_NVALS = {
    "revolute": 1,
    "continuous": 2,
    "prismatic": 1,
    "spherical": 4,
    "spherical-euler": 3,
}

data_joints = data["properties"]["state_joints"]

vis_to_data_indices = []
joints = urdf.get_actuated_joint_names()
for joint in joints:
    if joint not in data_joints:
        print(f"Joint {joint} expected, but not found in data")
        exit(11)

    vis_to_data_indices.append(data_joints.index(joint))

joint_types = data["properties"]["joint_types"]

if len(joint_types) != len(data_joints):
    print(
        f"Length of joint types array ({len(joint_types)}) does not match that of state joints ({len(data_joints)})"
    )
    exit(13)

joint_to_state_indices = {}

state_offset = 0
for joint, joint_type in zip(data_joints, joint_types):
    joint_to_state_indices[joint] = state_offset
    state_offset += JOINT_TYPE_NVALS[joint_type]

expected_config_size = state_offset


def process_state(state):
    if len(state) < expected_config_size:
        print(
            f"Stage {k} state data size ({len(state)}) smaller than expected configuration size ({expected_config_size})"
        )
        exit(10)

    angles = []

    for index in vis_to_data_indices:
        joint = data_joints[index]
        joint_type = joint_types[index]

        state_index = joint_to_state_indices[joint]

        if joint_type == "revolute" or joint_type == "prismatic":
            angles.append(state[state_index])
        elif joint_type == "continuous":
            angles.append(
                np.arctan2(state[state_index + 1], state[state_index])
            )
        # TODO: figure out spherical (cannot via URDF)
        elif joint_type == "spherical":
            angles.append(0.0)
        elif joint_type == "spherical-euler":
            angles.append(0.0)

    return np.array(angles)


configuration_key = (
    "joint_configuration" if data["properties"]["floating_base"] else "state"
)


def base_transform(stage):
    # World transform of the robot's base at the given stage
    T = np.eye(4)
    if data["properties"]["floating_base"]:
        q = stage["orientation"]
        T[:3, :3] = quaternion_to_rotation_matrix([q[3], q[0], q[1], q[2]])
        T[:3, 3] = stage["position"]
    return T


# Find the box the robot moves through over the whole trajectory
corner_signs = np.array(
    [[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], dtype=bool
)
corners = []
for k in range(data["properties"]["horizon"]):
    stage = data["stage_data"][k]
    urdf._urdf.update_cfg(process_state(stage[configuration_key]))
    lower, upper = urdf._urdf.scene.bounds
    T = base_transform(stage)
    corners.append(
        np.where(corner_signs, upper, lower) @ T[:3, :3].T + T[:3, 3]
    )
corners = np.concatenate(corners)
motion_lower = corners.min(axis=0)
motion_upper = corners.max(axis=0)

CAMERA_ELEVATION = np.radians(30)
CAMERA_YAW = np.radians(30)
CAMERA_MARGIN = 0.7
CAMERA_PAN = 0.2


def camera_view(fov, aspect):
    # Views the motion box from the left of its longer horizontal axis,
    # slightly from the front and above, close enough that it fills the view
    center = (motion_lower + motion_upper) / 2
    extent = motion_upper - motion_lower
    azimuth = (np.pi / 2 if extent[0] >= extent[1] else 0.0) - CAMERA_YAW

    forward = -np.array(
        [
            np.cos(CAMERA_ELEVATION) * np.cos(azimuth),
            np.cos(CAMERA_ELEVATION) * np.sin(azimuth),
            np.sin(CAMERA_ELEVATION),
        ]
    )
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    # Distance at which every corner of the box is inside both fields of view
    tan_v = np.tan(fov / 2) * CAMERA_MARGIN
    tan_h = tan_v * aspect
    box = np.where(corner_signs, motion_upper, motion_lower) - center
    distance = np.max(
        np.maximum(np.abs(box @ right) / tan_h, np.abs(box @ up) / tan_v)
        - box @ forward
    )

    # Pan the view down, so the robot sits a little above the middle
    look_at = center - CAMERA_PAN * distance * np.tan(fov / 2) * up

    return look_at - distance * forward, look_at


# Move client camera to the view of the motion
@server.on_client_connect
def _(client):
    position, look_at = camera_view(client.camera.fov, client.camera.aspect)
    client.camera.up_direction = (0.0, 0.0, 1.0)
    client.camera.position = position
    client.camera.look_at = look_at


if args.record_path:
    record_path = args.record_path
else:
    if not path.exists("output"):
        makedirs("output")
    record_path = f"output/{Path(args.input).stem}.mp4"

record_client = None
recorder = None

record_button = server.gui.add_button("Record")


# Records the next loop from the camera of the client that clicked
@record_button.on_click
def _(event):
    global record_client
    record_button.disabled = True
    record_client = event.client
    print("Recording the next loop")


# Main loop
while True:
    if record_client is not None:
        # Frames are rendered at the browser's size, rounded down to even
        # for the video encoder, and piped to ffmpeg at the trajectory's
        # playback rate
        record_width = record_client.camera.image_width // 2 * 2
        record_height = record_client.camera.image_height // 2 * 2
        recorder = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{record_width}x{record_height}",
                "-framerate",
                str(1.0 / (data["properties"]["dt"] * args.delay_factor)),
                "-i",
                "-",
                "-pix_fmt",
                "yuv420p",
                record_path,
            ],
            stdin=subprocess.PIPE,
        )

    # Animate each stage
    for k in range(data["properties"]["horizon"]):
        start = time()
        configuration = process_state(data["stage_data"][k][configuration_key])

        urdf.update_cfg(configuration)

        if target_positions is not None:
            target.position = target_positions[k]

        if shaded_urdf and not updated_cfg:
            shaded_urdf.update_cfg(configuration)
            updated_cfg = True

        # Move floating base if free flyer
        if data["properties"]["floating_base"]:
            robot_base.position = np.array(data["stage_data"][k]["position"])
            q = data["stage_data"][k]["orientation"].copy()
            q.insert(0, q.pop())
            robot_base.wxyz = np.array(q)

        if args.forces:
            stage = data["properties"]["stages"][k]
            stage_data = data["stage_data"][k]

            # Each force in its frame's coordinates, wrenches by their linear
            # part and thrusts along their frame's z axis
            force_frames = stage.get("ordered_force_frames") or []
            wrench_frames = stage.get("ordered_wrench_frames") or []
            thrust_frames = stage.get("ordered_thrust_frames") or []

            local_forces = []
            for i, frame in enumerate(force_frames):
                local_forces.append(
                    (frame, stage_data["forces"][3 * i : 3 * i + 3])
                )
            for i, frame in enumerate(wrench_frames):
                local_forces.append(
                    (frame, stage_data["wrenches"][6 * i : 6 * i + 3])
                )
            for i, frame in enumerate(thrust_frames):
                local_forces.append(
                    (frame, [0.0, 0.0, stage_data["thrusts"][i]])
                )

            if not local_forces:
                forces.visible = False
            else:
                R_base = quaternion_to_rotation_matrix(robot_base.wxyz)

                all_forces = []
                for frame, f_local in local_forces:
                    frame_visuals = urdf._urdf.link_map[frame].visuals
                    if frame_visuals and frame_visuals[0].origin is not None:
                        frame_T_visual = frame_visuals[0].origin
                    else:
                        frame_T_visual = np.eye(4)
                    frame_T = urdf._urdf.get_transform(frame) @ frame_T_visual
                    frame_R = frame_T[:3, :3]
                    frame_t = frame_T[:3, 3]

                    p0 = R_base @ frame_t + robot_base.position
                    p1 = p0 + args.force_scale * R_base @ frame_R @ np.array(
                        f_local
                    )

                    all_forces.append([p0, p1])

                forces.points = np.array(all_forces)

                forces.visible = True

        if recorder is not None:
            frame = record_client.get_render(record_height, record_width)
            recorder.stdin.write(frame.tobytes())
            continue

        sleep(
            max(
                0,
                data["properties"]["dt"] * args.delay_factor
                - (time() - start),
            )
        )

    if recorder is not None:
        recorder.stdin.close()
        recorder.wait()
        recorder = None
        record_client = None
        record_button.disabled = False
        print(f"Saved recording to {record_path}")

    # Without looping, a recording requested during the playback still
    # plays the trajectory once more
    if not args.loop and record_client is None:
        break
