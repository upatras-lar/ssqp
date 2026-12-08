import argparse
from math import pi
from time import time, sleep

import glfw
import mujoco
import mujoco.viewer
import numpy as np
import ssqpy
from ssqpy.solvers.sensitivity import loss, ssqp_sensitivity

"""
Panda MPC reference tuning example
The MPC moves the Panda's end effector around a circle in MuJoCo, with a soft
cost on the distance to the reference at every stage. The costs that keep the
arm near its initial configuration and slow it down pull the end effector
toward where it starts, near the center of the circle and closer to the
robot. At every step, the sensitivity of the MPC's
plan gives the gradient of a loss on the plan with respect to the references,
and the references take a gradient step, until the end effector follows the
circle itself

The reference is tuned at every point of the circle, one for each step of a
lap. The loss is the distance of the plan to the circle at every stage, and
each stage's gradient moves the reference of the point of the circle that
stage tracks

The MPC uses inverse dynamics, where its dynamics are an integrator and the
sensitivity has their exact curvature. The frame translation costs give it
Gauss-Newton curvature, and the steps of the MPC stop before they converge, so
the gradient is still approximate
"""

# --8<-- [start:constants]
MPC_H = 30
dt = 0.01

T_WGT = 3.0
R_WGT = 1.0
C_WGT = 1.0
V_WGT = 1e-1
U_WGT = 1e-3

CENTER = np.array((0.4, 0.0, 0.4))
RADIUS = 0.2

# The change of each reference per step is LEARNING_RATE times its gradient,
# up to MAX_STEP in meters along each axis
LEARNING_RATE = 1.0
MAX_STEP = 0.01
# --8<-- [end:constants]

# Points of the circle and of the references drawn in the viewer
DRAWN_POINTS = 50


def parse_args():
    parser = argparse.ArgumentParser(
        description="Panda circle MPC in MuJoCo that tunes its own references"
    )

    parser.add_argument(
        "-l",
        "--lap-time",
        type=float,
        default=2.0,
        help="Seconds for one lap of the circle",
    )

    parser.add_argument(
        "-t",
        "--tune",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to tune the references",
    )

    parser.add_argument(
        "-q",
        "--qp-solver",
        choices=["admm", "hpipm", "piqp"],
        default="hpipm",
        help="QP solver used at each SSQP iteration",
    )

    return parser.parse_args()


args = parse_args()

ssqpy.setSilentMode()

# --8<-- [start:circle]
# One point of the circle for every step of a lap, in the vertical plane in
# front of the robot
lap_steps = int(round(args.lap_time / dt))
angles = 2 * pi * np.arange(lap_steps) / lap_steps
circle = CENTER + RADIUS * np.stack(
    (np.zeros(lap_steps), np.sin(angles), np.cos(angles)), axis=1
)

# The tuned references, as offsets from the circle at each of its points
offsets = np.zeros((lap_steps, 3))
# --8<-- [end:circle]

# --8<-- [start:model]
# Desired end effector orientation, pointing down
Rd = np.eye(3)
Rd[1, 1] = -1
Rd[2, 2] = -1

model = ssqpy.model.Model(
    MPC_H,
    dt,
    from_preset=ssqpy.model.Preset.Panda,
    solver_mode=ssqpy.model.SolverMode.InverseDynamics,
)

nq = model.getnq()

init_state = np.zeros(2 * nq)
init_state[:nq] = [
    0.0013,
    -0.9115,
    -0.0010,
    -2.6316,
    -0.0008,
    1.7431,
    0.7862,
    0.0,
    0.0,
]

config_cost = ssqpy.model.costs.SquaredConfigurationErrorCost(
    model, init_state[:nq], C_WGT
)
v_cost = ssqpy.model.costs.SquaredJointVelocityCost(model, V_WGT)
u_cost = ssqpy.model.costs.SquaredControlCost(model, U_WGT)
rotation_cost = ssqpy.model.costs.FrameSquaredRotationErrorCost(
    model, "panda_ee", Rd, R_WGT
)

model.addRunningCost(config_cost)
model.addRunningCost(v_cost)
model.addRunningCost(u_cost)
model.addRunningCost(rotation_cost)

# The translation costs hold the tuned references. Their reference gradient
# is in world coordinates, unlike that of a pose cost, which is in the frame
# of its desired pose
reference_costs = []
for k in range(MPC_H + 1):
    reference_costs.append(
        ssqpy.model.costs.FrameSquaredTranslationErrorCost(
            model, "panda_ee", circle[k % lap_steps], T_WGT
        )
    )
    model.addCost(k, reference_costs[-1])

model.addCost(MPC_H, v_cost)
model.addCost(MPC_H, rotation_cost)
# --8<-- [end:model]

# --8<-- [start:mpc]
ssqp_params = ssqpy.solvers.ssqpParams()
ssqp_params.tolerance = 1e-3
ssqp_params.qp_solver_type = getattr(
    ssqpy.solvers.QPSolverType, args.qp_solver.upper()
)

mpc = ssqpy.solvers.MPC(model, ssqp_params, sqp_iters=4, qp_iters=100)

# The sensitivity reads every step of the MPC, which keeps using one solver
sensitivity = ssqp_sensitivity(mpc.solver())
# --8<-- [end:mpc]

# --8<-- [start:goal]
# The loss on the plan, the distance to the circle at every stage after the
# first, as half its square. It is not frozen, so that its costs can be
# moved along the circle with the MPC's
goal = loss(model, False)
goal_costs = []
for k in range(1, MPC_H + 1):
    goal_costs.append(
        ssqpy.model.costs.FrameSquaredTranslationErrorCost(
            model, "panda_ee", circle[k % lap_steps], 1.0
        )
    )
    goal.addCost(k, goal_costs[-1])
# --8<-- [end:goal]


# --8<-- [start:references]
def set_references(step):
    """
    Move the references of the MPC and the loss to the points of the circle
    the stages of this step track
    """
    for k, cost in enumerate(reference_costs):
        i = (step + k) % lap_steps
        cost.set_desired_translation(circle[i] + offsets[i])

    for k, cost in enumerate(goal_costs, start=1):
        cost.set_desired_translation(circle[(step + k) % lap_steps])
# --8<-- [end:references]


# --8<-- [start:tune]
def tune_step(step):
    """
    Move the references of the plan of the last step along the negative
    gradient of the loss
    """
    # The loss does not hold the MPC's costs, so its own gradient with respect
    # to their parameters is zero and is left out
    _, gradient = goal.gradient(sensitivity, reference_costs[1:], direct=False)

    # The translation cost parameters are its weight, then its reference
    gradient = gradient.reshape(MPC_H, 6)[:, 3:]

    points = (step + np.arange(1, MPC_H + 1)) % lap_steps
    offsets[points] -= np.clip(LEARNING_RATE * gradient, -MAX_STEP, MAX_STEP)
# --8<-- [end:tune]


# Draw points of the circle in red and the references in blue as extra
# geoms in the viewer scene
drawn = np.linspace(0, lap_steps, DRAWN_POINTS, endpoint=False).astype(int)


def draw_markers(scene):
    identity = np.eye(3).flatten()
    size = np.array((0.006, 0, 0))

    for n, i in enumerate(drawn):
        mujoco.mjv_initGeom(
            scene.geoms[n],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            size,
            circle[i],
            identity,
            np.array((1, 0, 0, 1), dtype=np.float32),
        )
        mujoco.mjv_initGeom(
            scene.geoms[DRAWN_POINTS + n],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            size,
            circle[i] + offsets[i],
            identity,
            np.array((0, 0.5, 1, 1), dtype=np.float32),
        )

    scene.ngeom = 2 * DRAWN_POINTS


mjmodel = mujoco.MjModel.from_xml_path("../../assets/mjcf/panda/panda.xml")
mjdata = mujoco.MjData(mjmodel)

mjdata.qpos = init_state[:nq]

step = 0
# Distance of the end effector to the circle after each step of this lap
errors = np.zeros(lap_steps)

# Start the viewer maximized
glfw.init()
glfw.window_hint(glfw.MAXIMIZED, glfw.TRUE)
# --8<-- [start:loop]
with mujoco.viewer.launch_passive(mjmodel, mjdata) as viewer:
    draw_markers(viewer.user_scn)

    while viewer.is_running():
        frame_start = time()

        state = np.hstack((mjdata.qpos, mjdata.qvel))
        set_references(step)

        control = mpc.step(state)[1].stage(0)
        if args.tune:
            tune_step(step)

        # MuJoCo has 8 actuators (7 arm joints and one finger), the model has
        # 9 DoF. The solver outputs accelerations, convert them to torques
        mjdata.ctrl = model.inverseDynamics(mjdata.qpos, mjdata.qvel, control)[:8]

        mujoco.mj_step(mjmodel, mjdata)

        step += 1
        position, _ = model.forwardKinematics(mjdata.qpos, "panda_ee")
        errors[(step - 1) % lap_steps] = np.linalg.norm(
            position - circle[step % lap_steps]
        )

        if step % lap_steps == 0:
            print(
                f"Lap {step // lap_steps}: distance to the circle "
                f"rms {np.sqrt(np.mean(errors**2)) * 1e3:.1f} mm, "
                f"max {errors.max() * 1e3:.1f} mm, largest reference offset "
                f"{np.linalg.norm(offsets, axis=1).max() * 1e3:.1f} mm"
            )

        with viewer.lock():
            draw_markers(viewer.user_scn)
        viewer.sync()

        to_sleep = dt - (time() - frame_start)
        if to_sleep > 0:
            sleep(to_sleep)
# --8<-- [end:loop]
