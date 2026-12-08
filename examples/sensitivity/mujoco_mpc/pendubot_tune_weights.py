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
Pendubot MPC weight tuning example
The MPC swings the pendubot up and balances it in MuJoCo, starting from cost
weights that are too weak to swing it up. At every step, the sensitivity of
the MPC's plan gives the gradient of a loss on the plan with respect to the
weights of the tip and velocity costs, and the weights take a small gradient
step. The pendulum is reset to hanging after every episode, so the swing-up
can be seen to improve as the weights are tuned

The loss is the distance of the tip to its upright position at the end of the
plan, plus a small cost on the controls. It asks for plans that end upright,
which is not one of the MPC's own costs, but it only looks as far ahead as the
plan does

The MPC uses inverse dynamics, where its dynamics are an integrator and the
sensitivity has their exact curvature. The steps of the MPC stop before they
converge and the torque limits are often active, so the gradient is still
approximate
"""

MPC_H = 45
dt = 0.01

# The control weight stays fixed, since scaling every weight by the same
# factor gives the same plan
U_WGT = 1e-3

torque_limit = 0.15

# Weight of the controls in the loss
LOSS_U_WGT = 1e-5

# The change of each log weight per step is LEARNING_RATE times its gradient,
# up to MAX_STEP
LEARNING_RATE = 100.0
MAX_STEP = 0.01

# Range of the tuned weights, which keeps them from drifting while the
# pendulum balances
TIP_WGT_RANGE = (0.1, 1000.0)
V_WGT_RANGE = (1e-4, 1.0)

# Distance of the tip from upright under which the pendulum counts as upright
UPRIGHT_DISTANCE = 0.05

TIP_REFERENCE = np.array((0.0, 0.0, 0.1))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pendubot MPC in MuJoCo that tunes its own cost weights"
    )

    parser.add_argument(
        "--tip-weight",
        type=float,
        default=1.0,
        help="Initial weight of the tip cost",
    )

    parser.add_argument(
        "--velocity-weight",
        type=float,
        default=1e-2,
        help="Initial weight of the joint velocity cost",
    )

    parser.add_argument(
        "-e",
        "--episode-length",
        type=float,
        default=6.0,
        help="Seconds before the pendulum is reset to hanging",
    )

    parser.add_argument(
        "-t",
        "--tune",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to tune the weights",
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

model = ssqpy.model.Model(
    MPC_H,
    dt,
    from_preset=ssqpy.model.Preset.DoublePendulum,
    actuated_joints=[0],
    solver_mode=ssqpy.model.SolverMode.InverseDynamics,
)

nq = model.getnq()
nv = model.getnv()

vel_cost = ssqpy.model.costs.SquaredJointVelocityCost(model, args.velocity_weight)
u_cost = ssqpy.model.costs.SquaredControlCost(model, U_WGT)
tip_cost = ssqpy.model.costs.FrameSquaredTranslationErrorCost(
    model, "tip", TIP_REFERENCE, args.tip_weight
)
config_cost = ssqpy.model.costs.SquaredConfigurationErrorCost(
    model,
    np.array((pi, 0.0)),
    np.array((1.0, 0.0)),
)

model.addRunningCost(vel_cost)
model.addRunningCost(u_cost)
model.addRunningCost(tip_cost)

model.addCost(MPC_H, tip_cost)
model.addCost(MPC_H, config_cost)

ssqp_params = ssqpy.solvers.ssqpParams()
ssqp_params.tolerance = 1e-3
ssqp_params.qp_solver_type = getattr(
    ssqpy.solvers.QPSolverType, args.qp_solver.upper()
)

mpc = ssqpy.solvers.MPC(model, ssqp_params, sqp_iters=4, qp_iters=100)

# The sensitivity reads every step of the MPC, which keeps using one solver
sensitivity = ssqp_sensitivity(mpc.solver())

# The tuned costs, with the size of the weight at the start of their parameters
tuned = [(tip_cost, 3), (vel_cost, nv)]
log_weights = np.log((args.tip_weight, args.velocity_weight))
log_ranges = np.log((TIP_WGT_RANGE, V_WGT_RANGE))

# The loss on the plan, frozen so that it keeps copies of its own costs
goal = loss(model, True)
goal.addCost(
    MPC_H,
    ssqpy.model.costs.FrameSquaredTranslationErrorCost(
        model, "tip", TIP_REFERENCE, 1.0
    ),
)
goal.addRunningCost(ssqpy.model.costs.SquaredControlCost(model, LOSS_U_WGT))


def set_weights(log_weights):
    for (cost, n), weight in zip(tuned, np.exp(log_weights)):
        theta = cost.parameters()
        theta[:n] = weight
        cost.update_parameters(theta)


def tune_step(log_weights):
    """
    Move the log weights along the negative gradient of the loss on the plan
    of the last step
    """
    sensitivity.update()
    adjoint = sensitivity.adjoint(goal.seed(mpc.solver()))

    # The gradient over each weight entry, then the chain rule through
    # w = exp(log w), applied to all the entries of a cost at once
    gradient = np.array(
        [
            sensitivity.costGradient(adjoint, cost)[:n] @ cost.parameters()[:n]
            for cost, n in tuned
        ]
    )

    step = np.clip(LEARNING_RATE * gradient, -MAX_STEP, MAX_STEP)
    log_weights = np.clip(log_weights - step, log_ranges[:, 0], log_ranges[:, 1])
    set_weights(log_weights)
    return log_weights


mjmodel = mujoco.MjModel.from_xml_path(
    "../../assets/mjcf/double_pendulum/double_pendulum.xml"
)
mjdata = mujoco.MjData(mjmodel)

episode_steps = int(args.episode_length / dt)
episode = 0
step = 0
# Time of the last step the tip was away from upright in this episode
last_away = 0.0

mpc.reinitialize(np.zeros(nq + nv))

# Start the viewer maximized
glfw.init()
glfw.window_hint(glfw.MAXIMIZED, glfw.TRUE)
with mujoco.viewer.launch_passive(mjmodel, mjdata) as viewer:
    while viewer.is_running():
        frame_start = time()

        state = np.hstack((mjdata.qpos, mjdata.qvel))

        # Fall back to zero control if the solver fails, and skip tuning
        try:
            control = mpc.step(state)[1].stage(0)
            if args.tune:
                log_weights = tune_step(log_weights)
        except RuntimeError:
            control = np.zeros(nv)

        # The solver outputs accelerations, convert them to torques
        torques = model.inverseDynamics(mjdata.qpos, mjdata.qvel, control)
        mjdata.ctrl[0] = np.clip(torques[0], -torque_limit, torque_limit)

        mujoco.mj_step(mjmodel, mjdata)
        viewer.sync()

        step += 1
        tip, _ = model.forwardKinematics(mjdata.qpos, "tip")
        if np.linalg.norm(tip - TIP_REFERENCE) > UPRIGHT_DISTANCE:
            last_away = step * dt

        if step == episode_steps:
            upright = (
                f"upright after {last_away:.2f} s"
                if last_away < args.episode_length
                else "not upright"
            )
            weights = np.exp(log_weights)
            print(
                f"Episode {episode}: {upright}, weights tip {weights[0]:.3g} "
                f"velocity {weights[1]:.3g}"
            )

            # Back to hanging for the next episode
            mujoco.mj_resetData(mjmodel, mjdata)
            mujoco.mj_forward(mjmodel, mjdata)
            mpc.reinitialize(np.zeros(nq + nv))
            episode += 1
            step = 0
            last_away = 0.0

        to_sleep = dt - (time() - frame_start)
        if to_sleep > 0:
            sleep(to_sleep)
