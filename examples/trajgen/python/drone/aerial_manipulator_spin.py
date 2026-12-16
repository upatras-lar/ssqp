import ssqpy
import numpy as np
import argparse

"""
Aerial manipulator spin example
Starting from hover with the arm hanging down, move the end effector to a
point, then turn the aerial manipulator a full turn about the vertical axis
while the end effector stays on that point. Moving the base costs about as
much as moving the arm, so both share the motion
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Aerial manipulator spin trajectory generation"
    )

    parser.add_argument(
        "-p",
        "--point",
        type=float,
        nargs=3,
        default=[0.5, 0.0, 0.6],
        help="The point to hold the end effector on (x y z), in meters",
    )

    parser.add_argument(
        "-m",
        "--solver-mode",
        choices=["forward", "inverse", "reduced"],
        default="reduced",
        help="Forward, inverse or reduced inverse dynamics",
    )

    parser.add_argument(
        "-o",
        "--output",
        default="../../data/aerial_manipulator_spin.json",
        help="Path of the output JSON file",
    )

    parser.add_argument(
        "-q",
        "--qp-solver",
        choices=["admm", "hpipm", "piqp"],
        default="piqp",
        help="QP solver used at each SSQP iteration",
    )

    return parser.parse_args()


args = parse_args()

SOLVER_MODES = {
    "forward": ssqpy.model.SolverMode.ForwardDynamics,
    "inverse": ssqpy.model.SolverMode.InverseDynamics,
    "reduced": ssqpy.model.SolverMode.ReducedInverseDynamics,
}

# Steps to reach the point, then steps to spin with the end effector on it
REACH_STEPS = 300
SPIN_STEPS = 1200
H = REACH_STEPS + SPIN_STEPS
dt = 0.01

MASS = 2.57
MAX_THRUST = 10.0
# Reaction torque per unit of thrust, negative for the counterclockwise rotors
# (rotor_0 and rotor_2)
TORQUE_COEFFS = [-0.0152, 0.0152, -0.0152, 0.0152]

F_WGT = 1e-3
U_WGT = 1e-3
JV_WGT = 0.1
# Base linear velocity weight, high enough that moving the base costs about as
# much as moving the arm
BV_LIN_WGT = 5.0
BV_ANG_WGT = 1e-1
YAW_WGT = 10.0
REST_WGT = 10.0

START_HEIGHT = 1.0
POINT = np.array(args.point)


def yaw_rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def yaw_quaternion(yaw):
    return np.array([0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)])


# Yaw at each stage, held at zero while reaching, then turning once from rest
# to rest
s = np.clip(np.arange(H + 1) - REACH_STEPS, 0, SPIN_STEPS) / SPIN_STEPS
yaws = 2 * np.pi * (3 * s**2 - 2 * s**3)

model = ssqpy.model.Model(
    H,
    dt,
    from_preset=ssqpy.model.Preset.AerialManipulator,
    solver_mode=SOLVER_MODES[args.solver_mode],
)

nq = model.getnq()
nv = model.getnv()
nu = model.getnu()

for k in range(H):
    for i, torque_coeff in enumerate(TORQUE_COEFFS):
        thrust = model.addThrust(k, f"rotor_{i}", torque_coeff)
        model.addConstraints(
            k,
            ssqpy.model.constraints.ForceBound(
                model, thrust, np.zeros(1), np.full(1, MAX_THRUST)
            ),
        )

# End effector on the point for the whole spin
ee_bound = ssqpy.model.constraints.FrameTranslationBound(
    model, "end_effector", POINT, POINT
)
for k in range(REACH_STEPS, H + 1):
    model.addConstraints(k, ee_bound)

thrust_cost = ssqpy.model.costs.SquaredForceCost(model, F_WGT)
u_cost = ssqpy.model.costs.SquaredControlCost(model, U_WGT)
joint_vel_cost = ssqpy.model.costs.SquaredJointVelocityCost(model, JV_WGT)
base_vel_cost = ssqpy.model.costs.FloatingBaseSquaredVelocityErrorCost(
    model,
    np.zeros(6),
    np.concatenate([np.full(3, BV_LIN_WGT), np.full(3, BV_ANG_WGT)]),
)

model.addRunningCost(thrust_cost)
model.addRunningCost(u_cost)
model.addRunningCost(joint_vel_cost)
model.addRunningCost(base_vel_cost)

# Level base following the yaw at every stage
for k in range(H + 1):
    model.addCost(
        k,
        ssqpy.model.costs.FloatingBaseSquaredRotationErrorCost(
            model, yaw_rotation(yaws[k]), YAW_WGT
        ),
    )

# All at rest at the end
model.addCost(
    H,
    ssqpy.model.costs.FloatingBaseSquaredVelocityErrorCost(
        model, np.zeros(6), REST_WGT
    ),
)
model.addCost(H, ssqpy.model.costs.SquaredJointVelocityCost(model, REST_WGT))

# Start hovering with the arm hanging down, the thrusts carrying the weight
init_state = np.zeros(nq + nv)
init_state[2] = START_HEIGHT
init_state[6] = 1.0
init_control = np.zeros(nu + len(TORQUE_COEFFS))
init_control[nu:] = MASS * 9.81 / len(TORQUE_COEFFS)

# Guess the base turning in place at its start, leaving the solver to choose
# how much the base and the arm each move
init_states = []
for yaw in yaws:
    guess = init_state.copy()
    guess[3:7] = yaw_quaternion(yaw)
    init_states.append(guess)

model.finalize(
    init_states=init_states,
    init_controls=[init_control],
)

solver = ssqpy.solvers.ssqp(
    model,
    tolerance=1e-3,
    max_iter=200,
    qp_solver_type=getattr(ssqpy.solvers.QPSolverType, args.qp_solver.upper()),
)

state, x, u = solver.solve()

print("Solver state:", state)

solver.write(args.output)
