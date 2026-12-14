import ssqpy
import numpy as np
import argparse

"""
Aerial manipulator reach example
Starting from hover with the arm hanging down, fly the aerial manipulator to a
hover point and reach a target with the end effector. The target is ahead of
the hover point, so the arm has to stretch out and the rotors have to balance
its weight off the center
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Aerial manipulator reach trajectory generation"
    )

    parser.add_argument(
        "-b",
        "--base-target",
        type=float,
        nargs=3,
        default=[0.5, 0.0, 0.8],
        help="The point to hover at (x y z), in meters",
    )

    parser.add_argument(
        "-e",
        "--ee-target",
        type=float,
        nargs=3,
        default=[0.9, 0.0, 0.6],
        help="The point to reach with the end effector (x y z), in meters",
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
        default="../../data/aerial_manipulator_reach.json",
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

H = 60
dt = 0.05

MASS = 2.57
MAX_THRUST = 10.0
# Reaction torque per unit of thrust, negative for the counterclockwise rotors
# (rotor_0 and rotor_2)
TORQUE_COEFFS = [-0.0152, 0.0152, -0.0152, 0.0152]

F_WGT = 1e-2
U_WGT = 1e-3
JA_WGT = 0.1
JV_WGT = 1e-2
BV_WGT = 1e-1
BR_WGT = 1.0
EE_WGT = 100.0
BASE_T_WGT = 100.0
BASE_R_WGT = 10.0
REST_WGT = 10.0

START_HEIGHT = 1.0
BASE_TARGET = np.array(args.base_target)
EE_TARGET = np.array(args.ee_target)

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

thrust_cost = ssqpy.model.costs.SquaredForceCost(model, F_WGT)
u_cost = ssqpy.model.costs.SquaredControlCost(model, U_WGT)
joint_angle_cost = ssqpy.model.costs.SquaredJointAngleCost(model, JA_WGT)
joint_vel_cost = ssqpy.model.costs.SquaredJointVelocityCost(model, JV_WGT)
base_vel_cost = ssqpy.model.costs.FloatingBaseSquaredVelocityErrorCost(
    model, np.zeros(6), BV_WGT
)
level_cost = ssqpy.model.costs.FloatingBaseSquaredRotationErrorCost(
    model, np.eye(3), BR_WGT
)

model.addRunningCost(thrust_cost)
model.addRunningCost(u_cost)
model.addRunningCost(joint_angle_cost)
model.addRunningCost(joint_vel_cost)
model.addRunningCost(base_vel_cost)
model.addRunningCost(level_cost)

# End effector on the target, base level at the hover point, all at rest
ee_cost = ssqpy.model.costs.FrameSquaredTranslationErrorCost(
    model, "end_effector", EE_TARGET, EE_WGT
)
base_cost = ssqpy.model.costs.FloatingBaseSquaredPoseErrorCost(
    model, BASE_TARGET, np.eye(3), BASE_T_WGT, BASE_R_WGT
)
model.addCost(H, base_cost)
model.addCost(
    H,
    ssqpy.model.costs.FloatingBaseSquaredVelocityErrorCost(
        model, np.zeros(6), REST_WGT
    ),
)
model.addCost(H, ssqpy.model.costs.SquaredJointVelocityCost(model, REST_WGT))

# Start hovering, the thrusts carrying the weight
init_state = np.zeros(nq + nv)
init_state[2] = START_HEIGHT
init_state[6] = 1.0
init_control = np.zeros(nu + len(TORQUE_COEFFS))
init_control[nu:] = MASS * 9.81 / len(TORQUE_COEFFS)

model.finalize(
    terminal_cost=ee_cost,
    init_states=[init_state],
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
