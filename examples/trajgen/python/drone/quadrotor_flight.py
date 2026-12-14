import ssqpy
import numpy as np
import argparse

"""
Quadrotor flight example
Starting from hover at the origin, fly the quadrotor to a target point and stop
there level. Each rotor is a single thrust control, bounded below by zero, so
the quadrotor has to tilt its body to move sideways
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quadrotor flight trajectory generation"
    )

    parser.add_argument(
        "-t",
        "--target",
        type=float,
        nargs=3,
        default=[1.0, 0.5, 0.5],
        help="The point to fly to (x y z), in meters",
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
        default="../../data/quadrotor_flight.json",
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

H = 40
dt = 0.05

MASS = 1.477
MAX_THRUST = 8.0
# Reaction torque per unit of thrust, negative for the counterclockwise rotors
# (rotor_0 and rotor_2)
TORQUE_COEFFS = [-0.0152, 0.0152, -0.0152, 0.0152]

F_WGT = 1e-2
U_WGT = 1e-3
V_WGT = 1e-1
TARGET_WGT = 100.0
REST_WGT = 10.0

TARGET = np.array(args.target)

model = ssqpy.model.Model(
    H,
    dt,
    from_preset=ssqpy.model.Preset.Quadrotor,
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
vel_cost = ssqpy.model.costs.FloatingBaseSquaredVelocityErrorCost(
    model, np.zeros(6), V_WGT
)

model.addRunningCost(thrust_cost)
model.addRunningCost(u_cost)
model.addRunningCost(vel_cost)

# Level at the target, at rest
target_cost = ssqpy.model.costs.FloatingBaseSquaredPoseErrorCost(
    model, TARGET, np.eye(3), TARGET_WGT
)
rest_cost = ssqpy.model.costs.FloatingBaseSquaredVelocityErrorCost(
    model, np.zeros(6), REST_WGT
)
model.addCost(H, rest_cost)

# Start hovering, the thrusts carrying the weight
init_state = np.zeros(nq + nv)
init_state[6] = 1.0
init_control = np.zeros(nu + len(TORQUE_COEFFS))
init_control[nu:] = MASS * 9.81 / len(TORQUE_COEFFS)

model.finalize(
    terminal_cost=target_cost,
    init_states=[init_state],
    init_controls=[init_control],
)

solver = ssqpy.solvers.ssqp(
    model,
    tolerance=1e-3,
    qp_solver_type=getattr(ssqpy.solvers.QPSolverType, args.qp_solver.upper()),
)

state, x, u = solver.solve()

print("Solver state:", state)

solver.write(args.output)
