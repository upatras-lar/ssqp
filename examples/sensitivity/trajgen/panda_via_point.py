import argparse

import numpy as np
import ssqpy
from ssqpy.solvers.sensitivity import loss, ssqp_sensitivity

from tuning import check_gradient, descend

"""
Panda via point example
The Panda moves to a final target and should pass through a via point half
way there. The via point is a soft cost, so with the via point itself as its
reference the arm cuts the corner and misses it. Tune the reference instead
of a weight, until the arm passes through the via point

The gradient here is approximate. The frame translation costs give the
sensitivity Gauss-Newton curvature, which is exact only where the end effector
is on its reference, and the model's dynamics give it no curvature
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tune the via point reference of a Panda motion until "
        "the arm passes through it"
    )

    parser.add_argument(
        "-v",
        "--via-point",
        type=float,
        nargs=3,
        default=(0.5, 0.0, 0.6),
        metavar=("X", "Y", "Z"),
        help="The end effector position half way through the motion",
    )

    parser.add_argument(
        "-t",
        "--target",
        type=float,
        nargs=3,
        default=(0.4, -0.3, 0.3),
        metavar=("X", "Y", "Z"),
        help="The final end effector position",
    )

    parser.add_argument(
        "-i",
        "--iterations",
        type=int,
        default=20,
        help="Number of gradient descent iterations",
    )

    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare the first gradient with finite differences over re-solves",
    )

    parser.add_argument(
        "-o",
        "--output",
        default="../../trajgen/data/panda_via_point.json",
        help="Path of the output JSON file for the tuned trajectory",
    )

    parser.add_argument(
        "--initial-output",
        default="../../trajgen/data/panda_via_point_initial.json",
        help="Path of the output JSON file for the trajectory before tuning",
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

# Every solve prints its iterations otherwise
ssqpy.unsetLogLevel(ssqpy.LogLevel.Info)

# --8<-- [start:model]
H = 100
dt = 0.01
VIA_STAGE = H // 2

V_WGT = 1.0
U_WGT = 1e-1
VIA_WGT = 40.0
T_WGT = 10.0

via_point = np.array(args.via_point)

model = ssqpy.model.Model(
    H,
    dt,
    from_preset=ssqpy.model.Preset.Panda,
    solver_mode=ssqpy.model.SolverMode.InverseDynamics,
)

nq = model.getnq()

init_state = np.zeros(2 * nq)
init_state[:nq] = [0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.8, 0.0, 0.0]

vel_cost = ssqpy.model.costs.SquaredJointVelocityCost(model, V_WGT)
u_cost = ssqpy.model.costs.SquaredControlCost(model, U_WGT)
via_cost = ssqpy.model.costs.FrameSquaredTranslationErrorCost(
    model, "panda_ee", via_point, VIA_WGT
)
target_cost = ssqpy.model.costs.FrameSquaredTranslationErrorCost(
    model, "panda_ee", np.array(args.target), T_WGT
)

model.addRunningCost(vel_cost)
model.addRunningCost(u_cost)
model.addCost(VIA_STAGE, via_cost)
model.addCost(H, target_cost)
model.addCost(H, vel_cost)

model.finalize(init_states=init_state)
# --8<-- [end:model]

# --8<-- [start:goal]
# The goal is the distance to the via point at its stage, as half its square.
# It is frozen, so it keeps a copy of its cost while the reference moves
goal = loss(model, True)
goal.addCost(
    VIA_STAGE,
    ssqpy.model.costs.FrameSquaredTranslationErrorCost(
        model, "panda_ee", via_point, 1.0
    ),
)
# --8<-- [end:goal]


# --8<-- [start:evaluate]
def solve():
    solver = ssqpy.solvers.ssqp(
        model,
        tolerance=1e-4,
        qp_solver_type=getattr(ssqpy.solvers.QPSolverType, args.qp_solver.upper()),
        max_iter=200,
    )
    state, _, _ = solver.solve()
    return solver, state


def set_reference(reference):
    # The translation cost parameters are its weight, then its reference
    theta = via_cost.parameters()
    theta[3:] = reference
    via_cost.update_parameters(theta)


def evaluate(reference, with_gradient):
    set_reference(reference)

    solver, state = solve()
    if state != ssqpy.solvers.SolverState.Success:
        return np.inf, None

    value = goal.value(solver)
    if not with_gradient:
        return value, None

    sensitivity = ssqp_sensitivity(solver)
    sensitivity.update()
    adjoint = sensitivity.adjoint(goal.seed(solver))

    return value, sensitivity.costGradient(adjoint, via_cost)[3:]
# --8<-- [end:evaluate]


def report(i, reference, value, gradient):
    print(
        f"{i:>3}  distance {np.sqrt(2.0 * value) * 1e3:7.2f} mm  "
        f"reference {np.array2string(reference, precision=4)}  "
        f"|gradient| {np.linalg.norm(gradient):.2e}"
    )


# --8<-- [start:tune]
# The reference starts on the via point
reference = via_point.copy()

if args.check:
    check_gradient(evaluate, reference, ["reference x", "reference y", "reference z"])

set_reference(reference)
solver, state = solve()
solver.write(args.initial_output)

# The step is a distance in meters
reference = descend(evaluate, reference, args.iterations, 0.05, report)
# --8<-- [end:tune]

set_reference(reference)
solver, state = solve()
print("Solver state:", state)
print(f"Via point: {np.array2string(via_point, precision=4)}")
print(f"Reference: {np.array2string(reference, precision=4)}")

solver.write(args.output)
