import argparse

import numpy as np
import ssqpy
from ssqpy.solvers.sensitivity import loss, ssqp_sensitivity

from tuning import check_gradient, descend

"""
Panda weight tuning example
The Panda reaches for a target with soft costs, whose weights trade how fast
it gets there against how much it moves. Tune the weights so that the
trajectory ends on the target with as little joint motion as possible, a goal
that is not one of the problem's own costs

The gradient here is approximate. The frame translation costs give the
sensitivity Gauss-Newton curvature, which is exact only where the end effector
is on its reference, and the model's dynamics give it no curvature
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tune the cost weights of a Panda reach for a goal "
        "outside the problem"
    )

    parser.add_argument(
        "-t",
        "--target",
        type=float,
        nargs=3,
        default=(0.4, -0.3, 0.3),
        metavar=("X", "Y", "Z"),
        help="The target end effector position",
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
        default="../../trajgen/data/panda_tuned_weights.json",
        help="Path of the output JSON file for the tuned trajectory",
    )

    parser.add_argument(
        "--initial-output",
        default="../../trajgen/data/panda_tuned_weights_initial.json",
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

H = 100
dt = 0.01

# The control weight stays fixed, since scaling every weight by the same
# factor gives the same solution
U_WGT = 1e-1
INITIAL_T_WGT = 1.0
INITIAL_TF_WGT = 1.0
INITIAL_V_WGT = 1.0

# Weights of the goal: the final distance to the target and the joint motion
LOSS_T_WGT = 10.0
LOSS_V_WGT = 0.3

target = np.array(args.target)

model = ssqpy.model.Model(
    H,
    dt,
    from_preset=ssqpy.model.Preset.Panda,
    solver_mode=ssqpy.model.SolverMode.InverseDynamics,
)

nq = model.getnq()
nv = model.getnv()

init_state = np.zeros(2 * nq)
init_state[:nq] = [0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.8, 0.0, 0.0]

track_cost = ssqpy.model.costs.FrameSquaredTranslationErrorCost(
    model, "panda_ee", target, INITIAL_T_WGT
)
final_cost = ssqpy.model.costs.FrameSquaredTranslationErrorCost(
    model, "panda_ee", target, INITIAL_TF_WGT
)
vel_cost = ssqpy.model.costs.SquaredJointVelocityCost(model, INITIAL_V_WGT)
u_cost = ssqpy.model.costs.SquaredControlCost(model, U_WGT)

model.addRunningCost(track_cost)
model.addRunningCost(vel_cost)
model.addRunningCost(u_cost)
model.addCost(H, final_cost)
model.addCost(H, vel_cost)

model.finalize(init_states=init_state)

# --8<-- [start:tuned]
# The tuned costs, with the size of the weight at the start of their parameters
tuned = [
    ("log tracking weight", track_cost, 3),
    ("log final weight", final_cost, 3),
    ("log velocity weight", vel_cost, nv),
]
# --8<-- [end:tuned]

# The goal, frozen so that it keeps copies of its own costs
goal = loss(model, True)
goal.addRunningCost(ssqpy.model.costs.SquaredJointVelocityCost(model, LOSS_V_WGT))
goal.addCost(
    H,
    ssqpy.model.costs.FrameSquaredTranslationErrorCost(
        model, "panda_ee", target, LOSS_T_WGT
    ),
)

# The two terms of the goal on their own, for the summary at the end
distance = loss(model, True)
distance.addCost(
    H,
    ssqpy.model.costs.FrameSquaredTranslationErrorCost(model, "panda_ee", target, 1.0),
)
motion = loss(model, True)
motion.addRunningCost(ssqpy.model.costs.SquaredJointVelocityCost(model, 1.0))


def solve():
    solver = ssqpy.solvers.ssqp(
        model,
        tolerance=1e-4,
        qp_solver_type=getattr(ssqpy.solvers.QPSolverType, args.qp_solver.upper()),
        max_iter=200,
    )
    state, _, _ = solver.solve()
    return solver, state


# --8<-- [start:evaluate]
def set_weights(log_weights):
    for (_, cost, n), weight in zip(tuned, np.exp(log_weights)):
        theta = cost.parameters()
        theta[:n] = weight
        cost.update_parameters(theta)


def evaluate(log_weights, with_gradient):
    set_weights(log_weights)

    solver, state = solve()
    if state != ssqpy.solvers.SolverState.Success:
        return np.inf, None

    value = goal.value(solver)
    if not with_gradient:
        return value, None

    sensitivity = ssqp_sensitivity(solver)
    sensitivity.update()
    adjoint = sensitivity.adjoint(goal.seed(solver))

    # The gradient over each weight entry, then the chain rule through
    # w = exp(log w), applied to all the entries of a cost at once
    gradient = np.zeros(len(tuned))
    for i, (_, cost, n) in enumerate(tuned):
        gradient[i] = (
            sensitivity.costGradient(adjoint, cost)[:n] @ cost.parameters()[:n]
        )
    return value, gradient
# --8<-- [end:evaluate]


def summary(solver):
    # Both costs are half the squared norm
    return (
        f"final distance {np.sqrt(2.0 * distance.value(solver)) * 1e3:.1f} mm, "
        f"sum of squared joint velocities {2.0 * motion.value(solver):.2f}"
    )


def report(i, log_weights, value, gradient):
    weights = "  ".join(f"{w:.3e}" for w in np.exp(log_weights))
    print(
        f"{i:>3}  goal {value:.4e}  weights (tracking, final, velocity) {weights}  "
        f"|gradient| {np.linalg.norm(gradient):.2e}"
    )


log_weights = np.log((INITIAL_T_WGT, INITIAL_TF_WGT, INITIAL_V_WGT))

if args.check:
    check_gradient(evaluate, log_weights, [name for name, _, _ in tuned])

set_weights(log_weights)
solver, state = solve()
before = summary(solver)
solver.write(args.initial_output)

log_weights = descend(evaluate, log_weights, args.iterations, 0.5, report)

set_weights(log_weights)
solver, state = solve()
print("Solver state:", state)
print("Before tuning:", before)
print("After tuning: ", summary(solver))

solver.write(args.output)
