import argparse

import numpy as np
import ssqpy
from ssqpy.solvers.sensitivity import loss, ssqp_sensitivity

from tuning import check_gradient, descend

"""
Pendubot weight recovery example
Solve the pendubot swing-up once with known weights to get a demonstration,
then start from wrong weights and tune them until the solution matches the
demonstration again

The gradient here is approximate. The model's dynamics give the sensitivity
no curvature and the torque limits are active over much of the swing, so the
gradient can be off by a large factor. It still points downhill close to the
demonstration, which is why the initial weights start near the true ones.
Further away, the swing changes shape and the descent stalls
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Recover the cost weights of a pendubot swing-up from "
        "a demonstration"
    )

    parser.add_argument(
        "-i",
        "--iterations",
        type=int,
        default=15,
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
        default="../../trajgen/data/pendubot_recovered.json",
        help="Path of the output JSON file for the tuned trajectory",
    )

    parser.add_argument(
        "--initial-output",
        default="../../trajgen/data/pendubot_recovered_initial.json",
        help="Path of the output JSON file for the trajectory before tuning",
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

# Every solve prints its iterations otherwise
ssqpy.unsetLogLevel(ssqpy.LogLevel.Info)

H = 200
dt = 0.01

# The control weight stays fixed, since scaling every weight by the same
# factor gives the same solution, so only the ratios can be recovered
U_WGT = 1e-3
TRUE_V_WGT = 1e-2
TRUE_C_WGT = 5.0
INITIAL_V_WGT = 1.5e-2
INITIAL_C_WGT = 3.3

DESIRED_CONFIG = np.array((-1.0, 0.0, 1.0, 0.0))

model = ssqpy.model.Model(
    H,
    dt,
    urdf_path="../../assets/urdf/double_pendulum/pendubot_cont.urdf",
    solver_mode=ssqpy.model.SolverMode.InverseDynamics,
)

nq = model.getnq()
nv = model.getnv()

vel_cost = ssqpy.model.costs.SquaredJointVelocityCost(model, TRUE_V_WGT)
u_cost = ssqpy.model.costs.SquaredControlCost(model, U_WGT)
config_cost = ssqpy.model.costs.SquaredConfigurationErrorCost(
    model, DESIRED_CONFIG, TRUE_C_WGT
)

model.addRunningCost(vel_cost)
model.addRunningCost(u_cost)

for k in range(H):
    if k > 150:
        model.addCost(k, config_cost)

model.finalize(terminal_cost=config_cost)


def solve():
    solver = ssqpy.solvers.ssqp(
        model,
        tolerance=1e-3,
        qp_solver_type=getattr(ssqpy.solvers.QPSolverType, args.qp_solver.upper()),
        filter_size=10,
        max_iter=200,
    )
    state, x, _ = solver.solve()
    return solver, state, x


# The demonstration, solved with the true weights
solver, state, demo_x = solve()
print("Demonstration:", state)

# The loss is the configuration error to the demonstration at every stage.
# It is frozen, so it keeps copies of its own costs
demo_loss = loss(model, True)
for k in range(1, H + 1):
    demo_loss.addCost(
        k,
        ssqpy.model.costs.SquaredConfigurationErrorCost(
            model, np.array(demo_x.stage(k)[:nq]), 1.0
        ),
    )


def set_weights(log_weights):
    v_wgt, c_wgt = np.exp(log_weights)
    vel_cost.update_parameters(np.full(nv, v_wgt))

    # The configuration cost parameters are its weight, then its reference
    theta = config_cost.parameters()
    theta[:nv] = c_wgt
    config_cost.update_parameters(theta)


def evaluate(log_weights, with_gradient):
    set_weights(log_weights)

    solver, state, _ = solve()
    if state != ssqpy.solvers.SolverState.Success:
        return np.inf, None

    value = demo_loss.value(solver)
    if not with_gradient:
        return value, None

    sensitivity = ssqp_sensitivity(solver)
    sensitivity.update()
    adjoint = sensitivity.adjoint(demo_loss.seed(solver))

    # The gradient over each weight entry, then the chain rule through
    # w = exp(log w), applied to all the entries of a cost at once
    v_gradient = sensitivity.costGradient(adjoint, vel_cost)
    c_gradient = sensitivity.costGradient(adjoint, config_cost)[:nv]
    return value, np.array(
        (
            v_gradient @ vel_cost.parameters(),
            c_gradient @ config_cost.parameters()[:nv],
        )
    )


def report(i, log_weights, value, gradient):
    v_wgt, c_wgt = np.exp(log_weights)
    print(
        f"{i:>3}  loss {value:.4e}  velocity weight {v_wgt:.4e}  "
        f"configuration weight {c_wgt:.4e}  |gradient| {np.linalg.norm(gradient):.2e}"
    )


log_weights = np.log((INITIAL_V_WGT, INITIAL_C_WGT))

if args.check:
    check_gradient(
        evaluate, log_weights, ["log velocity weight", "log configuration weight"]
    )

set_weights(log_weights)
solver, state, _ = solve()
solver.write(args.initial_output)

log_weights = descend(evaluate, log_weights, args.iterations, 0.25, report)

set_weights(log_weights)
solver, state, _ = solve()
print("Solver state:", state)
print(f"True weights:      velocity {TRUE_V_WGT:.4e}  configuration {TRUE_C_WGT:.4e}")
v_wgt, c_wgt = np.exp(log_weights)
print(f"Recovered weights: velocity {v_wgt:.4e}  configuration {c_wgt:.4e}")

solver.write(args.output)
