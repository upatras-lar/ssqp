import ssqpy
import ssqpy.model.costs as costs
import ssqpy.model.constraints as constraints
import numpy as np
import argparse

"""
Tron2 walking example
Walks forward with the legged (sole foot) configuration of the LimX Tron2
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tron2 walking trajectory generation"
    )

    parser.add_argument(
        "-d",
        "--distance",
        type=float,
        default=4.0,
        help="Distance to walk along the x axis",
    )

    parser.add_argument(
        "--foot-swing-steps",
        type=int,
        default=15,
        help="Number of steps for each foot swing",
    )

    parser.add_argument(
        "--standing-steps",
        type=int,
        default=15,
        help="Number of steps to stand for at the start and at the end of \
            the trajectory",
    )

    parser.add_argument(
        "-o",
        "--output",
        default="../../data/tron2_walk.json",
        help="Path of the output JSON file",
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

# Model Parameters
H = 200
dt = 0.02

# The sole foot Tron2, with contact frames at the corners of the soles
URDF_PATH = "../../../assets/urdf/tron2/tron2_sf.urdf"

# Each leg is hip pitch, hip roll, hip yaw, knee and ankle pitch
# Knees bent by 0.8 rad, with the feet flat under the hips
# fmt: off
INIT_CONFIG = np.array((
    -0.375145, -0.006041, -0.03194, 0.8, -0.426153,
    -0.375145, 0.006041, 0.03194, 0.8, -0.426153,
))
# fmt: on

# Weights
A_WGT = np.full(10, 1e-6)
# Do not move hip yaw joints too much
# Prevents stepping sideways
A_WGT[2] = 5e-3
A_WGT[7] = 5e-3

V_WGT = 5e-4
U_WGT = 1e-4
F_WGT = 1e-4

MAX_NORMAL_FORCE = 400

# Distance of the inner edges of the soles from the x axis
MIN_FOOT_Y = 0.1
MAX_FOOT_Y = 0.16

FOOT_SWING_STEPS = args.foot_swing_steps
GRADUAL_STEP = 1
STANDING_STEPS = args.standing_steps

model = ssqpy.model.Model(
    H,
    dt,
    urdf_path=URDF_PATH,
    free_flyer=True,
    solver_mode=ssqpy.model.SolverMode.ReducedInverseDynamics,
)

nq = model.getnq()
nv = model.getnv()
nu = model.getnu()

# Initial position for the base
base_pos = np.array((0.0, 0.0, 0.6732667))
final_pos = np.array((args.distance, 0.0, 0.6732667))

# Initial configuration
init = np.zeros(nq + nv)
init[:3] = base_pos
init[6] = 1.0
init[7:nq] = INIT_CONFIG

TOE_FRAMES = ("toe_in", "toe_out")
HEEL_FRAMES = ("heel_in", "heel_out")

# Create regularization costs
config_cost = costs.SquaredConfigurationErrorCost(model, INIT_CONFIG, A_WGT)
joint_vel_cost = costs.SquaredJointVelocityCost(model, V_WGT)
control_cost = costs.SquaredControlCost(model, U_WGT)
force_cost = costs.SquaredForceCost(model, F_WGT)

# Keep the outer edges of the soles above the ground
sole_ag_bounds = [
    constraints.FrameTranslationBound(
        model,
        frame + "_" + side,
        np.array((-np.inf, -np.inf, -0.01)),
        np.array((np.inf, np.inf, np.inf)),
    )
    for side in "LR"
    for frame in ("toe_out", "heel_out")
]

# Keep the inner edges of the soles above the ground, and in a band on each
# side of the x axis
# Without ankle roll joints, the feet would otherwise cross under the body or
# swing out wide to keep the robot balanced
sole_ag_bounds += [
    constraints.FrameTranslationBound(
        model,
        frame + "_L",
        np.array((-np.inf, MIN_FOOT_Y, -0.01)),
        np.array((np.inf, MAX_FOOT_Y, np.inf)),
    )
    for frame in ("toe_in", "heel_in")
]
sole_ag_bounds += [
    constraints.FrameTranslationBound(
        model,
        frame + "_R",
        np.array((-np.inf, -MAX_FOOT_Y, -0.01)),
        np.array((np.inf, -MIN_FOOT_Y, np.inf)),
    )
    for frame in ("toe_in", "heel_in")
]

fb_height_bound = constraints.FloatingBaseTranslationBound(
    model,
    np.array((-np.inf, -np.inf, 0.62)),
    np.array((np.inf, np.inf, np.inf)),
)

pose_cost = costs.FloatingBaseSquaredPoseErrorCost(
    model, final_pos, np.eye(3), 1e-5
)

rot_cost = costs.FloatingBaseSquaredRotationErrorCost(model, np.eye(3), 1.0)

final_config_cost = costs.SquaredConfigurationErrorCost(
    model, INIT_CONFIG, 1e-1
)

final_pose_bound = constraints.FloatingBasePoseBound(
    model, final_pos, np.eye(3)
)
final_vel_bound = constraints.FloatingBaseLinearVelocityBound(
    model, np.zeros(3), np.zeros(3)
)


def add_foot_cc(k, side, stance_steps):
    # The heel touches down first and the toe lifts off last
    frames = []
    if stance_steps <= FOOT_SWING_STEPS - GRADUAL_STEP:
        frames += HEEL_FRAMES
    if stance_steps >= GRADUAL_STEP:
        frames += TOE_FRAMES

    for frame in frames:
        model.addContactConstraint(
            k,
            frame + "_" + side,
            eq_tol=0.01,
            max_normal_force=MAX_NORMAL_FORCE,
        )


# Add regularization costs
model.addRunningCost(config_cost)
model.addRunningCost(joint_vel_cost)
model.addRunningCost(control_cost)
model.addRunningCost(force_cost)

model.addRunningCost(pose_cost)
model.addRunningCost(rot_cost)

for k in range(H):
    model.addConstraints(k, fb_height_bound)

    for bound in sole_ag_bounds:
        model.addConstraints(k, bound)

    if k < STANDING_STEPS or k >= H - STANDING_STEPS:
        add_foot_cc(k, "L", GRADUAL_STEP)
        add_foot_cc(k, "R", GRADUAL_STEP)
        continue

    # Alternate the stance foot, starting with the left one
    walk_step = k - STANDING_STEPS
    side = "L" if (walk_step // FOOT_SWING_STEPS) % 2 == 0 else "R"
    add_foot_cc(k, side, walk_step % FOOT_SWING_STEPS)

model.addCost(H, final_config_cost)
model.addCost(H, joint_vel_cost)

model.addConstraints(H, final_pose_bound)
model.addConstraints(H, final_vel_bound)

model.finalize(init_states=init)

ssqp_params = ssqpy.solvers.ssqpParams()
ssqp_params.tolerance = 1e-2
ssqp_params.min_alpha = 1e-2
ssqp_params.qp_solver_type = getattr(
    ssqpy.solvers.QPSolverType, args.qp_solver.upper()
)

hpipm_params = ssqpy.solvers.hpipmParams()
hpipm_params.tol_stat = 1e-3
hpipm_params.tol_comp = 1e-3
hpipm_params.tol_eq = 1e-3
hpipm_params.tol_ineq = 1e-3
hpipm_params.max_iter = 25
hpipm_params.square_root_riccati = False
hpipm_params.mu0 = 1.0
ssqp_params.hpipmParams = hpipm_params

admm_params = ssqpy.solvers.admmParams()
admm_params.max_iter = 50
admm_params.abs_tolerance = 1e-3
admm_params.rel_tolerance = 1e-3
ssqp_params.admmParams = admm_params

solver = ssqpy.solvers.ssqp(model, ssqp_params)

state, x, u = solver.solve()
print("Solver state:", state)
solver.write(args.output)
