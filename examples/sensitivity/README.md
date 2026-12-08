# Sensitivity examples

These examples use the sensitivity of an SSQP solution, in `ssqpy.solvers.sensitivity`, to tune the parameters of a problem's costs. After a solve, the sensitivity gives the gradient of a loss over the solution with respect to the initial state and the parameters of any cost, such as its weights or its reference. A plain gradient descent over those parameters then tunes the problem, offline with one solve per step in `trajgen`, and online during MPC in `mujoco_mpc`.

## Running the examples

Make sure the SSQP Python extension is built and the environment is set up, as described in the [examples README](../README.md):

```
source ../setup_env.sh
```

Run each script from its own directory, since asset and output paths are relative:

```
cd trajgen
python panda_via_point.py
```

All the scripts use `argparse`, so `--help` lists their parameters. The `trajgen` scripts print the loss and the parameters at every step, and write the trajectories before and after tuning to `../trajgen/data`, to be shown with the [visualizer](../trajgen/visualizer). The `mujoco_mpc` scripts also need `mujoco` and `glfw`, as described in the [MuJoCo MPC README](../mujoco_mpc/README.md), and a display for the MuJoCo viewer.

## Trajectory generation

The examples in `trajgen` tune the costs of trajectory generation problems. Each step of the tuning:

1. Sets the tuned parameters on the problem's costs, and solves the problem.
2. Computes the loss with a `loss`, built from stage costs like the problem itself. The loss is frozen, so it keeps its own copies of its costs, which do not change while the problem's costs are tuned.
3. Gets the gradient from an `ssqp_sensitivity` of the solver: the loss gives the seed, the sensitivity gives the adjoint, and `costGradient` gives the gradient over the parameters of each tuned cost.

Weights are tuned as their logarithm, which keeps them positive and lets them move across orders of magnitude. One weight stays fixed in each problem, since scaling every weight by the same factor gives the same solution. [`tuning.py`](trajgen/tuning.py) holds the gradient descent, with a backtracking line search, and the check of the gradient against finite differences, which every example runs with `--check`.

The gradients in these examples are approximate. The sensitivity uses the curvature that the model provides, and the model's dynamics provide none, so the examples use inverse dynamics, where the dynamics are an integrator. Active torque limits and the Gauss-Newton curvature of frame costs, which is exact only where the frame is on its reference, still leave an error. `--check` shows how large it is.

### `trajgen/pendubot_recover_weights.py`

The pendubot swing-up is solved once with known weights, as a demonstration. The weights then start away from the true ones, and are tuned until the solution matches the demonstration again, with the configuration error to the demonstration at every stage as the loss. The torque limits are active over much of the swing, so the gradient is far from exact, but close to the demonstration it still points downhill and the weights come back to within a few percent. Further away, the swing changes shape and the descent stalls.

| Parameter | Description |
|---|---|
| `-i`, `--iterations` | Number of gradient descent iterations (default 15) |
| `--check` | Compare the first gradient with finite differences over re-solves |
| `-o`, `--output` | Output JSON file for the tuned trajectory |
| `--initial-output` | Output JSON file for the trajectory before tuning |
| `-q`, `--qp-solver` | QP solver used at each SSQP iteration (default `piqp`) |

### `trajgen/panda_tune_weights.py`

The Panda reaches for a target with soft costs: a running cost and a final cost on the distance to the target, and a cost on the joint velocities. Their weights trade how fast the arm gets there against how much it moves. The loss asks for the arm to end on the target with little joint motion, which is not one of the problem's own costs, and the tuning finds the weights that balance the two. It prints the final distance and the joint motion before and after tuning.

| Parameter | Description |
|---|---|
| `-t`, `--target` | The target end effector position (default 0.4 -0.3 0.3) |
| `-i`, `--iterations` | Number of gradient descent iterations (default 20) |
| `--check` | Compare the first gradient with finite differences over re-solves |
| `-o`, `--output` | Output JSON file for the tuned trajectory |
| `--initial-output` | Output JSON file for the trajectory before tuning |
| `-q`, `--qp-solver` | QP solver used at each SSQP iteration (default `hpipm`) |

### `trajgen/panda_via_point.py`

The Panda moves to a final target, and should pass through a via point half way there. The via point is a soft cost, so with the via point itself as its reference the arm cuts the corner and misses it by several centimeters. The tuning moves the reference instead of a weight, with the distance to the via point at its stage as the loss, until the arm passes through the point. The tuned reference ends up past the via point, so that the soft cost pulls the arm exactly onto it.

| Parameter | Description |
|---|---|
| `-v`, `--via-point` | The end effector position half way through the motion (default 0.5 0.0 0.6) |
| `-t`, `--target` | The final end effector position (default 0.4 -0.3 0.3) |
| `-i`, `--iterations` | Number of gradient descent iterations (default 20) |
| `--check` | Compare the first gradient with finite differences over re-solves |
| `-o`, `--output` | Output JSON file for the tuned trajectory |
| `--initial-output` | Output JSON file for the trajectory before tuning |
| `-q`, `--qp-solver` | QP solver used at each SSQP iteration (default `hpipm`) |

## MPC

The examples in `mujoco_mpc` tune the costs of an MPC while it runs in [MuJoCo](https://mujoco.org/). `MPC.solver()` gives the solver the MPC steps with, so one `ssqp_sensitivity` of it reads every step. After each step, the sensitivity gives the gradient of a loss on the step's plan, and the tuned weights or references take a small gradient step before the next one.

A loss on the plan only looks as far ahead as the plan does, so it has to ask for something the plan can show. When tuning weights, it also needs a term the MPC's own costs do not have: a loss made of the same kinds of costs as the MPC is minimized by copying its weights into the MPC, which tunes nothing.

The MPC steps stop before they converge, so the gradients are approximate even where the curvature is exact. The examples use inverse dynamics, since in forward dynamics the missing curvature of the dynamics sends the pendubot's weights the wrong way.

### `mujoco_mpc/pendubot_tune_weights.py`

The pendubot MPC of [`../mujoco_mpc/pendubot.py`](../mujoco_mpc/pendubot.py), in inverse dynamics, starts with weights too weak to swing the pendulum up. The loss is the distance of the tip to upright at the end of the plan, plus a small cost on the controls, and the weights of the tip and velocity costs are tuned at every step, as logarithms, with the control weight fixed. Each step of a log weight is its gradient times `LEARNING_RATE`, up to `MAX_STEP`, and the weights stay within a range, since they keep drifting slowly while the pendulum balances.

The pendulum is reset to hanging every episode, and the script prints when it got upright and the weights at the end of each episode. The swing-up gets faster as the tip weight grows: the first episode gets upright after about 6 s, and from the third one on after about 3.3 s, faster than the weights of `pendubot.py` manage in inverse dynamics (about 6 s). The tuning takes about 0.35 ms per step, much less than the MPC step itself. With `--no-tune`, the initial weights never swing the pendulum up.

| Parameter | Description |
|---|---|
| `--tip-weight` | Initial weight of the tip cost (default 1.0) |
| `--velocity-weight` | Initial weight of the joint velocity cost (default 0.01) |
| `-e`, `--episode-length` | Seconds before the pendulum is reset to hanging (default 6.0) |
| `-t`, `--tune` | Whether to tune the weights, `--no-tune` to keep them fixed (default on) |
| `-q`, `--qp-solver` | QP solver used at each SSQP iteration (default `hpipm`) |

### `mujoco_mpc/panda_tune_references.py`

The Panda's end effector goes around a circle in the vertical plane in front of the robot, in inverse dynamics, with a soft cost on the distance to the reference at every stage. The costs on the configuration, the joint velocities and the accelerations pull it toward where it starts, near the center of the circle and closer to the robot, so that it stays about 13 cm off the circle. The reference is tuned at every point of the circle, one for each step of a lap, as an offset from the circle. The loss is the distance of the plan to the circle at every stage, which is not frozen, so that its costs move along the circle with the MPC's references. Each stage's gradient moves the reference of the point it tracks, by its gradient times `LEARNING_RATE`, up to `MAX_STEP`.

The viewer shows points of the circle in red and their references in blue, which move outward and away from the robot as they are tuned. The script prints the distance of the end effector to the circle over each lap. The first lap includes the approach to the circle and gets about 6 cm off it on average. From the second lap on the average is about 6 mm, with references up to about 40 cm away from the circle. With `--no-tune`, it stays at about 13 cm. The tuning takes about 1.3 ms per step, and the MPC step about 5 ms. It gets the gradient with one call to `loss.gradient`, while the pendubot example makes the calls it is made of one by one.

The translation costs hold the references because their reference gradient is in world coordinates. A `FrameSquaredPoseErrorCost` gives the gradient of its translation in the frame of its desired pose, which here points down, so it would need to be rotated first.

| Parameter | Description |
|---|---|
| `-l`, `--lap-time` | Seconds for one lap of the circle (default 2.0) |
| `-t`, `--tune` | Whether to tune the references, `--no-tune` to keep them on the circle (default on) |
| `-q`, `--qp-solver` | QP solver used at each SSQP iteration (default `hpipm`) |
