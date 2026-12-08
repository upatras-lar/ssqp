# Panda Reference Tuning (MPC)

[`examples/sensitivity/mujoco_mpc/panda_tune_references.py`](https://github.com/upatras-lar/ssqp/blob/main/examples/sensitivity/mujoco_mpc/panda_tune_references.py)
runs a Franka Panda [MPC](../concepts/mpc.md) in [MuJoCo](https://mujoco.org/) that moves the end effector around a
circle, and tunes the references of its own costs while it runs. The MPC tracks the circle with soft costs, next to
costs that keep the arm near its initial configuration and slow it down, and those pull the end effector about 13 cm
off the circle. After every MPC step, the [sensitivity](../concepts/sensitivity.md) of the plan gives the gradient of
the plan's distance to the circle with respect to the references, and the references take a gradient step. From the
second lap on, the end effector follows the circle to within about 6 mm.

It combines two earlier walkthroughs. [Panda Via Point (Sensitivity)](panda-via-point-sensitivity.md) tunes the
reference of a cost offline, with one solve per step of gradient descent, and
[Panda Circle (MPC)](panda-circle-mpc.md) runs a circle in closed loop against MuJoCo. Here there is no separate
tuning loop: the MPC's own steps are the solves, and every one of them is followed by a gradient step.

## The circle and the tuned references

```python title="examples/sensitivity/mujoco_mpc/panda_tune_references.py"
--8<-- "examples/sensitivity/mujoco_mpc/panda_tune_references.py:constants"
```

```python title="examples/sensitivity/mujoco_mpc/panda_tune_references.py"
--8<-- "examples/sensitivity/mujoco_mpc/panda_tune_references.py:circle"
```

The circle has a radius of 20 cm, in the vertical plane 40 cm in front of the robot, and one lap takes 2 s by default
(`--lap-time`). It is stored as one point for every step of a lap, 200 of them at $dt = 0.01\text{s}$, and the MPC
uses the same $dt$, so that the stage $k$ of the plan made at step $n$ tracks the point $n + k$, wrapped around the
lap.

What gets tuned is a reference for every one of these points, stored as its offset from the circle. The tuning does not
assume anything about the shape of the correction, such as a larger radius or a phase lead. A first version tuned just
those, a radius scale, a phase lead and a shift of the center. Its parameters kept chasing the error around the lap
instead of settling, and frozen at any one value they tracked much worse than while moving. The correction the arm
needs is different at every point of the circle.

## The model

```python title="examples/sensitivity/mujoco_mpc/panda_tune_references.py"
--8<-- "examples/sensitivity/mujoco_mpc/panda_tune_references.py:model"
```

The model is in `InverseDynamics` [solver mode](../concepts/model.md#solver-mode), so the controls are joint
accelerations and the dynamics are an integrator. The sensitivity uses the curvature that the model provides, and
the dynamics provide none, which is exact for an integrator (see [Accuracy](../concepts/sensitivity.md#accuracy) in
Sensitivity).

The configuration cost, with `C_WGT = 1.0`, pulls the arm toward its initial configuration, where the end effector is
near the center of the circle and 11 cm closer to the robot. Together with the velocity and control costs, it keeps the
end effector about 13 cm off the circle when the references are on it. The orientation cost keeps the end effector
pointing down at every stage.

Every stage has its own `FrameSquaredTranslationErrorCost`, since every stage tracks a different point. Its parameters
are the weight of each axis and then the desired translation, so the reference is `theta[3:]`, and its gradient is in
world coordinates. A `FrameSquaredPoseErrorCost` would track the position and the orientation at once, but its reference
is a pose, whose gradient is in the frame of the desired pose (see
[Cost parameters](../concepts/sensitivity.md#cost-parameters) in Sensitivity). With the end effector pointing down,
that frame flips the y and z axes, and taking its gradient as a world-frame one sends the references the wrong way.

## The MPC and its sensitivity

```python title="examples/sensitivity/mujoco_mpc/panda_tune_references.py"
--8<-- "examples/sensitivity/mujoco_mpc/panda_tune_references.py:mpc"
```

`MPC.solver()` gives the solver the MPC steps with. It is the same object for the lifetime of the MPC, so the
sensitivity is made once, and reads whatever step ran last. Each step runs at most 4 SQP iterations, so it usually
stops before it converges, and the gradient is that of a point near the solution.

## The loss

```python title="examples/sensitivity/mujoco_mpc/panda_tune_references.py"
--8<-- "examples/sensitivity/mujoco_mpc/panda_tune_references.py:goal"
```

The loss is half the squared distance of the plan to the circle, summed over the stages after the first. Stage 0 is
the current state, which the plan cannot change. The loss has its own translation costs, with unit weight, separate
from those of the MPC: their references stay on the circle, while those of the MPC move away from it as they are tuned.

Unlike the via point walkthrough, the loss is not frozen. A frozen loss holds copies of its costs, made when they are
added, and the points the loss measures against move along the circle at every step, so it would have to be built
again for each one. A loss that is not frozen holds the costs themselves, and the script moves their references
along with those of the MPC.

The loss only sees the plan, not the motion of the simulated arm. The two differ, since only the first control of
each plan is applied before the next step plans again from the new state, but a plan that stays on the circle is
also what keeps the arm on it.

## Moving the references

```python title="examples/sensitivity/mujoco_mpc/panda_tune_references.py"
--8<-- "examples/sensitivity/mujoco_mpc/panda_tune_references.py:references"
```

Before every step, `set_references` moves stage $k$ of the MPC to its point of the circle plus that point's tuned
offset, and stage $k$ of the loss to the point itself.

## The tuning step

```python title="examples/sensitivity/mujoco_mpc/panda_tune_references.py"
--8<-- "examples/sensitivity/mujoco_mpc/panda_tune_references.py:tune"
```

After every step, one call to `goal.gradient` gives the gradient of the loss with respect to the parameters of the
translation costs of stages 1 to 30, stacked in their order. It runs the steps that
[Panda Via Point (Sensitivity)](panda-via-point-sensitivity.md#gradient-of-the-loss) makes one by one: `update` reads
the step and factors its KKT matrix, the loss's seed gives its gradient with respect to the plan, `adjoint` solves the
transposed KKT system with it, and `costGradient` gives the gradient for each cost. The loss does not hold the MPC's
costs, so its own gradient with respect to their parameters is zero, and `direct=False` leaves it out.

Each cost has 6 parameters, the weight of each axis and then the reference, so the gradient reshapes to one row per
stage, of which the last three entries are the gradient with respect to the reference. Each row moves the offset of
the point its stage tracked.

Each step changes the offsets of the 30 points the plan covers, by `LEARNING_RATE` times their gradient, up to
`MAX_STEP` = 1 cm along each axis. A point is in the plan for 30 steps in a row, from the last stage to the first, so
every offset takes 30 steps per lap. The cap only acts in the first lap, where the arm is still on its way to the
circle and the gradients are large.

## The control loop

```python title="examples/sensitivity/mujoco_mpc/panda_tune_references.py"
--8<-- "examples/sensitivity/mujoco_mpc/panda_tune_references.py:loop"
```

Each pass of the loop moves the references, steps the MPC from the simulated state, tunes, and applies the first
control of the plan, converted from accelerations to torques with inverse dynamics. The viewer draws 50 of the points
of the circle in red and their references in blue. After every lap, the script prints the distance of the end effector
to the circle over the lap and the largest offset.

Run it from `examples/sensitivity/mujoco_mpc/`, with the environment set up as described in
[Running the Python examples](../examples.md#running-the-python-examples), and MuJoCo installed as for the other
`mujoco_mpc` examples:

```bash
python panda_tune_references.py
```

```
Lap 1: distance to the circle rms 55.8 mm, max 221.2 mm, largest reference offset 392.5 mm
Lap 2: distance to the circle rms 6.6 mm, max 11.9 mm, largest reference offset 414.3 mm
Lap 3: distance to the circle rms 6.2 mm, max 8.5 mm, largest reference offset 417.5 mm
Lap 4: distance to the circle rms 5.9 mm, max 8.8 mm, largest reference offset 416.6 mm
Lap 5: distance to the circle rms 6.1 mm, max 7.9 mm, largest reference offset 415.9 mm
Lap 6: distance to the circle rms 6.1 mm, max 8.1 mm, largest reference offset 416.0 mm
```

The first lap starts 22 cm from the circle, at the arm's initial position, and includes the approach. From the second
lap on the end effector stays within about 6 mm of the circle on average. With `--no-tune`, the references stay on the
circle and the end effector stays about 13 cm off it:

```
Lap 1: distance to the circle rms 136.0 mm, max 221.2 mm, largest reference offset 0.0 mm
Lap 2: distance to the circle rms 131.3 mm, max 146.9 mm, largest reference offset 0.0 mm
Lap 3: distance to the circle rms 131.1 mm, max 146.7 mm, largest reference offset 0.0 mm
```

The tuned references form a larger loop around the circle: on average 23 cm outward from it, more at the bottom than
at the top, and 20 cm farther from the robot, against the pull of the configuration cost toward the arm's initial
position. They hardly lead or lag the circle along the direction of motion. Like the via point, they overshoot
because the soft costs pull the end effector only part of the way to its references.

The tuning settles on a fixed correction. A run that stops tuning after three laps keeps the end effector within
about 6 mm of the circle with the references it has reached. The tuning takes about 1.3 ms per step, the MPC step
about 5 ms, so the loop holds real time at $dt = 0.01\text{s}$.

## Accuracy

The gradient is approximate. The translation costs give the sensitivity Gauss-Newton curvature, which is exact only
where the end effector is on its reference, and here it is far from it, by the size of the offsets. The MPC steps also
stop before they converge. Since the tuning keeps taking small steps along the gradient of every new plan, these errors
only need the gradient to point downhill, not to be exact.

The tuned references are tied to this circle, this lap time and these weights. They correct for what the MPC's other
costs do to the motion, so changing any of them means tuning again.

## Things to try

* Run with `--lap-time 1.0`. Without tuning, the end effector stays about 13.6 cm off the circle, and with tuning
  about 12 mm.
* Change `C_WGT`. A weaker configuration cost leaves less to correct, and with 0.3 the end effector is about 4 cm off
  the circle without tuning and about 4.5 mm with it.
* Lower `T_WGT`. A weaker tracking cost needs references much farther away. With `T_WGT = 1` the end effector starts
  about 21 cm off the circle, the references move more than a meter away, and after five laps it is still about 13 cm
  off.
* Replace the translation and orientation costs with one `FrameSquaredPoseErrorCost` per stage. Its gradient holds the
  6 weights and then the tangent of the pose, whose first three entries are the translation in the frame of the
  desired pose, so `Rd @ gradient[6:9]` gives the gradient in world coordinates.
* Tune weights instead, as in
  [`pendubot_tune_weights.py`](https://github.com/upatras-lar/ssqp/blob/main/examples/sensitivity/mujoco_mpc/pendubot_tune_weights.py),
  which tunes the weights of a pendubot MPC until it swings up faster.
