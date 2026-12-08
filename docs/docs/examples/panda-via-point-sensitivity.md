# Panda Via Point (Sensitivity)

[`examples/sensitivity/trajgen/panda_via_point.py`](https://github.com/upatras-lar/ssqp/blob/main/examples/sensitivity/trajgen/panda_via_point.py)
moves a Franka Panda's end effector to a target, passing through a via point half way there. The via point is a soft
cost, so with the via point itself as its reference the arm cuts the corner and misses it by almost 6 cm. Instead of
raising the weight until the miss is small enough, the example tunes the reference of the via point cost with the
[sensitivity](../concepts/sensitivity.md) of the solution, until the arm passes exactly through the via point.

This is the pattern every [sensitivity example](../examples.md) follows: a loss says what the solution should do, the
sensitivity gives the gradient of the loss with respect to the parameters of the problem's costs, and gradient
descent moves the parameters, one solve per step. A last section shows the same loop tuning weights instead, from
[`panda_tune_weights.py`](https://github.com/upatras-lar/ssqp/blob/main/examples/sensitivity/trajgen/panda_tune_weights.py).

## The problem

```python title="examples/sensitivity/trajgen/panda_via_point.py"
--8<-- "examples/sensitivity/trajgen/panda_via_point.py:model"
```

The motion lasts one second ($H = 100$ stages at $dt = 0.01\text{s}$), in `InverseDynamics`
[solver mode](../concepts/model.md#solver-mode), so the controls are joint accelerations. The joint velocity and
control costs keep the motion smooth, the target cost pulls the end effector to the target at the last stage, and the
via point cost pulls it toward the via point at stage $H/2$. All of these are soft, so at the solution each one gives
way a little to the others: the end effector stops short of the via point, on the side of the straight path to the
target.

`via_cost` is the cost the example tunes. Like every predefined cost, it has a parameter vector
$\boldsymbol{\theta}$, read with `parameters()` and set with `update_parameters`. For
`FrameSquaredTranslationErrorCost` it holds the weight of each axis first and then the desired translation, so the
reference is `theta[3:]`.

## The loss

```python title="examples/sensitivity/trajgen/panda_via_point.py"
--8<-- "examples/sensitivity/trajgen/panda_via_point.py:goal"
```

The loss is built from stage costs, like the problem. A translation cost with unit weight on the via point, at the via
point's stage, gives half the squared distance between the end effector and the via point. It is a separate cost from
`via_cost`, and the loss is frozen, so it holds a copy of it: when the example moves the reference of `via_cost`, the
loss stays on the via point. A loss that shared `via_cost` would move along with its reference, and measure the wrong
thing.

## Gradient of the loss

```python title="examples/sensitivity/trajgen/panda_via_point.py"
--8<-- "examples/sensitivity/trajgen/panda_via_point.py:evaluate"
```

`evaluate` is what the gradient descent calls. It sets the reference, solves the problem from scratch, and returns the
loss, along with its gradient when asked. A solve that fails returns an infinite loss, which the line search rejects.

The gradient takes three calls after the solve:

1. `ssqp_sensitivity(solver)` and `update()` read the solve: they find the active constraint rows, build the KKT
   matrix of the solution and factor it. Here the only active rows are the lower joint limits of the two fingers,
   which hold the gripper closed.
2. `goal.seed(solver)` gives the gradient of the loss with respect to the states and controls, and `adjoint` solves the
   transposed KKT system with it.
3. `costGradient(adjoint, via_cost)` gives the gradient of the loss with respect to all the parameters of `via_cost`,
   of which the example keeps the reference.

The loss does not read the parameters of `via_cost` itself, so its own direct gradient is zero, and the gradient from
the sensitivity is the whole of it.

## Tuning

```python title="examples/sensitivity/trajgen/panda_via_point.py"
--8<-- "examples/sensitivity/trajgen/panda_via_point.py:tune"
```

The reference starts on the via point. `descend`, from the examples'
[`tuning.py`](https://github.com/upatras-lar/ssqp/blob/main/examples/sensitivity/trajgen/tuning.py), moves it along the
negative gradient by a fixed distance, here 5 cm to start with, and halves the distance until the loss decreases
enough. After each accepted step it doubles the distance again. Run it from `examples/sensitivity/trajgen/`, with the
environment set up as described in [Running the Python examples](../examples.md#running-the-python-examples):

```bash
python panda_via_point.py
```

Each line shows the distance to the via point, the reference and the size of the gradient:

```
  0  distance   57.46 mm  reference [0.5 0.  0.6]  |gradient| 4.19e-02
  1  distance   21.04 mm  reference [0.5003 0.0111 0.6488]  |gradient| 1.47e-02
  2  distance   16.46 mm  reference [0.5015 0.0228 0.6973]  |gradient| 1.17e-02
  3  distance    3.52 mm  reference [0.5083 0.0169 0.674 ]  |gradient| 1.62e-03
  ...
 11  distance    0.11 mm  reference [0.518  0.0175 0.6777]  |gradient| 6.54e-05
  ...
 20  distance    0.00 mm  reference [0.5177 0.0176 0.6778]  |gradient| 3.25e-07
Solver state: SolverState.Success
Via point: [0.5 0.  0.6]
Reference: [0.5177 0.0176 0.6778]
```

The miss drops from 57 mm to a tenth of a millimeter in 11 steps, and the whole run takes a few seconds. The tuned
reference sits about 8 cm above the via point and a little to the side: the via point cost pulls the end effector only
part of the way to its reference, so the reference has to overshoot for the end effector to land on the via point.

The script writes the trajectories before and after tuning to `examples/trajgen/data/panda_via_point_initial.json` and
`panda_via_point.json`, to be shown with the
[visualizer](https://github.com/upatras-lar/ssqp/tree/main/examples/trajgen/visualizer).

## Checking the gradient

The gradient here is approximate. The frame translation costs give the sensitivity Gauss-Newton curvature, which is
exact only where the end effector is on its reference (see [Accuracy](../concepts/sensitivity.md#accuracy) in
Sensitivity). `--check` compares the first gradient with central differences over re-solves:

```
               parameter    sensitivity    finite diff
             reference x  -2.825469e-04  -8.456599e-04
             reference y  -9.272919e-03  -9.159489e-03
             reference z  -4.081919e-02  -4.131305e-02
```

The y and z entries are within about 1%, while the small x entry is off by a factor of three. The gradient still points
downhill, and the descent converges to the right reference anyway: when the arm passes through the via point, the loss
and its seed are zero, so the gradient vanishes there whatever its error elsewhere. A loss that cannot reach zero has
no such guarantee, and the gradient check is the first thing to run when adapting these examples to another problem.

## Tuning weights instead

`panda_tune_weights.py` runs the same loop on weights. The Panda reaches for a target with a running and a final cost
on the distance to it and a cost on the joint velocities, and the loss asks for the arm to end on the target with
little joint motion, which is not one of the problem's own costs.

```python title="examples/sensitivity/trajgen/panda_tune_weights.py"
--8<-- "examples/sensitivity/trajgen/panda_tune_weights.py:tuned"
```

```python title="examples/sensitivity/trajgen/panda_tune_weights.py"
--8<-- "examples/sensitivity/trajgen/panda_tune_weights.py:evaluate"
```

Each tuned weight is the logarithm of a weight shared by all the entries of a cost, which keeps it positive and lets it
move across orders of magnitude. Since every entry $w_i$ equals $e^{\log w}$, the gradient with respect to
$\log w$ is $\sum_i w_i \, \partial\Phi/\partial w_i$, the dot product in `evaluate`. The control weight stays fixed,
since scaling every weight by the same factor gives the same solution.

The tuning brings the final distance from 274 mm down to 80 mm, at the cost of more joint motion, as the loss weighs
them. Most of the gain comes in the first three steps. After that the tracking and velocity weights trade off against
each other in a narrow valley of the loss, and plain gradient descent zigzags across it, so progress is slow.

## Things to try

* Move the via point with `-v X Y Z` farther from the straight path to the target, and see how far the reference has
  to overshoot.
* Lower `VIA_WGT`. A weaker via point cost pulls less, so its reference has to move much farther, and with a weight
  of a few units the descent carries it meters away.
* Tune the weight of the via point cost along with its reference, with the logarithm of `theta[:3]` as in
  `panda_tune_weights.py`.
* Run [`pendubot_recover_weights.py`](https://github.com/upatras-lar/ssqp/blob/main/examples/sensitivity/trajgen/pendubot_recover_weights.py),
  which recovers the weights of a swing-up from a demonstration. Its torque limits are active over much of the swing,
  so `--check` shows a much larger gradient error than here.
