# Sensitivity

`ssqpy.solvers.sensitivity` (`ssqp::solvers::sensitivity` in C++) differentiates the solution of an SSQP solve. Given a
scalar loss $\Phi$ on the solution, it gives the gradient of $\Phi$ with respect to the initial state
$\boldsymbol{x}_0$ and to the parameters of any cost, such as its weights or its reference. The costs of a problem can
then be tuned by gradient descent, one solve per step, for a goal that is not one of the problem's own costs.

```python
from ssqpy.solvers.sensitivity import loss, ssqp_sensitivity

# A model with a running cost track_cost, finalized

# The loss, made of stage costs like the problem: the final distance to the target
goal = loss(model, frozen=True)
goal.addCost(H, ssqpy.model.costs.FrameSquaredTranslationErrorCost(model, "panda_ee", target, 1.0))

solver = ssqpy.solvers.ssqp(model, tolerance=1e-4)
state, x, u = solver.solve()

sensitivity = ssqp_sensitivity(solver)

# The loss and its gradient with respect to the parameters of the costs, in one call
value, grad_track = goal.gradient(sensitivity, [track_cost])

# The same steps one by one, which also give the gradient with respect to x0
adjoint = sensitivity.adjoint(goal.seed(solver))
grad_x0 = sensitivity.initialStateGradient(adjoint) + goal.directInitialStateGradient(solver)
```

`update` reads the solver's last solve, and must be called after every solve before the gradients are taken.
`gradient` calls it first, unless `update=False`, which reuses a sensitivity that has already read the solve, for
example for a second loss. It stacks the gradients of the costs in their order, each with `parameter_diff_size()`
entries, and adds the loss's own gradient (see [Losses](#losses)) unless `direct=False`. In C++, the same methods
write their results to output arguments, and `ssqp_sensitivity::Params` holds the keyword arguments of the Python
constructor.

## Formulation

At a solution of the [OCP](solver.md#formulation), with multipliers $\boldsymbol{\lambda}$ of the dynamics and
$\boldsymbol{\mu}$ of the constraints, the gradient of the Lagrangian

$$
\mathcal{L} = \sum_{k=0}^{H-1} \ell_k(\boldsymbol{x}_k, \boldsymbol{u}_k) + \ell_H(\boldsymbol{x}_H)
+ \sum_{k=0}^{H-1} \boldsymbol{\lambda}_k^\top \left( \boldsymbol{f}_k(\boldsymbol{x}_k, \boldsymbol{u}_k) \ominus \boldsymbol{x}_{k+1} \right)
- \sum_{k=0}^{H} \boldsymbol{\mu}_k^\top \boldsymbol{c}_k
$$

is zero, the dynamics hold, and every constraint row either sits at a bound or has a zero multiplier. Keeping only the
active rows $\mathcal{A}$, the rows at a bound with a nonzero multiplier, these conditions form a system of equations

$$
\boldsymbol{F}(\boldsymbol{y}, \boldsymbol{\theta}) =
\begin{bmatrix}
    \nabla_{\boldsymbol{x}_k} \mathcal{L} \\
    \nabla_{\boldsymbol{u}_k} \mathcal{L} \\
    \boldsymbol{f}_k(\boldsymbol{x}_k, \boldsymbol{u}_k) \ominus \boldsymbol{x}_{k+1} \\
    \boldsymbol{c}_\mathcal{A}(\boldsymbol{x}, \boldsymbol{u}) - \boldsymbol{b}_\mathcal{A}
\end{bmatrix} = \boldsymbol{0}
$$

in the unknowns $\boldsymbol{y} = (\boldsymbol{x}_{1:H}, \boldsymbol{u}_{0:H-1}, \boldsymbol{\lambda}, \boldsymbol{\mu}_\mathcal{A})$,
where $\boldsymbol{b}_\mathcal{A}$ are the bounds the active rows sit at and $\boldsymbol{\theta}$ are the parameters:
$\boldsymbol{x}_0$ and the parameters of the costs. As long as the active set stays the same, the solution moves with
$\boldsymbol{\theta}$ so that $\boldsymbol{F}$ stays zero, and by the implicit function theorem

$$
\boldsymbol{K} \frac{d\boldsymbol{y}}{d\boldsymbol{\theta}} = -\frac{\partial \boldsymbol{F}}{\partial \boldsymbol{\theta}},
\qquad \boldsymbol{K} = \frac{\partial \boldsymbol{F}}{\partial \boldsymbol{y}}
$$

$\boldsymbol{K}$ is the KKT matrix of the solution. It is made of the same blocks as the
[solver's QP](solver.md#formulation): the Hessians of the Lagrangian $\boldsymbol{Q}_k$, the dynamics Jacobians
$\boldsymbol{A}_k, \boldsymbol{B}_k$ and the active rows of the constraint Jacobians $\boldsymbol{D}_k, \boldsymbol{E}_k$.
The constraint Jacobians enter the stationarity rows negated, following the sign of the multipliers in
$\mathcal{L}$, so $\boldsymbol{K}$ is not symmetric.

Rather than solving for $d\boldsymbol{y}/d\boldsymbol{\theta}$, which takes one solve per parameter, the sensitivity
solves once for the adjoint $\boldsymbol{a}$ of the loss, and gets the gradient with respect to every parameter from it:

$$
\boldsymbol{K}^\top \boldsymbol{a} = \nabla_{\boldsymbol{y}} \Phi, \qquad
\frac{d\Phi}{d\boldsymbol{\theta}} = \frac{\partial \Phi}{\partial \boldsymbol{\theta}} - \boldsymbol{a}^\top \frac{\partial \boldsymbol{F}}{\partial \boldsymbol{\theta}}
$$

$\nabla_{\boldsymbol{y}} \Phi$ is the seed, which `adjoint` takes. The second term comes from the sensitivity, and the
first from the loss itself, so the two are added by the caller. The initial state only enters the conditions of stage 0,
and `initialStateGradient` returns

$$
-\left( \boldsymbol{Q}^{xu}_0 \boldsymbol{a}^u_0 + \boldsymbol{A}_0^\top \boldsymbol{a}^\lambda_0 + \boldsymbol{D}_0^\top \boldsymbol{a}^\mu_0 \right)
$$

The parameters of a cost $\ell$ enter the stationarity rows of the stages it sits on, and `costGradient` returns

$$
-\sum_k \nabla_{\boldsymbol{\theta}} \left( \boldsymbol{a}^{x\top}_k \nabla_{\boldsymbol{x}} \ell_k + \boldsymbol{a}^{u\top}_k \nabla_{\boldsymbol{u}} \ell_k \right)
$$

where the sum runs over every stage the cost object sits on, since they all share its parameters. Both gradients are with respect to
tangent perturbations, so the gradient for $\boldsymbol{x}_0$ has the size of the tangent state.

## Active set

A constraint row is active when it is within `active_distance_tolerance` of one of its bounds (by default the solver's
`constraint_tolerance`) and its multiplier is larger than `active_multiplier_tolerance` in magnitude. As in the
solver, a positive multiplier holds a row at its lower bound and a negative one at its upper bound. Equality rows are
always active, and the state-only rows of stage 0 never are, since $\boldsymbol{x}_0$ fixes them. Duplicate box rows that
bound the same entry on the same side are merged into the first of them, with the sum of their multipliers, since
duplicate rows would make $\boldsymbol{K}$ singular.

`activeRows(k)` lists the active rows of stage `k`, with the bound each one is at and its multiplier, and
`flaggedRows()` lists the rows that break the KKT conditions:

* `Violated`: past one of its bounds by more than the distance tolerance
* `FarFromBound`: has a multiplier, but is at neither bound
* `WrongSign`: is at a bound, but its multiplier's sign points at the other one

Flagged rows mean that the returned guess is not a clean KKT point, so the gradients are less reliable. `update` raises
if $\boldsymbol{K}$ is singular, for instance when two general constraint rows are duplicates of each other.

## Losses

A `loss` is a sum of stage costs on the solution, built like the costs of a model with `addCost(k, cost)` and
`addRunningCost(cost)`. At the solution a solver returned, it gives its `value`, the `seed` for `adjoint`, and its own
gradients `directInitialStateGradient` and `directCostGradient`, which add to those of the sensitivity. `gradient`
puts these together for the parameters of a list of costs, and returns the value with them.

A frozen loss holds copies of the costs it is given, so later changes to those costs do not reach it. A loss that is
not frozen holds the costs themselves, so it changes along with any cost it shares with the model. Tuning usually wants
a frozen loss: a loss on the distance to a via point should stay on the via point while the reference of the problem's
via point cost moves. The direct cost gradient of a frozen loss is zero for the model's costs, since it only holds
copies of them.

!!! note
    A loss made of the problem's own costs is of little use for tuning. Lowering every weight lowers the problem's
    cost, so its gradient points toward zero weights. The loss should measure the goal, and the problem's costs are
    the means to reach it.

A seed can also be filled by hand. `KKTVector(model)` is a zero vector with the blocks `x`, `u`, `lambda_` and `mu`,
each a `FlatVec` over the stages of the solver's guess, written through the views `stage(k)` returns. The `x` blocks are
with respect to tangent perturbations of the states, so the gradient $\boldsymbol{g}$ of a loss on the coefficients of
the configuration enters as $\boldsymbol{J}^\top \boldsymbol{g}$, with $\boldsymbol{J}$ from
`Model::integrateCoeffWiseJacobian`. The `lambda_` and `mu` blocks are with respect to the multipliers, in the solver's
signs. Entries that are not unknowns are ignored in a seed: `x` at stage 0, `lambda_` at the last stage and `mu` at the
inactive rows. A loss that reads $\boldsymbol{x}_0$ adds its gradient to the result of `initialStateGradient` instead.

## Cost parameters

The parameters $\boldsymbol{\theta}$ of a cost are read with `parameters()` and set with
`update_parameters(theta)`. The predefined costs hold their weight first, then their reference when they have one, as
listed on each cost in the [C++ API reference](../cpp-reference/ssqp/model/stagewise/predefined/costs.md), and all of
them have analytic parameter gradients. References that lie on a manifold, such as rotations, have a tangent of `parameter_diff_size()` entries,
which is the size of their gradients, and `parameter_right_plus(theta, dtheta)` applies a tangent step to them. The
tangent of a pose reference is a step of $SE(3)$ applied on the right, so the translation part of its gradient is in
the frame of the desired pose, not in world coordinates, unlike that of a translation reference.

A [custom cost](costs-constraints-dynamics.md) has no parameters by default. To give it some, override
`parameter_size`, `parameters` and `update_parameters`, and for parameters on a manifold `parameter_diff_size` and
`parameter_right_plus` too. Its parameter gradients then default to central differences with a step of
`parameter_step`, and can be overridden with analytic ones: `parameter_gradient_product`, which `costGradient` uses,
and `parameter_gradient`, which the direct gradients of a loss use. A frozen loss copies a cost written in Python with
its `clone()` method if it has one, and with `copy.deepcopy` otherwise.

When tuning weights, two choices help. Tuning the logarithm of a weight keeps it positive and lets it move across
orders of magnitude, and the gradient with respect to $\log w$ is $w$ times the gradient with respect to $w$. Scaling
every weight of a problem by the same factor gives the same solution, so one weight should stay fixed.

## MPC

`MPC.solver()` gives the `ssqp` solver an [MPC](mpc.md) helper steps with. It is the same object for the lifetime of
the helper, so one sensitivity of it reads every step:

```python
mpc = ssqpy.solvers.MPC(model, sqp_iters=5)
sensitivity = ssqp_sensitivity(mpc.solver())

while running:
    x, u = mpc.step(read_state_from_system())
    value, grad_track = goal.gradient(sensitivity, [track_cost])
```

`update`, which `gradient` calls, must run after each step and before the next one, which overwrites the solver's
state. It assembles and
factors $\boldsymbol{K}$, which allocates and can take about as long as a step, so it adds to the time budget of a
control loop. The iteration budget of MPC usually stops a step before it converges, with `MaxIterReached`, so the
gradients are those of a point near the solution (see [Convergence](#convergence)), and more `sqp_iters` make them more
accurate. A step that reaches its iteration budget with `skip_last_termination_check` set cannot be read.

MPC often moves the references of costs between steps. A frozen loss keeps the copies it made when its costs were
added, so a loss that should follow the moving references is either built again for each step, or not frozen.

## Accuracy

The gradients are exact derivatives of the solution only under the conditions below.

### Convergence

The formulation assumes that the returned guess satisfies the KKT conditions. `update` returns the state of the solve,
and the gradients of a solve that did not reach `Success` are those of a point that is not a solution. A tighter solver
`tolerance` gives more accurate gradients. `update` raises if there was no solve, or if the returned guess was never
checked, which happens when the solver reaches `max_iter` with `skip_last_termination_check` set.

### Curvature

$\boldsymbol{K}$ holds the Hessians of the Lagrangian $\boldsymbol{Q}_k$, built like those of the solver's QP from the
curvature the model provides: the cost Hessians and the `hessprod_*` terms of the dynamics and the constraints. The
model's own dynamics provide no curvature in any solver mode, the predefined constraints provide none, and the
predefined frame costs provide Gauss-Newton Hessians, which drop the second derivatives of their residuals. The
parameter gradients of manifold references, in the rotation, pose and configuration costs, are Gauss-Newton as well.

With these blocks, the gradients are the exact sensitivity of the solver's final QP rather than of the problem itself.
The two agree where the dropped terms vanish:

* In `InverseDynamics` mode the dynamics are an integrator, which has no curvature for fixed-base robots. In
  `ForwardDynamics` mode the missing curvature of the dynamics can change even the sign of a gradient.
* Quadratic costs on the joints and controls are exact. Frame costs are exact only where the frame is on its reference.
* Each active constraint row adds an error that grows with its multiplier, such as torque limits that are active over
  much of the trajectory.

Custom dynamics and constraints that implement `hessprod_*` give $\boldsymbol{K}$ their curvature. To see how large the
error is for a problem, compare a gradient with central differences over re-solves.

### Changes of the active set

The gradients are derivatives for the active set of the solution. Where a change of the parameters makes a row reach or
leave its bound, the solution, and with it the loss, has a kink, and the gradient only holds on one side of it. Rows
that sit on a bound with a multiplier near zero are about to change, and a problem with many active rows, like a
swing-up against its torque limits, can switch some of them under any change of the parameters.

## Limitations

* The parameters are those of the costs and the initial state. Parameters of the dynamics and the constraints are not
  supported.
* The gradients are computed in reverse mode: one adjoint per loss gives the gradient with respect to every parameter.

## Examples

[`examples/sensitivity`](https://github.com/upatras-lar/ssqp/tree/main/examples/sensitivity) tunes the costs of
trajectory generation problems by gradient descent: the weights of a pendubot swing-up recovered from a demonstration,
the weights of a Panda reach tuned for a goal outside the problem, and the reference of a via point cost moved until
the Panda passes through the via point. It also tunes the weights of a pendubot [MPC](#mpc) and the references of a Panda MPC
in MuJoCo while they run, with a gradient step on a loss over the plan after every step.
[Panda Via Point (Sensitivity)](../examples/panda-via-point-sensitivity.md) walks through the via point step by step, and
[Panda Reference Tuning (MPC)](../examples/panda-reference-tuning-mpc.md) the Panda MPC.
