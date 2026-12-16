# Trajectory generation examples

These examples use SSQP to generate trajectories offline, as optimal control problems (OCPs) solved from scratch. Each one defines a model, costs and constraints over a finite horizon, often with next to no initialization beyond the starting state, and lets the solver find the whole trajectory. Nothing here runs against a simulator or a real system. The result is written to a JSON file, which can be visualized with the [`visualizer`](visualizer) example or loaded for analysis.

There are two sets of examples, covering the same library from two sides:

- The **Python** examples use the `ssqpy` bindings, and most of them take their behavior from command line parameters.
- The **C++** examples use the library directly, and show how to define custom dynamics, costs and constraints in C++.

## Running the examples

### Python

Make sure the SSQP Python extension is built and the environment is set up, as described in the [examples README](../README.md):

```
source ../setup_env.sh
```

Run each script from its own directory, since asset paths are relative:

```
cd python/go2
python go2_gaits.py --gait trot
```

All the scripts that take parameters use `argparse`, so `--help` lists them. Every script that writes a trajectory takes `-o`/`--output`, which defaults to a file in `data`.

### C++

The C++ examples are only built when the library is configured with examples enabled, from the repository root:

```
cmake -S . -B build -DBUILD_EXAMPLES=ON
cmake --build build
```

Each example becomes an executable under `build/bin`, in the same subfolder as its source, which should be run from the repository root since asset and output paths are relative to it:

```
./build/bin/urdf/panda/panda_circle
```

A few of the C++ examples have a constant marked `@script-parameter` near the top (such as which move to perform), which can be changed in the source before building.

### Output

Every example prints the final solver state to the terminal, such as `Success`, when it finishes. The analytical examples, which have no robot to visualize, also print the full state and control trajectories.

Trajectories are written to `data/*.json`. This folder is not tracked by git. Visualize a result with the [`visualizer`](visualizer), giving it the URDF of the model and the JSON file:

```
python visualize.py --urdf-path ../../assets/urdf/go2/go2.urdf --input ../data/go2_jump.json
```

## Directory structure

```
trajgen/
├── python/
│   ├── di.py                    Double integrator with custom dynamics
│   ├── ball_joint.py            Ball joint
│   ├── a1_jump.py               A1 jump
│   ├── double_pendulum/         Pendubot and acrobot
│   ├── panda/                   Panda circle, obstacle and look at
│   ├── go2/                     Go2 (standing, jumps, gaits, ...)
│   │   └── utils/               Helper for building quadruped gaits
│   ├── g1/                      G1 humanoid
│   ├── talos/                   Talos humanoid
│   ├── tron2/                   Tron2 biped
│   └── drone/                   Quadrotor and aerial manipulator
├── c++/
│   ├── analytical/              Models with hand-written dynamics
│   └── urdf/                    Models loaded from URDF files
└── data/                        Generated trajectories (not tracked)
```

The scripts use the robot models in [`../assets`](../assets), either through SSQP's built in presets (`Preset.Go2`, `Preset.Panda`, and so on), or by loading an URDF or MJCF file. The Go2 scripts that use a single rigid body model, and the ones built on the kinematic planner, also use the models in [`../models`](../models).

## Python examples

### Simple systems

#### `python/di.py`

A double integrator, defined by custom dynamics written in Python (the `StageDynamics` interface), with a custom cost. It is the smallest example of defining a model without any robot description, and is the one used in the quickstart.

#### `python/ball_joint.py`

A ball joint, loaded from an MJCF file, driven to a target orientation. It shows a state living on a manifold, where the configuration is a quaternion.

| Parameter | Description |
|---|---|
| `-o`, `--output` | Output JSON file |

### Double pendulum

Both examples move a double pendulum to the upright position and keep it there, using costs that are only active for the last part of the horizon, and a terminal cost.

#### `python/double_pendulum/pendubot.py`

The pendubot, with only the shoulder joint actuated. The model has continuous joints, so the configuration holds the cosine and sine of each angle.

| Parameter | Description |
|---|---|
| `-o`, `--output` | Output JSON file |

#### `python/double_pendulum/acrobot.py`

The acrobot, with only the elbow joint actuated, using the double pendulum preset.

| Parameter | Description |
|---|---|
| `-a`, `--target-angle` | The angle of the shoulder joint to move to and remain at, in radians (default pi, upright) |
| `-o`, `--output` | Output JSON file |

### Panda

#### `python/panda/panda_circle.py`

The Panda's end effector traces a circle in the yz-plane, pointing down. Optionally, a box constraint keeps it inside a square inscribed in the circle. After solving, it can plot the end effector's error and trajectory.

| Parameter | Description |
|---|---|
| `-p`, `--plot` | Plot the tracking error and the trajectory (default on) |
| `-c`, `--constrain` | Add the box constraint (default on) |
| `-o`, `--output` | Output JSON file |

#### `python/panda/panda_obstacle.py`

The end effector moves from its starting position to a target, while a bound on the end effector's height, applied to the middle of the trajectory, acts as the obstacle.

| Parameter | Description |
|---|---|
| `-t`, `--target` | The target end effector position (default 0.3 0.3 0.1) |
| `--min-height` | Height the end effector may not go under in the middle of the trajectory (default 0.4) |
| `-o`, `--output` | Output JSON file |

#### `python/panda/panda_look_at.py`

The Panda's end effector keeps pointing at a target moving on a circle on the table in front of it, like a camera following an object, while a light cost keeps it near where it starts. A cost on the target's offset across the end effector's x and y axes, expressed in the end effector's own (`Local`) axes, has its minimum where the target lies on the end effector's z axis, so the solver turns the end effector towards the target instead of moving it there. A bound around the target, in the same axes, keeps it between 0.2 and 0.8 m ahead. With `--reference-frame world`, the cost and the bound are expressed in the world axes instead, and the end effector moves over the target, staying above it, without pointing at it. After solving, it prints the angle between the end effector's z axis and the direction to the target, and can plot it.

It writes the target's position at each stage to its own file, which `visualize.py` draws with `--target`. From the `visualizer` directory:

```bash
python visualize.py -u ../../assets/urdf/panda/panda.urdf -i ../data/panda_look_at.json \
    --target ../data/panda_look_at_target.json
```

| Parameter | Description |
|---|---|
| `-r`, `--reference-frame` | Axes of the pointing cost and the distance bound, `local` or `world` (default `local`) |
| `-p`, `--plot` | Plot the pointing error (default on) |
| `-o`, `--output` | Output JSON file |
| `-t`, `--target-output` | Output JSON file with the target's position at each stage |
| `-q`, `--qp-solver` | QP solver used at each SSQP iteration, `admm`, `hpipm` or `piqp` (default `hpipm`) |

### A1

#### `python/a1_jump.py`

A jump with the A1 quadruped. Contact constraints are added to all four feet for a number of steps at the start and at the end of the horizon, with no contacts in between.

| Parameter | Description |
|---|---|
| `--steps-before` | Steps with contacts at the start of the horizon (default 60) |
| `--steps-after` | Steps with contacts at the end of the horizon (default 50) |
| `-o`, `--output` | Output JSON file |

### Go2

All of these use the Go2 preset, with the reduced inverse dynamics formulation and contact constraints on the feet, unless noted.

#### `python/go2/go2_standing.py`

The Go2 stands in place, optionally on a slope that rises along the x axis.

| Parameter | Description |
|---|---|
| `-s`, `--slope` | Terrain slope along the x axis, rise over run (default 0, flat ground) |
| `-o`, `--output` | Output JSON file |

#### `python/go2/go2_handstand.py`

The Go2 balances upside down on its front left leg, with the center of mass directly above the foot.

| Parameter | Description |
|---|---|
| `-o`, `--output` | Output JSON file |

#### `python/go2/go2_jump.py`

A simple jump. The robot is in the air between two steps, where the contact constraints are left out. This is the example walked through in the documentation.

| Parameter | Description |
|---|---|
| `--start-step` | Step at which the robot leaves the ground (default 60) |
| `--end-step` | Step at which the robot lands (default 90) |
| `-o`, `--output` | Output JSON file |

#### `python/go2/go2_multi_jump.py`

A sequence of jumps, with a chosen set of feet to land on in between.

| Parameter | Description |
|---|---|
| `-j`, `--jump-steps` | The step ranges the robot is in the air for, as `START:END` pairs (default `50:70 100:120 150:180 210:240 270:300`) |
| `-l`, `--land-seq` | The feet to land on between consecutive jumps, one for each gap: `B` (back), `F` (front), `L` (left), `R` (right), or a single foot `FL`, `FR`, `RL`, `RR` (default `B R L F`) |
| `-o`, `--output` | Output JSON file |

#### `python/go2/go2_frog.py`

A series of jumps that moves the robot forward, with the final position fixed as a constraint.

| Parameter | Description |
|---|---|
| `-d`, `--distance` | Distance to travel along the x axis (default 2.0) |
| `-o`, `--output` | Output JSON file |

#### `python/go2/go2_frontflip.py`

A forward flip, turning once about the pitch axis and landing back on all four feet. By default the rear feet leave the ground first, so the robot tips forward over its front feet before it pushes off, and less of the turn is left for the air. The first pair of feet leaves at a fixed step and the other pair follows after the rear lead. The robot is then in the air for 0.5 s, and the rear feet land first, followed by the front feet. A bound on the base orientation around a reference, which turns at a constant rate from when the first feet leave the ground until the front feet land, makes the robot turn forward rather than backward. The initial guess follows the same reference on a ballistic arc. Bounds on the head, knees and base keep the body off the ground, and the trajectory ends standing still.

| Parameter | Description |
|---|---|
| `--rear-lead` | Steps the rear feet leave the ground before the front feet, negative for the front feet to leave first (default 10) |
| `-o`, `--output` | Output JSON file |

#### `python/go2/go2_gaits.py`

Gaits generated with the `GaitManager` helper, optionally on a slope that rises along the x axis, followed by a stretch of standing on all four feet.

| Parameter | Description |
|---|---|
| `-g`, `--gait` | `walk` (default), `amble`, `trot`, `pace`, `canter`, `gallop` or `rotatory-gallop` |
| `-c`, `--cycle-steps` | Steps per gait cycle (default depends on the gait) |
| `-f`, `--final-standing-steps` | Steps to stand on all four feet at the end (default 30) |
| `-s`, `--slope` | Terrain slope along the x axis, rise over run (default 0.2) |
| `-o`, `--output` | Output JSON file |

#### `python/go2/go2_stairs.py`

The Go2 walks up a staircase, which is defined as terrain.

| Parameter | Description |
|---|---|
| `-g`, `--gait` | `walk` (default), `amble` or `trot` |
| `-f`, `--final-standing-steps` | Steps to stand on all four feet at the end (default 40) |
| `-n`, `--num-steps` | Number of steps of the stairs (default 6) |
| `--step-height` | Height of each step (default 0.05) |
| `--step-length` | Length of each step along x (default 0.2) |
| `--step-x` | Position of the first step along x (default 0.2) |
| `--stand-height` | Standing height of the base above the terrain (default 0.3) |
| `-o`, `--output` | Output JSON file |

#### `python/go2/go2_circle.py`

The base traces a circle while all four feet stay on the ground.

| Parameter | Description |
|---|---|
| `-n`, `--circles` | Number of circles (default 1) |
| `-r`, `--radius` | Radius of the circle (default 0.15) |
| `-o`, `--output` | Output JSON file |

#### `python/go2/go2_srbd_walk.py` and `python/go2/go2_srbd_jump.py`

A walk and a jump using a single rigid body model, defined in Python in [`models/quadruped_srbd`](../models/quadruped_srbd), with the foot positions and the contact forces as the state and controls. The walk takes its references from the planner in [`models/quadruped_hlplanner`](../models/quadruped_hlplanner).

| Script | Parameter | Description |
|---|---|---|
| `go2_srbd_walk.py` | `-v`, `--velocity` | The commanded velocity, as forward, sideways and yaw (default 1 0 0) |
| `go2_srbd_jump.py` | `-t`, `--com-target` | The position of the center of mass to jump to (default 0.4 0 0.36) |
| both | `-o`, `--output` | Output JSON file |

### G1

#### `python/g1/g1_standing.py`

The G1 humanoid stands, with forces on its feet.

| Parameter | Description |
|---|---|
| `-o`, `--output` | Output JSON file |

#### `python/g1/g1_jump.py`

The G1 jumps in place.

| Parameter | Description |
|---|---|
| `--jump-start` | Step at which the robot leaves the ground (default 80) |
| `--jump-end` | Step at which the robot lands (default 120) |
| `-o`, `--output` | Output JSON file |

#### `python/g1/g1_walk.py`

The G1 walks forward, with alternating foot swings.

| Parameter | Description |
|---|---|
| `-d`, `--distance` | Distance to walk along the x axis (default 3.0) |
| `--foot-swing-steps` | Steps for each foot swing (default 25) |
| `--standing-steps` | Steps to stand for at the start and the end (default 15) |
| `-o`, `--output` | Output JSON file |

#### `python/g1/g1_pushups.py`

The 29 DoF G1 does push-ups from a plank, on the front corners of its feet and its flat palms, with the fingers forward. It loads [`g1_29dof_hands.urdf`](../assets/urdf/g1/g1_29dof_hands.urdf) instead of the preset, a copy of the G1 URDF with contact frames on the feet and palms; use it to visualize the result too. The palm contacts sit on the flat part of the palm, so the curled fingers dip slightly into the ground. In that copy the wrist pitch and yaw effort limits are raised so the wrists can bear the robot's weight, and the wrist yaw range is widened so the palms can lie flat while the forearms lean back in the plank. A cost on the torso height lowers and raises the body, while a configuration cost moves the robot between the plank and a bottom pose with the forearms upright and the elbows close to the body, keeping the legs and waist straight. A bound keeps the elbows from bending past straight. With `--two-limbs`, the robot pushes up on its left hand and right foot only, with the right hand resting on its back and the left leg raised behind. The hand moves in under the chest and the foot further out, so the body stays balanced over the line between them.

| Parameter | Description |
|---|---|
| `-n`, `--num-pushups` | Number of push-ups (default 2) |
| `-d`, `--depth` | How far the torso is lowered in each push-up (default 0.14) |
| `-p`, `--period` | Duration of each push-up, in seconds (default 1.6) |
| `-t`, `--two-limbs` | Push up on the left hand and right foot only |
| `-o`, `--output` | Output JSON file |
| `-q`, `--qp-solver` | QP solver used at each SSQP iteration, `admm`, `hpipm` or `piqp` (default `hpipm`) |

### Talos

#### `python/talos/talos_stand_1foot.py`

The Talos humanoid balances on one foot. Since its feet are flat, forces are applied at four points around each foot. This one is slow, taking a few minutes to converge.

| Parameter | Description |
|---|---|
| `-o`, `--output` | Output JSON file |

#### `python/talos/talos_jump.py`

An in-place jump with Talos.

| Parameter | Description |
|---|---|
| `--steps-before` | Steps before the jump (default 45) |
| `--steps-after` | Steps after the jump (default 45) |
| `-o`, `--output` | Output JSON file |

#### `python/talos/talos_walk.py`

Talos walks forward, and stands upright at the end.

| Parameter | Description |
|---|---|
| `-d`, `--distance` | Distance to walk along the x axis (default 2.0) |
| `--foot-swing-steps` | Steps for each foot swing (default 40) |
| `--final-standing-steps` | Steps to stand upright for at the end (default 20) |
| `-o`, `--output` | Output JSON file |

### Tron2

#### `python/tron2/tron2_walk.py`

The LimX Tron2, in its legged (sole foot) configuration, walks forward, with alternating foot swings. It loads its URDF, which has contact frames added at the corners of the soles. The legs have no ankle roll joints, so a flat foot cannot be placed under the body, and bounds keep the inner edges of the soles in a band on each side of the x axis, which stops the feet from crossing over or swinging out wide.

| Parameter | Description |
|---|---|
| `-d`, `--distance` | Distance to walk along the x axis (default 4.0) |
| `--foot-swing-steps` | Steps for each foot swing (default 15) |
| `--standing-steps` | Steps to stand for at the start and the end (default 15) |
| `-o`, `--output` | Output JSON file |
| `-q`, `--qp-solver` | QP solver used at each SSQP iteration, `admm`, `hpipm` or `piqp` (default `hpipm`) |

### Drones

These examples use a drone preset and add a thrust on each of its four rotors, bounded below by zero, with a reaction torque about the rotor axis signed by its spin direction. They run in any of the three dynamics modes, and `hpipm` and `piqp` converge in all three, except for the spin, which stops at the iteration limit in forward dynamics. With `admm`, the inverse dynamics mode can stop at the iteration limit, and the spin stops there in every mode.

#### `python/drone/quadrotor_flight.py`

The quadrotor flies from hover at the origin to a target point and stops there level. It can only push along its rotor axes, so it tilts to move sideways.

| Parameter | Description |
|---|---|
| `-t`, `--target` | The point to fly to (default 1.0 0.5 0.5) |
| `-m`, `--solver-mode` | `forward`, `inverse` or `reduced` inverse dynamics (default `reduced`) |
| `-o`, `--output` | Output JSON file |
| `-q`, `--qp-solver` | QP solver used at each SSQP iteration, `admm`, `hpipm` or `piqp` (default `piqp`) |

#### `python/drone/aerial_manipulator_reach.py`

A quadrotor carrying a 6-DOF arm flies to a hover point and reaches a target ahead of it with the end effector. The arm stretches out and the rotors balance its weight off the center.

| Parameter | Description |
|---|---|
| `-b`, `--base-target` | The point to hover at (default 0.5 0.0 0.8) |
| `-e`, `--ee-target` | The point to reach with the end effector (default 0.9 0.0 0.6) |
| `-m`, `--solver-mode` | `forward`, `inverse` or `reduced` inverse dynamics (default `reduced`) |
| `-o`, `--output` | Output JSON file |
| `-q`, `--qp-solver` | QP solver used at each SSQP iteration, `admm`, `hpipm` or `piqp` (default `piqp`) |

#### `python/drone/aerial_manipulator_spin.py`

The aerial manipulator starts hovering with its arm hanging down and has 3 s to move the end effector to a point. It then turns a full turn about the vertical axis over 12 s, while a constraint keeps the end effector on the point. The base's linear velocity is weighted about as much as the arm's motion, so the two share the reach: for a point above the drone, the base climbs part of the way and the arm bends up to cover the rest.

| Parameter | Description |
|---|---|
| `-p`, `--point` | The point to hold the end effector on (default 0.5 0.0 0.6) |
| `-m`, `--solver-mode` | `forward`, `inverse` or `reduced` inverse dynamics (default `reduced`) |
| `-o`, `--output` | Output JSON file |
| `-q`, `--qp-solver` | QP solver used at each SSQP iteration, `admm`, `hpipm` or `piqp` (default `piqp`) |

## C++ examples

The C++ examples have no command line parameters. Their settings are constants at the top of the source file.

### Analytical models

These define the dynamics by hand, as classes deriving from `StageDynamics`, together with their own costs and constraints.

| Example | Description |
|---|---|
| `analytical/di.cpp` | A double integrator |
| `analytical/point_mass.cpp` | A 1D point mass driven to a target position, with control bounds and a terminal constraint, solved with the HPIPM QP solver |
| `analytical/pendulum.cpp` | A damped pendulum, with its dynamics, costs and their derivatives written out |

### Models from URDF files

These load the model from an URDF file in `assets`, with SSQP computing the dynamics.

| Example | Description |
|---|---|
| `urdf/pendulum.cpp` | The same damped pendulum as above, but loaded from an URDF |
| `urdf/double_pendulum.cpp` | A double pendulum with only one joint actuated, swung up using a custom cost defined with lambda functions (with a Gauss-Newton Hessian, which stays positive semidefinite) |
| `urdf/iiwa.cpp` | A KUKA iiwa arm performing one of four moves (a small move, a mid-range move, and elbow-up and elbow-down poses), solved with the HPIPM QP solver |
| `urdf/panda/panda_poses.cpp` | The Panda reaching one of five poses or sequences (a simple reach, a side sweep, an overhead lift, and two grasp motions) |
| `urdf/panda/panda_circle.cpp` | The Panda's end effector tracing a circle, with an optional box constraint inside it |
| `urdf/a1/a1_standing.cpp` | The A1 standing on four feet, or on two |
| `urdf/a1/a1_inplace.cpp` | The A1 raising its feet in place, in pairs |
| `urdf/a1/a1_walk.cpp` | The A1 walking. This one is slow, taking a few minutes, and ends with the loose success state |
| `urdf/a1/a1_jump.cpp` | The A1 jumping |
| `urdf/talos/talos_standing.cpp` | The Talos humanoid standing |

The A1 and Talos examples use contact constraints, and forces at the feet as part of the controls.
