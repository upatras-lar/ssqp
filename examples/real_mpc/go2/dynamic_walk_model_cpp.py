# The dynamic walk of dynamic_walk_model, with its controller in C++
# (cpp/walk_controller.cpp). The C++ controller follows the Python one step by
# step and reads its constants from dynamic_walk_model, but changes to the
# Python controller's logic have to be made to the C++ one as well. It needs
# ssqpy built with -DSSQP_BUILD_GO2_CONTROLLER=ON

import numpy as np
import ssqpy

import dynamic_walk_model as dwm


def _require_go2():
    if not hasattr(ssqpy, "go2"):
        raise RuntimeError(
            "ssqpy was built without the go2 controller, rebuild it with "
            "-DSSQP_BUILD_GO2_CONTROLLER=ON"
        )


def create_edge_grid(resolution):
    """
    An edge grid (ssqpy.go2.EdgeGrid) to give create_controller as
    get_edge_distance, which the controller looks up without calling into
    Python. edge_grid.set(edges, x0, y0) takes the edge distances of a map
    whose first cell is centred at (x0, y0), and edge_grid.clear() leaves the
    edges out. Calling it with (x, y) gives the distance it looks up
    """
    _require_go2()
    return ssqpy.go2.EdgeGrid(resolution)


def create_controller(
    init_config,
    simulation=False,
    terrain=None,
    get_edge_distance=None,
    use_map=True,
):
    """
    The dynamic walk MPC of dynamic_walk_model.create_controller, with the
    controller run in C++ (ssqpy.go2.WalkController). It takes the same
    arguments and returns the same model, MPC and functions. The controller
    reads its constants from dynamic_walk_model when it is built
    """
    _require_go2()
    if terrain is None:
        terrain = ssqpy.model.terrain.HeightmapTerrain(np.zeros((2, 2)), 1.0)

    # The filter and the torques run alongside the solver, so they use their
    # own models
    model = dwm.build_go2_mpc_model(dwm.MPC_H)
    filter_model = dwm.build_go2_mpc_model(1)
    torque_model = dwm.build_go2_mpc_model(1)
    controller = ssqpy.go2.WalkController(
        dwm,
        model,
        filter_model,
        torque_model,
        np.asarray(init_config, dtype=float),
        simulation,
        terrain,
        get_edge_distance,
        use_map,
    )

    ssqp_params = ssqpy.solvers.ssqpParams()
    ssqp_params.tolerance = 1e-2
    ssqp_params.qp_solver_type = ssqpy.solvers.QPSolverType.HPIPM
    # The plan is used whether or not the last iteration converges, so the
    # termination check after it is skipped
    ssqp_params.skip_last_termination_check = True

    hpipm_params = ssqpy.solvers.hpipmParams()
    hpipm_params.tol_stat = 1e-4
    hpipm_params.tol_comp = 1e-4
    hpipm_params.tol_eq = 1e-4
    hpipm_params.tol_ineq = 1e-4
    hpipm_params.prediction_correction = True
    ssqp_params.hpipmParams = hpipm_params

    mpc = ssqpy.solvers.MPC(
        model,
        ssqp_params,
        sqp_iters=2,
        qp_iters=25,
        max_time=dwm.MAX_SOLVE_TIME,
    )

    def update_controller(
        v_cmd,
        dpad_x,
        dpad_y,
        orientation,
        jump,
        switch_gait,
        config,
        vel,
        contacts=None,
        forward_jump=False,
        dt=dwm.MPC_DT,
    ):
        return controller.update(
            np.asarray(v_cmd, dtype=float),
            dpad_x,
            dpad_y,
            np.asarray(orientation, dtype=float),
            bool(jump),
            bool(switch_gait),
            np.asarray(config, dtype=float),
            np.asarray(vel, dtype=float),
            contacts,
            bool(forward_jump),
            dt,
        )

    def compute_joint_torque_commands(commands, elapsed, config, vel):
        return controller.compute_joint_torque_commands(
            commands,
            elapsed,
            np.asarray(config, dtype=float),
            np.asarray(vel, dtype=float),
        )

    def update_state_estimator(config, vel, acc, t):
        return controller.update_state_estimator(
            np.asarray(config, dtype=float),
            np.asarray(vel, dtype=float),
            np.asarray(acc, dtype=float),
            t,
        )

    return (
        model,
        mpc,
        update_controller,
        controller.prepare_mpc_playback_plan,
        compute_joint_torque_commands,
        update_state_estimator,
        controller.flat_ground_height,
        controller.is_jump_active,
        controller.get_stance_foot_mask,
        controller.is_robot_lifted,
        controller.is_lift_pending,
        controller.is_robot_set_down,
    )
