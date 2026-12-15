#include "solvers/ssqp.hpp"
#include "sqp_step/filter.hpp"

#include "tracy/Tracy.hpp"

namespace ssqp
{
namespace solvers
{

namespace
{
auto to_compile_time(bool b)
{
    using T = std::integral_constant<bool, true>;
    using F = std::integral_constant<bool, false>;
    using V = std::variant<T, F>;
    return b ? V { T {} } : V { F {} };
}

// The numbers of a JSON array
VecX json_vector(const nlohmann::ordered_json &values)
{
    std::vector<double> v = values;
    return Eigen::Map<VecX>(v.data(), v.size());
}
}

std::pair<FlatVec, FlatVec> loadTrajectory(const std::string &filepath)
{
    using namespace nlohmann;

    std::ifstream in;
    in.open(filepath);
    if (!in)
    {
        throw std::runtime_error("SSQP trajectory file could not be opened");
    }

    const ordered_json j = json::parse(in);

    const ordered_json &properties = j["properties"];
    const ordered_json &stages     = properties["stages"];
    const ordered_json &stage_data = j["stage_data"];
    const uint          horizon    = properties["horizon"];

    uint x_size = 0;
    uint u_size = 0;

    std::vector<uint> x_stage_sizes(horizon + 1);
    std::vector<uint> u_stage_sizes(horizon);

    for (uint k = 0; k < horizon; ++k)
    {
        x_stage_sizes[k] = stages[k]["size"];
        u_stage_sizes[k] = stages[k]["control"];

        x_size += x_stage_sizes[k];
        u_size += u_stage_sizes[k];
    }

    x_stage_sizes[horizon]  = stages[horizon]["size"];
    x_size                 += x_stage_sizes[horizon];

    FlatVec x(x_size, x_stage_sizes);
    FlatVec u(u_size, u_stage_sizes);

    // The states of XML models with a floating base are split into the base
    // pose, the joint configuration and the velocities
    const bool split_state = properties.value("xml", false) &&
                             properties.value("floating_base", false);
    const uint nq = properties.value("nq", 0u);
    const uint nv = properties.value("nv", 0u);

    // States hold no velocities in kinematics
    const bool velocities = properties["solver_mode"] !=
                            model::DM_to_str.at(model::SolverMode::Kinematics);

    // Their first 6 controls act on the base in kinematics and inverse
    // dynamics
    const uint base =
      split_state && (properties["solver_mode"] ==
                        model::DM_to_str.at(model::SolverMode::Kinematics) ||
                      properties["solver_mode"] ==
                        model::DM_to_str.at(model::SolverMode::InverseDynamics))
        ? 6
        : 0;

    auto read_state = [&](const uint k)
    {
        const ordered_json &data = stage_data[k];

        if (!split_state)
        {
            x.stage(k) = json_vector(data["state"]);
            return;
        }

        x.stage(k).head(3)       = json_vector(data["position"]);
        x.stage(k).segment(3, 4) = json_vector(data["orientation"]);
        x.stage(k).segment(7, nq - 7) =
          json_vector(data["joint_configuration"]);

        if (velocities)
        {
            x.stage(k).segment(nq, 3) = json_vector(data["linear_velocity"]);
            x.stage(k).segment(nq + 3, 3) =
              json_vector(data["angular_velocity"]);
            x.stage(k).tail(nv - 6) = json_vector(data["joint_velocity"]);
        }
    };

    for (uint k = 0; k < horizon; ++k)
    {
        read_state(k);

        const ordered_json &data = stage_data[k];

        // Files without a kind of force have none of it
        const uint nf = stages[k].value("nforces", 0u);
        const uint nw = stages[k].value("nwrenches", 0u);
        const uint nt = stages[k].value("nthrusts", 0u);

        // Index of the first force in the controls
        const uint forces = u_stage_sizes[k] - 3 * nf - 6 * nw - nt;

        // Files that don't have the base controls leave them at zero
        u.stage(k).head(base).setZero();
        if (base > 0 && data.contains("base_control"))
        {
            u.stage(k).head(base) = json_vector(data["base_control"]);
        }

        u.stage(k).segment(base, forces - base) = json_vector(data["control"]);

        if (nf > 0)
        {
            u.stage(k).segment(forces, 3 * nf) = json_vector(data["forces"]);
        }

        if (nw > 0)
        {
            u.stage(k).segment(forces + 3 * nf, 6 * nw) =
              json_vector(data["wrenches"]);
        }

        if (nt > 0)
        {
            u.stage(k).tail(nt) = json_vector(data["thrusts"]);
        }
    }

    read_state(horizon);

    return { x, u };
}

ssqp::Params::Params(const std::string &filepath)
{
    using namespace nlohmann;

    std::ifstream in;
    in.open(filepath);
    if (!in)
    {
        throw std::runtime_error("SSQP parameter file could not be opened");
    }

    ordered_json j = json::parse(in);

    // Missing parameters keep their defaults
    max_iter  = j.value("max_iter", max_iter);
    max_time  = j.value("max_time", max_time);
    tolerance = j.value("tolerance", tolerance);
    constraint_tolerance =
      j.value("constraint_tolerance", constraint_tolerance);
    tolerance_final = j.value("tolerance_final", tolerance_final);
    tolerance_update_steps =
      j.value("tolerance_update_steps", tolerance_update_steps);

    loose_success = j.value("loose_success", loose_success);
    loose_success_tolerance =
      j.value("loose_success_tolerance", loose_success_tolerance);
    loose_success_stale_iters =
      j.value("loose_success_stale_iters", loose_success_stale_iters);

    if (j.value("line_search_method", "") == "merit")
    {
        line_search_method = LineSearchMethod::Merit;
    }
    else
    {
        line_search_method = LineSearchMethod::Filter;
    }

    filter_size = j.value("filter_size", filter_size);

    merit_mu_gamma    = j.value("merit_mu_gamma", merit_mu_gamma);
    merit_mu_c        = j.value("merit_mu_c", merit_mu_c);
    merit_armijo_beta = j.value("merit_armijo_beta", merit_armijo_beta);

    inv_alpha_scale_factor =
      j.value("inv_alpha_scale_factor", inv_alpha_scale_factor);
    min_alpha = j.value("min_alpha", min_alpha);

    accept_worse_update = j.value("accept_worse_update", accept_worse_update);
    skip_regularization = j.value("skip_regularization", skip_regularization);
    stop_on_qp_infeasibility =
      j.value("stop_on_qp_infeasibility", stop_on_qp_infeasibility);
    skip_last_termination_check =
      j.value("skip_last_termination_check", skip_last_termination_check);

    damping_init   = j.value("damping_init", damping_init);
    damping_min    = j.value("damping_min", damping_min);
    damping_max    = j.value("damping_max", damping_max);
    damping_factor = j.value("damping_factor", damping_factor);

    if (j.value("qp_solver_type", "") == "HPIPM")
    {
#ifdef WITH_HPIPM
        qp_solver_type = QPSolverType::HPIPM;
        if (j.contains("hpipm"))
        {
            hpipm_params = hpipm_qp::Params(j["hpipm"]);
        }
#else
        throw std::runtime_error("SSQP was not compiled with HPIPM support!");
#endif
    }
    else if (j.value("qp_solver_type", "") == "PIQP")
    {
#ifdef WITH_PIQP
        qp_solver_type = QPSolverType::PIQP;
        if (j.contains("piqp"))
        {
            piqp_params = piqp_qp::Params(j["piqp"]);
        }
#else
        throw std::runtime_error("SSQP was not compiled with PIQP support!");
#endif
    }
    else
    {
        qp_solver_type = QPSolverType::ADMM;
        if (j.contains("admm"))
        {
            admm_params = admm_qp::Params(j["admm"]);
        }
    }
}

void ssqp::Params::print() const
{
    std::cout << "SSQP Parameters" << std::endl;
    std::cout << "===============" << std::endl;
    std::cout << "Maximum iterations: " << max_iter << std::endl;
    if (max_time > 0.0)
    {
        std::cout << "Maximum time: " << max_time << "s" << std::endl;
    }
    std::cout << "Tolerance: " << tolerance << std::endl;
    if (constraint_tolerance > 0.0)
    {
        std::cout << "Constraint tolerance: " << constraint_tolerance
                  << std::endl;
    }
    if (tolerance_final > 0.0)
    {
        std::cout << "Final tolerance: " << tolerance_final << std::endl;
        std::cout << "Update steps: " << tolerance_update_steps << std::endl;
    }

    std::cout << "---------------" << std::endl;
    std::cout << "Loose success enabled: " << loose_success << std::endl;
    if (loose_success)
    {
        std::cout << "Loose success tolerance: " << loose_success_tolerance
                  << std::endl;
        std::cout << "Loose success stale iterations: "
                  << loose_success_stale_iters << std::endl;
    }

    std::cout << "---------------" << std::endl;
    std::cout << "Line search method: "
              << (line_search_method == LineSearchMethod::Filter ? "filter"
                                                                 : "merit")
              << std::endl;
    if (line_search_method == LineSearchMethod::Filter)
    {
        std::cout << "Filter size: " << filter_size << std::endl;
    }
    else if (line_search_method == LineSearchMethod::Merit)
    {
        std::cout << "Merit mu (gamma): " << merit_mu_gamma << std::endl;
        std::cout << "Merit mu (c): " << merit_mu_c << std::endl;
        std::cout << "Merit armijo beta: " << merit_armijo_beta << std::endl;
    }

    std::cout << "---------------" << std::endl;
    std::cout << "Inverse alpha scaling factor: " << inv_alpha_scale_factor
              << std::endl;
    std::cout << "Minimum alpha: " << min_alpha << std::endl;

    std::cout << "---------------" << std::endl;
    std::cout << "Accept worse update enabled: " << accept_worse_update
              << std::endl;
    std::cout << "Skip regularization: " << skip_regularization << std::endl;
    std::cout << "Stop on QP infeasibility: " << stop_on_qp_infeasibility
              << std::endl;
    std::cout << "Skip last termination check: " << skip_last_termination_check
              << std::endl;

    std::cout << "---------------" << std::endl;
    std::cout << "Initial damping: " << damping_init << std::endl;
    std::cout << "Minimum damping: " << damping_min << std::endl;
    std::cout << "Maximum damping: " << damping_max << std::endl;
    std::cout << "Damping factor: " << damping_factor << std::endl;

    std::cout << "---------------" << std::endl;
    std::cout << "QP Solver: " << QPSolverTypeName(qp_solver_type) << std::endl;
    std::cout << "---------------" << std::endl;

    if (qp_solver_type == QPSolverType::ADMM)
    {
        admm_params.print();
    }
    else if (qp_solver_type == QPSolverType::HPIPM)
    {
#ifdef WITH_HPIPM
        hpipm_params.print();
#else
        throw std::runtime_error("SSQP was not compiled with HPIPM support!");
#endif
    }
    else if (qp_solver_type == QPSolverType::PIQP)
    {
#ifdef WITH_PIQP
        piqp_params.print();
#else
        throw std::runtime_error("SSQP was not compiled with PIQP support!");
#endif
    }
}

void ssqp::Params::write(nlohmann::ordered_json &j) const
{
    j["max_iter"]               = max_iter;
    j["max_time"]               = max_time;
    j["tolerance"]              = tolerance;
    j["constraint_tolerance"]   = constraint_tolerance;
    j["tolerance_final"]        = tolerance_final;
    j["tolerance_update_steps"] = tolerance_update_steps;

    j["loose_success"]             = loose_success;
    j["loose_success_tolerance"]   = loose_success_tolerance;
    j["loose_success_stale_iters"] = loose_success_stale_iters;

    j["line_search_method"] =
      line_search_method == LineSearchMethod::Filter ? "filter" : "merit";

    j["filter_size"] = filter_size;

    j["merit_mu_gamma"]    = merit_mu_gamma;
    j["merit_mu_c"]        = merit_mu_c;
    j["merit_armijo_beta"] = merit_armijo_beta;

    j["inv_alpha_scale_factor"] = inv_alpha_scale_factor;
    j["min_alpha"]              = min_alpha;

    j["accept_worse_update"]         = accept_worse_update;
    j["skip_regularization"]         = skip_regularization;
    j["stop_on_qp_infeasibility"]    = stop_on_qp_infeasibility;
    j["skip_last_termination_check"] = skip_last_termination_check;

    j["damping_init"]   = damping_init;
    j["damping_min"]    = damping_min;
    j["damping_max"]    = damping_max;
    j["damping_factor"] = damping_factor;

    if (qp_solver_type == QPSolverType::ADMM)
    {
        j["qp_solver_type"] = "ADMM";
        admm_params.write(j);
    }
    else if (qp_solver_type == QPSolverType::HPIPM)
    {
#ifdef WITH_HPIPM
        j["qp_solver_type"] = "HPIPM";
        hpipm_params.write(j);
#else
        throw std::runtime_error("SSQP was not compiled with HPIPM support!");
#endif
    }
    else if (qp_solver_type == QPSolverType::PIQP)
    {
#ifdef WITH_PIQP
        j["qp_solver_type"] = "PIQP";
        piqp_params.write(j);
#else
        throw std::runtime_error("SSQP was not compiled with PIQP support!");
#endif
    }
}

bool ssqp::Params::write(const std::string &filepath) const
{
    using namespace nlohmann;

    std::ofstream out;
    out.open(filepath);
    if (!out)
    {
        return false;
    }

    ordered_json j;

    write(j);

    out << std::setw(4) << j;
    out.close();

    return true;
}

ssqp::Guess::Guess(const model::Dimensions &dims,
                   const model::Dimensions &lin_dims)
  : x(dims.state, dims.stage_state)
  , u(dims.control, dims.stage_control)
  , lambda(lin_dims.state, lin_dims.stage_state)
  , mu(dims.constraint, dims.stage_constraint)
{
}

void ssqp::IterationConvergenceData::print() const
{
    std::cout << "QP Solver Iteration Convergence Data" << std::endl;
    std::cout << "====================================" << std::endl;
    std::cout << "QP Solver Iterations: " << qp_iters << std::endl;
    std::cout << "QP Solver runtime: " << std::fixed << std::setprecision(2)
              << qp_duration_us << "us" << std::endl;
    std::cout << "Total SQP iteration runtime: " << std::fixed
              << std::setprecision(2) << iter_duration_us << "us" << std::endl;
    std::cout << "Step size: " << step_size << std::endl;
    std::cout << "Norm dx: " << std::fixed << std::setprecision(4) << norm_dx
              << std::endl;
    std::cout << "Norm du: " << std::fixed << std::setprecision(4) << norm_du
              << std::endl;
    std::cout << "Trajectory cost: " << std::fixed << std::setprecision(4)
              << trajectory_cost << std::endl;
    std::cout << "Trajectory stage gap: " << std::fixed << std::setprecision(4)
              << trajectory_stage_gap << std::endl;
    std::cout << "Trajectory constraint violation: " << std::fixed
              << std::setprecision(4) << trajectory_constraint_violation
              << std::endl;
    std::cout << "First violation stage: " << first_violation_stage
              << std::endl;
    std::cout << "Violation: " << std::fixed << std::setprecision(4)
              << violation << std::endl;
    std::cout << "------------------------------------" << std::endl;
}

// Moves storage from passed object's vectors to this object's ones
void ssqp::IterationConvergenceData::take_memory(
  ssqp::IterationConvergenceData &from)
{
    costs.swap(from.costs);
    gap_violations.swap(from.gap_violations);
    constraint_violations.swap(from.constraint_violations);

    costs.clear();
    gap_violations.clear();
    constraint_violations.clear();
}

void ssqp::ConvergenceData::print() const
{
    std::cout << "SSQP Convergence Data" << std::endl;
    std::cout << "=====================" << std::endl;
    std::cout << "Total runtime: " << std::fixed << std::setprecision(2)
              << total_duration_us << "us" << std::endl;
    std::cout << "Iterations: " << iterations << std::endl;
    std::cout << "Terminated due to loose success: " << loose_success
              << std::endl;
    std::cout << "Terminated due to constraint success: " << constraint_success
              << std::endl;
    std::cout << "Max iterations reached: " << max_iter_reached << std::endl;
    std::cout << "Time limit reached: " << time_limit_reached << std::endl;
    std::cout << "Final trajectory cost: " << std::fixed << std::setprecision(4)
              << trajectory_cost << std::endl;
    std::cout << "Final trajectory stage gap: " << std::fixed
              << std::setprecision(4) << trajectory_stage_gap << std::endl;
    std::cout << "Final trajectory constraint violation: " << std::fixed
              << std::setprecision(4) << trajectory_constraint_violation
              << std::endl;
    std::cout << "---------------------" << std::endl;
}

ssqp::ssqp(model::Model &model, const Params &params)
  : ssqp(static_cast<const model::Model &>(model), params)
{
    // TODO: this doesn't run from Python!
    if (!model.finalized())
    {
        model.finalize();
    }
}

ssqp::ssqp(const model::Model &model, const Params &params)
  : _params(params)
  , _model(model)
  , _guess(model.dims(), model.linear_dims())
  , _qp(model.linear_dims())
  , _qp_sol(model.linear_dims())
  , _prev_cost_dx(model.linear_dims().state, model.linear_dims().stage_state)
  , _cost_dx(_prev_cost_dx, false)
  , _prev_cost_du(_guess.u, false)
  , _cost_du(_guess.u, false)
  , _lagrangian_dx(_prev_cost_dx, false)
  , _lagrangian_du(_guess.u, false)
  , _candidate_x(_guess.x, false)
  , _candidate_u(_guess.u, false)
  , _scaled_dx(_prev_cost_dx, false)
  , _scaled_du(_guess.u, false)
  , _tolerance_init(_params.tolerance)
  , _damping(0.0)
  , _reduced_output(false)
{
    switch (_params.qp_solver_type)
    {
    case ADMM:
    {
        // Infeasibility is only detected when SSQP stops on it, so that ADMM
        // otherwise runs to the end as usual
        admm_qp::Params admm_params = _params.admm_params;
        if (!_params.stop_on_qp_infeasibility)
        {
            admm_params.primal_infs_tolerance = -1.0;
        }
        _qp_solver = std::make_unique<admm_qp>(_qp, admm_params);
        break;
    }
    case HPIPM:
#ifdef WITH_HPIPM
        _qp_solver = std::make_unique<hpipm_qp>(_qp, _params.hpipm_params);
#else
        throw std::runtime_error("SSQP was not compiled with HPIPM support!");
#endif
        break;
    case PIQP:
#ifdef WITH_PIQP
        _qp_solver = std::make_unique<piqp_qp>(_qp, _params.piqp_params);
#else
        throw std::runtime_error("SSQP was not compiled with PIQP support!");
#endif
        break;
    }

    if (model.xml())
    {
        const uint nv = model.nv();
        const uint nu = model.nu();

        _tmp_jac_x.resize(nv, nv);
        _tmp_jac_u.resize(nu, nu);
        _tmp_jac_r_inv.resize(nv, nv);
        _tmp_jac_r_inv_act.resize(nu, nu);

        _tmp_jr_inv_wrt_x.resize(nv, nv);
        _tmp_jr_inv_wrt_f.resize(nv, nv);
        _tmp_gammaf_w.resize(2 * nv);
    }

    updateDimensions();

    if (_params.constraint_tolerance < 0.0)
    {
        _params.constraint_tolerance = _params.tolerance;
    }

    logln_at(LogLevel::Debug, "SSQP initial guess:");
    logln_at(LogLevel::Debug, "x:");
    logln_at(LogLevel::Debug, _guess.x);
    logln_at(LogLevel::Debug, "u:");
    logln_at(LogLevel::Debug, _guess.u);
}

void ssqp::reinitialize()
{
    const model::Dimensions        &dims     = _model.dims();
    const model::DynamicsContainer &dynamics = _model.dynamics();

    for (uint k = 0; k <= dims.horizon; ++k)
    {
        assert(_guess.x.stage(k).size() == dynamics[k]->init_state().size() &&
               "Initial state of incorrect size passed");
        _guess.x.stage(k) = dynamics[k]->init_state();
    }

    for (uint k = 0; k < dims.horizon; ++k)
    {
        assert(_guess.u.stage(k).size() == dynamics[k]->init_control().size() &&
               "Initial controls of incorrect size passed");
        _guess.u.stage(k) = dynamics[k]->init_control();
    }

    _guess.lambda.vec.setZero();
    _guess.mu.vec.setZero();

    _prev_cost_dx.vec.setZero();
    _prev_cost_du.vec.setZero();
}

void ssqp::updateDimensions()
{
    const model::Dimensions &dims     = _model.dims();
    const model::Dimensions &lin_dims = _model.linear_dims();

    _guess.x.resize(dims.stage_state);
    _guess.u.resize(dims.stage_control);
    _guess.lambda.resize(lin_dims.stage_state);
    _guess.mu.resize(dims.stage_constraint);

    _qp.dims = lin_dims;
    _qp.stages.resize(lin_dims.horizon);
    _qp.box_rows.resize(lin_dims.horizon + 1);
    _qp_solver->updateDimensions();
    _qp_sol.resize(lin_dims);

    _prev_cost_dx.resize(lin_dims.stage_state);
    _cost_dx.resize(lin_dims.stage_state);
    _lagrangian_dx.resize(lin_dims.stage_state);
    _scaled_dx.resize(lin_dims.stage_state);
    _prev_cost_du.resize(dims.stage_control);
    _cost_du.resize(dims.stage_control);
    _lagrangian_du.resize(dims.stage_control);
    _scaled_du.resize(dims.stage_control);
    _candidate_x.resize(dims.stage_state);
    _candidate_u.resize(dims.stage_control);

    _cached_f.resize(lin_dims.horizon);
    _cached_c.resize(lin_dims.horizon + 1);

    _trial_costs.resize(lin_dims.horizon + 1);
    _trial_gaps.resize(lin_dims.horizon);
    _trial_violations.resize(lin_dims.horizon + 1);
    _trial_f.resize(lin_dims.horizon);
    _trial_c.resize(lin_dims.horizon + 1);

    const std::vector<uint> &stage_c  = dims.stage_constraint;
    const std::vector<uint> &stage_dc = lin_dims.stage_constraint;
    const uint max_c  = *std::max_element(stage_c.begin(), stage_c.end());
    const uint max_dc = *std::max_element(stage_dc.begin(), stage_dc.end());
    const uint max_dx = *std::max_element(lin_dims.stage_state.begin(),
                                          lin_dims.stage_state.end());
    const uint max_u  = *std::max_element(lin_dims.stage_control.begin(),
                                         lin_dims.stage_control.end());

    _tmp_c.resize(max_c);
    _tmp_neg_mu.resize(max_c);
    _tmp_below.resize(max_dc);
    _tmp_above.resize(max_dc);
    _tmp_con_dX.resize(max_dc, max_dx);
    _tmp_con_dU.resize(max_dc, max_u);

    _tmp.x1.resize(max_dx);
    _tmp.u1.resize(max_u);

    reinitialize();
}

const model::Model &ssqp::model() const
{
    return _model;
}

SolverState ssqp::solve(Guess &guess)
{
    ZoneScopedN("SSQP: solve");

    _check_bounds();

    _stage_0_state_only_rows.clear();
    if (_model.horizon() > 0 && _model.constraints()[0] != nullptr)
    {
        const auto &constraints = _model.constraints()[0];
        constraints->state_only_rows(_stage_0_state_only_rows);

#ifndef NDEBUG
        for (const uint row : _stage_0_state_only_rows)
        {
            assert(row < constraints->constraint_diff_size() &&
                   "Stage 0 state-only constraint row out of range");
        }
#endif
    }

    for (uint k = 0; k <= _model.horizon(); ++k)
    {
        _qp.box_rows[k].clear();
        const auto &constraints = _model.constraints()[k];
        if (constraints == nullptr)
        {
            continue;
        }

        constraints->box_rows(_qp.box_rows[k]);

#ifndef NDEBUG
        for (const model::BoxRow &box : _qp.box_rows[k])
        {
            assert(box.row < constraints->constraint_diff_size() &&
                   "Box constraint row out of range");
            assert((box.is_control ? k < _model.horizon() &&
                                       box.index < _qp.dims.stage_control[k]
                                   : box.index < _qp.dims.stage_state[k]) &&
                   "Box constraint index out of range");
        }
#endif
    }

    _stale_iters = 0;

    // The previous solve's iteration data returns its per-stage vectors to
    // the pool
    std::vector<IterationConvergenceData> &iteration_data =
      _convergence_data.iteration_data;
    if (_iteration_pool.size() < iteration_data.size())
    {
        _iteration_pool.resize(iteration_data.size());
    }
    for (uint i = 0; i < iteration_data.size(); ++i)
    {
        _iteration_pool[i].take_memory(iteration_data[i]);
    }

    iteration_data.clear();
    iteration_data.reserve(_params.max_iter);
    _convergence_data.loose_success      = false;
    _convergence_data.constraint_success = false;
    _convergence_data.max_iter_reached   = false;
    _convergence_data.time_limit_reached = false;

    SolverState ssqp_state;

    logln_at(LogLevel::Debug, "Starting SSQP solver loop");
    auto start_time = std::chrono::high_resolution_clock::now();

    // Start of the current iteration, including its QP setup
    auto start_setup_time = start_time;

    auto xml_model = to_compile_time(_model.xml());

    _damping = 0.0;

    std::visit([this](auto xml) { _setup_qp<true, xml.value>(); }, xml_model);
    _qp_solver->reset();

    // Evaluated after the first QP setup, whose dynamics passes leave the
    // kinematics results these evaluations need
    _current_metrics = { _lf(_guess.x, _guess.u),
                         _gammaf(_guess.x, _guess.u),
                         _cf(_guess.x, _guess.u) };

    // The filter starts from the current guess, since entries from previous
    // solves may refer to different bounds
    _filter_memory.clear();

    if (_params.line_search_method == LineSearchMethod::Filter)
    {
        _filter_memory.push_front(_current_metrics);
    }

    QPSolver::Solution &sol = _qp_sol;
    sol.dx.vec.setZero();
    sol.du.vec.setZero();
    sol.lambda.vec.setZero();
    sol.mu.vec.setZero();

    _params.tolerance = _tolerance_init;

    for (_iter = 0; _iter < _params.max_iter; ++_iter)
    {
        iteration_data.push_back(IterationConvergenceData());
        if (_iter < _iteration_pool.size())
        {
            iteration_data.back().take_memory(_iteration_pool[_iter]);
        }

        auto        start_iter_time = std::chrono::high_resolution_clock::now();
        SolverState state           = _qp_solver->solve(sol);

        sol.dx.stage(0).setZero();

        if (GlobalLogMask & LogLevel::Warning &&
            (sol.dx.vec.hasNaN() || sol.du.vec.hasNaN() ||
             sol.lambda.vec.hasNaN() || sol.mu.vec.hasNaN()))
        {
            logln_at(LogLevel::Warning,
                     "Warning: NaN detected in QP "
                     "solver solution");
        }

        _convergence_data.iteration_data.back().qp_duration_us =
          std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::high_resolution_clock::now() - start_iter_time)
            .count();

        switch (state)
        {
        case PRIMAL_INFEASIBLE:
            if (_params.stop_on_qp_infeasibility)
            {
                return _finish_unconverged(state, _iter, guess, start_time);
            }
            break;
        default:
            break;
        }

        _convergence_data.iteration_data.back().qp_iters =
          _qp_solver->iterations();

        // (cost, stage gap, constraint violation) of the point step::step()
        // returns, filled in by the line search itself so callers below
        // don't need to re-evaluate the accepted trajectory
        std::tuple<double, double, double> next_metrics;

        // Guess (x, u) update
        if (_params.line_search_method == LineSearchMethod::Filter)
        {
            _convergence_data.iteration_data.back().step_size = step::step(
              [this, &next_metrics](const step::Point &,
                                    const step::Point &b,
                                    const step::Point &,
                                    const double)
              {
                  return step::filter(
                    _current_metrics,
                    b,
                    _filter_memory,
                    [this](const FlatVec &x, const FlatVec &u)
                    { return _lf(x, u); },
                    [this](const FlatVec &x, const FlatVec &u)
                    { return _gammaf(x, u); },
                    [this](const FlatVec &x, const FlatVec &u)
                    { return _cf(x, u); },
                    next_metrics);
              },
              _guess.x,
              _guess.u,
              sol.dx,
              sol.du,
              _model.dynamics(),
              _params.inv_alpha_scale_factor,
              _params.min_alpha,
              _scaled_dx,
              _scaled_du,
              _candidate_x,
              _candidate_u);
        }
        else
        {
            const double lf_prev     = std::get<0>(_current_metrics);
            const double gammaf_prev = std::get<1>(_current_metrics);
            const double cf_prev     = std::get<2>(_current_metrics);
            const double mf_previous = lf_prev +
                                       _params.merit_mu_gamma * gammaf_prev +
                                       _params.merit_mu_c * cf_prev;

            FlatVec dx(sol.dx, false), du(sol.du, false);
            _lf_grad(_guess.x, _guess.u, dx, du);

            FlatVec tmp_x(dx, false), tmp_u(du, false);

            if (_params.merit_mu_gamma > 0.0)
            {
                _gammaf_grad(_guess.x, _guess.u, tmp_x, tmp_u, true);
                dx.vec += _params.merit_mu_gamma * tmp_x.vec;
                du.vec += _params.merit_mu_gamma * tmp_u.vec;

                tmp_x.vec.setZero();
                tmp_u.vec.setZero();
            }

            if (_params.merit_mu_c > 0.0)
            {
                _cf_grad(_guess.x, _guess.u, tmp_x, tmp_u, true);
                dx.vec += _params.merit_mu_c * tmp_x.vec;
                du.vec += _params.merit_mu_c * tmp_u.vec;
            }

            const double directional_derivative =
              (dx.vec.transpose() * sol.dx.vec +
               du.vec.transpose() * sol.du.vec)[0];

            _convergence_data.iteration_data.back().step_size = step::step(
              [this, mf_previous, directional_derivative, &next_metrics](
                const step::Point &,
                const step::Point &b,
                const step::Point &,
                const double alpha)
              {
                  return step::merit(
                    mf_previous,
                    directional_derivative,
                    b,
                    alpha,
                    [this, &next_metrics](const FlatVec &x, const FlatVec &u)
                    {
                        const double cost      = _lf(x, u);
                        const double gap       = _gammaf(x, u);
                        const double violation = _cf(x, u);

                        next_metrics = { cost, gap, violation };

                        return cost + _params.merit_mu_gamma * gap +
                               _params.merit_mu_c * violation;
                    },
                    _params.merit_armijo_beta);
              },
              _guess.x,
              _guess.u,
              sol.dx,
              sol.du,
              _model.dynamics(),
              _params.inv_alpha_scale_factor,
              _params.min_alpha,
              _scaled_dx,
              _scaled_du,
              _candidate_x,
              _candidate_u);
        }

        if (!_params.accept_worse_update &&
            _convergence_data.iteration_data.back().step_size <
              _params.min_alpha)
        {
            if (_params.skip_regularization)
            {
                logln_at(LogLevel::Error,
                         "SSQP: Line "
                         "search "
                         "failed "
                         "(regularizat"
                         "ion not "
                         "enabled)");
                throw std::runtime_error("SSQP: "
                                         "Line "
                                         "search "
                                         "failed");
            }

            // Retries reuse the QP setup
            if (_out_of_time(start_time, start_iter_time))
            {
                return _finish_unconverged(TIME_LIMIT_REACHED,
                                           _iter,
                                           guess,
                                           start_time);
            }

            // With damping, the retry solves the same QP with more damping,
            // until it reaches its largest weight
            if (_params.damping_init > 0.0 && _damping < _params.damping_max)
            {
                const double damping =
                  _damping == 0.0 ? _params.damping_init
                                  : std::min(_damping * _params.damping_factor,
                                             _params.damping_max);
                _add_damping(damping - _damping);
                _damping = damping;

                logln_at(LogLevel::Debug,
                         "Line search failed, increasing damping");
                _qp_solver->reset();
                --_iter;
                continue;
            }

            logln_at(LogLevel::Debug,
                     "Line search failed, "
                     "increasing regularization");
            _qp_solver->increaseRegularization();
            --_iter;
            continue;
        }

        // Shortened steps start or raise the damping, full steps lower it
        // until it is turned off again
        if (_params.damping_init > 0.0)
        {
            if (_convergence_data.iteration_data.back().step_size < 1.0)
            {
                _damping = _damping == 0.0
                             ? _params.damping_init
                             : std::min(_damping * _params.damping_factor,
                                        _params.damping_max);
            }
            else if ((_damping /= _params.damping_factor) < _params.damping_min)
            {
                _damping = 0.0;
            }
        }

        _guess.x         = _candidate_x;
        _guess.u         = _candidate_u;
        _current_metrics = next_metrics;

        if (_params.line_search_method == LineSearchMethod::Filter)
        {
            _filter_memory.push_front(next_metrics);

            if (_filter_memory.size() > _params.filter_size)
            {
                _filter_memory.pop_back();
            }
        }

        logln_at(LogLevel::Debug, "Current x: ");
        logln_at(LogLevel::Debug, _guess.x);
        logln_at(LogLevel::Debug, "Current u: ");
        logln_at(LogLevel::Debug, _guess.u);

        _guess.lambda = sol.lambda;
        _guess.mu     = sol.mu;

        // No QP follows the last iteration max_iter allows, so its QP setup is
        // skipped, and so can be the termination check, whose gradients feed
        // that setup
        const bool last_iteration = _iter + 1 == _params.max_iter;

        // Termination
        if (!(last_iteration && _params.skip_last_termination_check) &&
            (ssqp_state =
               _check_termination<Params::calculate_stagewise_convergence>()) !=
              ONGOING)
        {
            _convergence_data.iteration_data.back().iter_duration_us =
              std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::high_resolution_clock::now() - start_iter_time)
                .count();
            _convergence_data.iteration_data.back().trajectory_cost =
              std::get<0>(next_metrics);
            _convergence_data.iteration_data.back().trajectory_stage_gap =
              std::get<1>(next_metrics);
            _convergence_data.iteration_data.back()
              .trajectory_constraint_violation = std::get<2>(next_metrics);

            _convergence_data.total_duration_us =
              std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::high_resolution_clock::now() - start_time)
                .count();
            _convergence_data.iterations = _iter + 1;
            _convergence_data.state      = ssqp_state;

            _convergence_data.trajectory_cost =
              _convergence_data.iteration_data.back().trajectory_cost;
            _convergence_data.trajectory_stage_gap =
              _convergence_data.iteration_data.back().trajectory_stage_gap;
            _convergence_data.trajectory_constraint_violation =
              _convergence_data.iteration_data.back()
                .trajectory_constraint_violation;

            if (_iter % 40 == 0)
            {
                _printIterationHeader();
            }
            _printIterationInfo();
            logln_at(LogLevel::Info,
                     "SSQP: Total runtime: "
                       << _convergence_data.total_duration_us / 1000 << "ms");

            guess = _guess;
            return ssqp_state;
        }

        if (_params.loose_success)
        {
            _prev_cost_dx = _cost_dx;
            _prev_cost_du = _cost_du;
        }

        if (_params.tolerance_final > 0.0 &&
            _params.tolerance > _params.tolerance_final)
        {
            _params.tolerance += (_params.tolerance_final - _tolerance_init) /
                                 (_params.tolerance_update_steps == 0
                                    ? _params.max_iter
                                    : _params.tolerance_update_steps);
        }

        if (_iter % 40 == 0)
        {
            _printIterationHeader();
        }
        _printIterationInfo();

        if (_out_of_time(start_time, start_setup_time))
        {
            _convergence_data.iteration_data.back().iter_duration_us =
              std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::high_resolution_clock::now() - start_iter_time)
                .count();
            _convergence_data.iteration_data.back().trajectory_cost =
              std::get<0>(next_metrics);
            _convergence_data.iteration_data.back().trajectory_stage_gap =
              std::get<1>(next_metrics);
            _convergence_data.iteration_data.back()
              .trajectory_constraint_violation = std::get<2>(next_metrics);

            return _finish_unconverged(TIME_LIMIT_REACHED,
                                       _iter + 1,
                                       guess,
                                       start_time);
        }

        if (!last_iteration)
        {
            start_setup_time = std::chrono::high_resolution_clock::now();

            // Skip gradient calculation in _setup_qp, since they have been
            // calculated in _check_termination
            std::visit([this](auto xml) { _setup_qp<false, xml.value>(); },
                       xml_model);
            _qp_solver->reset();
        }

        _convergence_data.iteration_data.back().iter_duration_us =
          std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::high_resolution_clock::now() - start_iter_time)
            .count();
        _convergence_data.iteration_data.back().trajectory_cost =
          std::get<0>(next_metrics);
        _convergence_data.iteration_data.back().trajectory_stage_gap =
          std::get<1>(next_metrics);
        _convergence_data.iteration_data.back()
          .trajectory_constraint_violation = std::get<2>(next_metrics);

        FrameMarkNamed("SQP Iteration");
    }

    return _finish_unconverged(MAX_ITER_REACHED, _iter, guess, start_time);
}

bool ssqp::_out_of_time(
  const std::chrono::high_resolution_clock::time_point &start,
  const std::chrono::high_resolution_clock::time_point &iter_start) const
{
    if (_params.max_time <= 0.0)
    {
        return false;
    }

    const auto now = std::chrono::high_resolution_clock::now();

    return std::chrono::duration<double>((now - start) + (now - iter_start))
             .count() >= _params.max_time;
}

void ssqp::_check_bounds() const
{
    const model::ConstraintsContainer &constraints = _model.constraints();

    for (uint k = 0; k <= _model.horizon(); ++k)
    {
        if (constraints[k] == nullptr)
        {
            continue;
        }

        const VecX &lb = constraints[k]->lower_bound();
        const VecX &ub = constraints[k]->upper_bound();

        for (uint i = 0; i < lb.size(); ++i)
        {
            if (lb[i] > ub[i])
            {
                throw std::runtime_error(
                  "SSQP: Stage " + std::to_string(k) + " constraint row " +
                  std::to_string(i) + " has lower bound " +
                  std::to_string(lb[i]) + " above upper bound " +
                  std::to_string(ub[i]));
            }
        }
    }
}

SolverState ssqp::_finish_unconverged(
  SolverState state, uint iterations, Guess &guess,
  const std::chrono::high_resolution_clock::time_point &start)
{
    _convergence_data.total_duration_us =
      std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now() - start)
        .count();
    _convergence_data.iterations = iterations;
    _convergence_data.state      = state;

    _convergence_data.max_iter_reached     = state == MAX_ITER_REACHED;
    _convergence_data.time_limit_reached   = state == TIME_LIMIT_REACHED;
    _convergence_data.trajectory_cost      = std::get<0>(_current_metrics);
    _convergence_data.trajectory_stage_gap = std::get<1>(_current_metrics);
    _convergence_data.trajectory_constraint_violation =
      std::get<2>(_current_metrics);

    logln_at(LogLevel::Info,
             "SSQP: Total runtime: "
               << _convergence_data.total_duration_us / 1000 << "ms");

    guess = _guess;
    return state;
}

bool ssqp::write(const std::string &filepath)
{
    using namespace nlohmann;
    const model::Dimensions &dims = _model.dims();
    const double            &dt   = _model.dt();

    std::ofstream out;
    out.open(filepath);
    if (!out)
    {
        return false;
    }

    ordered_json j;
    j["solver"] = ordered_json({});
    _params.write(j["solver"]);

    j["convergence"]               = ordered_json({});
    j["convergence"]["runtime_ms"] = _convergence_data.total_duration_us / 1000;
    j["convergence"]["iterations"] = _iter;
    j["convergence"]["trajectory_cost"] = _convergence_data.trajectory_cost;
    j["convergence"]["trajectory_stage_gap"] =
      _convergence_data.trajectory_stage_gap;
    j["convergence"]["trajectory_constraint_violation"] =
      _convergence_data.trajectory_constraint_violation;
    j["convergence"]["iteration_data"] = ordered_json::array();

    for (uint i = 0; i < _convergence_data.iteration_data.size(); ++i)
    {
        ordered_json iteration_data({
          {                   "qp_iterations",_convergence_data.iteration_data[i].qp_iters                                              },
          {                   "qp_runtime_us",
           _convergence_data.iteration_data[i].qp_duration_us                               },
          {                "iter_duration_us",
           _convergence_data.iteration_data[i].iter_duration_us                             },
          {                       "step_size", _convergence_data.iteration_data[i].step_size },
          {                         "norm_dx",   _convergence_data.iteration_data[i].norm_dx },
          {                         "norm_du",   _convergence_data.iteration_data[i].norm_du },
          {                 "trajectory_cost",
           _convergence_data.iteration_data[i].trajectory_cost                              },
          {            "trajectory_stage_gap",
           _convergence_data.iteration_data[i].trajectory_stage_gap                         },
          { "trajectory_constraint_violation",
           _convergence_data.iteration_data[i]
           .trajectory_constraint_violation                                                 },
          {           "first_violation_stage",
           _convergence_data.iteration_data[i].first_violation_stage                        },
          {                       "violation", _convergence_data.iteration_data[i].violation }
        });

        if (_convergence_data.iteration_data[i].gap_violations.size() ==
            dims.horizon)
        {
            iteration_data["stage_costs"]          = ordered_json::array();
            iteration_data["stage_gap_violations"] = ordered_json::array();
            iteration_data["stage_constraint_"
                           "violations"]           = ordered_json::array();
            for (uint k = 0; k < dims.horizon; ++k)
            {
                iteration_data["stage_"
                               "costs"]
                  .push_back(_convergence_data.iteration_data[i].costs[k]);
                iteration_data["stage_gap_"
                               "violations"]
                  .push_back(
                    _convergence_data.iteration_data[i].gap_violations[k]);
                iteration_data["stage_"
                               "constraint_"
                               "violations"]
                  .push_back(_convergence_data.iteration_data[i]
                               .constraint_violations[k]);
            }

            iteration_data["stage_costs"].push_back(
              _convergence_data.iteration_data[i].costs[dims.horizon]);
            iteration_data["stage_constraint_"
                           "violations"]
              .push_back(_convergence_data.iteration_data[i]
                           .constraint_violations[dims.horizon]);
        }

        j["convergence"]["iteration_data"].push_back(iteration_data);
    }

    j["properties"]            = ordered_json({});
    j["properties"]["horizon"] = dims.horizon;
    j["properties"]["dt"]      = dt;

    model::SolverMode solver_mode     = _model.solverMode();
    bool              loaded_from_xml = _model.xml();
    if (loaded_from_xml)
    {
        j["properties"]["solver_mode"] = model::DM_to_str.at(solver_mode);
    }
    else
    {
        j["properties"]["solver_mode"] = "Custom";
    }
    j["properties"]["xml"]     = loaded_from_xml;
    j["properties"]["terrain"] = _model.terrain()->to_json();
    bool floating_base         = false;
    uint nq, nv, nu, njoints;
    if (loaded_from_xml || _model.hasCustomProperties())
    {
        floating_base = _model.floatingBase();
        nq            = _model.nq();
        nv            = _model.nv();
        nu            = _model.nu();
        njoints       = _model.njoints();

        j["properties"]["nq"]            = nq;
        j["properties"]["nv"]            = nv;
        j["properties"]["nu"]            = nu;
        j["properties"]["njoints"]       = njoints;
        j["properties"]["total_joints"]  = _model.total_joints();
        j["properties"]["floating_base"] = floating_base;
        j["properties"]["state_joints"]  = _model.orderedJoints();
        j["properties"]["joint_types"]   = _model.jointTypes();
    }

    j["properties"]["stages"] = ordered_json::array();
    j["stage_data"]           = ordered_json::array();

    // The states of XML models with a floating base are split into the base
    // pose, the joint configuration and the velocities
    const bool split_state = loaded_from_xml && floating_base;

    // States hold no velocities in kinematics
    const bool velocities = solver_mode != model::SolverMode::Kinematics;

    // Their first 6 controls act on the base in kinematics and inverse
    // dynamics
    const uint base =
      split_state && (solver_mode == model::SolverMode::Kinematics ||
                      solver_mode == model::SolverMode::InverseDynamics)
        ? 6
        : 0;

    auto write_state = [&](ordered_json &stage_data, const VecX &x)
    {
        if (!split_state)
        {
            stage_data["state"] = x;
            return;
        }

        stage_data["position"]            = x.head(3);
        stage_data["orientation"]         = x.segment(3, 4);
        stage_data["joint_configuration"] = x.segment(7, nq - 7);

        if (velocities)
        {
            stage_data["linear_velocity"]  = x.segment(nq, 3);
            stage_data["angular_velocity"] = x.segment(nq + 3, 3);
            stage_data["joint_velocity"]   = x.segment(nq + 6, nv - 6);
        }
    };

    for (uint k = 0; k < dims.horizon; ++k)
    {
        const model::StageForces &stage_forces = _model.stageForces(k);

        const uint nf = stage_forces.forces.size();
        const uint nw = stage_forces.wrenches.size();
        const uint nt = stage_forces.thrusts.size();

        j["properties"]["stages"].push_back(ordered_json({
          {                  "size",           dims.stage_state[k] },
          {               "control",         dims.stage_control[k] },
          {               "nforces",                            nf },
          {  "ordered_force_frames",  _model.orderedForceFrames(k) },
          {             "nwrenches",                            nw },
          { "ordered_wrench_frames", _model.orderedWrenchFrames(k) },
          {              "nthrusts",                            nt },
          { "ordered_thrust_frames", _model.orderedThrustFrames(k) }
        }));

        ordered_json stage_data;

        write_state(stage_data, _guess.x.stage(k));

        const VecX u = _guess.u.stage(k);

        // Index of the first force in the controls
        const uint forces = u.size() - stage_forces.width();

        if (base > 0)
        {
            stage_data["base_control"] = u.head(base);
        }

        stage_data["control"] = u.segment(base, forces - base);

        if (nf > 0)
        {
            stage_data["forces"] = u.segment(forces, 3 * nf);
        }

        if (nw > 0)
        {
            stage_data["wrenches"] = u.segment(forces + 3 * nf, 6 * nw);
        }

        if (nt > 0)
        {
            stage_data["thrusts"] = u.tail(nt);
        }

        j["stage_data"].push_back(stage_data);
    }

    j["properties"]["stages"].push_back(ordered_json({
      {                  "size", dims.stage_state[dims.horizon] },
      {               "control",                              0 },
      {               "nforces",                              0 },
      {  "ordered_force_frames",                             {} },
      {             "nwrenches",                              0 },
      { "ordered_wrench_frames",                             {} },
      {              "nthrusts",                              0 },
      { "ordered_thrust_frames",                             {} }
    }));

    ordered_json stage_data;

    write_state(stage_data, _guess.x.stage(dims.horizon));

    j["stage_data"].push_back(stage_data);

    out << std::setw(4) << j;
    out.close();

    return true;
}

const ssqp::ConvergenceData ssqp::convergenceData() const
{
    return _convergence_data;
}

MatX ssqp::feedbackGain(const uint k) const
{
    return _qp_solver->feedbackGain(k);
}

const ssqp::Guess &ssqp::guess() const
{
    return _guess;
}

void ssqp::setReducedOutput(bool reduced)
{
    _reduced_output = reduced;
}

void ssqp::_printIterationHeader() const
{
    log_at(LogLevel::Info, std::setw(18));
    log_at(LogLevel::Info, "SQP Iteration |");
    log_at(LogLevel::Info, std::setw(18));
    log_at(LogLevel::Info, "Norm/dx |");
    log_at(LogLevel::Info, std::setw(18));
    log_at(LogLevel::Info, "Norm/du |");
    log_at(LogLevel::Info, std::setw(18));
    log_at(LogLevel::Info, "Violation |");
    if (!_reduced_output)
    {
        log_at(LogLevel::Info, std::setw(18));
        log_at(LogLevel::Info, "Violation Stage |");
        log_at(LogLevel::Info, std::setw(18));
        log_at(LogLevel::Info, "QP Iterations |");
        log_at(LogLevel::Info, std::setw(18));
        log_at(LogLevel::Info, "QP Runtime (us) |");
        log_at(LogLevel::Info, std::setw(18));
        logln_at(LogLevel::Info, "Step Size");
    }
    else
    {
        log_at(LogLevel::Info, std::endl);
    }
}

void ssqp::_printIterationInfo() const
{
    const IterationConvergenceData &icd =
      _convergence_data.iteration_data.back();

    log_at(LogLevel::Info, std::setw(16));
    log_at(LogLevel::Info, _iter << " |");
    log_at(LogLevel::Info, std::setw(16) << std::setprecision(5));
    log_at(LogLevel::Info, icd.norm_dx << " |");
    log_at(LogLevel::Info, std::setw(16) << std::setprecision(5));
    log_at(LogLevel::Info, icd.norm_du << " |");
    log_at(LogLevel::Info, std::setw(16) << std::setprecision(5));
    log_at(LogLevel::Info, icd.violation << " |");
    if (!_reduced_output)
    {
        log_at(LogLevel::Info, std::setw(16));
        if (icd.first_violation_stage < 0.0)
        {
            log_at(LogLevel::Info, "-" << " |");
        }
        else
        {
            log_at(LogLevel::Info, icd.first_violation_stage << " |");
        }
        log_at(LogLevel::Info, std::setw(16));
        log_at(LogLevel::Info, icd.qp_iters << " |");
        log_at(LogLevel::Info, std::setw(16));
        log_at(LogLevel::Info, icd.qp_duration_us << " |");
        log_at(LogLevel::Info, std::setw(16));
        logln_at(LogLevel::Info, icd.step_size);
    }
    else
    {
        log_at(LogLevel::Info, std::endl);
    }
}

double ssqp::_lf(const FlatVec &x, const FlatVec &u) const
{
    ZoneScopedN("SSQP: _lf");

    const uint                   horizon = _model.horizon();
    double                       sum     = 0.0;
    const model::CostsContainer &costs   = _model.costs();

    for (uint k = 0; k < horizon; ++k)
    {
        model::Model::StageScope stage_scope(_model, k);
        costs[k]->evaluate(x.stage(k), u.stage(k), _tmp_cost);
        _trial_costs[k]  = _tmp_cost(0);
        sum             += _tmp_cost(0);
    }

    model::Model::StageScope stage_scope(_model, horizon);
    costs[horizon]->evaluate(x.stage(horizon), _emptyVec, _tmp_cost);
    _trial_costs[horizon] = _tmp_cost(0);
    return sum + _tmp_cost(0);
}

void ssqp::_lf_grad(const FlatVec &x, const FlatVec &u, FlatVec &dx,
                    FlatVec &du) const
{
    ZoneScopedN("SSQP: _lf_grad");

    const uint                   horizon = _model.horizon();
    const model::CostsContainer &costs   = _model.costs();

    for (uint k = 0; k < horizon; ++k)
    {
        model::Model::StageScope stage_scope(_model, k);
        dx.stage(k).setZero();
        du.stage(k).setZero();
        costs[k]->add_gradient(x.stage(k),
                               u.stage(k),
                               dx.stage(k),
                               du.stage(k));
    }

    model::Model::StageScope stage_scope(_model, horizon);
    VecX                     terminal_du;
    dx.stage(horizon).setZero();
    costs[horizon]->add_gradient(x.stage(horizon),
                                 _emptyVec,
                                 dx.stage(horizon),
                                 terminal_du);
}

double ssqp::_gammaf(const FlatVec &x, const FlatVec &u) const
{
    ZoneScopedN("SSQP: _gammaf");

    const uint                      horizon  = _model.horizon();
    const model::DynamicsContainer &dynamics = _model.dynamics();
    double                          sum      = 0.0;

    for (uint k = 0; k < horizon; ++k)
    {
        model::Model::StageScope stage_scope(_model, k);
        dynamics[k]->evaluate(x.stage(k), u.stage(k), _trial_f[k]);
        dynamics[k]->state_right_minus(_trial_f[k], x.stage(k + 1), _tmp_gap);
        _trial_gaps[k]  = _tmp_gap.lpNorm<Eigen::Infinity>();
        sum            += _trial_gaps[k];
    }

    return sum;
}

double ssqp::_gammaf_softmax(const FlatVec &x, const FlatVec &u) const
{
    const uint                      horizon  = _model.horizon();
    const model::DynamicsContainer &dynamics = _model.dynamics();
    double                          sum      = 0.0;

    for (uint k = 0; k < horizon; ++k)
    {
        model::Model::StageScope stage_scope(_model, k);
        dynamics[k]->evaluate(x.stage(k), u.stage(k), _tmp_f);
        dynamics[k]->state_right_minus(_tmp_f, x.stage(k + 1), _tmp_gap);
        const VecX &r = _tmp_gap;

        double soft_inf =
          (_params.merit_grad_softmax_beta * r.array().abs()).exp().sum();
        soft_inf = std::log(soft_inf) / _params.merit_grad_softmax_beta;

        sum += soft_inf;
    }

    return sum;
}

void ssqp::_gammaf_grad(const FlatVec &x, const FlatVec &u, FlatVec &dx,
                        FlatVec &du, bool reuse_cached_f) const
{
    ZoneScopedN("SSQP: _gammaf_grad");

    const uint                      horizon  = _model.horizon();
    const model::DynamicsContainer &dynamics = _model.dynamics();

    const uint nq = _model.nq();
    const uint nv = _model.nv();

    bool kinematic = _model.solverMode() == model::SolverMode::Kinematics;

    MatX &dXk = _tmp_dyn_dX;
    MatX &dUk = _tmp_dyn_dU;
    for (uint k = 0; k < horizon; ++k)
    {
        model::Model::StageScope stage_scope(_model, k);

        if (!reuse_cached_f)
        {
            dynamics[k]->evaluate(x.stage(k), u.stage(k), _tmp_f);
        }
        const VecX &f = reuse_cached_f ? _cached_f[k] : _tmp_f;

        VecX &r_k = _tmp_gap;
        dynamics[k]->state_right_minus(f, x.stage(k + 1), r_k);

        // The weights share their buffer with w below
        auto a = _tmp_gammaf_w.head(r_k.size());
        a      = (_params.merit_grad_softmax_beta * r_k.array().abs()).exp();
        r_k    = (r_k.array().sign() * a.array()) / a.sum();

        _tmp_jr_inv_wrt_f.setZero();
        _model.dDifference(f.head(nq),
                           x.stage(k + 1).head(nq),
                           _tmp_jr_inv_wrt_f,
                           0);

        _tmp_jr_inv_wrt_x.setZero();
        _model.dDifference(f.head(nq),
                           x.stage(k + 1).head(nq),
                           _tmp_jr_inv_wrt_x,
                           1);

        dynamics[k]->gradient(x.stage(k), u.stage(k), dXk, dUk);

        // w = J_rᵀ r_k, where J_r = [ Jr_inv_wrt_f, 0; 0, I ] (or just
        // Jr_inv_wrt_f if kinematic)
        // Since J_r is block-diagonal, this avoids ever constructing the
        // full J_r matrix or the matrix-matrix products J_r * dXk / J_r * dUk
        auto w = _tmp_gammaf_w.head(r_k.size());
        if (kinematic)
        {
            w.noalias() = _tmp_jr_inv_wrt_f.transpose() * r_k;
        }
        else
        {
            w.head(nv).noalias() = _tmp_jr_inv_wrt_f.transpose() * r_k.head(nv);
            w.tail(nv)           = r_k.tail(nv);

            dx.stage(k + 1).tail(nv) -= r_k.tail(nv);
        }

        dx.stage(k).noalias() += dXk.transpose() * w;
        du.stage(k).noalias() += dUk.transpose() * w;

        dx.stage(k + 1).head(nv).noalias() +=
          _tmp_jr_inv_wrt_x.transpose() * r_k.head(nv);
    }
}

void ssqp::_add_damping(const double weight)
{
    for (uint k = 0; k < _qp.dims.horizon; ++k)
    {
        _qp.stages[k].Qxx.diagonal().array() += weight;
        _qp.stages[k].Quu.diagonal().array() += weight;
    }

    _qp.Qxx_t.diagonal().array() += weight;
}

double ssqp::_cf(const FlatVec &x, const FlatVec &u) const
{
    ZoneScopedN("SSQP: _cf");

    const uint                         horizon     = _model.horizon();
    const model::ConstraintsContainer &constraints = _model.constraints();
    double                             sum         = 0.0;

    for (uint k = 0; k < horizon; ++k)
    {
        if (constraints[k] == nullptr)
        {
            _trial_violations[k] = 0.0;
            continue;
        }

        model::Model::StageScope stage_scope(_model, k);

        VecX &c     = _trial_c[k];
        auto  v     = _tmp_below.head(_qp.dims.stage_constraint[k]);
        auto  above = _tmp_above.head(_qp.dims.stage_constraint[k]);

        constraints[k]->evaluate(x.stage(k), u.stage(k), c);

        constraints[k]->right_minus_into(c, constraints[k]->lower_bound(), v);
        constraints[k]->right_minus_into(c,
                                         constraints[k]->upper_bound(),
                                         above);
        v = v.cwiseMin(0).cwiseAbs().cwiseMax(above);

        // x_0 fixes the state-only rows of stage 0, so they are left out
        if (k == 0)
        {
            for (const uint row : _stage_0_state_only_rows)
            {
                v[row] = 0.0;
            }
        }

        _trial_violations[k]  = v.lpNorm<Eigen::Infinity>();
        sum                  += _trial_violations[k];
    }

    _trial_violations[horizon] = 0.0;

    if (constraints[horizon] != nullptr)
    {
        model::Model::StageScope stage_scope(_model, horizon);

        VecX &c     = _trial_c[horizon];
        auto  v     = _tmp_below.head(_qp.dims.stage_constraint[horizon]);
        auto  above = _tmp_above.head(_qp.dims.stage_constraint[horizon]);

        constraints[horizon]->evaluate(x.stage(horizon), _emptyVec, c);

        constraints[horizon]->right_minus_into(
          c,
          constraints[horizon]->lower_bound(),
          v);
        constraints[horizon]->right_minus_into(
          c,
          constraints[horizon]->upper_bound(),
          above);
        _trial_violations[horizon] =
          v.cwiseMin(0).cwiseAbs().cwiseMax(above).lpNorm<Eigen::Infinity>();
        sum += _trial_violations[horizon];
    }

    return sum;
}

double ssqp::_cf_softmax(const FlatVec &x, const FlatVec &u) const
{
    const uint                         horizon     = _model.horizon();
    const model::ConstraintsContainer &constraints = _model.constraints();

    double sum = 0.0;

    for (uint k = 0; k < horizon; ++k)
    {
        if (constraints[k] == nullptr)
        {
            continue;
        }

        model::Model::StageScope stage_scope(_model, k);

        auto c     = _tmp_c.head(_model.dims().stage_constraint[k]);
        auto v     = _tmp_below.head(_qp.dims.stage_constraint[k]);
        auto above = _tmp_above.head(_qp.dims.stage_constraint[k]);

        constraints[k]->evaluate_into(x.stage(k), u.stage(k), c);

        constraints[k]->right_minus_into(c, constraints[k]->lower_bound(), v);
        constraints[k]->right_minus_into(c,
                                         constraints[k]->upper_bound(),
                                         above);
        v = v.cwiseMin(0).cwiseAbs().cwiseMax(above);

        // x_0 fixes the state-only rows of stage 0, so they are left out
        if (k == 0)
        {
            for (const uint row : _stage_0_state_only_rows)
            {
                v[row] = 0.0;
            }
        }

        sum += softmax_max(v, _params.merit_grad_softmax_beta);
    }

    if (constraints[horizon])
    {
        model::Model::StageScope stage_scope(_model, horizon);

        auto c     = _tmp_c.head(_model.dims().stage_constraint[horizon]);
        auto v     = _tmp_below.head(_qp.dims.stage_constraint[horizon]);
        auto above = _tmp_above.head(_qp.dims.stage_constraint[horizon]);

        constraints[horizon]->evaluate_into(x.stage(horizon), _emptyVec, c);

        constraints[horizon]->right_minus_into(
          c,
          constraints[horizon]->lower_bound(),
          v);
        constraints[horizon]->right_minus_into(
          c,
          constraints[horizon]->upper_bound(),
          above);
        v = v.cwiseMin(0).cwiseAbs().cwiseMax(above);

        sum += softmax_max(v, _params.merit_grad_softmax_beta);
    }

    return sum;
}

void ssqp::_cf_grad(const FlatVec &x, const FlatVec &u, FlatVec &dx,
                    FlatVec &du, bool reuse_cached_c) const
{
    ZoneScopedN("SSQP: _cf_grad");

    const uint                         horizon     = _model.horizon();
    const model::ConstraintsContainer &constraints = _model.constraints();

    for (uint k = 0; k < horizon; ++k)
    {
        if (constraints[k] == nullptr)
        {
            continue;
        }

        model::Model::StageScope stage_scope(_model, k);

        const uint nc  = _model.dims().stage_constraint[k];
        const uint ndc = _qp.dims.stage_constraint[k];

        if (!reuse_cached_c)
        {
            constraints[k]->evaluate_into(x.stage(k),
                                          u.stage(k),
                                          _tmp_c.head(nc));
        }
        ConstVecXRef c0 = reuse_cached_c ? ConstVecXRef(_cached_c[k])
                                         : ConstVecXRef(_tmp_c.head(nc));

        const VecX &lb = constraints[k]->lower_bound();
        const VecX &ub = constraints[k]->upper_bound();

        auto v     = _tmp_below.head(ndc);
        auto above = _tmp_above.head(ndc);
        constraints[k]->right_minus_into(c0, lb, v);
        constraints[k]->right_minus_into(c0, ub, above);
        v = v.cwiseMin(0).cwiseAbs().cwiseMax(above);

        // x_0 fixes the state-only rows of stage 0, so they are left out
        if (k == 0)
        {
            for (const uint row : _stage_0_state_only_rows)
            {
                v[row] = 0.0;
            }
        }

        // Softmax weights, signed by the side each row violates
        auto c_k = above;
        c_k =
          (_params.merit_grad_softmax_beta * (v.array() - v.maxCoeff())).exp();
        c_k /= c_k.sum();

        for (int i = 0; i < v.size(); ++i)
        {
            if (c0[i] < lb[i])
            {
                c_k[i] = -c_k[i];
            }
            else if (!(c0[i] > ub[i]))
            {
                c_k[i] = 0.0;
            }
        }

        if (k == 0)
        {
            for (const uint row : _stage_0_state_only_rows)
            {
                c_k[row] = 0.0;
            }
        }

        auto dXk = _tmp_con_dX.topLeftCorner(ndc, _qp.dims.stage_state[k]);
        auto dUk = _tmp_con_dU.topLeftCorner(ndc, _qp.dims.stage_control[k]);
        dXk.setZero();
        dUk.setZero();
        constraints[k]->add_gradient(x.stage(k), u.stage(k), dXk, dUk);

        dx.stage(k).noalias() += dXk.transpose() * c_k;
        du.stage(k).noalias() += dUk.transpose() * c_k;
    }

    if (constraints[horizon] == nullptr)
    {
        return;
    }

    model::Model::StageScope stage_scope(_model, horizon);

    const uint nc  = _model.dims().stage_constraint[horizon];
    const uint ndc = _qp.dims.stage_constraint[horizon];

    if (!reuse_cached_c)
    {
        constraints[horizon]->evaluate_into(x.stage(horizon),
                                            _emptyVec,
                                            _tmp_c.head(nc));
    }
    ConstVecXRef c0 = reuse_cached_c ? ConstVecXRef(_cached_c[horizon])
                                     : ConstVecXRef(_tmp_c.head(nc));

    const VecX &lb = constraints[horizon]->lower_bound();
    const VecX &ub = constraints[horizon]->upper_bound();

    auto v     = _tmp_below.head(ndc);
    auto above = _tmp_above.head(ndc);
    constraints[horizon]->right_minus_into(c0, lb, v);
    constraints[horizon]->right_minus_into(c0, ub, above);
    v = v.cwiseMin(0).cwiseAbs().cwiseMax(above);

    // Softmax weights, signed by the side each row violates
    auto c_H = above;
    c_H  = (_params.merit_grad_softmax_beta * (v.array() - v.maxCoeff())).exp();
    c_H /= c_H.sum();

    for (int i = 0; i < v.size(); ++i)
    {
        if (c0[i] < lb[i])
        {
            c_H[i] = -c_H[i];
        }
        else if (!(c0[i] > ub[i]))
        {
            c_H[i] = 0.0;
        }
    }

    // The terminal stage has no controls, so dU has no columns
    auto dXk = _tmp_con_dX.topLeftCorner(ndc, _qp.dims.stage_state[horizon]);
    auto dUk = _tmp_con_dU.topLeftCorner(ndc, 0);
    dXk.setZero();
    constraints[horizon]->add_gradient(x.stage(horizon), _emptyVec, dXk, dUk);

    dx.stage(horizon).noalias() += dXk.transpose() * c_H;
}
}
}
