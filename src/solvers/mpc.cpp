#include "solvers/mpc.hpp"

namespace ssqp
{
namespace solvers
{
namespace
{
bool same_dimensions(const model::Dimensions &lhs, const model::Dimensions &rhs)
{
    return lhs.horizon == rhs.horizon && lhs.state == rhs.state &&
           lhs.control == rhs.control && lhs.constraint == rhs.constraint &&
           lhs.stage_state == rhs.stage_state &&
           lhs.stage_control == rhs.stage_control &&
           lhs.stage_constraint == rhs.stage_constraint && lhs.nq == rhs.nq &&
           lhs.nv == rhs.nv && lhs.nu == rhs.nu && lhs.njoints == rhs.njoints &&
           lhs.total_joints == rhs.total_joints;
}
}

MPC::MPC(model::Model &model, const Params &params,
         const ssqp::Params &ssqp_params)
  : _ssqp_params(ssqp_params)
  , _model(model)
  , _keep_convergence_data(params.keep_convergence_data)
{
    _ssqp_params.max_iter = params.sqp_iters;
    _ssqp_params.max_time = params.max_time;

    switch (_ssqp_params.qp_solver_type)
    {
    case ssqp::QPSolverType::ADMM:
        _ssqp_params.admm_params.max_iter = params.qp_iters;
        break;
    case ssqp::QPSolverType::HPIPM:
        _ssqp_params.hpipm_params.max_iter = params.qp_iters;
        break;
    case ssqp::QPSolverType::PIQP:
        _ssqp_params.piqp_params.max_iter = params.qp_iters;
        break;
    }

    if (!model.finalized())
    {
        model.finalize();
    }

    _solver             = std::make_unique<ssqp>(_model, _ssqp_params);
    _solver_dims        = _model.dims();
    _solver_linear_dims = _model.linear_dims();
    _solution =
      std::make_unique<ssqp::Guess>(_model.dims(), _model.linear_dims());
}

// Sets MPC warm-start to the given state and zero controls
void MPC::reinitialize(const VecX &state)
{
    const uint               H             = _model.horizon();
    const std::vector<uint> &control_sizes = _model.dims().stage_control;

    for (uint k = 0; k < H; ++k)
    {
        _model.setInitState(k, state);
        _model.setInitControl(k, VecX::Zero(control_sizes[k]));
    }

    _model.setInitState(H, state);
    _prev_states.reset();
    _prev_controls.reset();
}

// Sets MPC warm-start to the given states and controls
void MPC::reinitialize(const FlatVec &states, const FlatVec &controls)
{
    const uint H = _model.horizon();

    for (uint k = 0; k < H; ++k)
    {
        _model.setInitState(k, states.stage(k));
        _model.setInitControl(k, controls.stage(k));
    }

    _model.setInitState(H, states.stage(H));
    _prev_states.reset();
    _prev_controls.reset();
}

void MPC::reinitialize(const std::vector<VecX> &states,
                       const std::vector<VecX> &controls)
{
    const uint H = _model.horizon();

    for (uint k = 0; k < H; ++k)
    {
        _model.setInitState(k, states[k]);
        _model.setInitControl(k, controls[k]);
    }

    _model.setInitState(H, states[H]);
    _prev_states.reset();
    _prev_controls.reset();
}

std::pair<FlatVec, FlatVec> MPC::step(const VecX &state)
{
    // The feedback state is authoritative on every call, including the first
    // one. Subsequent calls additionally shift the previous solution.
    _model.setInitState(0, state);

    if (_prev_states != nullptr)
    {
        const uint H = _model.horizon();

        for (uint k = 0; k + 2 <= H; ++k)
        {
            _model.setInitState(k + 1, _prev_states->stage(k + 2));
            _model.setInitControl(k, _prev_controls->stage(k + 1));
        }

        _model.dynamics()[H - 1]->evaluate(_prev_states->stage(H),
                                           _prev_controls->stage(H - 1),
                                           _terminal_state);
        _model.setInitState(H, _terminal_state);
        _model.setInitControl(H - 1, _prev_controls->stage(H - 1));
    }

    std::pair<FlatVec, FlatVec> p = step();

    if (_prev_states == nullptr)
    {
        _prev_states   = std::make_unique<FlatVec>(p.first);
        _prev_controls = std::make_unique<FlatVec>(p.second);
    }
    else
    {
        *_prev_states   = p.first;
        *_prev_controls = p.second;
    }

    return p;
}

std::pair<FlatVec, FlatVec> MPC::step(const std::vector<VecX> &states,
                                      const std::vector<VecX> &controls)
{
    const uint H = _model.horizon();

    for (uint k = 0; k < H; ++k)
    {
        _model.setInitState(k, states[k]);
        _model.setInitControl(k, controls[k]);
    }
    _model.setInitState(H, states[H]);

    return step();
}

std::pair<FlatVec, FlatVec> MPC::step(const FlatVec &states,
                                      const FlatVec &controls)
{
    const uint H = _model.horizon();

    for (uint k = 0; k < H; ++k)
    {
        _model.setInitState(k, states.stage(k));
        _model.setInitControl(k, controls.stage(k));
    }
    _model.setInitState(H, states.stage(H));

    return step();
}

std::pair<FlatVec, FlatVec> MPC::step()
{
    _model.updateDimensions();

    // updateDimensions also reinitializes the solver
    if (!same_dimensions(_solver_dims, _model.dims()) ||
        !same_dimensions(_solver_linear_dims, _model.linear_dims()))
    {
        _solver->updateDimensions();
        _solver_dims        = _model.dims();
        _solver_linear_dims = _model.linear_dims();
    }
    else
    {
        _solver->reinitialize();
    }

    SolverState state = _solver->solve(*_solution);

    if (_keep_convergence_data)
    {
        _convergence_data.push_back(_solver->convergenceData());
    }

    return { _solution->x, _solution->u };
}

MatX MPC::feedbackGain(const uint k) const
{
    return _solver->feedbackGain(k);
}

const ssqp &MPC::solver() const
{
    return *_solver;
}

const std::vector<ssqp::ConvergenceData> MPC::getConvergenceData() const
{
    if (!_keep_convergence_data)
    {
        logln_at(LogLevel::Warning,
                 "Warning: keep_convergence_data is "
                 "false, so convergence data "
                 "will be empty!");
    }

    return _convergence_data;
}
}
}
