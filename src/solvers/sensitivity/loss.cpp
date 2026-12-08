#include "solvers/sensitivity/loss.hpp"

#include <stdexcept>

namespace ssqp
{
namespace solvers
{
namespace sensitivity
{
namespace
{
// Throws if model is not finalized, before its dimensions are read
const model::Model &finalized(const model::Model &model)
{
    if (!model.finalized())
    {
        throw std::runtime_error("loss: the model must be finalized");
    }

    return model;
}

// Resize vector to the current dimensions of model, as its constructor sizes
// it, which only allocates when they changed
void fit_dimensions(const model::Model          &model,
                    ssqp_sensitivity::KKTVector &vector)
{
    const model::Dimensions &dims     = model.dims();
    const model::Dimensions &lin_dims = model.linear_dims();

    vector.x.resize(lin_dims.stage_state);
    vector.u.resize(dims.stage_control);
    vector.lambda.resize(lin_dims.stage_state);
    vector.mu.resize(lin_dims.stage_constraint);
}
}

loss::loss(const model::Model &model, const bool frozen,
           const double parameter_step)
  : _model(finalized(model))
  , _frozen(frozen)
  , _parameter_step(parameter_step)
  , _seed_scratch(model.dims(), model.linear_dims())
  , _adjoint_scratch(model.dims(), model.linear_dims())
{
    _costs.resize(model.horizon() + 1);
}

void loss::addCost(const uint                                          k,
                   const std::shared_ptr<model::stagewise::StageCost> &cost)
{
    _add(k, _frozen ? cost->clone() : cost);
}

void loss::addRunningCost(
  const std::shared_ptr<model::stagewise::StageCost> &cost)
{
    const std::shared_ptr<model::stagewise::StageCost> held =
      _frozen ? cost->clone() : cost;

    for (uint k = 0; k < _model.horizon(); ++k)
    {
        _add(k, held);
    }
}

bool loss::frozen() const
{
    return _frozen;
}

const std::vector<std::shared_ptr<model::stagewise::MergedStageCost>> &
loss::costs() const
{
    return _costs;
}

double loss::value(const ssqp &solver) const
{
    _check_solver(solver);

    const uint         horizon = _model.horizon();
    const ssqp::Guess &guess   = solver.guess();

    double total = 0.0;
    for (uint k = 0; k < horizon; ++k)
    {
        if (_costs[k] != nullptr)
        {
            model::Model::StageScope stage_scope(_model, k);
            _costs[k]->evaluate_into(guess.x.stage(k),
                                     guess.u.stage(k),
                                     _value_scratch);
            total += _value_scratch[0];
        }
    }

    if (_costs[horizon] != nullptr)
    {
        model::Model::StageScope stage_scope(_model, horizon);
        _costs[horizon]->evaluate_into(guess.x.stage(horizon),
                                       _no_controls,
                                       _value_scratch);
        total += _value_scratch[0];
    }

    return total;
}

void loss::seed(const ssqp &solver, ssqp_sensitivity::KKTVector &out) const
{
    _check_solver(solver);

    const uint         horizon = _model.horizon();
    const ssqp::Guess &guess   = solver.guess();

    out.x.vec.setZero();
    out.u.vec.setZero();
    out.lambda.vec.setZero();
    out.mu.vec.setZero();

    for (uint k = 0; k < horizon; ++k)
    {
        if (_costs[k] != nullptr)
        {
            model::Model::StageScope stage_scope(_model, k);
            _costs[k]->add_gradient(guess.x.stage(k),
                                    guess.u.stage(k),
                                    out.x.stage(k),
                                    out.u.stage(k));
        }
    }

    if (_costs[horizon] != nullptr)
    {
        model::Model::StageScope stage_scope(_model, horizon);
        _costs[horizon]->add_gradient(guess.x.stage(horizon),
                                      _no_controls,
                                      out.x.stage(horizon),
                                      _no_controls);
    }

    // x_0 is not an unknown, and its gradient is directInitialStateGradient
    out.x.stage(0).setZero();
}

void loss::directInitialStateGradient(const ssqp &solver, VecX &out) const
{
    _check_solver(solver);

    const ssqp::Guess &guess = solver.guess();

    out.setZero(_model.linear_dims().stage_state[0]);

    if (_costs[0] != nullptr)
    {
        _control_gradient_scratch.setZero(guess.u.stage(0).size());

        model::Model::StageScope stage_scope(_model, 0);
        _costs[0]->add_gradient(guess.x.stage(0),
                                guess.u.stage(0),
                                out,
                                _control_gradient_scratch);
    }
}

void loss::directCostGradient(const ssqp                  &solver,
                              model::stagewise::StageCost &cost,
                              VecX                        &out) const
{
    _check_solver(solver);

    const uint         horizon = _model.horizon();
    const ssqp::Guess &guess   = solver.guess();

    out.setZero(cost.parameter_diff_size());

    for (uint k = 0; k < horizon; ++k)
    {
        const uint times = _costs[k] != nullptr ? _costs[k]->count(cost) : 0;
        if (times > 0)
        {
            model::Model::StageScope stage_scope(_model, k);

            _stage_parameter_gradient.setZero(out.size());
            cost.add_parameter_gradient(guess.x.stage(k),
                                        guess.u.stage(k),
                                        _parameter_step,
                                        _stage_parameter_gradient);
            out += static_cast<double>(times) * _stage_parameter_gradient;
        }
    }

    // The terminal stage has no controls
    const uint times =
      _costs[horizon] != nullptr ? _costs[horizon]->count(cost) : 0;
    if (times > 0)
    {
        model::Model::StageScope stage_scope(_model, horizon);

        _stage_parameter_gradient.setZero(out.size());
        cost.add_parameter_gradient(guess.x.stage(horizon),
                                    _no_controls,
                                    _parameter_step,
                                    _stage_parameter_gradient);
        out += static_cast<double>(times) * _stage_parameter_gradient;
    }
}

double loss::gradient(
  ssqp_sensitivity                                                &sensitivity,
  const std::vector<std::shared_ptr<model::stagewise::StageCost>> &costs,
  const bool update, const bool direct, VecX &out) const
{
    const ssqp &solver = sensitivity.solver();
    _check_solver(solver);

    if (update)
    {
        sensitivity.update();
    }

    // The model's dimensions can change between solves, as in MPC
    fit_dimensions(_model, _seed_scratch);
    fit_dimensions(_model, _adjoint_scratch);

    seed(solver, _seed_scratch);
    sensitivity.adjoint(_seed_scratch, _adjoint_scratch);

    uint size = 0;
    for (const std::shared_ptr<model::stagewise::StageCost> &cost : costs)
    {
        size += cost->parameter_diff_size();
    }
    out.resize(size);

    uint offset = 0;
    for (const std::shared_ptr<model::stagewise::StageCost> &cost : costs)
    {
        sensitivity.costGradient(_adjoint_scratch,
                                 *cost,
                                 _cost_gradient_scratch);

        if (direct)
        {
            directCostGradient(solver, *cost, _direct_gradient_scratch);
            _cost_gradient_scratch += _direct_gradient_scratch;
        }

        out.segment(offset, _cost_gradient_scratch.size()) =
          _cost_gradient_scratch;
        offset += _cost_gradient_scratch.size();
    }

    return value(solver);
}

void loss::_add(const uint                                          k,
                const std::shared_ptr<model::stagewise::StageCost> &cost)
{
    // Costs see the forces of their stage, as on the model
    cost->set_stage_forces(_model.forces(k), _model.wrenches(k));

    if (_costs[k] == nullptr)
    {
        _costs[k] = std::make_shared<model::stagewise::MergedStageCost>();
    }

    _costs[k]->add(cost);
}

void loss::_check_solver(const ssqp &solver) const
{
    if (&solver.model() != &_model)
    {
        throw std::runtime_error("loss: the solver is not on the loss's model");
    }
}
}
}
}
