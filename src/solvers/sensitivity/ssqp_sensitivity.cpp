#include "solvers/sensitivity/ssqp_sensitivity.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ssqp
{
namespace solvers
{
namespace sensitivity
{
ssqp_sensitivity::KKTVector::KKTVector(const model::Dimensions &dims,
                                       const model::Dimensions &lin_dims)
  : x(lin_dims.state, lin_dims.stage_state)
  , u(dims.control, dims.stage_control)
  , lambda(lin_dims.state, lin_dims.stage_state)
  , mu(lin_dims.constraint, lin_dims.stage_constraint)
{
}

ssqp_sensitivity::ssqp_sensitivity(const ssqp &solver, const Params &params)
  : _solver(solver)
  , _params(params)
{
}

SolverState ssqp_sensitivity::update()
{
    const SolverState state = _solver._convergence_data.state;

    if (state == ONGOING)
    {
        throw std::runtime_error("ssqp_sensitivity: No solve to read");
    }

    if (state == MAX_ITER_REACHED &&
        _solver._params.skip_last_termination_check)
    {
        throw std::runtime_error(
          "ssqp_sensitivity: The returned guess was never checked, since "
          "skip_last_termination_check is set");
    }

    _state = state;
    _find_active_set();
    _evaluate_hessians();
    _gather_jacobians();
    _factor_kkt();

    return _state;
}

SolverState ssqp_sensitivity::state() const
{
    return _state;
}

const ssqp &ssqp_sensitivity::solver() const
{
    return _solver;
}

const std::vector<ssqp_sensitivity::ActiveRow> &ssqp_sensitivity::activeRows(
  const uint k) const
{
    return _active_rows[k];
}

const std::vector<ssqp_sensitivity::FlaggedRow> &ssqp_sensitivity::flaggedRows()
  const
{
    return _flagged_rows;
}

const ssqp_sensitivity::KKTMatrix &ssqp_sensitivity::kkt() const
{
    return _kkt;
}

void ssqp_sensitivity::adjoint(const KKTVector &seed, KKTVector &out) const
{
    const uint horizon = _kkt.stages.size();

    // Gather the seed's entries for the unknowns
    for (uint k = 0; k < horizon; ++k)
    {
        if (k > 0)
        {
            _compact_seed.segment(_x_offset[k], seed.x.stage(k).size()) =
              seed.x.stage(k);
        }
        _compact_seed.segment(_u_offset[k], seed.u.stage(k).size()) =
          seed.u.stage(k);
        _compact_seed.segment(_lambda_offset[k], seed.lambda.stage(k).size()) =
          seed.lambda.stage(k);

        const std::vector<ActiveRow> &active = _active_rows[k];
        for (uint j = 0; j < active.size(); ++j)
        {
            _compact_seed[_mu_offset[k] + j] = seed.mu.stage(k)[active[j].row];
        }
    }

    _compact_seed.segment(_x_offset[horizon], seed.x.stage(horizon).size()) =
      seed.x.stage(horizon);

    const std::vector<ActiveRow> &terminal_active = _active_rows[horizon];
    for (uint j = 0; j < terminal_active.size(); ++j)
    {
        _compact_seed[_mu_offset[horizon] + j] =
          seed.mu.stage(horizon)[terminal_active[j].row];
    }

    _compact_adjoint = _kkt_lu.solve(_compact_seed);

    // Scatter the solution, leaving zero on the entries that are not unknowns
    out.x.vec.setZero();
    out.lambda.vec.setZero();
    out.mu.vec.setZero();

    for (uint k = 0; k < horizon; ++k)
    {
        if (k > 0)
        {
            out.x.stage(k) =
              _compact_adjoint.segment(_x_offset[k], out.x.stage(k).size());
        }
        out.u.stage(k) =
          _compact_adjoint.segment(_u_offset[k], out.u.stage(k).size());
        out.lambda.stage(k) =
          _compact_adjoint.segment(_lambda_offset[k],
                                   out.lambda.stage(k).size());

        const std::vector<ActiveRow> &active = _active_rows[k];
        for (uint j = 0; j < active.size(); ++j)
        {
            out.mu.stage(k)[active[j].row] =
              _compact_adjoint[_mu_offset[k] + j];
        }
    }

    out.x.stage(horizon) =
      _compact_adjoint.segment(_x_offset[horizon], out.x.stage(horizon).size());

    for (uint j = 0; j < terminal_active.size(); ++j)
    {
        out.mu.stage(horizon)[terminal_active[j].row] =
          _compact_adjoint[_mu_offset[horizon] + j];
    }
}

void ssqp_sensitivity::initialStateGradient(const KKTVector &adjoint,
                                            VecX            &out) const
{
    // x_0 enters the u_0 stationarity rows, the stage 0 dynamics and the
    // active rows of stage 0
    const KKTStage &stage = _kkt.stages[0];

    out.noalias()  = stage.Qxu * adjoint.u.stage(0);
    out.noalias() += stage.A.transpose() * adjoint.lambda.stage(0);

    const std::vector<ActiveRow> &active = _active_rows[0];
    for (uint j = 0; j < active.size(); ++j)
    {
        out.noalias() +=
          adjoint.mu.stage(0)[active[j].row] * stage.D.row(j).transpose();
    }

    out = -out;
}

void ssqp_sensitivity::costGradient(const KKTVector             &adjoint,
                                    model::stagewise::StageCost &cost,
                                    VecX                        &out)
{
    const model::Model          &model   = _solver._model;
    const uint                   horizon = model.horizon();
    const model::CostsContainer &costs   = model.costs();
    const ssqp::Guess           &guess   = _solver._guess;

    // The cost enters F only through its gradient in the stationarity rows
    out.setZero(cost.parameter_diff_size());

    for (uint k = 0; k < horizon; ++k)
    {
        const uint times = costs[k]->count(cost);
        if (times > 0)
        {
            model::Model::StageScope stage_scope(model, k);

            _stage_parameter_gradient.setZero(out.size());
            cost.add_parameter_gradient_product(guess.x.stage(k),
                                                guess.u.stage(k),
                                                adjoint.x.stage(k),
                                                adjoint.u.stage(k),
                                                _params.parameter_step,
                                                _stage_parameter_gradient);
            out -= static_cast<double>(times) * _stage_parameter_gradient;
        }
    }

    // The terminal stage has no controls
    const uint times = costs[horizon]->count(cost);
    if (times > 0)
    {
        const VecX               empty;
        model::Model::StageScope stage_scope(model, horizon);

        _stage_parameter_gradient.setZero(out.size());
        cost.add_parameter_gradient_product(guess.x.stage(horizon),
                                            empty,
                                            adjoint.x.stage(horizon),
                                            empty,
                                            _params.parameter_step,
                                            _stage_parameter_gradient);
        out -= static_cast<double>(times) * _stage_parameter_gradient;
    }
}

void ssqp_sensitivity::_find_active_set()
{
    const model::Model                &model       = _solver._model;
    const uint                         horizon     = model.horizon();
    const model::ConstraintsContainer &constraints = model.constraints();

    const double mu_tol   = _params.active_multiplier_tolerance;
    const double dist_tol = _params.active_distance_tolerance < 0.0
                              ? _solver._params.constraint_tolerance
                              : _params.active_distance_tolerance;

    const std::vector<uint> &state_only = _solver._stage_0_state_only_rows;

    _active_rows.resize(horizon + 1);
    _flagged_rows.clear();

    // The stage buffers hold the rows of the largest stage, so that no stage
    // resizes them
    uint max_rows = 0;
    for (uint k = 0; k <= horizon; ++k)
    {
        max_rows =
          std::max(max_rows,
                   static_cast<uint>(_solver._guess.mu.stage(k).size()));
    }
    _lower_room.resize(max_rows);
    _upper_room.resize(max_rows);
    _neg_mu.resize(max_rows);

    for (uint k = 0; k <= horizon; ++k)
    {
        std::vector<ActiveRow> &active = _active_rows[k];
        active.clear();

        if (constraints[k] == nullptr)
        {
            continue;
        }

        const auto mu = _solver._guess.mu.stage(k);

        // The solver caches c at the returned guess
        const VecX &c = _solver._cached_c[k];
        constraints[k]->right_minus_into(constraints[k]->lower_bound(),
                                         c,
                                         _lower_room.head(mu.size()));
        constraints[k]->right_minus_into(constraints[k]->upper_bound(),
                                         c,
                                         _upper_room.head(mu.size()));

        for (uint i = 0; i < mu.size(); ++i)
        {
            // x_0 fixes the state-only rows of stage 0, so they have no
            // unknowns
            if (k == 0 && std::find(state_only.begin(), state_only.end(), i) !=
                            state_only.end())
            {
                continue;
            }

            // Distances to each bound, negative past it
            const double lower_dist = -_lower_room[i];
            const double upper_dist = _upper_room[i];

            if (lower_dist < -dist_tol || upper_dist < -dist_tol)
            {
                _flagged_rows.push_back({ k, i, Violated });
            }

            if (_lower_room[i] == _upper_room[i])
            {
                active.push_back({ i, Equality, mu[i] });
                continue;
            }

            // Inactive, or weakly active with a multiplier of about zero
            if (std::abs(mu[i]) <= mu_tol)
            {
                continue;
            }

            const bool   at_lower   = mu[i] > 0.0;
            const double dist       = at_lower ? lower_dist : upper_dist;
            const double other_dist = at_lower ? upper_dist : lower_dist;

            if (dist < dist_tol)
            {
                active.push_back({ i, at_lower ? Lower : Upper, mu[i] });
            }
            else
            {
                _flagged_rows.push_back(
                  { k, i, other_dist < dist_tol ? WrongSign : FarFromBound });
            }
        }

        _merge_box_duplicates(k);
    }
}

void ssqp_sensitivity::_merge_box_duplicates(const uint k)
{
    const std::vector<model::BoxRow> &boxes  = _solver._qp.box_rows[k];
    std::vector<ActiveRow>           &active = _active_rows[k];

    // Box row declared for a constraint row, if any
    const auto box_of = [&boxes](const uint row) -> const model::BoxRow *
    {
        for (const model::BoxRow &box : boxes)
        {
            if (box.row == row)
            {
                return &box;
            }
        }
        return nullptr;
    };

    for (std::size_t a = 0; a < active.size(); ++a)
    {
        const model::BoxRow *box_a = box_of(active[a].row);
        if (box_a == nullptr)
        {
            continue;
        }

        for (std::size_t b = a + 1; b < active.size();)
        {
            const model::BoxRow *box_b = box_of(active[b].row);
            if (box_b != nullptr && active[b].side == active[a].side &&
                box_b->index == box_a->index &&
                box_b->is_control == box_a->is_control)
            {
                active[a].mu += active[b].mu;
                active.erase(active.begin() + b);
            }
            else
            {
                ++b;
            }
        }
    }
}

void ssqp_sensitivity::_set_neg_mu(const uint k)
{
    // Merged multipliers sit on the first of their duplicate rows
    _neg_mu.head(_solver._guess.mu.stage(k).size()).setZero();
    for (const ActiveRow &active : _active_rows[k])
    {
        _neg_mu[active.row] = -active.mu;
    }
}

void ssqp_sensitivity::_evaluate_hessians()
{
    const model::Model                &model       = _solver._model;
    const uint                         horizon     = model.horizon();
    const model::CostsContainer       &costs       = model.costs();
    const model::DynamicsContainer    &dynamics    = model.dynamics();
    const model::ConstraintsContainer &constraints = model.constraints();
    const ssqp::Guess                 &guess       = _solver._guess;

    _kkt.stages.resize(horizon);

    for (uint k = 0; k < horizon; ++k)
    {
        model::Model::StageScope stage_scope(model, k);

        const auto x      = guess.x.stage(k);
        const auto u      = guess.u.stage(k);
        const auto lambda = guess.lambda.stage(k);
        KKTStage  &stage  = _kkt.stages[k];

        // The costs set each block, and the dynamics and constraints add to it
        costs[k]->hessian_xx(x, u, stage.Qxx);
        dynamics[k]->add_hessprod_xx(x, u, lambda, stage.Qxx);
        costs[k]->hessian_xu(x, u, stage.Qxu);
        dynamics[k]->add_hessprod_xu(x, u, lambda, stage.Qxu);
        costs[k]->hessian_uu(x, u, stage.Quu);
        dynamics[k]->add_hessprod_uu(x, u, lambda, stage.Quu);

        // The Lagrangian holds -mu^T c, and only the active rows have
        // multipliers
        if (!_active_rows[k].empty())
        {
            _set_neg_mu(k);
            const auto neg_mu = _neg_mu.head(guess.mu.stage(k).size());
            constraints[k]->add_hessprod_xx(x, u, neg_mu, stage.Qxx);
            constraints[k]->add_hessprod_xu(x, u, neg_mu, stage.Qxu);
            constraints[k]->add_hessprod_uu(x, u, neg_mu, stage.Quu);
        }
    }

    model::Model::StageScope stage_scope(model, horizon);

    const auto x = guess.x.stage(horizon);
    const VecX empty;

    costs[horizon]->hessian_xx(x, empty, _kkt.Qxx_t);

    if (!_active_rows[horizon].empty())
    {
        _set_neg_mu(horizon);
        constraints[horizon]->add_hessprod_xx(
          x,
          empty,
          _neg_mu.head(guess.mu.stage(horizon).size()),
          _kkt.Qxx_t);
    }
}

void ssqp_sensitivity::_gather_jacobians()
{
    const QPData &qp      = _solver._qp;
    const uint    horizon = qp.dims.horizon;

    for (uint k = 0; k < horizon; ++k)
    {
        const QPStage &qp_stage = qp.stages[k];
        KKTStage      &stage    = _kkt.stages[k];

        stage.A = qp_stage.A;
        stage.B = qp_stage.B;
        _copy_active_rows(qp_stage.D, k, stage.D);
        _copy_active_rows(qp_stage.E, k, stage.E);
    }

    _copy_active_rows(qp.Dt, horizon, _kkt.Dt);
}

void ssqp_sensitivity::_copy_active_rows(const MatX &all, const uint k,
                                         MatX &out) const
{
    const std::vector<ActiveRow> &active = _active_rows[k];

    // Sized like the solver's block, which keeps the size between updates
    // while the number of active rows changes
    out.resize(all.rows(), all.cols());
    for (uint j = 0; j < active.size(); ++j)
    {
        out.row(j) = all.row(active[j].row);
    }
}

template<typename Derived>
void ssqp_sensitivity::_add_kkt_block(const uint row, const uint col,
                                      const Eigen::MatrixBase<Derived> &block)
{
    // Stored transposed, since the adjoint solves K^T a = g
    for (Eigen::Index j = 0; j < block.cols(); ++j)
    {
        for (Eigen::Index i = 0; i < block.rows(); ++i)
        {
            if (block(i, j) != 0.0)
            {
                _kkt_entries.emplace_back(col + j, row + i, block(i, j));
            }
        }
    }
}

void ssqp_sensitivity::_factor_kkt()
{
    const uint horizon = _kkt.stages.size();

    _x_offset.resize(horizon + 1);
    _u_offset.resize(horizon);
    _mu_offset.resize(horizon + 1);
    _lambda_offset.resize(horizon);

    // x_0 is not an unknown
    uint size = 0;
    for (uint k = 0; k < horizon; ++k)
    {
        const KKTStage &stage = _kkt.stages[k];

        _x_offset[k] = size;
        if (k > 0)
        {
            size += stage.Qxx.rows();
        }
        _u_offset[k]       = size;
        size              += stage.Quu.rows();
        _mu_offset[k]      = size;
        size              += _active_rows[k].size();
        _lambda_offset[k]  = size;
        size              += stage.A.rows();
    }

    _x_offset[horizon]   = size;
    size                += _kkt.Qxx_t.rows();
    _mu_offset[horizon]  = size;
    size                += _active_rows[horizon].size();

    // Each Jacobian block enters its own rows and, transposed, the
    // stationarity rows, with -D^T and -E^T for the active rows
    _kkt_entries.clear();
    for (uint k = 0; k < horizon; ++k)
    {
        const KKTStage &stage  = _kkt.stages[k];
        const uint      active = _active_rows[k].size();
        const uint      nx     = stage.A.rows();
        const uint      x      = _x_offset[k];
        const uint      u      = _u_offset[k];
        const uint      mu     = _mu_offset[k];
        const uint      lambda = _lambda_offset[k];
        const uint      x_next = _x_offset[k + 1];

        _add_kkt_block(u, u, stage.Quu);
        _add_kkt_block(lambda, u, stage.B);
        _add_kkt_block(u, lambda, stage.B.transpose());
        _add_kkt_block(mu, u, stage.E.topRows(active));
        _add_kkt_block(u, mu, -stage.E.topRows(active).transpose());
        _add_kkt_block(lambda, x_next, -MatX::Identity(nx, nx));
        _add_kkt_block(x_next, lambda, -MatX::Identity(nx, nx));

        if (k > 0)
        {
            _add_kkt_block(x, x, stage.Qxx);
            _add_kkt_block(x, u, stage.Qxu);
            _add_kkt_block(u, x, stage.Qxu.transpose());
            _add_kkt_block(lambda, x, stage.A);
            _add_kkt_block(x, lambda, stage.A.transpose());
            _add_kkt_block(mu, x, stage.D.topRows(active));
            _add_kkt_block(x, mu, -stage.D.topRows(active).transpose());
        }
    }

    const uint terminal_active = _active_rows[horizon].size();
    const uint x_terminal      = _x_offset[horizon];
    const uint mu_terminal     = _mu_offset[horizon];

    _add_kkt_block(x_terminal, x_terminal, _kkt.Qxx_t);
    _add_kkt_block(mu_terminal, x_terminal, _kkt.Dt.topRows(terminal_active));
    _add_kkt_block(x_terminal,
                   mu_terminal,
                   -_kkt.Dt.topRows(terminal_active).transpose());

    _kkt_transpose.resize(size, size);
    _kkt_transpose.setFromTriplets(_kkt_entries.begin(), _kkt_entries.end());
    _kkt_lu.compute(_kkt_transpose);

    if (_kkt_lu.info() != Eigen::Success)
    {
        throw std::runtime_error("ssqp_sensitivity: K is singular");
    }

    _compact_seed.resize(size);
    _compact_adjoint.resize(size);
}
}
}
}
