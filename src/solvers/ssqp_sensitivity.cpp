#include "solvers/ssqp_sensitivity.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ssqp
{
namespace solvers
{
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

    return _state;
}

SolverState ssqp_sensitivity::state() const
{
    return _state;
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

    for (uint k = 0; k <= horizon; ++k)
    {
        std::vector<ActiveRow> &active = _active_rows[k];
        active.clear();

        if (constraints[k] == nullptr)
        {
            continue;
        }

        // The solver caches c at the returned guess
        const VecX &c = _solver._cached_c[k];
        constraints[k]->right_minus(constraints[k]->lower_bound(),
                                    c,
                                    _lower_room);
        constraints[k]->right_minus(constraints[k]->upper_bound(),
                                    c,
                                    _upper_room);

        const auto mu = _solver._guess.mu.stage(k);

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
}
}
