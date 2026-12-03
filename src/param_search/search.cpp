#include "param_search/search.hpp"

namespace ssqp
{
namespace param_search
{
HyperParamSearch::HyperParamSearch(
  const std::vector<solvers::ssqp::Params>         &hyperparams,
  const std::vector<std::shared_ptr<model::Model>> &problems)
  : _hyperparams(hyperparams)
  , _problems(problems)
{
}

void HyperParamSearch::addHyperparams(const solvers::ssqp::Params &sqp_params)
{
    _hyperparams.push_back(sqp_params);
}

void HyperParamSearch::addProblem(const std::shared_ptr<model::Model> &model)
{
    _problems.push_back(model);
}

const std::vector<std::shared_ptr<model::Model>> &HyperParamSearch::problems()
  const
{
    return _problems;
}

const solvers::ssqp::Params HyperParamSearch::search() const
{
    if (_hyperparams.empty())
    {
        throw std::runtime_error("HyperParamSearch::search: no hyperparameter "
                                 "candidates provided");
    }

    double score = std::numeric_limits<double>::infinity();
    const solvers::ssqp::Params *best_params = nullptr;

    for (const solvers::ssqp::Params &sqp_params : _hyperparams)
    {
        double metric = 0.0;

        for (const std::shared_ptr<model::Model> &problem : _problems)
        {
            solvers::ssqp        solver(*problem, sqp_params);
            solvers::ssqp::Guess solution(problem->dims(),
                                          problem->linear_dims());

            try
            {
                solvers::SolverState state = solver.solve(solution);

                const solvers::ssqp::ConvergenceData cd =
                  solver.convergenceData();

                metric += cd.iterations + 2.0 * (cd.total_duration_us / 1000) +
                          20.0 * cd.trajectory_cost +
                          8.0 * cd.trajectory_constraint_violation +
                          cd.trajectory_stage_gap;
            }
            catch (std::runtime_error &e)
            {
            }
        }

        metric /= _problems.size();

        if (metric < score)
        {
            best_params = &sqp_params;
            score       = metric;
        }
    }

    return *best_params;
}
}
}
