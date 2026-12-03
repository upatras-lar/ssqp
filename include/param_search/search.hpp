#ifndef SSQP_PARAM_SEARCH_SEARCH_HPP
#define SSQP_PARAM_SEARCH_SEARCH_HPP

#include <omp.h>

#include <vector>

#include "solvers/ssqp.hpp"
#include "model/Model.hpp"

namespace ssqp
{
namespace param_search
{
class HyperParamSearch
{
  public:
    HyperParamSearch() = default;
    HyperParamSearch(
      const std::vector<solvers::ssqp::Params>         &hyperparams,
      const std::vector<std::shared_ptr<model::Model>> &problems);

    void addHyperparams(const solvers::ssqp::Params &sqp_params);

    void addProblem(const std::shared_ptr<model::Model> &model);

    const std::vector<std::shared_ptr<model::Model>> &problems() const;

    const solvers::ssqp::Params search() const;

  protected:
    std::vector<solvers::ssqp::Params>         _hyperparams;
    std::vector<std::shared_ptr<model::Model>> _problems;
};
}
}

#endif
