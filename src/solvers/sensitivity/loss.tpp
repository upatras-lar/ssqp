#include <type_traits>

namespace ssqp
{
namespace solvers
{
namespace sensitivity
{
template<typename L, typename... Args>
std::shared_ptr<model::stagewise::StageCost> loss::addCost(const uint k,
                                                           Args &&...args)
{
    static_assert(std::is_base_of_v<model::stagewise::StageCost, L>,
                  "Invalid cost");

    std::shared_ptr<model::stagewise::StageCost> cost =
      std::make_shared<L>(std::forward<Args>(args)...);

    _add(k, cost);

    return cost;
}

template<typename L, typename... Args>
std::shared_ptr<model::stagewise::StageCost> loss::addRunningCost(
  Args &&...args)
{
    static_assert(std::is_base_of_v<model::stagewise::StageCost, L>,
                  "Invalid cost");

    std::shared_ptr<model::stagewise::StageCost> cost =
      std::make_shared<L>(std::forward<Args>(args)...);

    for (uint k = 0; k < _model.horizon(); ++k)
    {
        _add(k, cost);
    }

    return cost;
}
}
}
}
