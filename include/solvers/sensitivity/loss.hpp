#ifndef SSQP_SOLVERS_SENSITIVITY_LOSS_HPP
#define SSQP_SOLVERS_SENSITIVITY_LOSS_HPP

#include <memory>
#include <vector>

#include "types.hpp"
#include "model/Model.hpp"
#include "model/stagewise/Merged.hpp"
#include "solvers/ssqp.hpp"
#include "solvers/sensitivity/ssqp_sensitivity.hpp"

namespace ssqp
{
namespace solvers
{
namespace sensitivity
{
/** Loss on the solution of an SSQP solve, made of stage costs
 * The loss is the sum of its costs over the stages they are added to,
 * evaluated at the solution a solver returned, as the costs of a model are
 *
 * A frozen loss holds copies of the costs it is given, so that later changes
 * to those costs do not reach it. A loss that is not frozen holds the costs
 * themselves and follows their changes, so it depends on the parameters of
 * any cost it shares with its model
 *
 * The loss gives the seed of its gradient with respect to the solution, for
 * ssqp_sensitivity::adjoint, and its own gradients with respect to the
 * initial state and the parameters of a cost, which add to those of
 * ssqp_sensitivity::initialStateGradient and ssqp_sensitivity::costGradient
 */
class loss
{
  public:
    // A loss on the solutions of model, which must be finalized
    // parameter_step is the step of the central differences that costs
    // without an analytic parameter gradient use
    loss(const model::Model &model, const bool frozen,
         const double parameter_step = 6e-6);

    // Add a new cost for stage k of StageCost type L
    // The loss holds the created cost itself, frozen or not
    // Returns: the created cost
    template<typename L, typename... Args>
    std::shared_ptr<model::stagewise::StageCost> addCost(const uint k,
                                                         Args &&...args);

    // Add a cost for stage k, or a copy of it if the loss is frozen
    // Throws if the loss is frozen and the cost cannot be cloned
    void addCost(const uint                                          k,
                 const std::shared_ptr<model::stagewise::StageCost> &cost);

    // Add a new running cost of StageCost type L
    // A running cost is a cost added to every non-terminal stage
    // The loss holds the created cost itself, frozen or not
    // Returns: the created cost
    template<typename L, typename... Args>
    std::shared_ptr<model::stagewise::StageCost> addRunningCost(Args &&...args);

    // Add a running cost, or a copy of it shared by every stage if the loss
    // is frozen
    // A running cost is a cost added to every non-terminal stage
    // Throws if the loss is frozen and the cost cannot be cloned
    void addRunningCost(
      const std::shared_ptr<model::stagewise::StageCost> &cost);

    // Whether the loss holds copies of the costs it is given
    bool frozen() const;

    // The sum of the costs of each stage, null for the stages without costs
    const std::vector<std::shared_ptr<model::stagewise::MergedStageCost>> &
    costs() const;

    // Value of the loss at the solution solver returned
    double value(const ssqp &solver) const;

    /** Seed of the loss at the solution solver returned, written to out
     * Holds the gradient of the loss with respect to the states after x_0 and
     * the controls, and zero on x_0 and the multipliers
     * out must have the model's dimensions
     */
    void seed(const ssqp &solver, ssqp_sensitivity::KKTVector &out) const;

    /** The loss's own gradient with respect to the initial state x_0, at the
     * solution solver returned, written to out
     * It is with respect to a tangent perturbation of x_0, and adds to the
     * result of ssqp_sensitivity::initialStateGradient
     */
    void directInitialStateGradient(const ssqp &solver, VecX &out) const;

    /** The loss's own gradient with respect to the parameters of cost, at the
     * solution solver returned, written to out
     * It sums over every stage the loss holds cost on, so it is zero unless
     * the loss holds cost itself, which a frozen loss only does for the costs
     * it created. It is with respect to a tangent perturbation of the
     * parameters, and adds to the result of ssqp_sensitivity::costGradient
     *
     * Costs without an analytic parameter gradient use central differences,
     * which set their parameters while they run
     */
    void directCostGradient(const ssqp                  &solver,
                            model::stagewise::StageCost &cost, VecX &out) const;

    /** Value of the loss at the solve sensitivity reads, and its gradient with
     * respect to the parameters of costs, written to out
     * The gradient of each cost takes parameter_diff_size entries of out, in
     * the order of costs. It sums over every stage of the model and the loss
     * that holds the cost
     *
     * If update is set, sensitivity reads the solver's last solve first, and
     * throws as ssqp_sensitivity::update does. Otherwise it must have read
     * the last solve already. sensitivity.state() tells how close the solve
     * is to a KKT point
     *
     * If direct is set, the loss's own gradient (see directCostGradient) is
     * added. It is zero unless the loss holds some of the costs itself
     */
    double gradient(
      ssqp_sensitivity &sensitivity,
      const std::vector<std::shared_ptr<model::stagewise::StageCost>> &costs,
      const bool update, const bool direct, VecX &out) const;

  protected:
    const model::Model &_model;
    const bool          _frozen;
    const double        _parameter_step;

    // The sum of the costs of each stage, null for the stages without costs
    std::vector<std::shared_ptr<model::stagewise::MergedStageCost>> _costs;

    // Controls of the terminal stage and their gradient, which are empty
    mutable VecX _no_controls;

    // The value of one stage, the control gradient of stage 0 and a cost's
    // parameter gradient on one stage, kept between calls
    mutable VecX _value_scratch = VecX(1);
    mutable VecX _control_gradient_scratch;
    mutable VecX _stage_parameter_gradient;

    // The seed and adjoint of gradient and the gradient of one cost from the
    // sensitivity and the loss itself, kept between calls
    mutable ssqp_sensitivity::KKTVector _seed_scratch, _adjoint_scratch;
    mutable VecX _cost_gradient_scratch, _direct_gradient_scratch;

    // Add a cost the loss holds as given to stage k
    void _add(const uint                                          k,
              const std::shared_ptr<model::stagewise::StageCost> &cost);

    // Throws if solver is not on the loss's model
    void _check_solver(const ssqp &solver) const;
};
}
}
}

#include "src/solvers/sensitivity/loss.tpp"

#endif
