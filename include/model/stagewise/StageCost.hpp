#ifndef SSQP_MODEL_STAGEWISE_STAGE_COST_HPP
#define SSQP_MODEL_STAGEWISE_STAGE_COST_HPP

#include <stdexcept>
#include <typeinfo>

#include "model/stagewise/Function.hpp"

namespace ssqp
{
namespace model
{
namespace stagewise
{
/** General abstract constraint function for an optimization stage $k$: $\ell_k(\boldsymbol{x}, \boldsymbol{u})$
 * Defines the required functions for a stage cost, while providing 
 * default implementations for some
 */
class StageCost : public Function
{
  public:
    StageCost();
    StageCost(const std::string &name);

    // Set enabled status for StageCost
    // A stage always keeps at least one cost, so this has no effect if every
    // cost on the stage is disabled
    virtual void set_enabled(const bool enabled);

    // Whether this cost is enabled
    virtual bool enabled() const;

    // Set the forces and wrenches of the stage this cost is added to, in the
    // order they appear in the controls
    // Called by the model when it's finalized, once for every stage the cost
    // is added to; has no effect by default
    virtual void set_stage_forces(
      const std::vector<std::shared_ptr<Force>> &forces,
      const std::vector<std::shared_ptr<Force>> &wrenches);

    // A new copy of this cost, with the same parameters and stage forces,
    // that changes independently of it
    // Throws by default, for costs that cannot be copied
    virtual std::shared_ptr<StageCost> clone() const;

    // Cost function output size, always $1$
    uint output_size() const final
    {
        return 1;
    }

    // Get cost Jacobians with respect to $\boldsymbol{x}$ and $\boldsymbol{u}$, evaluated at
    // given $(\boldsymbol{x}, \boldsymbol{u})$: $\nabla_x \ell_k(\boldsymbol{x}, \boldsymbol{u})$ and $\nabla_u \ell_k(\boldsymbol{x}, \boldsymbol{u})$
    // Returns:
    //  dx: gradient with respect to $\boldsymbol{x}$, $n_{dx} \times 1$
    //  du: gradient with respect to $\boldsymbol{u}$, $n_u \times 1$
    virtual void gradient(ConstVecXRef x, ConstVecXRef u, VecX &dx,
                          VecX &du) const = 0;

    // Get cost function hessian matrix with respect to $\boldsymbol{xx}$, evaluated at given
    // $(\boldsymbol{x}, \boldsymbol{u})$:
    // $\nabla_{xx}^2 \ell_k(\boldsymbol{x}, \boldsymbol{u})$
    // Returns:
    //  Hxx: Hessian matrix, $n_{dx} \times n_{dx}$
    virtual void hessian_xx(ConstVecXRef x, ConstVecXRef u,
                            MatX &Hxx) const = 0;

    // Get cost function hessian matrix with respect to $\boldsymbol{xu}$, evaluated at given
    // $(\boldsymbol{x}, \boldsymbol{u})$:
    // $\nabla_{xu}^2 \ell_k(\boldsymbol{x}, \boldsymbol{u})$
    // Returns:
    //  Hxu: Hessian matrix, $n_{dx} \times n_u$
    virtual void hessian_xu(ConstVecXRef x, ConstVecXRef u,
                            MatX &Hxu) const = 0;

    // Get cost function hessian matrix with respect to $\boldsymbol{uu}$, evaluated at given
    // $(\boldsymbol{x}, \boldsymbol{u})$:
    // $\nabla_{uu}^2 \ell_k(\boldsymbol{x}, \boldsymbol{u})$
    // Returns:
    //  Huu: Hessian matrix, $n_u \times n_u$
    virtual void hessian_uu(ConstVecXRef x, ConstVecXRef u,
                            MatX &Huu) const = 0;

    // Add the cost gradients to dx and du, which must already be sized
    // $n_{dx}$ and $n_u$
    // Defaults to adding the output of gradient
    virtual void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                              VecXRef du) const;

    // Add $\nabla_{xx}^2 \ell_k(\boldsymbol{x}, \boldsymbol{u})$ to Hxx, which
    // must already be $n_{dx} \times n_{dx}$
    // Defaults to adding the output of hessian_xx
    virtual void add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                                MatXRef Hxx) const;

    // Add $\nabla_{xu}^2 \ell_k(\boldsymbol{x}, \boldsymbol{u})$ to Hxu, which
    // must already be $n_{dx} \times n_u$
    // Defaults to adding the output of hessian_xu
    virtual void add_hessian_xu(ConstVecXRef x, ConstVecXRef u,
                                MatXRef Hxu) const;

    // Add $\nabla_{uu}^2 \ell_k(\boldsymbol{x}, \boldsymbol{u})$ to Huu, which
    // must already be $n_u \times n_u$
    // Defaults to adding the output of hessian_uu
    virtual void add_hessian_uu(ConstVecXRef x, ConstVecXRef u,
                                MatXRef Huu) const;

    /** Parameters $\boldsymbol{\theta}$ of the cost, such as its weights and
     * references
     * The parameters may lie on a manifold, like a rotation reference, with 
     * the operator parameter_right_plus between them and their tangent vectors,
     * as for states
     * 
     * A cost has no parameters by default
     */

    // Size of the parameter vector $\boldsymbol{\theta}$
    virtual uint parameter_size() const;

    // Size of the parameter tangent vector, $n_{d\theta}$
    // Defaults to parameter_size
    virtual uint parameter_diff_size() const;

    // Write the parameter vector $\boldsymbol{\theta}$ (size $n_\theta$) to out
    virtual void parameters(VecX &out) const;

    // Set the parameter vector $\boldsymbol{\theta}$ (size $n_\theta$)
    virtual void update_parameters(ConstVecXRef theta);

    // The right plus operator $\boldsymbol{\theta} \oplus \boldsymbol{d\theta}$ (size $n_\theta$) between parameters and a
    // parameter tangent vector, written to out
    // Defaults to $\boldsymbol{\theta} + \boldsymbol{d\theta}$
    virtual void parameter_right_plus(ConstVecXRef theta, ConstVecXRef dtheta,
                                      VecX &out) const;

    /** Add the parameter gradient of the cost, $\nabla_{\theta} \ell_k$,
     * evaluated at given $(\boldsymbol{x}, \boldsymbol{u})$, to out, which must already be sized $n_{d\theta}$
     *
     * Defaults to central differences of the cost with a step of `step` along
     * each parameter tangent direction, which set the parameters while they
     * run and restore them afterwards
     */
    virtual void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                        const double step, VecXRef out);

    /** Add the product of the parameter Jacobian of the cost gradient with
     * $\boldsymbol{s}$, $\nabla_{\theta} (\boldsymbol{s}_x^\top \nabla_x \ell_k + \boldsymbol{s}_u^\top \nabla_u \ell_k)$, evaluated at given $(\boldsymbol{x}, \boldsymbol{u})$, to out, which must already
     * be sized $n_{d\theta}$
     *
     * Defaults to central differences of the gradient with a step of `step`
     * along each parameter tangent direction, which set the parameters while
     * they run and restore them afterwards
     */
    virtual void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                                ConstVecXRef s_x,
                                                ConstVecXRef s_u,
                                                const double step, VecXRef out);

  protected:
    bool        _enabled = true;
    static uint TOTAL;

    // A new copy of this cost as a T, for the clone of T
    // Throws if T is not the exact type of this cost, so that a subclass of
    // T that does not override clone is not copied as a T
    template<typename T>
    std::shared_ptr<StageCost> _clone_as() const;

  private:
    // Hold the outputs the default add methods add, one per output so that
    // each keeps its size between calls
    mutable VecX _add_scratch_dx, _add_scratch_du;
    mutable MatX _add_scratch_xx, _add_scratch_xu, _add_scratch_uu;

    // Parameters, perturbed parameters, tangent step, cost value and
    // gradients of the default add_parameter_gradient and
    // add_parameter_gradient_product, kept between calls
    VecX _param_scratch_theta, _param_scratch_perturbed, _param_scratch_step;
    VecX _param_scratch_value = VecX(1);
    VecX _param_scratch_dx, _param_scratch_du;
};

template<typename T>
std::shared_ptr<StageCost> StageCost::_clone_as() const
{
    if (typeid(*this) != typeid(T))
    {
        throw std::runtime_error("Cost " + _names[0] + " cannot be cloned");
    }
    return std::make_shared<T>(static_cast<const T &>(*this));
}
}
}
}

#endif