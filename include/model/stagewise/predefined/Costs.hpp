#ifndef SSQP_MODEL_STAGEWISE_PREDEFINED_COSTS_HPP
#define SSQP_MODEL_STAGEWISE_PREDEFINED_COSTS_HPP

#include <memory>

#include "types.hpp"
#include "pinocchio_wrapper/PinocchioWrapper.hpp"
#include "model/Model.hpp"
#include "model/stagewise/StageCost.hpp"

namespace ssqp
{
namespace model
{
namespace stagewise
{
namespace predefined
{
namespace costs
{
// Note: The $\odot$ symbol below denoted the element-wise product

// Base of the predefined costs, which implement the methods that write to or
// add to outputs that are already sized
// The methods that set their outputs size them and call those, and the
// Hessians default to zero
class PredefinedStageCost : public StageCost
{
  public:
    PredefinedStageCost(const Model &model, const std::string &name);

    void evaluate(ConstVecXRef x, ConstVecXRef u, VecX &out) const override;
    void gradient(ConstVecXRef x, ConstVecXRef u, VecX &dx,
                  VecX &du) const override;
    void hessian_xx(ConstVecXRef x, ConstVecXRef u, MatX &Hxx) const override;
    void hessian_xu(ConstVecXRef x, ConstVecXRef u, MatX &Hxu) const override;
    void hessian_uu(ConstVecXRef x, ConstVecXRef u, MatX &Huu) const override;

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override = 0;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override   = 0;
    void add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxx) const override;
    void add_hessian_xu(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxu) const override;
    void add_hessian_uu(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Huu) const override;

  protected:
    // Size of the state difference
    const uint _ndx;
};

/** Predefined squared joint angle cost
 *
 * Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot \boldsymbol{x}_{ang} \rVert_2^2$
 * 
 * where:
 *  - $\boldsymbol{x}_{ang}$ is the angular (position) part of the state
 *    Note that this will ignore the first 7 elements if the model has a 
 *    floating base
 *  - $\boldsymbol{w}$ is the weight on the angular term
 * 
 * Assumes:
 *  - The model joint configuration is the first part of the state vector (size
 *    `model.nq()`), appearing after the floating base (if present)
 *
 * Parameters $\boldsymbol{\theta}$: the weight $\boldsymbol{w}$
 */
class SquaredJointAngleCost : public PredefinedStageCost
{
  public:
    SquaredJointAngleCost(const Model &model, const double weight,
                          const std::string &name = "");
    SquaredJointAngleCost(const Model &model, const VecX &weight,
                          const std::string &name = "");

    void set_weight(const double weight);
    void set_weight(const VecX &weight);

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override;
    void add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxx) const override;

    std::shared_ptr<StageCost> clone() const override;

    uint parameter_size() const override;
    void parameters(VecX &out) const override;
    void update_parameters(ConstVecXRef theta) override;
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override;
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step,
                                        VecXRef      out) override;

  protected:
    const bool _free_flyer;
    const uint _nq, _nv;
    VecX       _weight;
};

/** Predefined squared joint velocity cost
 *
 * Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot \boldsymbol{x}_{vel} \rVert_2^2$
 * 
 * where:
 *  - $\boldsymbol{x}_{vel}$ is the velocity part of the state
 *  - $\boldsymbol{w}$ is the weight on the velocity term
 * 
 * Assumes:
 *  - The model joint velocity is the final part of the state vector (size
 *    `model.nv()`)
 *
 * Parameters $\boldsymbol{\theta}$: the weight $\boldsymbol{w}$
 */
class SquaredJointVelocityCost : public PredefinedStageCost
{
  public:
    SquaredJointVelocityCost(const Model &model, const double weight,
                             const std::string &name = "");
    SquaredJointVelocityCost(const Model &model, const VecX &weight,
                             const std::string &name = "");

    void set_weight(const double weight);
    void set_weight(const VecX &weight);

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override;
    void add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxx) const override;

    std::shared_ptr<StageCost> clone() const override;

    uint parameter_size() const override;
    void parameters(VecX &out) const override;
    void update_parameters(ConstVecXRef theta) override;
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override;
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step,
                                        VecXRef      out) override;

  protected:
    const uint _nv, _njoints;
    VecX       _weight;
};

/** Predefined squared control cost
 *
 * Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot \boldsymbol{u}_{ctrl} \rVert_2^2$
 * 
 * where:
 *  - $\boldsymbol{u}_{ctrl}$ is the control part of the controls
 *  - $\boldsymbol{w}$ is the weight on the control term
 * 
 * Assumes:
 *  - The model control is the first part of the control vector (size
 *    `model.nu()`)
 *
 * Parameters $\boldsymbol{\theta}$: the weight $\boldsymbol{w}$
 */
class SquaredControlCost : public PredefinedStageCost
{
  public:
    SquaredControlCost(const Model &model, const double weight,
                       const std::string &name = "");
    SquaredControlCost(const Model &model, const VecX &weight,
                       const std::string &name = "");

    void set_weight(const double weight);
    void set_weight(const VecX &weight);

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override;
    void add_hessian_uu(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Huu) const override;

    std::shared_ptr<StageCost> clone() const override;

    uint parameter_size() const override;
    void parameters(VecX &out) const override;
    void update_parameters(ConstVecXRef theta) override;
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override;
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step,
                                        VecXRef      out) override;

  protected:
    const uint _nu;
    VecX       _weight;
};

/** Predefined squared torque cost
 *
 * Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot \boldsymbol{\tau} \rVert_2^2$
 * where:
 *  - $\boldsymbol{\tau}$ is the actuated-joint torque of the given state and
 *    controls (see Model::getActuatedTorqueVector), of size `model.nu()`
 *  - $\boldsymbol{w}$ is the weight on the torque term
 *
 * The torque depends on the model's solver mode:
 *  - Forward Dynamics: the non-force part of the controls
 *  - Inverse Dynamics: the inverse dynamics torque of every joint, base
 *    included
 *  - Reduced Inverse Dynamics: the inverse dynamics torque of the actuated
 *    joints
 *
 * Assumes:
 *  - The model is not in Kinematics mode
 *
 * The torque accounts for the forces of the stage the cost is added to, which
 * the model passes in when it's finalized. A single instance can only be
 * added to several stages if they all have the same forces, so construct one
 * instance per stage otherwise
 *
 * Parameters $\boldsymbol{\theta}$: the weight $\boldsymbol{w}$
 */
class SquaredTorqueCost : public PredefinedStageCost
{
  public:
    SquaredTorqueCost(const Model &model, const double weight,
                      const std::string &name = "");
    SquaredTorqueCost(const Model &model, const VecX &weight,
                      const std::string &name = "");

    void set_weight(const double weight);
    void set_weight(const VecX &weight);

    // Throws if the cost was already given different forces by another stage
    void set_stage_forces(const StageForces &stage_forces) override;

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override;
    void add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxx) const override;
    void add_hessian_xu(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxu) const override;
    void add_hessian_uu(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Huu) const override;

    std::shared_ptr<StageCost> clone() const override;

    uint parameter_size() const override;
    void parameters(VecX &out) const override;
    void update_parameters(ConstVecXRef theta) override;
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override;
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step,
                                        VecXRef      out) override;

  protected:
    const Model *_model;
    const uint   _nq, _nv, _nu;
    VecX         _weight;

    // Forces of the stages this cost is added to
    StageForces _stage_forces;
    bool        _has_stage_forces = false;

    // Holds the torque, sized once by the constructor
    mutable VecX _tau_scratch;

    // Torque derivatives and their product with a direction, for the
    // parameter gradient product
    MatX _dtau_dx_scratch, _dtau_du_scratch;
    VecX _dtau_s_scratch;
};

/** Predefined squared acceleration cost
 *
 * Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot \boldsymbol{a} \rVert_2^2$
 * where:
 *  - $\boldsymbol{a}$ is the full acceleration of the given state and
 *    controls (see Model::getFullAccelerationVector), of size `model.nv()`
 *  - $\boldsymbol{w}$ is the weight on the acceleration term
 *
 * The acceleration depends on the model's solver mode:
 *  - Forward Dynamics: the forward dynamics acceleration
 *  - Inverse Dynamics: the non-force part of the controls
 *  - Reduced Inverse Dynamics: the actuated accelerations in the controls,
 *    along with the base and unactuated accelerations they imply
 *
 * Assumes:
 *  - The model is not in Kinematics mode
 *
 * The acceleration accounts for the forces of the stage the cost is added to,
 * which the model passes in when it's finalized. A single instance can only
 * be added to several stages if they all have the same forces, so construct
 * one instance per stage otherwise
 *
 * The Hessians use the Gauss-Newton approximation, which drops the second
 * derivatives of the acceleration
 *
 * Parameters $\boldsymbol{\theta}$: the weight $\boldsymbol{w}$
 */
class SquaredAccelerationCost : public PredefinedStageCost
{
  public:
    SquaredAccelerationCost(const Model &model, const double weight,
                            const std::string &name = "");
    SquaredAccelerationCost(const Model &model, const VecX &weight,
                            const std::string &name = "");

    void set_weight(const double weight);
    void set_weight(const VecX &weight);

    // Throws if the cost was already given different forces by another stage
    void set_stage_forces(const StageForces &stage_forces) override;

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override;
    void add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxx) const override;
    void add_hessian_xu(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxu) const override;
    void add_hessian_uu(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Huu) const override;

    std::shared_ptr<StageCost> clone() const override;

    uint parameter_size() const override;
    void parameters(VecX &out) const override;
    void update_parameters(ConstVecXRef theta) override;
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override;
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step,
                                        VecXRef      out) override;

  protected:
    const Model *_model;
    const uint   _nv;
    VecX         _weight;

    // Forces of the stages this cost is added to
    StageForces _stage_forces;
    bool        _has_stage_forces = false;

    // Holds the acceleration, sized once by the constructor
    mutable VecX _a_scratch;

    // Acceleration derivatives, and their rows scaled by the squared weights
    mutable MatX _da_dx_scratch, _da_du_scratch, _weighted_jac_scratch;

    // Product of the acceleration derivatives with a direction, for the
    // parameter gradient product
    VecX _da_s_scratch;
};

/** Predefined squared force cost
 *
 * Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot \boldsymbol{u}_{f} \rVert_2^2$
 * 
 * where:
 *  - $\boldsymbol{u}_{f}$ is the force part of the controls
 *  - $\boldsymbol{w}$ is the weight on the force term
 * 
 * Assumes:
 *  - The model forces make up the second and final part of the control vector,
 *    following the control part of size `model.nu()`, for any remaining
 *    elements
 *
 * Parameters $\boldsymbol{\theta}$: the weight $\boldsymbol{w}$, which is a single entry when the cost has one 
 * weight for every force
 */
class SquaredForceCost : public PredefinedStageCost
{
  public:
    SquaredForceCost(const Model &model, const double weight,
                     const std::string &name = "");
    SquaredForceCost(const Model &model, const VecX &weight,
                     const std::string &name = "");

    void set_weight(const double weight);
    void set_weight(const VecX &weight);

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override;
    void add_hessian_uu(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Huu) const override;

    std::shared_ptr<StageCost> clone() const override;

    uint parameter_size() const override;
    void parameters(VecX &out) const override;
    void update_parameters(ConstVecXRef theta) override;
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override;
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step,
                                        VecXRef      out) override;

  protected:
    const uint _nv, _nu;
    double     _weight;
    VecX       _weight_vec;
    bool       _single_weight;
};

/** Predefined squared configuration error cost
 *
 * Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot (\boldsymbol{q} - \boldsymbol{q}_d)\rVert_2^2$
 * 
 * where:
 *  - $\boldsymbol{q}$ is the configuration part of the state
 *  - $\boldsymbol{q}_d$ is the desired configuration
 *  - $\boldsymbol{w}$ is the weight for the configuration error
 * 
 * Assumes:
 *  - The model joint configuration is the first part of the state vector (size
 *    `model.nq()`)
 *
 * Parameters $\boldsymbol{\theta}$: the weight $\boldsymbol{w}$, then the desired configuration $\boldsymbol{q}_d$, with the 
 * tangent step of the model's integrate
 * 
 * The parameter gradient product of the reference uses the Gauss-Newton
 * approximation, like the Hessian, which drops the terms with the second derivative of the
 * difference
 */
class SquaredConfigurationErrorCost : public PredefinedStageCost
{
  public:
    SquaredConfigurationErrorCost(const Model       &model,
                                  const VecX        &desired_configuration,
                                  const double       weight,
                                  const std::string &name = "");
    SquaredConfigurationErrorCost(const Model       &model,
                                  const VecX        &desired_configuration,
                                  const VecX        &weight,
                                  const std::string &name = "");

    void set_desired_configuration(const VecX &desired_configuration);
    void set_weight(const double weight);
    void set_weight(const VecX &weight);

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override;
    void add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxx) const override;

    std::shared_ptr<StageCost> clone() const override;

    uint parameter_size() const override;
    uint parameter_diff_size() const override;
    void parameters(VecX &out) const override;
    void update_parameters(ConstVecXRef theta) override;
    void parameter_right_plus(ConstVecXRef theta, ConstVecXRef dtheta,
                              VecX &out) const override;
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override;
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step,
                                        VecXRef      out) override;

  protected:
    const Model *_model;
    const uint   _nq, _nv;
    VecX         _desired_configuration;
    VecX         _full_desired_configuration;
    const bool   _free_flyer;
    VecX         _weight;

    // Scratch for the difference, sized once by the constructor, and for the
    // difference Jacobian and its weighted rows
    mutable VecX _diff_scratch;
    mutable MatX _jac_scratch, _weighted_jac_scratch;

    // Scratch for the parameter gradient product, the difference Jacobian over
    // the desired configuration and the error's Jacobian along s, and for the
    // full configuration, tangent step and result of parameter_right_plus
    MatX         _desired_jac_scratch;
    VecX         _error_step_scratch;
    mutable VecX _plus_q_scratch, _plus_v_scratch, _plus_out_scratch;
};

/** Predefined squared floating base translation error cost
 *
 * Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot R^\top (\boldsymbol{t}_f - \boldsymbol{t}_d)\rVert_2^2$
 *
 * where:
 *  - $\boldsymbol{t}_f$ is the floating base translation (in $\mathcal{R}^3$)
 *  - $\boldsymbol{t}_d$ is the desired translation of the floating base (in $\mathcal{R}^3$)
 *  - $\boldsymbol{w}$ is the weight on the translation error
 *  - $R$ is the rotation of the reference frame the error is expressed in
 *    (World, Fixed, Local or Base, identity for World, with Local and Base
 *    both the base's axes)
 *
 * Assumes:
 *  - The model joint configuration is the first part of the state vector (size
 *    `model.nq()`)
 *  - The floating base translation is extracted from the base pose of the model
 *    state representation
 *
 * Parameters $\boldsymbol{\theta}$: the weight $\boldsymbol{w}$, then the desired translation $\boldsymbol{t}_d$
 */
class FloatingBaseSquaredTranslationErrorCost : public PredefinedStageCost
{
  public:
    FloatingBaseSquaredTranslationErrorCost(
      const Model &model, const Vec3 &desired_translation, const double weight,
      const ReferenceFrame &reference_frame = ReferenceFrame::World,
      const std::string &name               = "");

    FloatingBaseSquaredTranslationErrorCost(
      const Model &model, const Vec3 &desired_translation, const Vec3 &weight,
      const ReferenceFrame &reference_frame = ReferenceFrame::World,
      const std::string &name               = "");

    void set_desired_translation(const Vec3 &desired_translation);
    void set_weight(const double weight);
    void set_weight(const Vec3 &weight);
    void set_reference_frame(const ReferenceFrame &reference_frame);

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override;
    void add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxx) const override;

    std::shared_ptr<StageCost> clone() const override;

    uint parameter_size() const override;
    void parameters(VecX &out) const override;
    void update_parameters(ConstVecXRef theta) override;
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override;
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step,
                                        VecXRef      out) override;

  protected:
    const Model   *_model;
    const uint     _nq, _nv;
    Vec3           _desired_translation;
    Vec3           _weight;
    ReferenceFrame _reference_frame;
};

/** Predefined squared floating base rotation error cost
 *
 * Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot \log_{SO(3)}(R_f^\top R_d)\rVert_2^2$
 *
 * where:
 *  - $R_f$ is the floating base rotation (in $\mathit{SO3}$)
 *  - $R_d$ is the desired rotation of the floating base (in $\mathit{SO3}$)
 *  - $\boldsymbol{w}$ is the weight on the rotation error
 *
 * Assumes:
 *  - The model joint configuration is the first part of the state vector (size
 *    `model.nq()`)
 *  - The floating base orientation is extracted from the base pose of the model
 *    state representation
 *
 * Parameters $\boldsymbol{\theta}$: the weight $\boldsymbol{w}$, then the desired rotation $R_d$ as a quaternion 
 * (x, y, z, w), with the tangent step $R_d \operatorname{Exp}(\boldsymbol{\delta})$
 * 
 * The parameter gradient product of the reference uses the Gauss-Newton
 * approximation, like the Hessian, which drops the terms with the second derivative of the log
 */
class FloatingBaseSquaredRotationErrorCost : public PredefinedStageCost
{
  public:
    FloatingBaseSquaredRotationErrorCost(const Model       &model,
                                         const Mat3        &desired_rotation,
                                         const double       weight,
                                         const std::string &name = "");

    FloatingBaseSquaredRotationErrorCost(const Model       &model,
                                         const Mat3        &desired_rotation,
                                         const Vec3        &weight,
                                         const std::string &name = "");

    void set_desired_rotation(const Mat3 &desired_rotation);
    void set_weight(const double weight);
    void set_weight(const Vec3 &weight);

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override;
    // Hessians use GN approximation
    void add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxx) const override;

    std::shared_ptr<StageCost> clone() const override;

    uint parameter_size() const override;
    uint parameter_diff_size() const override;
    void parameters(VecX &out) const override;
    void update_parameters(ConstVecXRef theta) override;
    void parameter_right_plus(ConstVecXRef theta, ConstVecXRef dtheta,
                              VecX &out) const override;
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override;
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step,
                                        VecXRef      out) override;

  protected:
    const Model *_model;
    const uint   _nq, _nv;
    Mat3         _desired_rotation;
    Vec3         _weight;
};

/** Predefined squared floating base pose error cost
 *
 * Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} D^\top W D$
 *
 * where:
 *  - $D = \log_{SE(3)} T_d^{-1}T$
 *  - $T$ is the floating base pose (in $\mathit{SE3}$)
 *  - $T_d$ is the desired floating base pose (in $\mathit{SE3}$)
 *  - $W$ is a weight matrix, made up of parameters $w_p$ for translation and $w_r$
 *    for rotation
 *
 * Assumes:
 *  - The model joint configuration is the first part of the state vector (size
 *    `model.nq()`)
 *
 * Parameters $\boldsymbol{\theta}$: the diagonal of $W$, then the desired pose $T_d$ as its 
 * translation and its rotation as a quaternion (x, y, z, w), with the tangent
 * step $T_d \operatorname{Exp}(\boldsymbol{\delta})$, linear part first. The tangent is in the
 * frame of $T_d$, so the linear part of a parameter gradient is $R_d^\top$ times the gradient
 * with respect to the translation in world coordinates
 *
 * The parameter gradient product of the reference uses the Gauss-Newton
 * approximation, like the Hessian, which drops the terms with the second derivative of the log
 */
class FloatingBaseSquaredPoseErrorCost : public PredefinedStageCost
{
  public:
    FloatingBaseSquaredPoseErrorCost(const Model       &model,
                                     const Mat4        &desired_pose,
                                     const double       weight,
                                     const std::string &name = "");

    FloatingBaseSquaredPoseErrorCost(const Model       &model,
                                     const Mat4        &desired_pose,
                                     const double       translation_weight,
                                     const double       rotation_weight,
                                     const std::string &name = "");

    FloatingBaseSquaredPoseErrorCost(const Model       &model,
                                     const Mat4        &desired_pose,
                                     const Vec6        &weight,
                                     const std::string &name = "");

    FloatingBaseSquaredPoseErrorCost(const Model       &model,
                                     const Vec3        &desired_translation,
                                     const Mat3        &desired_rotation,
                                     const double       weight,
                                     const std::string &name = "");

    FloatingBaseSquaredPoseErrorCost(const Model       &model,
                                     const Vec3        &desired_translation,
                                     const Mat3        &desired_rotation,
                                     const double       translation_weight,
                                     const double       rotation_weight,
                                     const std::string &name = "");

    FloatingBaseSquaredPoseErrorCost(const Model       &model,
                                     const Vec3        &desired_translation,
                                     const Mat3        &desired_rotation,
                                     const Vec6        &weight,
                                     const std::string &name = "");

    void set_desired_pose(const Mat4 &desired_pose);
    void set_desired_translation(const Vec3 &desired_translation);
    void set_desired_rotation(const Mat3 &desired_rotation);
    void set_translation_weight(const double translation_weight);
    void set_rotation_weight(const double rotation_weight);
    void set_weight(const double weight);
    void set_weight(const Vec6 &weight);

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override;
    // Hessians use GN approximation
    void add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxx) const override;

    std::shared_ptr<StageCost> clone() const override;

    uint parameter_size() const override;
    uint parameter_diff_size() const override;
    void parameters(VecX &out) const override;
    void update_parameters(ConstVecXRef theta) override;
    void parameter_right_plus(ConstVecXRef theta, ConstVecXRef dtheta,
                              VecX &out) const override;
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override;
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step,
                                        VecXRef      out) override;

  protected:
    const Model *_model;
    const uint   _nq, _nv;
    Mat4         _desired_pose, _desired_pose_inv;
    Mat6         _weight;
};

/** Predefined squared floating base velocity error cost
 *
 * Defines the cost term
 * $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot (\boldsymbol{v}_b - \boldsymbol{v}_d)\rVert_2^2$
 *
 * where:
 *  - $\boldsymbol{v}_b$ is the floating base velocity (in $\mathcal{R}^6$), with
 *    its linear and angular parts expressed in the reference frame (Local or
 *    Base by default, both the base frame, World or Fixed)
 *  - $\boldsymbol{v}_d$ is the desired floating base velocity (in $\mathcal{R}^6$),
 *    expressed in the same reference frame
 *  - $\boldsymbol{w}$ is the weight on the velocity error
 *
 * Assumes:
 *  - The model joint configuration is the first part of the state vector (size
 *    `model.nq()`)
 *  - The model joint velocity is the final part of the state vector (size
 *    `model.nv()`)
 *
 * Parameters $\boldsymbol{\theta}$: the weight $\boldsymbol{w}$, then the desired velocity $\boldsymbol{v}_d$
 */
class FloatingBaseSquaredVelocityErrorCost : public PredefinedStageCost
{
  public:
    FloatingBaseSquaredVelocityErrorCost(
      const Model &model, const Vec6 &desired_velocity, const double weight,
      const ReferenceFrame &reference_frame = ReferenceFrame::Local,
      const std::string &name               = "");

    FloatingBaseSquaredVelocityErrorCost(
      const Model &model, const Vec6 &desired_velocity, const Vec6 &weight,
      const ReferenceFrame &reference_frame = ReferenceFrame::Local,
      const std::string &name               = "");

    void set_desired_velocity(const Vec6 &desired_velocity);
    void set_weight(const double weight);
    void set_weight(const Vec6 &weight);
    void set_reference_frame(const ReferenceFrame &reference_frame);

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override;
    void add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxx) const override;

    std::shared_ptr<StageCost> clone() const override;

    uint parameter_size() const override;
    void parameters(VecX &out) const override;
    void update_parameters(ConstVecXRef theta) override;
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override;
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step,
                                        VecXRef      out) override;

  protected:
    const Model   *_model;
    const uint     _nq, _nv;
    Vec6           _desired_velocity;
    Vec6           _weight;
    ReferenceFrame _reference_frame;
};

/** Predefined squared frame translation error cost
 *
 * Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot R^\top (\boldsymbol{t} - \boldsymbol{t}_d)\rVert_2^2$
 *
 * where:
 *  - $\boldsymbol{t}$ is the frame translation for a given frame of the model (in $\mathcal{R}^3$)
 *  - $\boldsymbol{t}_d$ is the desired translation for that frame (in $\mathcal{R}^3$)
 *  - $\boldsymbol{w}$ is the weight on the translation error
 *  - $R$ is the rotation of the reference frame the error is expressed in
 *    (World, Fixed, Local or Base, identity for World)
 *
 * Assumes:
 *  - The model joint configuration is the first part of the state vector (size
 *    `model.nq()`)
 *
 * Parameters $\boldsymbol{\theta}$: the weight $\boldsymbol{w}$, then the desired translation $\boldsymbol{t}_d$
 */
class FrameSquaredTranslationErrorCost : public PredefinedStageCost
{
  public:
    FrameSquaredTranslationErrorCost(
      const Model &model, const std::string &frame,
      const Vec3 &desired_translation, const double weight,
      const ReferenceFrame &reference_frame = ReferenceFrame::World,
      const std::string &name               = "");
    FrameSquaredTranslationErrorCost(
      const Model &model, const std::string &frame,
      const Vec3 &desired_translation, const Vec3 &weight,
      const ReferenceFrame &reference_frame = ReferenceFrame::World,
      const std::string &name               = "");

    void set_desired_translation(const Vec3 &desired_translation);
    void set_weight(const double weight);
    void set_weight(const Vec3 &weight);
    void set_reference_frame(const ReferenceFrame &reference_frame);

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override;
    void add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxx) const override;

    std::shared_ptr<StageCost> clone() const override;

    uint parameter_size() const override;
    void parameters(VecX &out) const override;
    void update_parameters(ConstVecXRef theta) override;
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override;
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step,
                                        VecXRef      out) override;

  protected:
    const Model      *_model;
    const uint        _nq, _nv;
    Vec3              _desired_translation;
    const std::string _frame;
    const uint        _frame_id;
    Vec3              _weight;
    ReferenceFrame    _reference_frame;
    mutable MatX      _jac_scratch;

    // Scratch for the error Jacobian, and its transpose times the squared
    // weights
    mutable MatX _error_jac_scratch, _weighted_jac_scratch;
};

/** Predefined squared frame terrain height error cost
 *
 * Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} w^2 (p_z - h(p_x, p_y) - d_d)^2$
 *
 * where:
 *  - $\boldsymbol{p}$ is the frame translation for a given frame of the model (in $\mathcal{R}^3$)
 *  - $h$ is the height of the terrain at the frame's horizontal position, the
 *    model's terrain unless the cost is given one of its own
 *  - $d_d$ is the desired height of the frame above the terrain
 *  - $w$ is the weight on the height error
 *
 * Assumes:
 *  - The model joint configuration is the first part of the state vector (size
 *    `model.nq()`)
 *
 * Parameters $\boldsymbol{\theta}$: the weight $w$, then the desired height $d_d$
 */
class FrameSquaredTerrainHeightErrorCost : public PredefinedStageCost
{
  public:
    FrameSquaredTerrainHeightErrorCost(const Model       &model,
                                       const std::string &frame,
                                       const double       desired_height,
                                       const double       weight,
                                       const std::string &name = "");

    void set_desired_height(const double desired_height);
    void set_weight(const double weight);

    // Terrain used by this cost in place of the model's terrain
    // A null terrain restores the model's terrain
    void set_terrain(const std::shared_ptr<terrain::Terrain> &terrain);

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override;
    void add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxx) const override;

    std::shared_ptr<StageCost> clone() const override;

    uint parameter_size() const override;
    void parameters(VecX &out) const override;
    void update_parameters(ConstVecXRef theta) override;
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override;
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step,
                                        VecXRef      out) override;

  protected:
    const Model      *_model;
    const uint        _nq, _nv;
    const std::string _frame;
    const uint        _frame_id;
    double            _desired_height;
    double            _weight;
    mutable MatX      _jac_scratch;

    // Scratch for the gradient of the height above the terrain
    mutable VecX _height_grad_scratch;

    std::shared_ptr<terrain::Terrain> _terrain;

    std::shared_ptr<terrain::Terrain> cost_terrain() const;
};

/** Predefined squared frame rotation error cost
 *
 * Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot \log_{SO(3)}R^\top R_d\rVert_2^2$
 * 
 * where:
 *  - $R$ is the frame rotation for a given frame of the model (in $\mathit{SO3}$)
 *  - $R_d$ is the desired rotation for that frame (in $\mathit{SO3}$)
 *  - $\boldsymbol{w}$ is the weight on the rotation error
 *
 * Assumes:
 *  - The model joint configuration is the first part of the state vector (size
 *    `model.nq()`)
 *
 * Parameters $\boldsymbol{\theta}$: the weight $\boldsymbol{w}$, then the desired rotation $R_d$ as a quaternion 
 * (x, y, z, w), with the tangent step $R_d \operatorname{Exp}(\boldsymbol{\delta})$
 * 
 * The parameter gradient product of the reference uses the Gauss-Newton
 * approximation, like the Hessian, which drops the terms with the second derivative of the log
 */
class FrameSquaredRotationErrorCost : public PredefinedStageCost
{
  public:
    FrameSquaredRotationErrorCost(const Model &model, const std::string &frame,
                                  const Mat3        &desired_rotation,
                                  const double       weight,
                                  const std::string &name = "");

    FrameSquaredRotationErrorCost(const Model &model, const std::string &frame,
                                  const Mat3        &desired_rotation,
                                  const Vec3        &weight,
                                  const std::string &name = "");

    void set_desired_rotation(const Mat3 &desired_rotation);
    void set_weight(const double weight);
    void set_weight(const Vec3 &weight);

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override;
    // Hessians use GN approximation
    void add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxx) const override;

    std::shared_ptr<StageCost> clone() const override;

    uint parameter_size() const override;
    uint parameter_diff_size() const override;
    void parameters(VecX &out) const override;
    void update_parameters(ConstVecXRef theta) override;
    void parameter_right_plus(ConstVecXRef theta, ConstVecXRef dtheta,
                              VecX &out) const override;
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override;
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step,
                                        VecXRef      out) override;

  protected:
    const Model      *_model;
    const uint        _nq, _nv;
    Mat3              _desired_rotation;
    const std::string _frame;
    const uint        _frame_id;
    Vec3              _weight;
    mutable MatX      _jac_scratch;
};

/** Predefined squared frame pose error cost
 *
 * Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} D^\top W D$
 * 
 * where:
 *  - $D = \log_{SE(3)} T_d^{-1}T$
 *  - $T$ is the frame pose for a given frame of the model (in $\mathit{SE3}$)
 *  - $T_d$ is the desired pose for that frame (in $\mathit{SE3}$)
 *  - $W$ is a weight matrix, made up of parameters $w_p$ for translation and $w_r$
 *    for rotation
 *
 * Assumes:
 *  - The model joint configuration is the first part of the state vector (size
 *    `model.nq()`)
 *
 * Parameters $\boldsymbol{\theta}$: the diagonal of $W$, then the desired pose $T_d$ as its translation
 * and its rotation as a quaternion (x, y, z, w), with the tangent step
 * $T_d \operatorname{Exp}(\boldsymbol{\delta})$, linear part first. The tangent is in the frame of $T_d$,
 * so the linear part of a parameter gradient is $R_d^\top$ times the gradient with respect to the
 * translation in world coordinates
 *
 * The parameter gradient product of the reference uses the Gauss-Newton
 * approximation, like the Hessian, which drops the terms with the second derivative of the log
 */
class FrameSquaredPoseErrorCost : public PredefinedStageCost
{
  public:
    FrameSquaredPoseErrorCost(const Model &model, const std::string &frame,
                              const Mat4 &desired_pose, const double weight,
                              const std::string &name = "");

    FrameSquaredPoseErrorCost(const Model &model, const std::string &frame,
                              const Mat4        &desired_pose,
                              const double       translation_weight,
                              const double       rotation_weight,
                              const std::string &name = "");

    FrameSquaredPoseErrorCost(const Model &model, const std::string &frame,
                              const Mat4 &desired_pose, const Vec6 &weight,
                              const std::string &name = "");

    FrameSquaredPoseErrorCost(const Model &model, const std::string &frame,
                              const Vec3 &desired_translation,
                              const Mat3 &desired_rotation, const double weight,
                              const std::string &name = "");

    FrameSquaredPoseErrorCost(const Model &model, const std::string &frame,
                              const Vec3        &desired_translation,
                              const Mat3        &desired_rotation,
                              const double       translation_weight,
                              const double       rotation_weight,
                              const std::string &name = "");

    FrameSquaredPoseErrorCost(const Model &model, const std::string &frame,
                              const Vec3 &desired_translation,
                              const Mat3 &desired_rotation, const Vec6 &weight,
                              const std::string &name = "");

    void set_desired_pose(const Mat4 &desired_pose);
    void set_desired_translation(const Vec3 &desired_translation);
    void set_desired_rotation(const Mat3 &desired_rotation);
    void set_translation_weight(const double translation_weight);
    void set_rotation_weight(const double rotation_weight);
    void set_weight(const double weight);
    void set_weight(const Vec6 &weight);

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override;
    // Hessians use GN approximation
    void add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxx) const override;

    std::shared_ptr<StageCost> clone() const override;

    uint parameter_size() const override;
    uint parameter_diff_size() const override;
    void parameters(VecX &out) const override;
    void update_parameters(ConstVecXRef theta) override;
    void parameter_right_plus(ConstVecXRef theta, ConstVecXRef dtheta,
                              VecX &out) const override;
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override;
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step,
                                        VecXRef      out) override;

  protected:
    const Model      *_model;
    const uint        _nq, _nv;
    Mat4              _desired_pose, _desired_pose_inv;
    const std::string _frame;
    const uint        _frame_id;
    Mat6              _weight;
    mutable MatX      _jac_scratch;

    // Scratch for the error Jacobian, and its transpose times the weight
    mutable MatX _error_jac_scratch, _weighted_jac_scratch;
};

/** Predefined squared frame velocity error cost
 *
 * Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot (\boldsymbol{v}_f - \boldsymbol{v}_d)\rVert_2^2$
 * 
 * where:
 *  - $\boldsymbol{v}_f$ is the frame velocity for a given frame of the model
 *    (in $\mathcal{R}^6$), with its linear and angular parts expressed in the
 *    reference frame (World by default, Local, Fixed or Base)
 *  - $\boldsymbol{v}_d$ is the desired velocity for that frame (in $\mathcal{R}^6$),
 *    expressed in the same reference frame
 *  - $\boldsymbol{w}$ is the weight on the velocity error
 *
 * Assumes:
 *  - The model joint configuration is the first part of the state vector (size
 *    `model.nq()`)
 *  - The model joint velocity is the final part of the state vector (size
 *    `model.nv()`)
 *
 * Parameters $\boldsymbol{\theta}$: the weight $\boldsymbol{w}$, then the desired velocity $\boldsymbol{v}_d$
 */
class FrameSquaredVelocityErrorCost : public PredefinedStageCost
{
  public:
    FrameSquaredVelocityErrorCost(
      const Model &model, const std::string &frame,
      const Vec6 &desired_velocity, const double weight,
      const ReferenceFrame &reference_frame = ReferenceFrame::World,
      const std::string &name               = "");
    FrameSquaredVelocityErrorCost(
      const Model &model, const std::string &frame,
      const Vec6 &desired_velocity, const Vec6 &weight,
      const ReferenceFrame &reference_frame = ReferenceFrame::World,
      const std::string &name               = "");

    void set_desired_velocity(const Vec6 &desired_velocity);
    void set_weight(const double weight);
    void set_weight(const Vec6 &weight);
    void set_reference_frame(const ReferenceFrame &reference_frame);

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override;
    void add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxx) const override;

    std::shared_ptr<StageCost> clone() const override;

    uint parameter_size() const override;
    void parameters(VecX &out) const override;
    void update_parameters(ConstVecXRef theta) override;
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override;
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step,
                                        VecXRef      out) override;

  protected:
    const Model      *_model;
    const uint        _nq, _nv;
    Vec6              _desired_velocity;
    const std::string _frame;
    const uint        _frame_id;
    Vec6              _weight;
    ReferenceFrame    _reference_frame;
    mutable MatX      _jac_scratch;
    mutable MatX      _dVdq_scratch, _dVdv_scratch;
};

/** Predefined center of mass (CoM) tracking cost
 *
 * Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot R^\top (\boldsymbol{c} - \boldsymbol{c}_r)\rVert_2^2$
 *
 * where:
 *  - $\boldsymbol{c}$ is the center of mass for the model (in $\mathcal{R}^3$)
 *  - $\boldsymbol{c}_r$ is the reference point for the center of mass (in $\mathcal{R}^3$)
 *  - $R$ is the rotation of the reference frame the error is expressed in
 *    (World, Fixed or Base, identity for World)
 *
 * Assumes:
 *  - The model joint configuration is the first part of the state vector (size
 *    `model.nq()`)
 *
 * Parameters $\boldsymbol{\theta}$: the weight $\boldsymbol{w}$, then the reference point $\boldsymbol{c}_r$
 */
class CenterOfMassTrackingCost : public PredefinedStageCost
{
  public:
    CenterOfMassTrackingCost(
      const Model &model, const Vec3 &cref, const double weight,
      const ReferenceFrame &reference_frame = ReferenceFrame::World,
      const std::string &name               = "");
    CenterOfMassTrackingCost(
      const Model &model, const Vec3 &cref, const Vec3 &weight,
      const ReferenceFrame &reference_frame = ReferenceFrame::World,
      const std::string &name               = "");

    void set_weight(const double weight);
    void set_weight(const Vec3 &weight);
    void set_reference_frame(const ReferenceFrame &reference_frame);

    void set_cref(const Vec3 &cref);

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override;
    void add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxx) const override;

    std::shared_ptr<StageCost> clone() const override;

    uint parameter_size() const override;
    void parameters(VecX &out) const override;
    void update_parameters(ConstVecXRef theta) override;
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override;
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step,
                                        VecXRef      out) override;

  protected:
    const Model *_model;

    Vec3           _cref;
    const uint     _nq, _nv;
    Vec3           _weight;
    ReferenceFrame _reference_frame;

    // The center of mass Jacobian, for the parameter gradient product
    MatX _com_jac_scratch;
};

/** Predefined frames squared inverse distance cost
 *
 * Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \sum_{i < j} \frac{w}{2 \lVert \boldsymbol{\sigma} \odot R^\top (\boldsymbol{t}_i - \boldsymbol{t}_j)\rVert_2^2}$
 *
 * where:
 *  - $\boldsymbol{t}_i$ is the frame translation for frame $i$ of the model (in $\mathcal{R}^3$)
 *  - $w$ is the weight on the translation error
 *  - $\boldsymbol{\sigma}$ is the distance scale, a per-axis vector (in $\mathcal{R}^3$) determining the
 *    scaling factor for each axis; the factors work in an inverse manner, i.e.
 *    larger values place less importance on an axis, while smaller ones place
 *    more
 *  - $R$ is the rotation of the reference frame whose axes the distance scale
 *    applies along (World, Fixed or Base, identity for World)
 *
 * Assumes:
 *  - The model joint configuration is the first part of the state vector (size
 *    `model.nq()`)
 *
 * Parameters $\boldsymbol{\theta}$: the weight $w$
 */
class FramesInverseSquaredDistanceCost : public PredefinedStageCost
{
  public:
    FramesInverseSquaredDistanceCost(
      const Model &model, const std::vector<std::string> &frames,
      const double weight, const double distance_scale = 100.0,
      const ReferenceFrame &reference_frame = ReferenceFrame::World,
      const std::string &name               = "");
    FramesInverseSquaredDistanceCost(
      const Model &model, const std::vector<std::string> &frames,
      const double weight, const Vec3 &distance_scale,
      const ReferenceFrame &reference_frame = ReferenceFrame::World,
      const std::string &name               = "");

    void set_weight(const double weight);

    void set_distance_scale(const double distance_scale);
    void set_distance_scale(const Vec3 &distance_scale);
    void set_reference_frame(const ReferenceFrame &reference_frame);

    void evaluate_into(ConstVecXRef x, ConstVecXRef u,
                       VecXRef out) const override;
    void add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                      VecXRef du) const override;
    void add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                        MatXRef Hxx) const override;

    std::shared_ptr<StageCost> clone() const override;

    uint parameter_size() const override;
    void parameters(VecX &out) const override;
    void update_parameters(ConstVecXRef theta) override;
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override;
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step,
                                        VecXRef      out) override;

  protected:
    // Resolves each frame name to its index once, at construction
    static std::vector<uint> _resolveFrameIds(
      const Model &model, const std::vector<std::string> &frames);

    const Model                   *_model;
    const uint                     _nq, _nv;
    const std::vector<std::string> _frames;
    const std::vector<uint>        _frame_ids;
    double                         _weight;
    Vec3                           _distance_scale;
    ReferenceFrame                 _reference_frame;
    mutable MatX                   _jac_scratch;
    mutable std::vector<MatX>      _jac_cache;

    // Each frame's translation in the reference axes, and its Jacobian along
    // a direction, for the parameter gradient product
    std::vector<Vec3> _translation_scratch, _translation_jac_s_scratch;
};
}
}
}
}
}

#endif