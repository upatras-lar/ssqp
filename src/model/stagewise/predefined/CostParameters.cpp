#include "model/stagewise/predefined/Costs.hpp"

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
// SquaredJointAngleCost
uint SquaredJointAngleCost::parameter_size() const
{
    return _weight.size();
}

void SquaredJointAngleCost::parameters(VecX &out) const
{
    out = _weight;
}

void SquaredJointAngleCost::update_parameters(ConstVecXRef theta)
{
    assert(theta.size() == _weight.size() && "Invalid parameter vector size");
    _weight = theta;
}

void SquaredJointAngleCost::add_parameter_gradient(ConstVecXRef x,
                                                   ConstVecXRef u,
                                                   const double step,
                                                   VecXRef      out)
{
    // The cost is 0.5 * sum (w_i q_i)^2
    ConstVecXRef q  = _free_flyer ? x.segment(7, _nq - 7) : x.head(_nq);
    out            += (_weight.array() * q.array().square()).matrix();
}

void SquaredJointAngleCost::add_parameter_gradient_product(
  ConstVecXRef x, ConstVecXRef u, ConstVecXRef s_x, ConstVecXRef s_u,
  const double step, VecXRef out)
{
    // s_x^T (w^2 q) is linear in each w_i^2
    if (_free_flyer)
    {
        out += (2.0 * _weight.array() * s_x.segment(6, _nv - 6).array() *
                x.segment(7, _nq - 7).array())
                 .matrix();
    }
    else
    {
        out +=
          (2.0 * _weight.array() * s_x.head(_nv).array() * x.head(_nv).array())
            .matrix();
    }
}

// SquaredJointVelocityCost
uint SquaredJointVelocityCost::parameter_size() const
{
    return _njoints;
}

void SquaredJointVelocityCost::parameters(VecX &out) const
{
    out = _weight;
}

void SquaredJointVelocityCost::update_parameters(ConstVecXRef theta)
{
    assert(theta.size() == _njoints && "Invalid parameter vector size");
    _weight = theta;
}

void SquaredJointVelocityCost::add_parameter_gradient(ConstVecXRef x,
                                                      ConstVecXRef u,
                                                      const double step,
                                                      VecXRef      out)
{
    // The cost is 0.5 * sum (w_i v_i)^2
    out += (_weight.array() * x.tail(_njoints).array().square()).matrix();
}

void SquaredJointVelocityCost::add_parameter_gradient_product(
  ConstVecXRef x, ConstVecXRef u, ConstVecXRef s_x, ConstVecXRef s_u,
  const double step, VecXRef out)
{
    // s_x^T (w^2 v) is linear in each w_i^2
    out += (2.0 * _weight.array() * s_x.tail(_njoints).array() *
            x.tail(_njoints).array())
             .matrix();
}

// SquaredControlCost
uint SquaredControlCost::parameter_size() const
{
    return _nu;
}

void SquaredControlCost::parameters(VecX &out) const
{
    out = _weight;
}

void SquaredControlCost::update_parameters(ConstVecXRef theta)
{
    assert(theta.size() == _nu && "Invalid parameter vector size");
    _weight = theta;
}

void SquaredControlCost::add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                                const double step, VecXRef out)
{
    // The cost is 0.5 * sum (w_i u_i)^2
    out += (_weight.array() * u.head(_nu).array().square()).matrix();
}

void SquaredControlCost::add_parameter_gradient_product(
  ConstVecXRef x, ConstVecXRef u, ConstVecXRef s_x, ConstVecXRef s_u,
  const double step, VecXRef out)
{
    // s_u^T (w^2 u) is linear in each w_i^2
    out.head(_nu) +=
      (2.0 * _weight.array() * s_u.head(_nu).array() * u.head(_nu).array())
        .matrix();
}

// SquaredTorqueCost
uint SquaredTorqueCost::parameter_size() const
{
    return _nu;
}

void SquaredTorqueCost::parameters(VecX &out) const
{
    out = _weight;
}

void SquaredTorqueCost::update_parameters(ConstVecXRef theta)
{
    assert(theta.size() == _nu && "Invalid parameter vector size");
    _weight = theta;
}

void SquaredTorqueCost::add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                               const double step, VecXRef out)
{
    // The cost is 0.5 * sum (w_i tau_i)^2
    _model->getActuatedTorqueVector(x, u, _tau_scratch, _stage_forces);
    out += (_weight.array() * _tau_scratch.array().square()).matrix();
}

void SquaredTorqueCost::add_parameter_gradient_product(
  ConstVecXRef x, ConstVecXRef u, ConstVecXRef s_x, ConstVecXRef s_u,
  const double step, VecXRef out)
{
    // s^T J^T (w^2 tau) is linear in each w_i^2, with J the torque Jacobian
    _model->getActuatedTorqueVector(x, u, _tau_scratch, _stage_forces);
    _model->getActuatedTorqueVectorDerivatives(x,
                                               u,
                                               _dtau_dx_scratch,
                                               _dtau_du_scratch,
                                               _stage_forces);

    _dtau_s_scratch.noalias()  = _dtau_dx_scratch * s_x;
    _dtau_s_scratch.noalias() += _dtau_du_scratch * s_u;

    out +=
      (2.0 * _weight.array() * _tau_scratch.array() * _dtau_s_scratch.array())
        .matrix();
}

// SquaredAccelerationCost
uint SquaredAccelerationCost::parameter_size() const
{
    return _nv;
}

void SquaredAccelerationCost::parameters(VecX &out) const
{
    out = _weight;
}

void SquaredAccelerationCost::update_parameters(ConstVecXRef theta)
{
    assert(theta.size() == _nv && "Invalid parameter vector size");
    _weight = theta;
}

void SquaredAccelerationCost::add_parameter_gradient(ConstVecXRef x,
                                                     ConstVecXRef u,
                                                     const double step,
                                                     VecXRef      out)
{
    // The cost is 0.5 * sum (w_i a_i)^2
    _model->getFullAccelerationVector(x, u, _a_scratch, _stage_forces);
    out += (_weight.array() * _a_scratch.array().square()).matrix();
}

void SquaredAccelerationCost::add_parameter_gradient_product(
  ConstVecXRef x, ConstVecXRef u, ConstVecXRef s_x, ConstVecXRef s_u,
  const double step, VecXRef out)
{
    // s^T J^T (w^2 a) is linear in each w_i^2, with J the acceleration
    // Jacobian
    _model->getFullAccelerationVector(x, u, _a_scratch, _stage_forces);
    _model->getFullAccelerationVectorDerivatives(x,
                                                 u,
                                                 _da_dx_scratch,
                                                 _da_du_scratch,
                                                 _stage_forces);

    _da_s_scratch.noalias()  = _da_dx_scratch * s_x;
    _da_s_scratch.noalias() += _da_du_scratch * s_u;

    out += (2.0 * _weight.array() * _a_scratch.array() * _da_s_scratch.array())
             .matrix();
}

// SquaredForceCost
uint SquaredForceCost::parameter_size() const
{
    return _single_weight ? 1 : _weight_vec.size();
}

void SquaredForceCost::parameters(VecX &out) const
{
    if (_single_weight)
    {
        out.resize(1);
        out[0] = _weight;
    }
    else
    {
        out = _weight_vec;
    }
}

void SquaredForceCost::update_parameters(ConstVecXRef theta)
{
    assert(theta.size() == parameter_size() && "Invalid parameter vector size");

    if (_single_weight)
    {
        _weight = theta[0];
    }
    else
    {
        _weight_vec = theta;
    }
}

void SquaredForceCost::add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                              const double step, VecXRef out)
{
    assert(u.size() >= _nu && "Invalid control passed (size < nu)");

    // The cost is 0.5 * sum (w_i f_i)^2, with one w for every f_i when there
    // is a single weight
    const uint nf = u.size() - _nu;
    if (_single_weight)
    {
        out[0] += _weight * u.tail(nf).squaredNorm();
    }
    else
    {
        out += (_weight_vec.array() * u.tail(nf).array().square()).matrix();
    }
}

void SquaredForceCost::add_parameter_gradient_product(
  ConstVecXRef x, ConstVecXRef u, ConstVecXRef s_x, ConstVecXRef s_u,
  const double step, VecXRef out)
{
    assert(u.size() >= _nu && "Invalid control passed (size < nu)");

    // s_f^T (w^2 f) is linear in each w_i^2
    const uint nf = u.size() - _nu;
    if (_single_weight)
    {
        out[0] += 2.0 * _weight * s_u.tail(nf).dot(u.tail(nf));
    }
    else
    {
        out += (2.0 * _weight_vec.array() * s_u.tail(nf).array() *
                u.tail(nf).array())
                 .matrix();
    }
}

// SquaredConfigurationErrorCost
uint SquaredConfigurationErrorCost::parameter_size() const
{
    return _weight.size() + _desired_configuration.size();
}

uint SquaredConfigurationErrorCost::parameter_diff_size() const
{
    return 2 * _weight.size();
}

void SquaredConfigurationErrorCost::parameters(VecX &out) const
{
    out.resize(parameter_size());
    out << _weight, _desired_configuration;
}

void SquaredConfigurationErrorCost::update_parameters(ConstVecXRef theta)
{
    assert(theta.size() == parameter_size() && "Invalid parameter vector size");

    const uint nq_d = _desired_configuration.size();

    _weight                                = theta.head(_weight.size());
    _desired_configuration                 = theta.tail(nq_d);
    _full_desired_configuration.tail(nq_d) = theta.tail(nq_d);
}

void SquaredConfigurationErrorCost::parameter_right_plus(ConstVecXRef theta,
                                                         ConstVecXRef dtheta,
                                                         VecX        &out) const
{
    const uint nv_d = _weight.size();
    const uint nq_d = _desired_configuration.size();

    // The desired configuration is integrated as part of a full one, with the
    // floating base at the identity and left in place
    _plus_q_scratch.resize(_nq);
    _plus_v_scratch.resize(_nv);
    _plus_out_scratch.resize(_nq);
    _plus_q_scratch.head(_nq - nq_d).setZero();
    _plus_v_scratch.head(_nv - nv_d).setZero();
    if (_free_flyer)
    {
        _plus_q_scratch[6] = 1.0;
    }
    _plus_q_scratch.tail(nq_d) = theta.tail(nq_d);
    _plus_v_scratch.tail(nv_d) = dtheta.tail(nv_d);
    _model->integrate(_plus_q_scratch, _plus_v_scratch, _plus_out_scratch);

    out.resize(nv_d + nq_d);
    out.head(nv_d) = theta.head(nv_d) + dtheta.head(nv_d);
    out.tail(nq_d) = _plus_out_scratch.tail(nq_d);
}

void SquaredConfigurationErrorCost::add_parameter_gradient(ConstVecXRef x,
                                                           ConstVecXRef u,
                                                           const double step,
                                                           VecXRef      out)
{
    assert(x.size() >= _nq && "Invalid state passed (size < nq)");

    const uint n = _weight.size();

    VecX &diff = _diff_scratch;
    _model->difference(x.head(_nq), _full_desired_configuration, diff);

    MatX &Jd = _desired_jac_scratch;
    Jd.setZero(_nv, _nv);
    _model->dDifference(x.head(_nq), _full_desired_configuration, Jd, 1);

    // The cost is 0.5 * sum (w_i e_i)^2, and e moves with the desired
    // configuration by its difference Jacobian
    VecX &weighted_error = _error_step_scratch;
    weighted_error = (_weight.array().square() * diff.tail(n).array()).matrix();

    out.head(n) += (_weight.array() * diff.tail(n).array().square()).matrix();
    out.tail(n).noalias() +=
      Jd.bottomRightCorner(n, n).transpose() * weighted_error;
}

void SquaredConfigurationErrorCost::add_parameter_gradient_product(
  ConstVecXRef x, ConstVecXRef u, ConstVecXRef s_x, ConstVecXRef s_u,
  const double step, VecXRef out)
{
    assert(x.size() >= _nq && "Invalid state passed (size < nq)");

    const uint n      = _weight.size();
    const uint offset = _nv - n;

    VecX &diff = _diff_scratch;
    _model->difference(x.head(_nq), _full_desired_configuration, diff);

    MatX &J = _jac_scratch;
    J.setZero(_nv, _nv);
    _model->dDifference(x.head(_nq), _full_desired_configuration, J, 0);

    MatX &Jd = _desired_jac_scratch;
    Jd.setZero(_nv, _nv);
    _model->dDifference(x.head(_nq), _full_desired_configuration, Jd, 1);

    // The error's Jacobian along s, J s, as in add_gradient
    VecX &Js = _error_step_scratch;
    Js.resize(n);
    Js.noalias() = J.bottomRightCorner(n, n) * s_x.segment(offset, n);

    // s^T J^T (w^2 e) is linear in each w_i^2, and e moves with the desired
    // configuration by its difference Jacobian, while the change of J is left
    // out
    out.head(n) +=
      (2.0 * _weight.array() * diff.tail(n).array() * Js.array()).matrix();
    Js.array()            *= _weight.array().square();
    out.tail(n).noalias() += Jd.bottomRightCorner(n, n).transpose() * Js;
}

// FloatingBaseSquaredTranslationErrorCost
uint FloatingBaseSquaredTranslationErrorCost::parameter_size() const
{
    return 6;
}

void FloatingBaseSquaredTranslationErrorCost::parameters(VecX &out) const
{
    out.resize(6);
    out << _weight, _desired_translation;
}

void FloatingBaseSquaredTranslationErrorCost::update_parameters(
  ConstVecXRef theta)
{
    assert(theta.size() == 6 && "Invalid parameter vector size");
    _weight              = theta.head<3>();
    _desired_translation = theta.tail<3>();
}

void FloatingBaseSquaredTranslationErrorCost::add_parameter_gradient(
  ConstVecXRef x, ConstVecXRef u, const double step, VecXRef out)
{
    const Mat3 A     = _reference_frame.axes(x);
    const Vec3 error = A.transpose() * (x.head<3>() - _desired_translation);

    // The cost is 0.5 * sum (w_i e_i)^2, and e moves with the desired
    // translation by -A^T
    out.head<3>() += (_weight.array() * error.array().square()).matrix();
    out.tail<3>() -= A * (_weight.array().square() * error.array()).matrix();
}

void FloatingBaseSquaredTranslationErrorCost::add_parameter_gradient_product(
  ConstVecXRef x, ConstVecXRef u, ConstVecXRef s_x, ConstVecXRef s_u,
  const double step, VecXRef out)
{
    Eigen::Quaterniond q(x[6], x[3], x[4], x[5]);
    Mat3               R = q.toRotationMatrix();

    const Mat3 A     = _reference_frame.axes(x);
    const Vec3 error = A.transpose() * (x.head<3>() - _desired_translation);

    // The error's Jacobian along s, J s, as in add_gradient, with omega the
    // angular tangent the axes turn with
    Vec3 omega = Vec3::Zero();
    if (_reference_frame.type() == ReferenceFrame::Base)
    {
        omega = s_x.segment<3>(3);
    }
    const Vec3 Js = A.transpose() * R * s_x.head<3>() + error.cross(omega);

    // s^T J^T (w^2 e) is linear in each w_i^2, and e moves with the desired
    // translation, as does its e x omega part of J s
    const Vec3 w2 = _weight.array().square();
    out.head<3>() +=
      (2.0 * _weight.array() * error.array() * Js.array()).matrix();
    out.tail<3>() -= A * ((w2.array() * Js.array()).matrix() +
                          omega.cross((w2.array() * error.array()).matrix()));
}

// FloatingBaseSquaredRotationErrorCost
uint FloatingBaseSquaredRotationErrorCost::parameter_size() const
{
    return 7;
}

uint FloatingBaseSquaredRotationErrorCost::parameter_diff_size() const
{
    return 6;
}

void FloatingBaseSquaredRotationErrorCost::parameters(VecX &out) const
{
    out.resize(7);
    out.head<3>() = _weight;
    out.tail<4>() = Eigen::Quaterniond(_desired_rotation).coeffs();
}

void FloatingBaseSquaredRotationErrorCost::update_parameters(ConstVecXRef theta)
{
    assert(theta.size() == 7 && "Invalid parameter vector size");
    _weight = theta.head<3>();
    _desired_rotation =
      Eigen::Quaterniond(theta[6], theta[3], theta[4], theta[5])
        .normalized()
        .toRotationMatrix();
}

void FloatingBaseSquaredRotationErrorCost::parameter_right_plus(
  ConstVecXRef theta, ConstVecXRef dtheta, VecX &out) const
{
    out.resize(7);
    out.head<3>() = theta.head<3>() + dtheta.head<3>();

    const Eigen::Quaterniond q(theta[6], theta[3], theta[4], theta[5]);
    const Vec3               delta = dtheta.tail<3>();
    const double             angle = delta.norm();

    Eigen::Quaterniond step = Eigen::Quaterniond::Identity();
    if (angle > 0.0)
    {
        step = Eigen::AngleAxisd(angle, delta / angle);
    }
    out.tail<4>() = (q * step).normalized().coeffs();
}

void FloatingBaseSquaredRotationErrorCost::add_parameter_gradient(
  ConstVecXRef x, ConstVecXRef u, const double step, VecXRef out)
{
    Eigen::Quaterniond q(x[6], x[3], x[4], x[5]);
    Mat3               R = q.toRotationMatrix();

    const Mat3 d       = R.transpose() * _desired_rotation;
    const Vec3 phi     = dynamics_backend::logSO3(d);
    const Mat3 j_r_inv = dynamics_backend::JlogSO3(d);

    // The cost is 0.5 * sum (w_i phi_i)^2, and phi moves with the desired
    // rotation by Jr^-1
    out.head<3>() += (_weight.array() * phi.array().square()).matrix();
    out.tail<3>() +=
      j_r_inv.transpose() * (_weight.array().square() * phi.array()).matrix();
}

void FloatingBaseSquaredRotationErrorCost::add_parameter_gradient_product(
  ConstVecXRef x, ConstVecXRef u, ConstVecXRef s_x, ConstVecXRef s_u,
  const double step, VecXRef out)
{
    Eigen::Quaterniond q(x[6], x[3], x[4], x[5]);
    Mat3               R = q.toRotationMatrix();

    const Mat3 d       = R.transpose() * _desired_rotation;
    const Vec3 phi     = dynamics_backend::logSO3(d);
    const Mat3 j_r_inv = dynamics_backend::JlogSO3(d);

    // The error's Jacobian along s, J s, as in add_gradient
    const Vec3 Js = -j_r_inv * (d.transpose() * s_x.segment<3>(3));

    // s^T J^T (w^2 phi) is linear in each w_i^2, and phi moves with the
    // desired rotation by Jr^-1, while the change of J is left out
    const Vec3 w2 = _weight.array().square();
    out.head<3>() +=
      (2.0 * _weight.array() * phi.array() * Js.array()).matrix();
    out.tail<3>() += j_r_inv.transpose() * (w2.array() * Js.array()).matrix();
}

// FloatingBaseSquaredPoseErrorCost
uint FloatingBaseSquaredPoseErrorCost::parameter_size() const
{
    return 13;
}

uint FloatingBaseSquaredPoseErrorCost::parameter_diff_size() const
{
    return 12;
}

void FloatingBaseSquaredPoseErrorCost::parameters(VecX &out) const
{
    const Mat3 rotation = _desired_pose.topLeftCorner<3, 3>();

    out.resize(13);
    out.head<6>()     = _weight.diagonal();
    out.segment<3>(6) = _desired_pose.topRightCorner<3, 1>();
    out.tail<4>()     = Eigen::Quaterniond(rotation).coeffs();
}

void FloatingBaseSquaredPoseErrorCost::update_parameters(ConstVecXRef theta)
{
    assert(theta.size() == 13 && "Invalid parameter vector size");
    _weight.diagonal()                   = theta.head<6>();
    _desired_pose.topRightCorner<3, 1>() = theta.segment<3>(6);
    _desired_pose.topLeftCorner<3, 3>() =
      Eigen::Quaterniond(theta[12], theta[9], theta[10], theta[11])
        .normalized()
        .toRotationMatrix();
    _desired_pose_inv = inverseSE3(_desired_pose);
}

void FloatingBaseSquaredPoseErrorCost::parameter_right_plus(ConstVecXRef theta,
                                                            ConstVecXRef dtheta,
                                                            VecX &out) const
{
    Mat4 pose                   = Mat4::Identity();
    pose.topRightCorner<3, 1>() = theta.segment<3>(6);
    pose.topLeftCorner<3, 3>() =
      Eigen::Quaterniond(theta[12], theta[9], theta[10], theta[11])
        .normalized()
        .toRotationMatrix();

    const Mat4 moved    = pose * dynamics_backend::expSE3(dtheta.tail<6>());
    const Mat3 rotation = moved.topLeftCorner<3, 3>();

    out.resize(13);
    out.head<6>()     = theta.head<6>() + dtheta.head<6>();
    out.segment<3>(6) = moved.topRightCorner<3, 1>();
    out.tail<4>()     = Eigen::Quaterniond(rotation).normalized().coeffs();
}

void FloatingBaseSquaredPoseErrorCost::add_parameter_gradient(ConstVecXRef x,
                                                              ConstVecXRef u,
                                                              const double step,
                                                              VecXRef      out)
{
    Mat4 pose = Mat4::Zero();

    Eigen::Quaterniond q(x[6], x[3], x[4], x[5]);

    pose.topLeftCorner<3, 3>()  = q.toRotationMatrix();
    pose.topRightCorner<3, 1>() = x.head<3>();
    pose(3, 3)                  = 1.0;

    const Mat4 d     = _desired_pose_inv * pose;
    const Vec6 log6  = dynamics_backend::logSE3(d);
    const Mat6 Jlog6 = dynamics_backend::JlogSE3(d);

    // The cost is 0.5 * D^T W D with W diagonal, and D moves with the desired
    // pose by -Jlog6 Ad(d^-1)
    out.head<6>() += 0.5 * log6.array().square().matrix();
    out.tail<6>() -= dynamics_backend::SE3ToActionMatrixInverse(d).transpose() *
                     (Jlog6.transpose() * (_weight * log6));
}

void FloatingBaseSquaredPoseErrorCost::add_parameter_gradient_product(
  ConstVecXRef x, ConstVecXRef u, ConstVecXRef s_x, ConstVecXRef s_u,
  const double step, VecXRef out)
{
    Mat4 pose = Mat4::Zero();

    Eigen::Quaterniond q(x[6], x[3], x[4], x[5]);

    pose.topLeftCorner<3, 3>()  = q.toRotationMatrix();
    pose.topRightCorner<3, 1>() = x.head<3>();
    pose(3, 3)                  = 1.0;

    const Mat4 d     = _desired_pose_inv * pose;
    const Vec6 log6  = dynamics_backend::logSE3(d);
    const Mat6 Jlog6 = dynamics_backend::JlogSE3(d);

    // The error's Jacobian along s, J s, as in add_gradient
    const Vec6 Js = Jlog6 * s_x.head<6>();

    // s^T J^T W D is linear in the diagonal of W, and D moves with the desired
    // pose by -Jlog6 Ad(d^-1), while the change of J is left out
    out.head<6>() += (Js.array() * log6.array()).matrix();
    out.tail<6>() -= dynamics_backend::SE3ToActionMatrixInverse(d).transpose() *
                     (Jlog6.transpose() * (_weight * Js));
}

// FloatingBaseSquaredVelocityErrorCost
uint FloatingBaseSquaredVelocityErrorCost::parameter_size() const
{
    return 12;
}

void FloatingBaseSquaredVelocityErrorCost::parameters(VecX &out) const
{
    out.resize(12);
    out << _weight, _desired_velocity;
}

void FloatingBaseSquaredVelocityErrorCost::update_parameters(ConstVecXRef theta)
{
    assert(theta.size() == 12 && "Invalid parameter vector size");
    _weight           = theta.head<6>();
    _desired_velocity = theta.tail<6>();
}

void FloatingBaseSquaredVelocityErrorCost::add_parameter_gradient(
  ConstVecXRef x, ConstVecXRef u, const double step, VecXRef out)
{
    assert(x.size() >= _nq + 6 && "Invalid state passed (size < nq + 6)");

    // The velocity, as in add_gradient
    Vec6                       velocity = x.segment<6>(_nq);
    const ReferenceFrame::Type type     = _reference_frame.type();
    if (type != ReferenceFrame::Local && type != ReferenceFrame::Base)
    {
        Eigen::Quaterniond q(x[6], x[3], x[4], x[5]);
        const Mat3         A =
          _reference_frame.rotation().transpose() * q.toRotationMatrix();

        velocity.head<3>() = A * velocity.head<3>();
        velocity.tail<3>() = A * velocity.tail<3>();
    }
    const Vec6 error = velocity - _desired_velocity;

    // The cost is 0.5 * sum (w_i e_i)^2, and e moves against the desired
    // velocity
    out.head<6>() += (_weight.array() * error.array().square()).matrix();
    out.tail<6>() -= (_weight.array().square() * error.array()).matrix();
}

void FloatingBaseSquaredVelocityErrorCost::add_parameter_gradient_product(
  ConstVecXRef x, ConstVecXRef u, ConstVecXRef s_x, ConstVecXRef s_u,
  const double step, VecXRef out)
{
    assert(x.size() >= _nq + 6 && "Invalid state passed (size < nq + 6)");

    // The velocity and its Jacobian along s, J s, as in add_gradient
    Vec6                       velocity = x.segment<6>(_nq);
    Vec6                       Js       = s_x.segment<6>(_nv);
    const ReferenceFrame::Type type     = _reference_frame.type();
    if (type != ReferenceFrame::Local && type != ReferenceFrame::Base)
    {
        // The base's rotation turns with the base's angular tangent
        Eigen::Quaterniond q(x[6], x[3], x[4], x[5]);
        const Mat3         A =
          _reference_frame.rotation().transpose() * q.toRotationMatrix();
        const Vec3 omega = s_x.segment<3>(3);

        Js.head<3>() = A * (Js.head<3>() + omega.cross(velocity.head<3>()));
        Js.tail<3>() = A * (Js.tail<3>() + omega.cross(velocity.tail<3>()));
        velocity.head<3>() = A * velocity.head<3>();
        velocity.tail<3>() = A * velocity.tail<3>();
    }
    const Vec6 error = velocity - _desired_velocity;

    // s^T J^T (w^2 e) is linear in each w_i^2, and J does not depend on the
    // desired velocity
    out.head<6>() +=
      (2.0 * _weight.array() * error.array() * Js.array()).matrix();
    out.tail<6>() -= (_weight.array().square() * Js.array()).matrix();
}

// FrameSquaredTranslationErrorCost
uint FrameSquaredTranslationErrorCost::parameter_size() const
{
    return 6;
}

void FrameSquaredTranslationErrorCost::parameters(VecX &out) const
{
    out.resize(6);
    out << _weight, _desired_translation;
}

void FrameSquaredTranslationErrorCost::update_parameters(ConstVecXRef theta)
{
    assert(theta.size() == 6 && "Invalid parameter vector size");
    _weight              = theta.head<3>();
    _desired_translation = theta.tail<3>();
}

void FrameSquaredTranslationErrorCost::add_parameter_gradient(ConstVecXRef x,
                                                              ConstVecXRef u,
                                                              const double step,
                                                              VecXRef      out)
{
    assert(x.size() >= _nq && "Invalid state passed (size < nq)");

    Vec3 pos;
    Mat3 R;
    std::tie(pos, R) = _model->forwardKinematics(x.head(_nq), _frame_id);

    const ReferenceFrame::Type type = _reference_frame.type();
    const Mat3 A = type == ReferenceFrame::Local ? R : _reference_frame.axes(x);
    const Vec3 error = A.transpose() * (pos - _desired_translation);

    // The cost is 0.5 * sum (w_i e_i)^2, and e moves with the desired
    // translation by -A^T
    out.head<3>() += (_weight.array() * error.array().square()).matrix();
    out.tail<3>() -= A * (_weight.array().square() * error.array()).matrix();
}

void FrameSquaredTranslationErrorCost::add_parameter_gradient_product(
  ConstVecXRef x, ConstVecXRef u, ConstVecXRef s_x, ConstVecXRef s_u,
  const double step, VecXRef out)
{
    assert(x.size() >= _nq && "Invalid state passed (size < nq)");

    Vec3 pos;
    Mat3 R;
    std::tie(pos, R) = _model->forwardKinematics(x.head(_nq), _frame_id);
    _model->frameJacobian(x.head(_nq), _frame_id, false, _jac_scratch);

    const ReferenceFrame::Type type = _reference_frame.type();
    const Mat3 A = type == ReferenceFrame::Local ? R : _reference_frame.axes(x);
    const Vec3 error = A.transpose() * (pos - _desired_translation);

    // The error's Jacobian along s, J s, as in add_gradient, with omega the
    // angular tangent the axes turn with
    Vec3 velocity, omega;
    velocity.noalias() = _jac_scratch.topRows(3) * s_x.head(_nv);
    if (type == ReferenceFrame::Local)
    {
        omega.noalias() = _jac_scratch.bottomRows(3) * s_x.head(_nv);
        omega           = R.transpose() * omega;
    }
    else if (type == ReferenceFrame::Base)
    {
        omega = s_x.segment<3>(3);
    }
    else
    {
        omega.setZero();
    }
    const Vec3 Js = A.transpose() * velocity + error.cross(omega);

    // s^T J^T (w^2 e) is linear in each w_i^2, and e moves with the desired
    // translation, as does its e x omega part of J s
    const Vec3 w2 = _weight.array().square();
    out.head<3>() +=
      (2.0 * _weight.array() * error.array() * Js.array()).matrix();
    out.tail<3>() -= A * ((w2.array() * Js.array()).matrix() +
                          omega.cross((w2.array() * error.array()).matrix()));
}

// FrameSquaredTerrainHeightErrorCost
uint FrameSquaredTerrainHeightErrorCost::parameter_size() const
{
    return 2;
}

void FrameSquaredTerrainHeightErrorCost::parameters(VecX &out) const
{
    out.resize(2);
    out << _weight, _desired_height;
}

void FrameSquaredTerrainHeightErrorCost::update_parameters(ConstVecXRef theta)
{
    assert(theta.size() == 2 && "Invalid parameter vector size");
    _weight         = theta[0];
    _desired_height = theta[1];
}

void FrameSquaredTerrainHeightErrorCost::add_parameter_gradient(
  ConstVecXRef x, ConstVecXRef u, const double step, VecXRef out)
{
    assert(x.size() >= _nq && "Invalid state passed (size < nq)");

    Vec3 pos;
    std::tie(pos, std::ignore) =
      _model->forwardKinematics(x.head(_nq), _frame_id);

    const double error =
      pos[2] - cost_terrain()->at(pos[0], pos[1]).height - _desired_height;

    // The cost is 0.5 * (w e)^2, and e moves against the desired height
    out[0] += _weight * error * error;
    out[1] -= _weight * _weight * error;
}

void FrameSquaredTerrainHeightErrorCost::add_parameter_gradient_product(
  ConstVecXRef x, ConstVecXRef u, ConstVecXRef s_x, ConstVecXRef s_u,
  const double step, VecXRef out)
{
    assert(x.size() >= _nq && "Invalid state passed (size < nq)");

    Vec3 pos;
    std::tie(pos, std::ignore) =
      _model->forwardKinematics(x.head(_nq), _frame_id);
    _model->frameJacobian(x.head(_nq), _frame_id, false, _jac_scratch);

    terrain::Terrain::TerrainPoint tp = cost_terrain()->at(pos[0], pos[1]);

    // The height error and its Jacobian along s
    const double error = pos[2] - tp.height - _desired_height;
    Vec3         velocity;
    velocity.noalias() = _jac_scratch.topRows(3) * s_x.head(_nv);
    const double Js    = Vec3(-tp.dhdx, -tp.dhdy, 1).dot(velocity);

    // s^T J^T (w^2 e) is linear in w^2, and only e moves with the desired
    // height
    out[0] += 2.0 * _weight * error * Js;
    out[1] -= _weight * _weight * Js;
}

// FrameSquaredRotationErrorCost
uint FrameSquaredRotationErrorCost::parameter_size() const
{
    return 7;
}

uint FrameSquaredRotationErrorCost::parameter_diff_size() const
{
    return 6;
}

void FrameSquaredRotationErrorCost::parameters(VecX &out) const
{
    out.resize(7);
    out.head<3>() = _weight;
    out.tail<4>() = Eigen::Quaterniond(_desired_rotation).coeffs();
}

void FrameSquaredRotationErrorCost::update_parameters(ConstVecXRef theta)
{
    assert(theta.size() == 7 && "Invalid parameter vector size");
    _weight = theta.head<3>();
    _desired_rotation =
      Eigen::Quaterniond(theta[6], theta[3], theta[4], theta[5])
        .normalized()
        .toRotationMatrix();
}

void FrameSquaredRotationErrorCost::parameter_right_plus(ConstVecXRef theta,
                                                         ConstVecXRef dtheta,
                                                         VecX        &out) const
{
    out.resize(7);
    out.head<3>() = theta.head<3>() + dtheta.head<3>();

    const Eigen::Quaterniond q(theta[6], theta[3], theta[4], theta[5]);
    const Vec3               delta = dtheta.tail<3>();
    const double             angle = delta.norm();

    Eigen::Quaterniond step = Eigen::Quaterniond::Identity();
    if (angle > 0.0)
    {
        step = Eigen::AngleAxisd(angle, delta / angle);
    }
    out.tail<4>() = (q * step).normalized().coeffs();
}

void FrameSquaredRotationErrorCost::add_parameter_gradient(ConstVecXRef x,
                                                           ConstVecXRef u,
                                                           const double step,
                                                           VecXRef      out)
{
    assert(x.size() >= _nq && "Invalid state passed (size < nq)");

    Mat3 R;
    std::tie(std::ignore, R) =
      _model->forwardKinematics(x.head(_nq), _frame_id);

    const Mat3 d       = R.transpose() * _desired_rotation;
    const Vec3 phi     = dynamics_backend::logSO3(d);
    const Mat3 j_r_inv = dynamics_backend::JlogSO3(d);

    // The cost is 0.5 * sum (w_i phi_i)^2, and phi moves with the desired
    // rotation by Jr^-1
    out.head<3>() += (_weight.array() * phi.array().square()).matrix();
    out.tail<3>() +=
      j_r_inv.transpose() * (_weight.array().square() * phi.array()).matrix();
}

void FrameSquaredRotationErrorCost::add_parameter_gradient_product(
  ConstVecXRef x, ConstVecXRef u, ConstVecXRef s_x, ConstVecXRef s_u,
  const double step, VecXRef out)
{
    assert(x.size() >= _nq && "Invalid state passed (size < nq)");

    Mat3 R;
    std::tie(std::ignore, R) =
      _model->forwardKinematics(x.head(_nq), _frame_id);
    _model->frameJacobian(x.head(_nq), _frame_id, true, _jac_scratch);

    const Mat3 d       = R.transpose() * _desired_rotation;
    const Vec3 phi     = dynamics_backend::logSO3(d);
    const Mat3 j_r_inv = dynamics_backend::JlogSO3(d);

    // The error's Jacobian along s, J s, as in add_gradient, with omega the
    // frame's angular tangent
    Vec3 omega;
    omega.noalias() = _jac_scratch.bottomRows<3>() * s_x.head(_nv);
    const Vec3 Js   = -j_r_inv * (d.transpose() * omega);

    // s^T J^T (w^2 phi) is linear in each w_i^2, and phi moves with the
    // desired rotation by Jr^-1, while the change of J is left out
    const Vec3 w2 = _weight.array().square();
    out.head<3>() +=
      (2.0 * _weight.array() * phi.array() * Js.array()).matrix();
    out.tail<3>() += j_r_inv.transpose() * (w2.array() * Js.array()).matrix();
}

// FrameSquaredPoseErrorCost
uint FrameSquaredPoseErrorCost::parameter_size() const
{
    return 13;
}

uint FrameSquaredPoseErrorCost::parameter_diff_size() const
{
    return 12;
}

void FrameSquaredPoseErrorCost::parameters(VecX &out) const
{
    const Mat3 rotation = _desired_pose.topLeftCorner<3, 3>();

    out.resize(13);
    out.head<6>()     = _weight.diagonal();
    out.segment<3>(6) = _desired_pose.topRightCorner<3, 1>();
    out.tail<4>()     = Eigen::Quaterniond(rotation).coeffs();
}

void FrameSquaredPoseErrorCost::update_parameters(ConstVecXRef theta)
{
    assert(theta.size() == 13 && "Invalid parameter vector size");
    _weight.diagonal()                   = theta.head<6>();
    _desired_pose.topRightCorner<3, 1>() = theta.segment<3>(6);
    _desired_pose.topLeftCorner<3, 3>() =
      Eigen::Quaterniond(theta[12], theta[9], theta[10], theta[11])
        .normalized()
        .toRotationMatrix();
    _desired_pose_inv = inverseSE3(_desired_pose);
}

void FrameSquaredPoseErrorCost::parameter_right_plus(ConstVecXRef theta,
                                                     ConstVecXRef dtheta,
                                                     VecX        &out) const
{
    Mat4 pose                   = Mat4::Identity();
    pose.topRightCorner<3, 1>() = theta.segment<3>(6);
    pose.topLeftCorner<3, 3>() =
      Eigen::Quaterniond(theta[12], theta[9], theta[10], theta[11])
        .normalized()
        .toRotationMatrix();

    const Mat4 moved    = pose * dynamics_backend::expSE3(dtheta.tail<6>());
    const Mat3 rotation = moved.topLeftCorner<3, 3>();

    out.resize(13);
    out.head<6>()     = theta.head<6>() + dtheta.head<6>();
    out.segment<3>(6) = moved.topRightCorner<3, 1>();
    out.tail<4>()     = Eigen::Quaterniond(rotation).normalized().coeffs();
}

void FrameSquaredPoseErrorCost::add_parameter_gradient(ConstVecXRef x,
                                                       ConstVecXRef u,
                                                       const double step,
                                                       VecXRef      out)
{
    assert(x.size() >= _nq && "Invalid state passed (size < nq)");

    Mat4 pose = _model->forwardKinematicsSE3(x.head(_nq), _frame_id);

    const Mat4 d     = _desired_pose_inv * pose;
    const Vec6 log6  = dynamics_backend::logSE3(d);
    const Mat6 Jlog6 = dynamics_backend::JlogSE3(d);

    // The cost is 0.5 * D^T W D with W diagonal, and D moves with the desired
    // pose by -Jlog6 Ad(d^-1)
    out.head<6>() += 0.5 * log6.array().square().matrix();
    out.tail<6>() -= dynamics_backend::SE3ToActionMatrixInverse(d).transpose() *
                     (Jlog6.transpose() * (_weight * log6));
}

void FrameSquaredPoseErrorCost::add_parameter_gradient_product(
  ConstVecXRef x, ConstVecXRef u, ConstVecXRef s_x, ConstVecXRef s_u,
  const double step, VecXRef out)
{
    assert(x.size() >= _nq && "Invalid state passed (size < nq)");

    Mat4 pose = _model->forwardKinematicsSE3(x.head(_nq), _frame_id);
    _model->frameJacobian(x.head(_nq), _frame_id, true, _jac_scratch);

    const Mat4 d     = _desired_pose_inv * pose;
    const Vec6 log6  = dynamics_backend::logSE3(d);
    const Mat6 Jlog6 = dynamics_backend::JlogSE3(d);

    // The error's Jacobian along s, J s, as in add_gradient, with xi the
    // frame's tangent
    Vec6 xi;
    xi.noalias()  = _jac_scratch * s_x.head(_nv);
    const Vec6 Js = Jlog6 * xi;

    // s^T J^T W D is linear in the diagonal of W, and D moves with the desired
    // pose by -Jlog6 Ad(d^-1), while the change of J is left out
    out.head<6>() += (Js.array() * log6.array()).matrix();
    out.tail<6>() -= dynamics_backend::SE3ToActionMatrixInverse(d).transpose() *
                     (Jlog6.transpose() * (_weight * Js));
}

// FrameSquaredVelocityErrorCost
uint FrameSquaredVelocityErrorCost::parameter_size() const
{
    return 12;
}

void FrameSquaredVelocityErrorCost::parameters(VecX &out) const
{
    out.resize(12);
    out << _weight, _desired_velocity;
}

void FrameSquaredVelocityErrorCost::update_parameters(ConstVecXRef theta)
{
    assert(theta.size() == 12 && "Invalid parameter vector size");
    _weight           = theta.head<6>();
    _desired_velocity = theta.tail<6>();
}

void FrameSquaredVelocityErrorCost::add_parameter_gradient(ConstVecXRef x,
                                                           ConstVecXRef u,
                                                           const double step,
                                                           VecXRef      out)
{
    assert(x.size() >= _nq + _nv && "Invalid state passed (size < nq + nv)");

    const Vec6 local_velocity =
      _model->frameVelocity(x.head(_nq), x.tail(_nv), _frame_id, true);

    // The velocity in the reference axes, as in add_gradient
    Mat3 Rt = Mat3::Identity();
    if (_reference_frame.type() != ReferenceFrame::Local)
    {
        Mat3 R;
        std::tie(std::ignore, R) =
          _model->forwardKinematics(x.head(_nq), _frame_id);
        Rt = _reference_frame.axes(x).transpose() * R;
    }

    Vec6 velocity;
    velocity.head<3>() = Rt * local_velocity.head<3>();
    velocity.tail<3>() = Rt * local_velocity.tail<3>();
    const Vec6 error   = velocity - _desired_velocity;

    // The cost is 0.5 * sum (w_i e_i)^2, and e moves against the desired
    // velocity
    out.head<6>() += (_weight.array() * error.array().square()).matrix();
    out.tail<6>() -= (_weight.array().square() * error.array()).matrix();
}

void FrameSquaredVelocityErrorCost::add_parameter_gradient_product(
  ConstVecXRef x, ConstVecXRef u, ConstVecXRef s_x, ConstVecXRef s_u,
  const double step, VecXRef out)
{
    assert(x.size() >= _nq + _nv && "Invalid state passed (size < nq + nv)");

    const Vec6 local_velocity =
      _model->frameVelocity(x.head(_nq), x.tail(_nv), _frame_id, true);
    _model->frameVelocityDerivatives(x.head(_nq),
                                     x.tail(_nv),
                                     _frame_id,
                                     true,
                                     _dVdq_scratch,
                                     _dVdv_scratch);

    // The local velocity's Jacobian along s
    Vec6 Js;
    Js.noalias()  = _dVdq_scratch * s_x.head(_nv);
    Js.noalias() += _dVdv_scratch * s_x.tail(_nv);

    Mat3 Rt = Mat3::Identity();
    if (_reference_frame.type() != ReferenceFrame::Local)
    {
        // The local velocity rotated by the frame's rotation, which turns
        // with the frame's angular tangent along s, as in add_gradient
        Mat3 R;
        std::tie(std::ignore, R) =
          _model->forwardKinematics(x.head(_nq), _frame_id);

        Vec3 omega;
        omega.noalias()  = _dVdv_scratch.bottomRows<3>() * s_x.head(_nv);
        Js.head<3>()    += omega.cross(local_velocity.head<3>());
        Js.tail<3>()    += omega.cross(local_velocity.tail<3>());

        Rt = _reference_frame.axes(x).transpose() * R;
    }

    Vec6 velocity;
    velocity.head<3>() = Rt * local_velocity.head<3>();
    velocity.tail<3>() = Rt * local_velocity.tail<3>();
    Js.head<3>()       = Rt * Js.head<3>();
    Js.tail<3>()       = Rt * Js.tail<3>();

    // Base axes turn with the base's angular tangent
    if (_reference_frame.type() == ReferenceFrame::Base)
    {
        Js.head<3>() += velocity.head<3>().cross(s_x.segment<3>(3));
        Js.tail<3>() += velocity.tail<3>().cross(s_x.segment<3>(3));
    }
    const Vec6 error = velocity - _desired_velocity;

    // s^T J^T (w^2 e) is linear in each w_i^2, and J does not depend on the
    // desired velocity
    out.head<6>() +=
      (2.0 * _weight.array() * error.array() * Js.array()).matrix();
    out.tail<6>() -= (_weight.array().square() * Js.array()).matrix();
}

// CenterOfMassTrackingCost
uint CenterOfMassTrackingCost::parameter_size() const
{
    return 6;
}

void CenterOfMassTrackingCost::parameters(VecX &out) const
{
    out.resize(6);
    out << _weight, _cref;
}

void CenterOfMassTrackingCost::update_parameters(ConstVecXRef theta)
{
    assert(theta.size() == 6 && "Invalid parameter vector size");
    _weight = theta.head<3>();
    _cref   = theta.tail<3>();
}

void CenterOfMassTrackingCost::add_parameter_gradient(ConstVecXRef x,
                                                      ConstVecXRef u,
                                                      const double step,
                                                      VecXRef      out)
{
    const Mat3 A = _reference_frame.axes(x);
    const Vec3 error =
      A.transpose() * (_model->centerOfMass(x.head(_nq)) - _cref);

    // The cost is 0.5 * sum (w_i e_i)^2, and e moves with the reference point
    // by -A^T
    out.head<3>() += (_weight.array() * error.array().square()).matrix();
    out.tail<3>() -= A * (_weight.array().square() * error.array()).matrix();
}

void CenterOfMassTrackingCost::add_parameter_gradient_product(
  ConstVecXRef x, ConstVecXRef u, ConstVecXRef s_x, ConstVecXRef s_u,
  const double step, VecXRef out)
{
    ConstVecXRef q = x.head(_nq);

    _com_jac_scratch.resize(3, _nv);
    _model->jacobianCenterOfMass(q, _com_jac_scratch);

    const Mat3 A     = _reference_frame.axes(x);
    const Vec3 error = A.transpose() * (_model->centerOfMass(q) - _cref);

    // The error's Jacobian along s, J s, as in add_gradient, with omega the
    // angular tangent the axes turn with
    Vec3 velocity;
    velocity.noalias() = _com_jac_scratch * s_x.head(_nv);
    Vec3 omega         = Vec3::Zero();
    if (_reference_frame.type() == ReferenceFrame::Base)
    {
        omega = s_x.segment<3>(3);
    }
    const Vec3 Js = A.transpose() * velocity + error.cross(omega);

    // s^T J^T (w^2 e) is linear in each w_i^2, and e moves with the reference
    // point, as does its e x omega part of J s
    const Vec3 w2 = _weight.array().square();
    out.head<3>() +=
      (2.0 * _weight.array() * error.array() * Js.array()).matrix();
    out.tail<3>() -= A * ((w2.array() * Js.array()).matrix() +
                          omega.cross((w2.array() * error.array()).matrix()));
}

// FramesInverseSquaredDistanceCost
uint FramesInverseSquaredDistanceCost::parameter_size() const
{
    return 1;
}

void FramesInverseSquaredDistanceCost::parameters(VecX &out) const
{
    out.resize(1);
    out[0] = _weight;
}

void FramesInverseSquaredDistanceCost::update_parameters(ConstVecXRef theta)
{
    assert(theta.size() == 1 && "Invalid parameter vector size");
    _weight = theta[0];
}

void FramesInverseSquaredDistanceCost::add_parameter_gradient(ConstVecXRef x,
                                                              ConstVecXRef u,
                                                              const double step,
                                                              VecXRef      out)
{
    assert(x.size() >= _nq && "Invalid state passed (size < nq)");

    const Mat3 Rt = _reference_frame.axes(x).transpose();

    // Each translation in the reference axes, as in evaluate_into
    _translation_scratch.resize(_frames.size());
    for (uint i = 0; i < _frames.size(); ++i)
    {
        std::tie(_translation_scratch[i], std::ignore) =
          _model->forwardKinematics(x.head(_nq), _frame_ids[i]);
        _translation_scratch[i] = Rt * _translation_scratch[i];
    }

    // The cost is linear in w, so this is the cost divided by w
    for (uint i = 0; i < _frames.size(); ++i)
    {
        for (uint j = i + 1; j < _frames.size(); ++j)
        {
            const Vec3 d = _translation_scratch[i] - _translation_scratch[j];
            out[0] +=
              1.0 /
              (2.0 *
               (_distance_scale.array() * d.array()).matrix().squaredNorm());
        }
    }
}

void FramesInverseSquaredDistanceCost::add_parameter_gradient_product(
  ConstVecXRef x, ConstVecXRef u, ConstVecXRef s_x, ConstVecXRef s_u,
  const double step, VecXRef out)
{
    assert(x.size() >= _nq && "Invalid state passed (size < nq)");

    const Mat3 Rt = _reference_frame.axes(x).transpose();

    // Each translation and its Jacobian along s, as in add_gradient
    _translation_scratch.resize(_frames.size());
    _translation_jac_s_scratch.resize(_frames.size());
    for (uint i = 0; i < _frames.size(); ++i)
    {
        Vec3 &translation = _translation_scratch[i];
        Vec3 &Js          = _translation_jac_s_scratch[i];

        std::tie(translation, std::ignore) =
          _model->forwardKinematics(x.head(_nq), _frame_ids[i]);
        translation = Rt * translation;

        _model->frameJacobian(x.head(_nq), _frame_ids[i], false, _jac_scratch);
        Vec3 velocity;
        velocity.noalias() = _jac_scratch.topRows<3>() * s_x.head(_nv);
        Js                 = Rt * velocity;

        // Base axes turn with the base's angular tangent
        if (_reference_frame.type() == ReferenceFrame::Base)
        {
            Js += translation.cross(s_x.segment<3>(3));
        }
    }

    // The cost is linear in w, so this is its gradient along s divided by w
    const Vec3 d2 = _distance_scale.array().square();
    for (uint i = 0; i < _frames.size(); ++i)
    {
        for (uint j = i + 1; j < _frames.size(); ++j)
        {
            const Vec3   d = _translation_scratch[i] - _translation_scratch[j];
            const double s =
              (_distance_scale.array() * d.array()).matrix().squaredNorm();
            const Vec3 g_d = -(d2.array() * d.array()).matrix() / (s * s);

            out[0] +=
              (_translation_jac_s_scratch[i] - _translation_jac_s_scratch[j])
                .dot(g_d);
        }
    }
}
}
}
}
}
}
