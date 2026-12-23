#include "dynamics_backend/DynamicsBackend.hpp"
#include "dynamics_backend/PinocchioBackend.hpp"
#ifdef WITH_ARTICULUS
#include "dynamics_backend/ArticulusBackend.hpp"
#endif

#include <cstring>
#include <memory>
#include <stdexcept>
#include <variant>
#include <vector>

namespace ssqp
{
namespace dynamics_backend
{
#ifdef WITH_ARTICULUS
using BackendState = std::variant<std::shared_ptr<PinocchioState>,
                                  std::shared_ptr<ArticulusState>>;
#else
using BackendState = std::variant<std::shared_ptr<PinocchioState>>;
#endif

struct ModelImpl
{
    // State of the backend the model was made with
    BackendState backend;

    // Dynamics caches, the default one first and then one per stage
    std::vector<std::unique_ptr<DynamicsCache>> dynamics_caches;
    // Index of the kinematics and dynamics caches queries use
    uint active_cache = 0;
};

namespace
{
// Calls f with the model's backend state
template<class F>
decltype(auto) visitByState(const std::shared_ptr<ModelImpl> &impl, F &&f)
{
    return std::visit([&](const auto &state) -> decltype(auto)
                      { return f(*state); },
                      impl->backend);
}
}

bool sameBits(ConstVecXRef a, ConstVecXRef b)
{
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

std::shared_ptr<ModelImpl> makeImpl(const model::DynamicsBackendType backend)
{
    auto impl = std::make_shared<ModelImpl>();

    switch (backend)
    {
    case model::DynamicsBackendType::Pinocchio:
        impl->backend = makePinocchioState();
        break;
#ifdef WITH_ARTICULUS
    case model::DynamicsBackendType::Articulus:
        impl->backend = makeArticulusState();
        break;
#endif
    default:
        throw std::invalid_argument(
          "ssqp was built without the requested dynamics backend");
    }

    return impl;
}

void makeStageCaches(const std::shared_ptr<ModelImpl> &impl, const uint stages)
{
    impl->dynamics_caches.clear();
    for (uint i = 0; i <= stages; ++i)
    {
        impl->dynamics_caches.push_back(std::make_unique<DynamicsCache>());
    }

    visitByState(impl,
                 [&](auto &state) { makeKinematicsCaches(state, stages + 1); });

    impl->active_cache = 0;
}

uint activeCacheIndex(const std::shared_ptr<ModelImpl> &impl)
{
    return impl->active_cache;
}

void setActiveCacheIndex(const std::shared_ptr<ModelImpl> &impl,
                         const uint                        index)
{
    impl->active_cache = index;
}

DynamicsCache &activeDynamicsCache(const std::shared_ptr<ModelImpl> &impl)
{
    return *impl->dynamics_caches[impl->active_cache];
}

void buildModelFromUrdf(const std::string         &urdf,
                        std::shared_ptr<ModelImpl> impl, bool free_flyer)
{
    visitByState(impl,
                 [&](auto &state)
                 { buildModelFromUrdf(state, urdf, free_flyer); });
    makeStageCaches(impl, 0);
}

void buildModelFromUrdfXML(const std::string         &urdf,
                           std::shared_ptr<ModelImpl> impl, bool free_flyer)
{
    visitByState(impl,
                 [&](auto &state)
                 { buildModelFromUrdfXML(state, urdf, free_flyer); });
    makeStageCaches(impl, 0);
}

void buildModelFromMjcf(const std::string         &mjcf,
                        std::shared_ptr<ModelImpl> impl, bool free_flyer)
{
    visitByState(impl,
                 [&](auto &state)
                 { buildModelFromMjcf(state, mjcf, free_flyer); });
    makeStageCaches(impl, 0);
}

bool hasFrame(const std::shared_ptr<ModelImpl> &impl, const std::string &frame)
{
    return visitByState(impl,
                        [&](auto &state) { return hasFrame(state, frame); });
}

uint getFrameId(const std::shared_ptr<ModelImpl> &impl,
                const std::string                &frame)
{
    return visitByState(impl,
                        [&](auto &state) { return getFrameId(state, frame); });
}

void printFramesAndJoints(const std::shared_ptr<ModelImpl> &impl)
{
    visitByState(impl, [&](auto &state) { printFramesAndJoints(state); });
}

std::vector<std::string> getOrderedBodyFrames(
  const std::shared_ptr<ModelImpl> &impl)
{
    return visitByState(impl,
                        [&](auto &state)
                        { return getOrderedBodyFrames(state); });
}

std::vector<JointType> getOrderedJointTypes(
  const std::shared_ptr<ModelImpl> &impl)
{
    return visitByState(impl,
                        [&](auto &state)
                        { return getOrderedJointTypes(state); });
}

std::vector<std::string> getOrderedActuatedJoints(
  const std::shared_ptr<ModelImpl> &impl,
  const std::vector<uint>          &actuated_joints)
{
    return visitByState(
      impl,
      [&](auto &state)
      { return getOrderedActuatedJoints(state, actuated_joints); });
}

uint getTotalActuatedJoints(const std::shared_ptr<ModelImpl> &impl)
{
    return visitByState(impl,
                        [&](auto &state)
                        { return getTotalActuatedJoints(state); });
}

VecX neutralPose(const std::shared_ptr<ModelImpl> &impl)
{
    return visitByState(impl, [&](auto &state) { return neutralPose(state); });
}

std::pair<uint, uint> modelDimensions(const std::shared_ptr<ModelImpl> &impl)
{
    return visitByState(impl,
                        [&](auto &state) { return modelDimensions(state); });
}

uint modelJoints(const std::shared_ptr<ModelImpl> &impl)
{
    return visitByState(impl, [&](auto &state) { return modelJoints(state); });
}

std::vector<uint> modelBoundedJointIndices(
  const std::shared_ptr<ModelImpl> &impl,
  std::unordered_map<uint, uint>   &indices_to_config,
  std::unordered_map<uint, uint> &indices_to_tangent, const bool free_flyer)
{
    return visitByState(impl,
                        [&](auto &state)
                        {
                            return modelBoundedJointIndices(state,
                                                            indices_to_config,
                                                            indices_to_tangent,
                                                            free_flyer);
                        });
}

std::pair<VecX, VecX> modelBounds(
  const std::shared_ptr<ModelImpl>     &impl,
  const std::vector<uint>              &bounded_joint_indices,
  const std::unordered_map<uint, uint> &indices_to_config,
  const bool free_flyer, const bool skip_velocities, const bool skip_torques)
{
    return visitByState(impl,
                        [&](auto &state)
                        {
                            return modelBounds(state,
                                               bounded_joint_indices,
                                               indices_to_config,
                                               free_flyer,
                                               skip_velocities,
                                               skip_torques);
                        });
}

std::pair<VecX, VecX> modelEffortLimits(const std::shared_ptr<ModelImpl> &impl)
{
    return visitByState(impl,
                        [&](auto &state) { return modelEffortLimits(state); });
}

VecX integrate(const std::shared_ptr<ModelImpl> &impl, ConstVecXRef q,
               ConstVecXRef v)
{
    VecX out(modelDimensions(impl).first);
    integrate(impl, q, v, out);
    return out;
}

void integrate(const std::shared_ptr<ModelImpl> &impl, ConstVecXRef q,
               ConstVecXRef v, VecXRef out)
{
    visitByState(impl, [&](auto &state) { integrate(state, q, v, out); });
}

VecX difference(const std::shared_ptr<ModelImpl> &impl, ConstVecXRef q0,
                ConstVecXRef q1)
{
    VecX out(modelDimensions(impl).second);
    difference(impl, q0, q1, out);
    return out;
}

void difference(const std::shared_ptr<ModelImpl> &impl, ConstVecXRef q0,
                ConstVecXRef q1, VecXRef out)
{
    visitByState(impl, [&](auto &state) { difference(state, q0, q1, out); });
}

void getFramejMfMatrix(const std::shared_ptr<ModelImpl> &impl,
                       const std::string &frame, uint &joint_id, Mat3 &rotation,
                       Vec3 &translation)
{
    const uint frame_id = getFrameId(impl, frame);
    visitByState(
      impl,
      [&](auto &state)
      { getFramejMfMatrix(state, frame_id, joint_id, rotation, translation); });
}

Vec6 framejMfAct(const std::shared_ptr<ModelImpl> &impl,
                 const std::string &frame, const Vec3 &force, uint &joint_id)
{
    return framejMfAct(impl, getFrameId(impl, frame), force, joint_id);
}

Vec6 framejMfAct(const std::shared_ptr<ModelImpl> &impl, const uint frame_id,
                 const Vec3 &force, uint &joint_id)
{
    return visitByState(
      impl,
      [&](auto &state)
      { return framejMfAct(state, frame_id, force, joint_id); });
}

Vec6 framejMfActWrench(const std::shared_ptr<ModelImpl> &impl,
                       const uint frame_id, const Vec6 &wrench, uint &joint_id)
{
    return visitByState(
      impl,
      [&](auto &state)
      { return framejMfActWrench(state, frame_id, wrench, joint_id); });
}

void crba(const std::shared_ptr<ModelImpl> &impl, ConstVecXRef q, MatX &M,
          bool local)
{
    visitByState(impl,
                 [&](auto &state)
                 { crba(state, impl->active_cache, q, M, local); });
}

VecX aba(const std::shared_ptr<ModelImpl> &impl, ConstVecXRef q, ConstVecXRef v,
         ConstVecXRef tau, const std::vector<Vec6> &fext)
{
    VecX ddq(modelDimensions(impl).second);
    aba(impl, q, v, tau, fext, ddq);
    return ddq;
}

VecX aba(const std::shared_ptr<ModelImpl> &impl, ConstVecXRef q, ConstVecXRef v,
         ConstVecXRef tau)
{
    VecX ddq(modelDimensions(impl).second);
    aba(impl, q, v, tau, ddq);
    return ddq;
}

void aba(const std::shared_ptr<ModelImpl> &impl, ConstVecXRef q, ConstVecXRef v,
         ConstVecXRef tau, const std::vector<Vec6> &fext, VecXRef ddq)
{
    visitByState(impl,
                 [&](auto &state)
                 { aba(state, impl->active_cache, q, v, tau, fext, ddq); });
}

void aba(const std::shared_ptr<ModelImpl> &impl, ConstVecXRef q, ConstVecXRef v,
         ConstVecXRef tau, VecXRef ddq)
{
    visitByState(impl,
                 [&](auto &state)
                 { aba(state, impl->active_cache, q, v, tau, ddq); });
}

void computeABADerivatives(const std::shared_ptr<ModelImpl> &impl,
                           ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
                           MatX &aba_partial_dq, MatX &aba_partial_dv,
                           MatX &Minv)
{
    visitByState(impl,
                 [&](auto &state)
                 {
                     computeABADerivatives(state,
                                           impl->active_cache,
                                           q,
                                           v,
                                           tau,
                                           aba_partial_dq,
                                           aba_partial_dv,
                                           Minv);
                 });
}

void computeABADerivatives(const std::shared_ptr<ModelImpl> &impl,
                           ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
                           const std::vector<Vec6> &fext, MatX &aba_partial_dq,
                           MatX &aba_partial_dv, MatX &Minv)
{
    visitByState(impl,
                 [&](auto &state)
                 {
                     computeABADerivatives(state,
                                           impl->active_cache,
                                           q,
                                           v,
                                           tau,
                                           fext,
                                           aba_partial_dq,
                                           aba_partial_dv,
                                           Minv);
                 });
}

VecX rnea(const std::shared_ptr<ModelImpl> &impl, ConstVecXRef q,
          ConstVecXRef v, ConstVecXRef a)
{
    VecX tau(modelDimensions(impl).second);
    rnea(impl, q, v, a, tau);
    return tau;
}

VecX rnea(const std::shared_ptr<ModelImpl> &impl, ConstVecXRef q,
          ConstVecXRef v, ConstVecXRef a, const std::vector<Vec6> &fext)
{
    VecX tau(modelDimensions(impl).second);
    rnea(impl, q, v, a, fext, tau);
    return tau;
}

void rnea(const std::shared_ptr<ModelImpl> &impl, ConstVecXRef q,
          ConstVecXRef v, ConstVecXRef a, VecXRef tau)
{
    visitByState(impl,
                 [&](auto &state)
                 { rnea(state, impl->active_cache, q, v, a, tau); });
}

void rnea(const std::shared_ptr<ModelImpl> &impl, ConstVecXRef q,
          ConstVecXRef v, ConstVecXRef a, const std::vector<Vec6> &fext,
          VecXRef tau)
{
    visitByState(impl,
                 [&](auto &state)
                 { rnea(state, impl->active_cache, q, v, a, fext, tau); });
}

void computeRNEADerivatives(const std::shared_ptr<ModelImpl> &impl,
                            ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
                            MatX &rnea_partial_dq, MatX &rnea_partial_dv,
                            MatX &rnea_partial_da)
{
    visitByState(impl,
                 [&](auto &state)
                 {
                     computeRNEADerivatives(state,
                                            impl->active_cache,
                                            q,
                                            v,
                                            a,
                                            rnea_partial_dq,
                                            rnea_partial_dv,
                                            rnea_partial_da);
                 });
}

void computeRNEADerivatives(const std::shared_ptr<ModelImpl> &impl,
                            ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
                            const std::vector<Vec6> &fext,
                            MatX &rnea_partial_dq, MatX &rnea_partial_dv,
                            MatX &rnea_partial_da)
{
    visitByState(impl,
                 [&](auto &state)
                 {
                     computeRNEADerivatives(state,
                                            impl->active_cache,
                                            q,
                                            v,
                                            a,
                                            fext,
                                            rnea_partial_dq,
                                            rnea_partial_dv,
                                            rnea_partial_da);
                 });
}

void dIntegrate(const std::shared_ptr<ModelImpl> &impl, ConstVecXRef q,
                ConstVecXRef v, MatX &J, const uint arg_pos)
{
    visitByState(impl,
                 [&](auto &state) { dIntegrate(state, q, v, J, arg_pos); });
}

void dDifference(const std::shared_ptr<ModelImpl> &impl, ConstVecXRef q0,
                 ConstVecXRef q1, MatX &J, const uint arg_pos)
{
    visitByState(impl,
                 [&](auto &state) { dDifference(state, q0, q1, J, arg_pos); });
}

void integrateCoeffWiseJacobian(const std::shared_ptr<ModelImpl> &impl,
                                ConstVecXRef q, MatX &J)
{
    visitByState(impl,
                 [&](auto &state) { integrateCoeffWiseJacobian(state, q, J); });
}

std::pair<Vec3, Mat3> forwardKinematics(const std::shared_ptr<ModelImpl> &impl,
                                        ConstVecXRef                      q,
                                        const std::string                &frame)
{
    return forwardKinematics(impl, q, getFrameId(impl, frame));
}

std::pair<Vec3, Mat3> forwardKinematics(const std::shared_ptr<ModelImpl> &impl,
                                        ConstVecXRef q, const uint frame_id)
{
    return visitByState(
      impl,
      [&](auto &state)
      { return forwardKinematics(state, impl->active_cache, q, frame_id); });
}

std::pair<Vec3, Mat3> forwardKinematics(const std::shared_ptr<ModelImpl> &impl,
                                        ConstVecXRef q, ConstVecXRef v,
                                        const std::string &frame)
{
    return forwardKinematics(impl, q, v, getFrameId(impl, frame));
}

std::pair<Vec3, Mat3> forwardKinematics(const std::shared_ptr<ModelImpl> &impl,
                                        ConstVecXRef q, ConstVecXRef v,
                                        const uint frame_id)
{
    return visitByState(
      impl,
      [&](auto &state)
      { return forwardKinematics(state, impl->active_cache, q, v, frame_id); });
}

Mat4 forwardKinematicsSE3(const std::shared_ptr<ModelImpl> &impl,
                          ConstVecXRef q, const std::string &frame)
{
    return forwardKinematicsSE3(impl, q, getFrameId(impl, frame));
}

Mat4 forwardKinematicsSE3(const std::shared_ptr<ModelImpl> &impl,
                          ConstVecXRef q, const uint frame_id)
{
    return visitByState(
      impl,
      [&](auto &state)
      { return forwardKinematicsSE3(state, impl->active_cache, q, frame_id); });
}

Vec6 frameVelocity(const std::shared_ptr<ModelImpl> &impl,
                   const std::string &frame, bool local)
{
    return frameVelocity(impl, getFrameId(impl, frame), local);
}

Vec6 frameVelocity(const std::shared_ptr<ModelImpl> &impl, const uint frame_id,
                   bool local)
{
    return visitByState(
      impl,
      [&](auto &state)
      { return frameVelocity(state, impl->active_cache, frame_id, local); });
}

void frameVelocityDerivatives(const std::shared_ptr<ModelImpl> &impl,
                              ConstVecXRef q, ConstVecXRef v,
                              const std::string frame, MatXRef dVdq,
                              MatXRef dVdv, bool local)
{
    frameVelocityDerivatives(impl,
                             q,
                             v,
                             getFrameId(impl, frame),
                             dVdq,
                             dVdv,
                             local);
}

void frameVelocityDerivatives(const std::shared_ptr<ModelImpl> &impl,
                              ConstVecXRef q, ConstVecXRef v,
                              const uint frame_id, MatXRef dVdq, MatXRef dVdv,
                              bool local)
{
    visitByState(impl,
                 [&](auto &state)
                 {
                     frameVelocityDerivatives(state,
                                              impl->active_cache,
                                              q,
                                              v,
                                              frame_id,
                                              dVdq,
                                              dVdv,
                                              local);
                 });
}

void frameJacobian(const std::shared_ptr<ModelImpl> &impl, ConstVecXRef q,
                   const std::string &frame, MatXRef J, bool local)
{
    frameJacobian(impl, q, getFrameId(impl, frame), J, local);
}

void frameJacobian(const std::shared_ptr<ModelImpl> &impl, ConstVecXRef q,
                   const uint frame_id, MatXRef J, bool local)
{
    visitByState(
      impl,
      [&](auto &state)
      { frameJacobian(state, impl->active_cache, q, frame_id, J, local); });
}

void computeJointJacobians(const std::shared_ptr<ModelImpl> &impl,
                           ConstVecXRef                      q)
{
    visitByState(impl,
                 [&](auto &state)
                 { computeJointJacobians(state, impl->active_cache, q); });
}

void frameJacobian(const std::shared_ptr<ModelImpl> &impl,
                   const std::string &frame, MatXRef J, bool local)
{
    frameJacobian(impl, getFrameId(impl, frame), J, local);
}

void frameJacobian(const std::shared_ptr<ModelImpl> &impl, const uint frame_id,
                   MatXRef J, bool local)
{
    visitByState(
      impl,
      [&](auto &state)
      { frameJacobian(state, impl->active_cache, frame_id, J, local); });
}

Vec3 centerOfMass(const std::shared_ptr<ModelImpl> &impl, ConstVecXRef q)
{
    return visitByState(impl,
                        [&](auto &state) { return centerOfMass(state, q); });
}

MatX jacobianCenterOfMass(const std::shared_ptr<ModelImpl> &impl,
                          ConstVecXRef                      q)
{
    MatX J(3, modelDimensions(impl).second);
    jacobianCenterOfMass(impl, q, J);
    return J;
}

void jacobianCenterOfMass(const std::shared_ptr<ModelImpl> &impl,
                          ConstVecXRef q, MatXRef J)
{
    visitByState(impl, [&](auto &state) { jacobianCenterOfMass(state, q, J); });
}

VecX randomConfiguration(const std::shared_ptr<ModelImpl> &impl)
{
    return visitByState(impl,
                        [&](auto &state)
                        { return randomConfiguration(state); });
}

VecX getAllDynamicParameters(const std::shared_ptr<ModelImpl> &impl)
{
    return visitByState(impl,
                        [&](auto &state)
                        { return getAllDynamicParameters(state); });
}

void setAllDynamicParameters(std::shared_ptr<ModelImpl> &impl,
                             const VecX                 &parameters)
{
    visitByState(impl,
                 [&](auto &state)
                 { setAllDynamicParameters(state, parameters); });

    // Dynamics results depend on the inertias, which the caches' keys don't
    // cover
    for (const std::unique_ptr<DynamicsCache> &cache : impl->dynamics_caches)
    {
        cache->clear();
    }
}

MatX computeJointTorqueRegressor(const std::shared_ptr<ModelImpl> &impl,
                                 ConstVecXRef q, ConstVecXRef v, ConstVecXRef a)
{
    return visitByState(
      impl,
      [&](auto &state) { return computeJointTorqueRegressor(state, q, v, a); });
}
}
}
