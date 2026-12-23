#ifndef SSQP_DYNAMICS_BACKEND_PINOCCHIO_BACKEND_HPP
#define SSQP_DYNAMICS_BACKEND_PINOCCHIO_BACKEND_HPP

#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "dynamics_backend/DynamicsBackend.hpp"

namespace ssqp
{
namespace dynamics_backend
{
// A model's Pinocchio state, defined where Pinocchio is included
// The functions below take it in place of the ModelImpl of their
// counterparts in DynamicsBackend.hpp, and those taking a cache index run on
// that kinematics cache
struct PinocchioState;

std::shared_ptr<PinocchioState> makePinocchioState();

void buildModelFromUrdf(PinocchioState &state, const std::string &urdf,
                        bool free_flyer);
void buildModelFromUrdfXML(PinocchioState &state, const std::string &urdf,
                           bool free_flyer);
void buildModelFromMjcf(PinocchioState &state, const std::string &mjcf,
                        bool free_flyer);

void makeKinematicsCaches(PinocchioState &state, const uint count);

bool hasFrame(const PinocchioState &state, const std::string &frame);
uint getFrameId(const PinocchioState &state, const std::string &frame);
void printFramesAndJoints(const PinocchioState &state);

std::vector<std::string> getOrderedBodyFrames(const PinocchioState &state);
std::vector<JointType>   getOrderedJointTypes(const PinocchioState &state);
std::vector<std::string> getOrderedActuatedJoints(
  const PinocchioState &state, const std::vector<uint> &actuated_joints);
uint getTotalActuatedJoints(const PinocchioState &state);

VecX neutralPose(const PinocchioState &state);

std::pair<uint, uint> modelDimensions(const PinocchioState &state);
uint                  modelJoints(const PinocchioState &state);

std::vector<uint> modelBoundedJointIndices(
  const PinocchioState           &state,
  std::unordered_map<uint, uint> &indices_to_config,
  std::unordered_map<uint, uint> &indices_to_tangent, const bool free_flyer);

std::pair<VecX, VecX> modelBounds(
  const PinocchioState &state, const std::vector<uint> &bounded_joint_indices,
  const std::unordered_map<uint, uint> &indices_to_config,
  const bool free_flyer, const bool skip_velocities, const bool skip_torques);

std::pair<VecX, VecX> modelEffortLimits(const PinocchioState &state);

void integrate(const PinocchioState &state, ConstVecXRef q, ConstVecXRef v,
               VecXRef out);
void difference(const PinocchioState &state, ConstVecXRef q0, ConstVecXRef q1,
                VecXRef out);

void getFramejMfMatrix(const PinocchioState &state, const uint frame_id,
                       uint &joint_id, Mat3 &rotation, Vec3 &translation);
Vec6 framejMfAct(const PinocchioState &state, const uint frame_id,
                 const Vec3 &force, uint &joint_id);
Vec6 framejMfActWrench(const PinocchioState &state, const uint frame_id,
                       const Vec6 &wrench, uint &joint_id);

void crba(PinocchioState &state, const uint cache, ConstVecXRef q, MatX &M,
          bool local);

void aba(PinocchioState &state, const uint cache, ConstVecXRef q,
         ConstVecXRef v, ConstVecXRef tau, VecXRef ddq);
void aba(PinocchioState &state, const uint cache, ConstVecXRef q,
         ConstVecXRef v, ConstVecXRef tau, const std::vector<Vec6> &fext,
         VecXRef ddq);

void computeABADerivatives(PinocchioState &state, const uint cache,
                           ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
                           MatX &aba_partial_dq, MatX &aba_partial_dv,
                           MatX &Minv);
void computeABADerivatives(PinocchioState &state, const uint cache,
                           ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
                           const std::vector<Vec6> &fext, MatX &aba_partial_dq,
                           MatX &aba_partial_dv, MatX &Minv);

void rnea(PinocchioState &state, const uint cache, ConstVecXRef q,
          ConstVecXRef v, ConstVecXRef a, VecXRef tau);
void rnea(PinocchioState &state, const uint cache, ConstVecXRef q,
          ConstVecXRef v, ConstVecXRef a, const std::vector<Vec6> &fext,
          VecXRef tau);

void computeRNEADerivatives(PinocchioState &state, const uint cache,
                            ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
                            MatX &rnea_partial_dq, MatX &rnea_partial_dv,
                            MatX &rnea_partial_da);
void computeRNEADerivatives(PinocchioState &state, const uint cache,
                            ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
                            const std::vector<Vec6> &fext,
                            MatX &rnea_partial_dq, MatX &rnea_partial_dv,
                            MatX &rnea_partial_da);

void dIntegrate(const PinocchioState &state, ConstVecXRef q, ConstVecXRef v,
                MatX &J, const uint arg_pos);
void dDifference(const PinocchioState &state, ConstVecXRef q0, ConstVecXRef q1,
                 MatX &J, const uint arg_pos);
void integrateCoeffWiseJacobian(const PinocchioState &state, ConstVecXRef q,
                                MatX &J);

std::pair<Vec3, Mat3> forwardKinematics(PinocchioState &state, const uint cache,
                                        ConstVecXRef q, const uint frame_id);
std::pair<Vec3, Mat3> forwardKinematics(PinocchioState &state, const uint cache,
                                        ConstVecXRef q, ConstVecXRef v,
                                        const uint frame_id);
Mat4 forwardKinematicsSE3(PinocchioState &state, const uint cache,
                          ConstVecXRef q, const uint frame_id);

Vec6 frameVelocity(const PinocchioState &state, const uint cache,
                   const uint frame_id, bool local);

void frameVelocityDerivatives(PinocchioState &state, const uint cache,
                              ConstVecXRef q, ConstVecXRef v,
                              const uint frame_id, MatXRef dVdq, MatXRef dVdv,
                              bool local);

void frameJacobian(PinocchioState &state, const uint cache, ConstVecXRef q,
                   const uint frame_id, MatXRef J, bool local);
void computeJointJacobians(PinocchioState &state, const uint cache,
                           ConstVecXRef q);
void frameJacobian(const PinocchioState &state, const uint cache,
                   const uint frame_id, MatXRef J, bool local);

Vec3 centerOfMass(PinocchioState &state, ConstVecXRef q);
void jacobianCenterOfMass(PinocchioState &state, ConstVecXRef q, MatXRef J);

VecX randomConfiguration(const PinocchioState &state);

VecX getAllDynamicParameters(const PinocchioState &state);
void setAllDynamicParameters(PinocchioState &state, const VecX &parameters);
MatX computeJointTorqueRegressor(PinocchioState &state, ConstVecXRef q,
                                 ConstVecXRef v, ConstVecXRef a);
}
}

#endif
