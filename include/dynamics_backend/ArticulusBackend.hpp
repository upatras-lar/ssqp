#ifndef SSQP_DYNAMICS_BACKEND_ARTICULUS_BACKEND_HPP
#define SSQP_DYNAMICS_BACKEND_ARTICULUS_BACKEND_HPP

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
// A model's Articulus state, defined where Articulus is included
// The functions below take it in place of the ModelImpl of their
// counterparts in DynamicsBackend.hpp, and those taking a cache index run on
// that cache
// Inputs and outputs use the joint order, configuration layout and frame
// names of the Pinocchio backend, translated to Articulus inside
struct ArticulusState;

std::shared_ptr<ArticulusState> makeArticulusState();

void buildModelFromUrdf(ArticulusState &state, const std::string &urdf,
                        bool free_flyer);
void buildModelFromUrdfXML(ArticulusState &state, const std::string &urdf,
                           bool free_flyer);
void buildModelFromMjcf(ArticulusState &state, const std::string &mjcf,
                        bool free_flyer);

void makeKinematicsCaches(ArticulusState &state, const uint count);

bool hasFrame(const ArticulusState &state, const std::string &frame);
uint getFrameId(const ArticulusState &state, const std::string &frame);
void printFramesAndJoints(const ArticulusState &state);

std::vector<std::string> getOrderedBodyFrames(const ArticulusState &state);
std::vector<JointType>   getOrderedJointTypes(const ArticulusState &state);
std::vector<std::string> getOrderedActuatedJoints(
  const ArticulusState &state, const std::vector<uint> &actuated_joints);
uint getTotalActuatedJoints(const ArticulusState &state);

VecX neutralPose(const ArticulusState &state);

std::pair<uint, uint> modelDimensions(const ArticulusState &state);
uint                  modelJoints(const ArticulusState &state);

std::vector<uint> modelBoundedJointIndices(
  const ArticulusState           &state,
  std::unordered_map<uint, uint> &indices_to_config,
  std::unordered_map<uint, uint> &indices_to_tangent, const bool free_flyer);

std::pair<VecX, VecX> modelBounds(
  const ArticulusState &state, const std::vector<uint> &bounded_joint_indices,
  const std::unordered_map<uint, uint> &indices_to_config,
  const bool free_flyer, const bool skip_velocities, const bool skip_torques);

std::pair<VecX, VecX> modelEffortLimits(const ArticulusState &state);

void integrate(ArticulusState &state, ConstVecXRef q, ConstVecXRef v,
               VecXRef out);
void difference(ArticulusState &state, ConstVecXRef q0, ConstVecXRef q1,
                VecXRef out);

void getFramejMfMatrix(const ArticulusState &state, const uint frame_id,
                       uint &joint_id, Mat3 &rotation, Vec3 &translation);
Vec6 framejMfAct(const ArticulusState &state, const uint frame_id,
                 const Vec3 &force, uint &joint_id);
Vec6 framejMfActWrench(const ArticulusState &state, const uint frame_id,
                       const Vec6 &wrench, uint &joint_id);

void crba(ArticulusState &state, const uint cache, ConstVecXRef q, MatX &M,
          bool local);

void aba(ArticulusState &state, const uint cache, ConstVecXRef q,
         ConstVecXRef v, ConstVecXRef tau, VecXRef ddq);
void aba(ArticulusState &state, const uint cache, ConstVecXRef q,
         ConstVecXRef v, ConstVecXRef tau, const std::vector<Vec6> &fext,
         VecXRef ddq);

void computeABADerivatives(ArticulusState &state, const uint cache,
                           ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
                           MatX &aba_partial_dq, MatX &aba_partial_dv,
                           MatX &Minv);
void computeABADerivatives(ArticulusState &state, const uint cache,
                           ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
                           const std::vector<Vec6> &fext, MatX &aba_partial_dq,
                           MatX &aba_partial_dv, MatX &Minv);

void rnea(ArticulusState &state, const uint cache, ConstVecXRef q,
          ConstVecXRef v, ConstVecXRef a, VecXRef tau);
void rnea(ArticulusState &state, const uint cache, ConstVecXRef q,
          ConstVecXRef v, ConstVecXRef a, const std::vector<Vec6> &fext,
          VecXRef tau);

void computeRNEADerivatives(ArticulusState &state, const uint cache,
                            ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
                            MatX &rnea_partial_dq, MatX &rnea_partial_dv,
                            MatX &rnea_partial_da);
void computeRNEADerivatives(ArticulusState &state, const uint cache,
                            ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
                            const std::vector<Vec6> &fext,
                            MatX &rnea_partial_dq, MatX &rnea_partial_dv,
                            MatX &rnea_partial_da);

void dIntegrate(ArticulusState &state, ConstVecXRef q, ConstVecXRef v, MatX &J,
                const uint arg_pos);
void dDifference(ArticulusState &state, ConstVecXRef q0, ConstVecXRef q1,
                 MatX &J, const uint arg_pos);
void integrateCoeffWiseJacobian(const ArticulusState &state, ConstVecXRef q,
                                MatX &J);

std::pair<Vec3, Mat3> forwardKinematics(ArticulusState &state, const uint cache,
                                        ConstVecXRef q, const uint frame_id);
std::pair<Vec3, Mat3> forwardKinematics(ArticulusState &state, const uint cache,
                                        ConstVecXRef q, ConstVecXRef v,
                                        const uint frame_id);
Mat4 forwardKinematicsSE3(ArticulusState &state, const uint cache,
                          ConstVecXRef q, const uint frame_id);

Vec6 frameVelocity(const ArticulusState &state, const uint cache,
                   const uint frame_id, bool local);

// The linear rows of the derivatives in the LOCAL_WORLD_ALIGNED frame are the
// exact derivatives of the frame velocity, which Pinocchio's are not
void frameVelocityDerivatives(ArticulusState &state, const uint cache,
                              ConstVecXRef q, ConstVecXRef v,
                              const uint frame_id, MatXRef dVdq, MatXRef dVdv,
                              bool local);

void frameJacobian(ArticulusState &state, const uint cache, ConstVecXRef q,
                   const uint frame_id, MatXRef J, bool local);
void computeJointJacobians(ArticulusState &state, const uint cache,
                           ConstVecXRef q);
void frameJacobian(ArticulusState &state, const uint cache, const uint frame_id,
                   MatXRef J, bool local);

Vec3 centerOfMass(ArticulusState &state, ConstVecXRef q);
void jacobianCenterOfMass(ArticulusState &state, ConstVecXRef q, MatXRef J);

VecX randomConfiguration(ArticulusState &state);

VecX getAllDynamicParameters(const ArticulusState &state);
void setAllDynamicParameters(ArticulusState &state, const VecX &parameters);
MatX computeJointTorqueRegressor(ArticulusState &state, ConstVecXRef q,
                                 ConstVecXRef v, ConstVecXRef a);
}
}

#endif
