#include "dynamics_backend/PinocchioBackend.hpp"

#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/parsers/mjcf.hpp>
#include <pinocchio/multibody/model.hpp>
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/aba-derivatives.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/kinematics-derivatives.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/frames-derivatives.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/algorithm/rnea-derivatives.hpp>
#include <pinocchio/algorithm/center-of-mass.hpp>
#include <pinocchio/algorithm/regressor.hpp>

#include <boost/variant.hpp>
#include <memory>
#include <optional>
#include <vector>

namespace ssqp
{
namespace dynamics_backend
{
// Results of kinematics passes at one configuration and velocity, so that
// queries at the same point share a single pass
struct KinematicsCache
{
    explicit KinematicsCache(const pinocchio::Model &model) : data(model) {}

    pinocchio::Data data;

    // Point the flags below hold results for
    VecX q, v;

    // Results for q
    bool placements = false;
    bool jacobians  = false;

    // Results for q and v
    bool velocities       = false;
    bool world_velocities = false;

    // Joint forces in Pinocchio's type, kept so that passes with forces don't
    // allocate them each time
    pinocchio::container::aligned_vector<pinocchio::Force> forces;
};

struct PinocchioState
{
    pinocchio::Model model;
    // Data must be constructed after Model. Constructing a temporary Data and
    // move-assigning it into Pinocchio's default Data reads uninitialized
    // Eigen solver state under sanitizers.
    // Used by the center of mass and regressor algorithms
    std::optional<pinocchio::Data> data;

    // Kinematics caches, the default one first and then one per stage
    std::vector<std::unique_ptr<KinematicsCache>> kinematics_caches;
};

namespace
{
// Points the cache at configuration q, dropping results for any other one
void setConfiguration(KinematicsCache &cache, ConstVecXRef q)
{
    if (sameBits(cache.q, q))
    {
        return;
    }

    cache.q                = q;
    cache.placements       = false;
    cache.jacobians        = false;
    cache.velocities       = false;
    cache.world_velocities = false;
}

// Points the cache at velocity v, dropping results for any other one
void setVelocity(KinematicsCache &cache, ConstVecXRef v)
{
    if (sameBits(cache.v, v))
    {
        return;
    }

    cache.v                = v;
    cache.velocities       = false;
    cache.world_velocities = false;
}

// The functions below run a kinematics pass on the given cache only if its
// results for the given point are missing
// A pass also marks the results it computes along the way, which match those
// of the pass computing them alone up to roundoff

KinematicsCache &ensurePlacements(PinocchioState &state, const uint cache_index,
                                  ConstVecXRef q)
{
    KinematicsCache &cache = *state.kinematics_caches[cache_index];
    setConfiguration(cache, q);

    if (!cache.placements)
    {
        pinocchio::forwardKinematics(state.model, cache.data, q);
        cache.placements = true;
    }

    return cache;
}

KinematicsCache &ensureJacobians(PinocchioState &state, const uint cache_index,
                                 ConstVecXRef q)
{
    KinematicsCache &cache = *state.kinematics_caches[cache_index];
    setConfiguration(cache, q);

    if (!cache.jacobians)
    {
        pinocchio::computeJointJacobians(state.model, cache.data, q);
        cache.placements = true;
        cache.jacobians  = true;
    }

    return cache;
}

KinematicsCache &ensureVelocities(PinocchioState &state, const uint cache_index,
                                  ConstVecXRef q, ConstVecXRef v)
{
    KinematicsCache &cache = *state.kinematics_caches[cache_index];
    setConfiguration(cache, q);
    setVelocity(cache, v);

    if (!cache.velocities)
    {
        pinocchio::forwardKinematics(state.model, cache.data, q, v);
        cache.placements = true;
        cache.velocities = true;
    }

    return cache;
}

// Velocity derivatives only need the placements, the Jacobians and the joint
// velocities in the world frame, which follow from the local ones
KinematicsCache &ensureVelocityDerivatives(PinocchioState &state,
                                           const uint      cache_index,
                                           ConstVecXRef q, ConstVecXRef v)
{
    ensureJacobians(state, cache_index, q);
    KinematicsCache &cache = ensureVelocities(state, cache_index, q, v);

    if (!cache.world_velocities)
    {
        for (pinocchio::JointIndex i = 1;
             i < (pinocchio::JointIndex)state.model.njoints;
             ++i)
        {
            cache.data.ov[i] = cache.data.oMi[i].act(cache.data.v[i]);
        }
        cache.world_velocities = true;
    }

    return cache;
}
}

struct JointTypeIdentifier : public boost::static_visitor<void>
{
    const pinocchio::Model &model;
    pinocchio::JointIndex   joint_id;

    JointTypeIdentifier(const pinocchio::Model &model, pinocchio::JointIndex id)
      : model(model)
      , joint_id(id)
    {
    }
};

Vec3 logSO3(const Mat3 &mat)
{
    return pinocchio::log3(mat);
}

Mat3 JlogSO3(const Mat3 &mat)
{
    Mat3 Jlog;
    pinocchio::Jlog3(mat, Jlog);
    return Jlog;
}

Vec6 logSE3(const Mat4 &mat)
{
    return pinocchio::log6(mat);
}

Mat4 expSE3(const Vec6 &twist)
{
    return pinocchio::exp6(pinocchio::Motion(twist)).toHomogeneousMatrix();
}

Mat6 JlogSE3(const Mat4 &mat)
{
    Mat6 Jlog;
    Jlog.setZero();
    pinocchio::Jlog6(pinocchio::SE3(mat), Jlog);
    return Jlog;
}

Mat6 SE3ToActionMatrixInverse(const Mat4 &mat)
{
    return pinocchio::SE3(mat).toActionMatrixInverse();
}

std::shared_ptr<PinocchioState> makePinocchioState()
{
    return std::make_shared<PinocchioState>();
}

void makeKinematicsCaches(PinocchioState &state, const uint count)
{
    state.kinematics_caches.clear();

    for (uint i = 0; i < count; ++i)
    {
        state.kinematics_caches.push_back(
          std::make_unique<KinematicsCache>(state.model));
    }
}

void buildModelFromUrdf(PinocchioState &state, const std::string &urdf,
                        bool free_flyer)
{
    if (free_flyer)
    {
        pinocchio::urdf::buildModel(urdf,
                                    pinocchio::JointModelFreeFlyer(),
                                    state.model);
    }
    else
    {
        pinocchio::urdf::buildModel(urdf, state.model);
    }
    state.data.emplace(state.model);
}

void buildModelFromUrdfXML(PinocchioState &state, const std::string &urdf,
                           bool free_flyer)
{
    if (free_flyer)
    {
        pinocchio::urdf::buildModelFromXML(urdf,
                                           pinocchio::JointModelFreeFlyer(),
                                           state.model);
    }
    else
    {
        pinocchio::urdf::buildModelFromXML(urdf, state.model);
    }
    state.data.emplace(state.model);
}

void buildModelFromMjcf(PinocchioState &state, const std::string &mjcf,
                        bool free_flyer)
{
    if (free_flyer)
    {
        pinocchio::mjcf::buildModel(mjcf,
                                    pinocchio::JointModelFreeFlyer(),
                                    state.model);
    }
    else
    {
        pinocchio::mjcf::buildModel(mjcf, state.model);
    }
    state.data.emplace(state.model);
}

std::pair<uint, uint> modelDimensions(const PinocchioState &state)
{
    return { state.model.nq, state.model.nv };
}

uint modelJoints(const PinocchioState &state)
{
    return state.model.njoints;
}

std::vector<uint> modelBoundedJointIndices(
  const PinocchioState           &state,
  std::unordered_map<uint, uint> &indices_to_config,
  std::unordered_map<uint, uint> &indices_to_tangent, const bool free_flyer)
{
    uint offset = 1;
    if (free_flyer)
    {
        offset += 1;
    }

    std::vector<uint> indices;

    uint acc_config  = 0;
    uint acc_tangent = 0;

    for (pinocchio::JointIndex i = 1; i < state.model.njoints; ++i)
    {
        const std::string jname = state.model.joints[i].shortname();

        if ((jname.find("JointModelR") != std::string::npos &&
             state.model.joints[i].nq() == 1) // Revolute Joint with bounds
            || (jname.find("JointModelP") != std::string::npos &&
                state.model.joints[i].nq() == 1)) // Prismatic Joint

        {
            indices.push_back(i - offset);
            indices_to_config[i - offset]  = acc_config;
            indices_to_tangent[i - offset] = acc_tangent;
        }

        acc_config  += state.model.joints[i].nq();
        acc_tangent += state.model.joints[i].nv();
    }

    return indices;
}

std::pair<VecX, VecX> modelBounds(
  const PinocchioState &state, const std::vector<uint> &bounded_joint_indices,
  const std::unordered_map<uint, uint> &indices_to_config,
  const bool free_flyer, const bool skip_velocities, const bool skip_torques)
{
    uint nv_reduced = state.model.nv;
    if (free_flyer)
    {
        nv_reduced -= 6;
    }

    uint nbounds = bounded_joint_indices.size() +
                   (!skip_velocities + !skip_torques) * nv_reduced;
    VecX lb(nbounds), ub(nbounds);

    for (uint i = 0; i < bounded_joint_indices.size(); ++i)
    {
        lb[i] =
          state.model
            .lowerPositionLimit[indices_to_config.at(bounded_joint_indices[i])];
        ub[i] =
          state.model
            .upperPositionLimit[indices_to_config.at(bounded_joint_indices[i])];
    }

    if (!skip_velocities)
    {
        lb.segment(bounded_joint_indices.size(), nv_reduced) =
          -state.model.velocityLimit.tail(nv_reduced);
        ub.segment(bounded_joint_indices.size(), nv_reduced) =
          state.model.velocityLimit.tail(nv_reduced);
    }

    if (!skip_torques)
    {
        lb.segment(bounded_joint_indices.size() + nv_reduced, nv_reduced) =
          -state.model.effortLimit.tail(nv_reduced);
        ub.segment(bounded_joint_indices.size() + nv_reduced, nv_reduced) =
          state.model.effortLimit.tail(nv_reduced);
    }

    return { lb, ub };
}

std::pair<VecX, VecX> modelEffortLimits(const PinocchioState &state)
{
    return { -state.model.effortLimit, state.model.effortLimit };
}

void integrate(const PinocchioState &state, ConstVecXRef q, ConstVecXRef v,
               VecXRef out)
{
    pinocchio::integrate(state.model, q, v, out);
}

void difference(const PinocchioState &state, ConstVecXRef q0, ConstVecXRef q1,
                VecXRef out)
{
    pinocchio::difference(state.model, q0, q1, out);
}

void getFramejMfMatrix(const PinocchioState &state, const uint frame_id,
                       uint &joint_id, Mat3 &rotation, Vec3 &translation)
{
    pinocchio::SE3 jMf = state.model.frames[frame_id].placement;
    joint_id           = state.model.frames[frame_id].parentJoint;
    rotation           = jMf.rotation();
    translation        = jMf.translation();
}

Vec6 framejMfAct(const PinocchioState &state, const uint frame_id,
                 const Vec3 &force, uint &joint_id)
{
    pinocchio::Force f = pinocchio::Force::Zero();
    f.linear()         = force;

    pinocchio::Force res = state.model.frames[frame_id].placement.act(f);
    joint_id             = state.model.frames[frame_id].parentJoint;

    return res.toVector();
}

Vec6 framejMfActWrench(const PinocchioState &state, const uint frame_id,
                       const Vec6 &wrench, uint &joint_id)
{
    pinocchio::Force f = pinocchio::Force::Zero();
    f.linear()         = wrench.head<3>();
    f.angular()        = wrench.tail<3>();

    pinocchio::Force res = state.model.frames[frame_id].placement.act(f);
    joint_id             = state.model.frames[frame_id].parentJoint;

    return res.toVector();
}

void crba(PinocchioState &state, const uint cache_index, ConstVecXRef q,
          MatX &M, bool local)
{
    KinematicsCache &cache = *state.kinematics_caches[cache_index];
    setConfiguration(cache, q);

    pinocchio::crba(state.model,
                    cache.data,
                    q,
                    local ? pinocchio::Convention::LOCAL
                          : pinocchio::Convention::WORLD);

    // The WORLD convention also leaves the placements and Jacobians
    if (!local)
    {
        cache.placements = true;
        cache.jacobians  = true;
    }

    M = cache.data.M.selfadjointView<Eigen::Upper>();
}

void aba(PinocchioState &state, const uint cache_index, ConstVecXRef q,
         ConstVecXRef v, ConstVecXRef tau, const std::vector<Vec6> &fext,
         VecXRef ddq)
{
    KinematicsCache &cache = *state.kinematics_caches[cache_index];

    auto &forces = cache.forces;
    forces.resize(fext.size());
    for (uint i = 0; i < fext.size(); ++i)
    {
        forces[i].linear()  = fext[i].head(3);
        forces[i].angular() = fext[i].tail(3);
    }

    setConfiguration(cache, q);
    setVelocity(cache, v);

    pinocchio::aba(state.model, cache.data, q, v, tau, forces);

    // The pass leaves the joint velocities, which need the placements too
    cache.velocities = cache.placements;

    ddq = cache.data.ddq;
}

void aba(PinocchioState &state, const uint cache_index, ConstVecXRef q,
         ConstVecXRef v, ConstVecXRef tau, VecXRef ddq)
{
    KinematicsCache &cache = *state.kinematics_caches[cache_index];
    setConfiguration(cache, q);
    setVelocity(cache, v);

    pinocchio::aba(state.model, cache.data, q, v, tau);

    // The pass leaves the joint velocities, which need the placements too
    cache.velocities = cache.placements;

    ddq = cache.data.ddq;
}

void computeABADerivatives(PinocchioState &state, const uint cache_index,
                           ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
                           MatX &aba_partial_dq, MatX &aba_partial_dv,
                           MatX &Minv)
{
    KinematicsCache &cache = *state.kinematics_caches[cache_index];
    setConfiguration(cache, q);
    setVelocity(cache, v);

    pinocchio::computeABADerivatives(state.model, cache.data, q, v, tau);

    // The pass leaves the placements, Jacobians and world velocities
    cache.placements       = true;
    cache.jacobians        = true;
    cache.world_velocities = true;

    aba_partial_dq = cache.data.ddq_dq;
    aba_partial_dv = cache.data.ddq_dv;
    Minv           = cache.data.Minv;
}

void computeABADerivatives(PinocchioState &state, const uint cache_index,
                           ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
                           const std::vector<Vec6> &fext, MatX &aba_partial_dq,
                           MatX &aba_partial_dv, MatX &Minv)
{
    KinematicsCache &cache = *state.kinematics_caches[cache_index];

    auto &forces = cache.forces;
    forces.resize(fext.size());
    for (uint i = 0; i < fext.size(); ++i)
    {
        forces[i].linear()  = fext[i].head(3);
        forces[i].angular() = fext[i].tail(3);
    }

    setConfiguration(cache, q);
    setVelocity(cache, v);

    pinocchio::computeABADerivatives(state.model,
                                     cache.data,
                                     q,
                                     v,
                                     tau,
                                     forces);

    // The pass leaves the placements, Jacobians and world velocities
    cache.placements       = true;
    cache.jacobians        = true;
    cache.world_velocities = true;

    aba_partial_dq = cache.data.ddq_dq;
    aba_partial_dv = cache.data.ddq_dv;
    Minv           = cache.data.Minv;
}

void rnea(PinocchioState &state, const uint cache_index, ConstVecXRef q,
          ConstVecXRef v, ConstVecXRef a, VecXRef tau)
{
    KinematicsCache &cache = *state.kinematics_caches[cache_index];
    setConfiguration(cache, q);
    setVelocity(cache, v);

    pinocchio::rnea(state.model, cache.data, q, v, a);

    // The pass leaves the joint velocities, which need the placements too
    cache.velocities = cache.placements;

    tau = cache.data.tau;
}

void rnea(PinocchioState &state, const uint cache_index, ConstVecXRef q,
          ConstVecXRef v, ConstVecXRef a, const std::vector<Vec6> &fext,
          VecXRef tau)
{
    KinematicsCache &cache = *state.kinematics_caches[cache_index];

    auto &forces = cache.forces;
    forces.resize(fext.size());
    for (uint i = 0; i < fext.size(); ++i)
    {
        forces[i].linear()  = fext[i].head<3>();
        forces[i].angular() = fext[i].tail<3>();
    }

    setConfiguration(cache, q);
    setVelocity(cache, v);

    pinocchio::rnea(state.model, cache.data, q, v, a, forces);

    // The pass leaves the joint velocities, which need the placements too
    cache.velocities = cache.placements;

    tau = cache.data.tau;
}

void computeRNEADerivatives(PinocchioState &state, const uint cache_index,
                            ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
                            MatX &rnea_partial_dq, MatX &rnea_partial_dv,
                            MatX &rnea_partial_da)
{
    KinematicsCache &cache = *state.kinematics_caches[cache_index];
    setConfiguration(cache, q);
    setVelocity(cache, v);

    pinocchio::computeRNEADerivatives(state.model, cache.data, q, v, a);

    // The pass leaves every kinematics result
    cache.placements       = true;
    cache.jacobians        = true;
    cache.velocities       = true;
    cache.world_velocities = true;

    rnea_partial_dq = cache.data.dtau_dq;
    rnea_partial_dv = cache.data.dtau_dv;
    rnea_partial_da = cache.data.M;

    rnea_partial_da = rnea_partial_da.selfadjointView<Eigen::Upper>();
}

void computeRNEADerivatives(PinocchioState &state, const uint cache_index,
                            ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
                            const std::vector<Vec6> &fext,
                            MatX &rnea_partial_dq, MatX &rnea_partial_dv,
                            MatX &rnea_partial_da)
{
    KinematicsCache &cache = *state.kinematics_caches[cache_index];

    auto &forces = cache.forces;
    forces.resize(fext.size());
    for (uint i = 0; i < fext.size(); ++i)
    {
        forces[i].linear()  = fext[i].head<3>();
        forces[i].angular() = fext[i].tail<3>();
    }

    setConfiguration(cache, q);
    setVelocity(cache, v);

    pinocchio::computeRNEADerivatives(state.model, cache.data, q, v, a, forces);

    // The pass leaves every kinematics result
    cache.placements       = true;
    cache.jacobians        = true;
    cache.velocities       = true;
    cache.world_velocities = true;

    rnea_partial_dq = cache.data.dtau_dq;
    rnea_partial_dv = cache.data.dtau_dv;
    rnea_partial_da = cache.data.M;

    rnea_partial_da = rnea_partial_da.selfadjointView<Eigen::Upper>();
}

bool hasFrame(const PinocchioState &state, const std::string &frame)
{
    for (pinocchio::FrameIndex i = 0; i < state.model.nframes; ++i)
    {
        const pinocchio::Frame &model_frame = state.model.frames[i];
        if (frame == model_frame.name)
        {
            return true;
        }
    }

    return false;
}

uint getFrameId(const PinocchioState &state, const std::string &frame)
{
    return state.model.getFrameId(frame);
}

void printFramesAndJoints(const PinocchioState &state)
{
    std::cout << "Number of joints: " << state.model.njoints << std::endl;
    for (pinocchio::JointIndex i = 0; i < state.model.njoints; ++i)
    {
        std::cout << "[" << i << "] " << state.model.names[i] << std::endl;
    }

    std::cout << "\nNumber of frames: " << state.model.nframes << std::endl;
    for (pinocchio::FrameIndex i = 0; i < state.model.nframes; ++i)
    {
        const pinocchio::Frame &frame = state.model.frames[i];
        std::cout << "[" << i << "] " << frame.name << "  type: " << frame.type
                  << std::endl;
    }
}

std::vector<std::string> getOrderedBodyFrames(const PinocchioState &state)
{
    std::vector<std::string> names;
    names.reserve(state.model.frames.size());

    for (pinocchio::FrameIndex i = 0; i < state.model.nframes; ++i)
    {
        const pinocchio::Frame &frame = state.model.frames[i];

        if (frame.type == pinocchio::FrameType::OP_FRAME ||
            frame.type == pinocchio::FrameType::BODY)
        {
            names.push_back(frame.name);
        }
    }

    return names;
}

std::vector<JointType> getOrderedJointTypes(const PinocchioState &state)
{
    std::vector<JointType> types;
    types.reserve(state.model.joints.size());

    for (pinocchio::JointIndex jid = 1; jid < state.model.joints.size(); ++jid)
    {
        const auto &j = state.model.joints[jid];

        if (j.nv() == 0) continue;

        std::string shortname = j.shortname();

        // Skip floating-base joints
        if (shortname == "JointModelFreeFlyer" ||
            shortname == "JointModelPlanar" ||
            shortname == "JointModelTranslation")
        {
            continue;
        }

        if (shortname.find("JointModelRUB") != std::string::npos)
        {
            types.push_back(JointType::Continuous);
            continue;
        }

        if (shortname.find("JointModelR") != std::string::npos)
        {
            types.push_back(JointType::Revolute);
            continue;
        }

        if (shortname == "JointModelSpherical")
        {
            types.push_back(JointType::Spherical);
            continue;
        }

        if (shortname == "JointModelSphericalZYX")
        {
            types.push_back(JointType::SphericalEuler);
            continue;
        }

        if (shortname.find("JointModelP") != std::string::npos)
        {
            types.push_back(JointType::Prismatic);
            continue;
        }

        types.push_back(JointType::Unknown);
    }

    return types;
}

std::vector<std::string> getOrderedActuatedJoints(
  const PinocchioState &state, const std::vector<uint> &actuated_joints)
{
    std::vector<std::string> names;
    names.reserve(state.model.joints.size());

    uint pin_joint_idx = 0;
    uint act_joint_idx = 0;
    for (pinocchio::JointIndex jid = 1; jid < state.model.joints.size(); ++jid)
    {
        const auto &j = state.model.joints[jid];

        if (j.nv() == 0) continue;

        std::string shortname = j.shortname();

        // Skip floating-base joints
        if (shortname == "JointModelFreeFlyer" ||
            shortname == "JointModelPlanar" ||
            shortname == "JointModelTranslation")
        {
            continue;
        }

        if (actuated_joints.empty() ||
            actuated_joints[act_joint_idx] == pin_joint_idx)
        {
            names.push_back(state.model.names[jid]);
            if (++act_joint_idx == actuated_joints.size())
            {
                break;
            }
            ++pin_joint_idx;
            continue;
        }

        ++pin_joint_idx;
    }

    return names;
}

uint getTotalActuatedJoints(const PinocchioState &state)
{
    uint total = 0;

    for (pinocchio::JointIndex jid = 1; jid < state.model.joints.size(); ++jid)
    {
        const auto &j = state.model.joints[jid];

        if (j.nv() == 0) continue;

        // Skip floating-base joints
        if (j.shortname() == "JointModelFreeFlyer" ||
            j.shortname() == "JointModelPlanar" ||
            j.shortname() == "JointModelTranslation")
        {
            continue;
        }

        ++total;
    }

    return total;
}

VecX neutralPose(const PinocchioState &state)
{
    return pinocchio::neutral(state.model);
}

void dIntegrate(const PinocchioState &state, ConstVecXRef q, ConstVecXRef v,
                MatX &J, const uint arg_pos)
{
    pinocchio::dIntegrate(state.model,
                          q,
                          v,
                          J,
                          static_cast<pinocchio::ArgumentPosition>(arg_pos));
}

void dDifference(const PinocchioState &state, ConstVecXRef q0, ConstVecXRef q1,
                 MatX &J, const uint arg_pos)
{
    pinocchio::dDifference(state.model,
                           q0,
                           q1,
                           J,
                           static_cast<pinocchio::ArgumentPosition>(arg_pos));
}

void integrateCoeffWiseJacobian(const PinocchioState &state, ConstVecXRef q,
                                MatX &J)
{
    // Pinocchio only writes the block of each joint
    J.setZero();
    pinocchio::integrateCoeffWiseJacobian(state.model, q, J);
}

std::pair<Vec3, Mat3> forwardKinematics(PinocchioState &state,
                                        const uint cache_index, ConstVecXRef q,
                                        const uint frame_id)
{
    pinocchio::Data &data = ensurePlacements(state, cache_index, q).data;
    pinocchio::updateFramePlacement(state.model, data, frame_id);

    return { data.oMf[frame_id].translation(), data.oMf[frame_id].rotation() };
}

std::pair<Vec3, Mat3> forwardKinematics(PinocchioState &state,
                                        const uint cache_index, ConstVecXRef q,
                                        ConstVecXRef v, const uint frame_id)
{
    pinocchio::Data &data = ensureVelocities(state, cache_index, q, v).data;
    pinocchio::updateFramePlacement(state.model, data, frame_id);

    return { data.oMf[frame_id].translation(), data.oMf[frame_id].rotation() };
}

Mat4 forwardKinematicsSE3(PinocchioState &state, const uint cache_index,
                          ConstVecXRef q, const uint frame_id)
{
    pinocchio::Data &data = ensurePlacements(state, cache_index, q).data;
    pinocchio::updateFramePlacement(state.model, data, frame_id);

    return data.oMf[frame_id].toHomogeneousMatrix();
}

Vec6 frameVelocity(const PinocchioState &state, const uint cache_index,
                   const uint frame_id, bool local)
{
    return pinocchio::getFrameVelocity(
             state.model,
             state.kinematics_caches[cache_index]->data,
             frame_id,
             local ? pinocchio::ReferenceFrame::LOCAL
                   : pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED)
      .toVector();
}

void frameVelocityDerivatives(PinocchioState &state, const uint cache_index,
                              ConstVecXRef q, ConstVecXRef v,
                              const uint frame_id, MatXRef dVdq, MatXRef dVdv,
                              bool local)
{
    pinocchio::Data &data =
      ensureVelocityDerivatives(state, cache_index, q, v).data;

    set_zero(dVdq);
    set_zero(dVdv);

    pinocchio::getFrameVelocityDerivatives(
      state.model,
      data,
      frame_id,
      local ? pinocchio::ReferenceFrame::LOCAL
            : pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED,
      dVdq,
      dVdv);
}

void frameJacobian(PinocchioState &state, const uint cache_index,
                   ConstVecXRef q, const uint frame_id, MatXRef J, bool local)
{
    pinocchio::getFrameJacobian(
      state.model,
      ensureJacobians(state, cache_index, q).data,
      frame_id,
      local ? pinocchio::ReferenceFrame::LOCAL
            : pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED,
      J);
}

void computeJointJacobians(PinocchioState &state, const uint cache_index,
                           ConstVecXRef q)
{
    ensureJacobians(state, cache_index, q);
}

void frameJacobian(const PinocchioState &state, const uint cache_index,
                   const uint frame_id, MatXRef J, bool local)
{
    pinocchio::getFrameJacobian(
      state.model,
      state.kinematics_caches[cache_index]->data,
      frame_id,
      local ? pinocchio::ReferenceFrame::LOCAL
            : pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED,
      J);
}

Vec3 centerOfMass(PinocchioState &state, ConstVecXRef q)
{
    return pinocchio::centerOfMass(state.model, *state.data, q, false);
}

void jacobianCenterOfMass(PinocchioState &state, ConstVecXRef q, MatXRef J)
{
    J = pinocchio::jacobianCenterOfMass(state.model, *state.data, q, false);
}

VecX randomConfiguration(const PinocchioState &state)
{
    VecX rc(state.model.nq);
    pinocchio::randomConfiguration(state.model,
                                   state.model.lowerPositionLimit,
                                   state.model.upperPositionLimit,
                                   rc);

    return rc;
}

VecX getAllDynamicParameters(const PinocchioState &state)
{
    VecX parameters(10 * (state.model.njoints - 1));

    for (uint i = 1; i < state.model.njoints; ++i)
    {
        parameters.segment<10>(10 * (i - 1)) =
          state.model.inertias[i].toDynamicParameters();
    }

    return parameters;
}

void setAllDynamicParameters(PinocchioState &state, const VecX &parameters)
{
    for (uint i = 1; i < state.model.njoints; ++i)
    {
        state.model.inertias[i] = pinocchio::Inertia::FromDynamicParameters(
          parameters.segment<10>(10 * (i - 1)));
    }
}

MatX computeJointTorqueRegressor(PinocchioState &state, ConstVecXRef q,
                                 ConstVecXRef v, ConstVecXRef a)
{
    return pinocchio::computeJointTorqueRegressor(state.model,
                                                  *state.data,
                                                  q,
                                                  v,
                                                  a);
}
}
}
