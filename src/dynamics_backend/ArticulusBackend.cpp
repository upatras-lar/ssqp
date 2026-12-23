#include "dynamics_backend/ArticulusBackend.hpp"

#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/center_of_mass.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/configuration_derivatives.hpp>
#include <articulus/algorithm/crba.hpp>
#include <articulus/algorithm/derivative_workspace.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/jacobian_time_derivative.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/algorithm/parameter_regressor.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/workspace.hpp>
#include <articulus/io/mjcf.hpp>
#include <articulus/io/urdf.hpp>
#include <tinyxml2.h>

#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace ssqp
{
namespace dynamics_backend
{
// How the libraries store a joint's configuration
//  - Copy: the same in both
//  - Continuous: (cos, sin) in ssqp, the angle in Articulus
//  - Spherical: quaternion (x, y, z, w) in ssqp, (w, x, y, z) in Articulus
//  - FreeFlyer: (position, quaternion xyzw) and (linear, angular) velocity in
//    ssqp, (quaternion wxyz, position) and (angular, linear) in Articulus
enum class ArticulusLayout
{
    Copy,
    Continuous,
    Spherical,
    FreeFlyer
};

// A joint in ssqp's order, the first one being the universe
struct ArticulusJoint
{
    std::string     name;
    int             body;
    ArticulusLayout layout;
    JointType       type;

    // Sizes and offsets in ssqp's configuration and tangent
    uint nq, nv, q, v;
    // Offsets in Articulus' configuration and tangent
    int q_art, v_art;
};

// A frame of ssqp's frame table, either an Articulus body or an Articulus
// frame on one
struct ArticulusFrame
{
    std::string name;
    int         body;
    // Articulus frame, -1 for the body itself
    int frame;
    // ssqp joint of the body
    uint joint;
    // Pose of the frame in the body
    articulus::SE3<double> placement;
};

// Kinematics and dynamics scratch of one stage
struct ArticulusCache
{
    explicit ArticulusCache(const articulus::Model<double> &model)
      : kinematics(model)
      , dynamics(model)
      , derivatives(model)
    {
    }

    // Body poses and velocities, kept between queries at the same point
    articulus::Workspace<double> kinematics;
    // Dynamics passes, which drop the body poses of their workspace
    articulus::Workspace<double>           dynamics;
    articulus::DerivativeWorkspace<double> derivatives;

    // Point the flags below hold results for, in ssqp's layout
    VecX q, v;

    // Results for q
    bool placements = false;
    // Results for q and v
    bool velocities = false;
};

struct ArticulusState
{
    articulus::Model<double> model;

    std::vector<ArticulusJoint> joints;
    // ssqp joint of every Articulus body, the parent's for fixed bodies
    std::vector<uint> body_joint;
    // Articulus tangent index of every ssqp tangent index
    std::vector<int> v_index;
    uint             nq = 0, nv = 0;

    std::vector<ArticulusFrame>           frames;
    std::unordered_map<std::string, uint> frame_ids;

    // Limits in ssqp's layout
    VecX lower_q, upper_q, velocity_limit, effort_limit;

    // Used by the center of mass and regressor algorithms
    std::unique_ptr<articulus::Workspace<double>> workspace;

    // Caches, the default one first and then one per stage
    std::vector<std::unique_ptr<ArticulusCache>> caches;

    // Scratch in Articulus' layout
    std::vector<double>                          q, q1, v, a, out;
    std::vector<double>                          m0, m1, m2;
    std::vector<articulus::SpatialForce<double>> fext;

    std::mt19937 generator;
};

namespace
{
constexpr double inf = std::numeric_limits<double>::infinity();

// Articulus stores missing limits as the largest double
double fromArticulusLimit(const double limit)
{
    if (limit >= std::numeric_limits<double>::max())
    {
        return inf;
    }
    if (limit <= -std::numeric_limits<double>::max())
    {
        return -inf;
    }
    return limit;
}

Vec3 toEigen(const articulus::Vec3<double> &v)
{
    return { v.x, v.y, v.z };
}

Mat3 toEigen(const articulus::Mat3<double> &m)
{
    return Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(m.v);
}

articulus::Vec3<double> toArticulus(const Vec3 &v)
{
    return { v.x(), v.y(), v.z() };
}

Vec6 toEigen(const articulus::SpatialMotion<double> &m)
{
    Vec6 out;
    out << toEigen(m.linear), toEigen(m.angular);
    return out;
}

// Converts a configuration from ssqp's layout to Articulus'
void configurationToArticulus(const ArticulusState &state, ConstVecXRef q,
                              std::vector<double> &out)
{
    out.resize(state.model.nq());

    for (const ArticulusJoint &joint : state.joints)
    {
        if (joint.nq == 0)
        {
            continue;
        }

        const double *in = q.data() + joint.q;
        double       *o  = out.data() + joint.q_art;

        switch (joint.layout)
        {
        case ArticulusLayout::Copy:
            for (uint k = 0; k < joint.nq; ++k)
            {
                o[k] = in[k];
            }
            break;
        case ArticulusLayout::Continuous:
            o[0] = std::atan2(in[1], in[0]);
            break;
        case ArticulusLayout::Spherical:
            o[0] = in[3];
            o[1] = in[0];
            o[2] = in[1];
            o[3] = in[2];
            break;
        case ArticulusLayout::FreeFlyer:
            o[0] = in[6];
            o[1] = in[3];
            o[2] = in[4];
            o[3] = in[5];
            o[4] = in[0];
            o[5] = in[1];
            o[6] = in[2];
            break;
        }
    }
}

// Converts a configuration from Articulus' layout to ssqp's
void configurationFromArticulus(const ArticulusState &state, const double *q,
                                VecXRef out)
{
    for (const ArticulusJoint &joint : state.joints)
    {
        if (joint.nq == 0)
        {
            continue;
        }

        const double *in = q + joint.q_art;
        double       *o  = out.data() + joint.q;

        switch (joint.layout)
        {
        case ArticulusLayout::Copy:
            for (uint k = 0; k < joint.nq; ++k)
            {
                o[k] = in[k];
            }
            break;
        case ArticulusLayout::Continuous:
            o[0] = std::cos(in[0]);
            o[1] = std::sin(in[0]);
            break;
        case ArticulusLayout::Spherical:
            o[0] = in[1];
            o[1] = in[2];
            o[2] = in[3];
            o[3] = in[0];
            break;
        case ArticulusLayout::FreeFlyer:
            o[0] = in[4];
            o[1] = in[5];
            o[2] = in[6];
            o[3] = in[1];
            o[4] = in[2];
            o[5] = in[3];
            o[6] = in[0];
            break;
        }
    }
}

void tangentToArticulus(const ArticulusState &state, ConstVecXRef x,
                        std::vector<double> &out)
{
    out.resize(state.nv);
    for (uint i = 0; i < state.nv; ++i)
    {
        out[state.v_index[i]] = x[i];
    }
}

void tangentFromArticulus(const ArticulusState &state, const double *x,
                          VecXRef out)
{
    for (uint i = 0; i < state.nv; ++i)
    {
        out[i] = x[state.v_index[i]];
    }
}

// Reads a row-major nv x nv Articulus matrix
void squareFromArticulus(const ArticulusState &state, const double *m,
                         MatX &out)
{
    const uint nv = state.nv;
    out.resize(nv, nv);
    for (uint j = 0; j < nv; ++j)
    {
        for (uint i = 0; i < nv; ++i)
        {
            out(i, j) = m[state.v_index[i] * nv + state.v_index[j]];
        }
    }
}

// Reads a column-major 6 x nv Articulus matrix of spatial motions
void motionsFromArticulus(const ArticulusState &state, const double *m,
                          MatXRef out)
{
    for (uint i = 0; i < state.nv; ++i)
    {
        const double *column = m + 6 * state.v_index[i];
        for (uint r = 0; r < 3; ++r)
        {
            out(r, i)     = column[3 + r];
            out(3 + r, i) = column[r];
        }
    }
}

// Joint forces in ssqp's order are body forces in Articulus, as both are
// expressed in the frame of the joint
void forcesToArticulus(ArticulusState &state, const std::vector<Vec6> &fext)
{
    state.fext.assign(state.model.num_bodies(),
                      articulus::SpatialForce<double> {});
    for (uint j = 0; j < state.joints.size(); ++j)
    {
        state.fext[state.joints[j].body] = { toArticulus(fext[j].tail<3>()),
                                             toArticulus(fext[j].head<3>()) };
    }
}

// Points the cache at configuration q, dropping results for any other one
void setConfiguration(ArticulusCache &cache, ConstVecXRef q)
{
    if (sameBits(cache.q, q))
    {
        return;
    }

    cache.q          = q;
    cache.placements = false;
    cache.velocities = false;
}

// Points the cache at velocity v, dropping results for any other one
void setVelocity(ArticulusCache &cache, ConstVecXRef v)
{
    if (sameBits(cache.v, v))
    {
        return;
    }

    cache.v          = v;
    cache.velocities = false;
}

// The functions below run a kinematics pass on the given cache only if its
// results for the given point are missing

ArticulusCache &ensurePlacements(ArticulusState &state, const uint cache_index,
                                 ConstVecXRef q)
{
    ArticulusCache &cache = *state.caches[cache_index];
    setConfiguration(cache, q);

    if (!cache.placements)
    {
        configurationToArticulus(state, q, state.q);
        articulus::forward_kinematics(state.model,
                                      cache.kinematics,
                                      state.q.data());
        cache.placements = true;
    }

    return cache;
}

ArticulusCache &ensureVelocities(ArticulusState &state, const uint cache_index,
                                 ConstVecXRef q, ConstVecXRef v)
{
    ArticulusCache &cache = *state.caches[cache_index];
    setConfiguration(cache, q);
    setVelocity(cache, v);

    if (!cache.velocities)
    {
        configurationToArticulus(state, q, state.q);
        tangentToArticulus(state, v, state.v);
        articulus::forward_velocities(state.model,
                                      cache.kinematics,
                                      state.q.data(),
                                      state.v.data());
        cache.placements = true;
        cache.velocities = true;
    }

    return cache;
}

articulus::SE3<double> framePose(const ArticulusState &state,
                                 const ArticulusCache &cache,
                                 const uint            frame_id)
{
    const ArticulusFrame &frame = state.frames[frame_id];
    return cache.kinematics.pose[frame.body] * frame.placement;
}

articulus::ReferenceFrame referenceFrame(const bool local)
{
    return local ? articulus::ReferenceFrame::Local
                 : articulus::ReferenceFrame::LocalWorldAligned;
}

// Moving joint names in the order Pinocchio adds them, which is depth first
// from the root link with each link's children sorted by joint name, and the
// fixed joint names with their child links
// Temporary until Articulus can order joints this way itself
struct UrdfJointOrder
{
    std::vector<std::string>                         moving;
    std::vector<std::pair<std::string, std::string>> fixed;
};

struct UrdfJoint
{
    std::string type, child;
};

void visitUrdfLink(
  const std::map<std::string, std::map<std::string, UrdfJoint>> &children,
  const std::string &link, UrdfJointOrder &order)
{
    const auto it = children.find(link);
    if (it == children.end())
    {
        return;
    }

    for (const auto &[name, joint] : it->second)
    {
        if (joint.type == "fixed")
        {
            order.fixed.emplace_back(name, joint.child);
        }
        else
        {
            order.moving.push_back(name);
        }
        visitUrdfLink(children, joint.child, order);
    }
}

UrdfJointOrder urdfJointOrder(const std::string &xml)
{
    tinyxml2::XMLDocument document;
    if (document.Parse(xml.data(), xml.size()) != tinyxml2::XML_SUCCESS)
    {
        throw std::invalid_argument("Could not parse the URDF");
    }

    const tinyxml2::XMLElement *robot = document.FirstChildElement("robot");
    if (robot == nullptr)
    {
        throw std::invalid_argument("The URDF has no robot element");
    }

    // Children of every link, sorted by joint name as std::map keeps them
    std::map<std::string, std::map<std::string, UrdfJoint>> children;
    std::set<std::string>                                   child_links;

    for (const tinyxml2::XMLElement *joint = robot->FirstChildElement("joint");
         joint != nullptr;
         joint = joint->NextSiblingElement("joint"))
    {
        const tinyxml2::XMLElement *parent = joint->FirstChildElement("parent");
        const tinyxml2::XMLElement *child  = joint->FirstChildElement("child");
        const char                 *name   = joint->Attribute("name");
        const char                 *type   = joint->Attribute("type");
        if (parent == nullptr || child == nullptr || name == nullptr ||
            type == nullptr || parent->Attribute("link") == nullptr ||
            child->Attribute("link") == nullptr)
        {
            throw std::invalid_argument("The URDF has an incomplete joint");
        }

        children[parent->Attribute("link")][name] = { type,
                                                      child->Attribute(
                                                        "link") };
        child_links.insert(child->Attribute("link"));
    }

    UrdfJointOrder order;
    for (const tinyxml2::XMLElement *link = robot->FirstChildElement("link");
         link != nullptr;
         link = link->NextSiblingElement("link"))
    {
        const char *name = link->Attribute("name");
        if (name != nullptr && child_links.count(name) == 0)
        {
            visitUrdfLink(children, name, order);
            break;
        }
    }

    return order;
}

// Fills the joint, frame and limit tables of a loaded model, given its moving
// bodies in ssqp's joint order after the root body
void finishModel(
  ArticulusState &state, const std::vector<int> &bodies,
  const std::vector<std::pair<std::string, std::string>> &fixed_joints,
  const bool                                              free_flyer)
{
    const articulus::Model<double> &model = state.model;

    state.joints.clear();
    state.nq = 0;
    state.nv = 0;

    for (uint j = 0; j < bodies.size(); ++j)
    {
        const int   body = bodies[j];
        const auto &kind = model.joint_models()[body].model;

        ArticulusJoint joint;
        joint.name  = j == 0 ? "universe" : model.joint_info(body).name;
        joint.body  = body;
        joint.q     = state.nq;
        joint.v     = state.nv;
        joint.nv    = model.joint_models()[body].nv();
        joint.nq    = model.joint_models()[body].nq();
        joint.q_art = std::max(model.q_index()[body], 0);
        joint.v_art = std::max(model.v_index()[body], 0);

        using articulus::ContinuousRotationJoint;
        using articulus::FixedJoint;
        using articulus::PrismaticJoint;
        using articulus::RevoluteJoint;
        using articulus::SE3Joint;
        using articulus::SO3Joint;

        if (std::holds_alternative<FixedJoint<double>>(kind))
        {
            joint.layout = ArticulusLayout::Copy;
            joint.type   = JointType::Unknown;
        }
        else if (std::holds_alternative<RevoluteJoint<double>>(kind))
        {
            joint.layout = ArticulusLayout::Copy;
            joint.type   = JointType::Revolute;
        }
        else if (std::holds_alternative<PrismaticJoint<double>>(kind))
        {
            joint.layout = ArticulusLayout::Copy;
            joint.type   = JointType::Prismatic;
        }
        else if (std::holds_alternative<ContinuousRotationJoint<double>>(kind))
        {
            joint.layout = ArticulusLayout::Continuous;
            joint.type   = JointType::Continuous;
            joint.nq     = 2;
        }
        else if (std::holds_alternative<SO3Joint<double>>(kind))
        {
            joint.layout = ArticulusLayout::Spherical;
            joint.type   = JointType::Spherical;
        }
        else if (std::holds_alternative<SE3Joint<double>>(kind))
        {
            joint.layout = ArticulusLayout::FreeFlyer;
            joint.type   = JointType::Unknown;
        }
        else
        {
            throw std::invalid_argument("Joint " + joint.name +
                                        " has a type the Articulus backend "
                                        "does not support");
        }

        state.nq += joint.nq;
        state.nv += joint.nv;
        state.joints.push_back(joint);
    }

    state.v_index.resize(state.nv);
    for (const ArticulusJoint &joint : state.joints)
    {
        for (uint k = 0; k < joint.nv; ++k)
        {
            state.v_index[joint.v + k] = joint.v_art + k;
        }
        if (joint.layout == ArticulusLayout::FreeFlyer)
        {
            for (uint k = 0; k < 3; ++k)
            {
                state.v_index[joint.v + k]     = joint.v_art + 3 + k;
                state.v_index[joint.v + 3 + k] = joint.v_art + k;
            }
        }
    }

    // Bodies on fixed joints belong to the joint of their parent, which comes
    // first in Articulus' body order
    std::vector<int> body_joint(model.num_bodies(), -1);
    for (uint j = 0; j < state.joints.size(); ++j)
    {
        body_joint[state.joints[j].body] = j;
    }
    for (int b = 0; b < model.num_bodies(); ++b)
    {
        if (body_joint[b] < 0)
        {
            body_joint[b] = body_joint[model.parent()[b]];
        }
    }
    state.body_joint.assign(body_joint.begin(), body_joint.end());

    // Frame names follow Pinocchio's, so link, joint and fixed joint names and
    // the universe all name a frame
    state.frames.clear();
    state.frame_ids.clear();
    auto addFrame =
      [&](const std::string &name, const int body, const int frame)
    {
        if (state.frame_ids.count(name) > 0)
        {
            return;
        }

        ArticulusFrame entry;
        entry.name      = name;
        entry.body      = body;
        entry.frame     = frame;
        entry.joint     = state.body_joint[body];
        entry.placement = frame < 0 ? articulus::SE3<double>::identity()
                                    : model.frames()[frame].Xframe.to_pose();

        state.frame_ids[name] = state.frames.size();
        state.frames.push_back(entry);
    };

    addFrame("universe", 0, -1);
    for (int b = 0; b < model.num_bodies(); ++b)
    {
        addFrame(model.body_name(b), b, -1);
    }
    for (int f = 0; f < model.num_frames(); ++f)
    {
        addFrame(model.frame_name(f), model.frames()[f].parent_body, f);
    }
    for (uint j = 1; j < state.joints.size(); ++j)
    {
        addFrame(state.joints[j].name, state.joints[j].body, -1);
    }
    for (const auto &[name, child] : fixed_joints)
    {
        const auto it = state.frame_ids.find(child);
        if (it != state.frame_ids.end())
        {
            const ArticulusFrame target = state.frames[it->second];
            addFrame(name, target.body, target.frame);
        }
    }

    state.lower_q = VecX::Constant(state.nq, -inf);
    state.upper_q = VecX::Constant(state.nq, inf);
    for (const ArticulusJoint &joint : state.joints)
    {
        if (joint.layout != ArticulusLayout::Copy)
        {
            continue;
        }
        for (uint k = 0; k < joint.nq; ++k)
        {
            state.lower_q[joint.q + k] =
              fromArticulusLimit(model.lower_q_limits()[joint.q_art + k]);
            state.upper_q[joint.q + k] =
              fromArticulusLimit(model.upper_q_limits()[joint.q_art + k]);
        }
    }

    state.velocity_limit.resize(state.nv);
    state.effort_limit.resize(state.nv);
    for (uint j = 0; j < state.joints.size(); ++j)
    {
        const ArticulusJoint &joint = state.joints[j];

        // Pinocchio also leaves the limits of the free flyer it adds at the
        // largest double
        const bool added = free_flyer && j == 1;

        for (uint k = 0; k < joint.nv; ++k)
        {
            const uint   i        = joint.v + k;
            const double velocity = model.velocity_limits()[state.v_index[i]];
            const double effort   = model.effort_limits()[state.v_index[i]];

            state.velocity_limit[i] =
              added ? velocity : fromArticulusLimit(velocity);
            state.effort_limit[i] = added ? effort : fromArticulusLimit(effort);
        }
    }

    state.workspace = std::make_unique<articulus::Workspace<double>>(model);
}

// Moving bodies of a model in Articulus' body order
std::vector<int> movingBodies(const articulus::Model<double> &model)
{
    std::vector<int> bodies;
    for (int b = 1; b < model.num_bodies(); ++b)
    {
        if (model.joint_models()[b].nv() > 0)
        {
            bodies.push_back(b);
        }
    }
    return bodies;
}

void buildFromUrdfText(ArticulusState &state, const std::string &xml,
                       const bool free_flyer)
{
    articulus::urdf::UrdfOptions options;
    options.add_visual_frames    = false;
    options.add_collision_frames = false;
    options.allow_mimic_joints   = true;
    options.free_floating_base   = free_flyer;
    options.check_inertia        = false;

    state.model = articulus::urdf::parse(xml, options);

    std::unordered_map<std::string, int> joint_bodies;
    for (const int b : movingBodies(state.model))
    {
        joint_bodies[state.model.joint_info(b).name] = b;
    }

    std::vector<int> bodies = { 0 };
    if (free_flyer && joint_bodies.count("root_joint") > 0)
    {
        bodies.push_back(joint_bodies.at("root_joint"));
    }

    const UrdfJointOrder order = urdfJointOrder(xml);
    for (const std::string &name : order.moving)
    {
        const auto it = joint_bodies.find(name);
        if (it == joint_bodies.end())
        {
            throw std::invalid_argument("URDF joint " + name +
                                        " has no Articulus body");
        }
        bodies.push_back(it->second);
    }

    if (bodies.size() != joint_bodies.size() + 1)
    {
        throw std::invalid_argument(
          "The URDF joints do not match the Articulus bodies");
    }

    finishModel(state, bodies, order.fixed, free_flyer);
}
}

std::shared_ptr<ArticulusState> makeArticulusState()
{
    return std::make_shared<ArticulusState>();
}

void makeKinematicsCaches(ArticulusState &state, const uint count)
{
    state.caches.clear();

    for (uint i = 0; i < count; ++i)
    {
        state.caches.push_back(std::make_unique<ArticulusCache>(state.model));
    }
}

void buildModelFromUrdf(ArticulusState &state, const std::string &urdf,
                        bool free_flyer)
{
    std::ifstream file(urdf);
    if (!file)
    {
        throw std::invalid_argument("Could not open URDF " + urdf);
    }
    std::stringstream text;
    text << file.rdbuf();

    buildFromUrdfText(state, text.str(), free_flyer);
}

void buildModelFromUrdfXML(ArticulusState &state, const std::string &urdf,
                           bool free_flyer)
{
    buildFromUrdfText(state, urdf, free_flyer);
}

void buildModelFromMjcf(ArticulusState &state, const std::string &mjcf,
                        bool free_flyer)
{
    articulus::mjcf::MjcfOptions options;
    options.allow_mimic_joints = true;
    options.free_floating_base = free_flyer;
    options.check_inertia      = false;

    state.model = articulus::mjcf::load_file(mjcf, options);

    // Articulus adds MJCF bodies depth first in file order, as Pinocchio does
    std::vector<int> bodies = movingBodies(state.model);
    bodies.insert(bodies.begin(), 0);

    finishModel(state, bodies, {}, free_flyer);
}

std::pair<uint, uint> modelDimensions(const ArticulusState &state)
{
    return { state.nq, state.nv };
}

uint modelJoints(const ArticulusState &state)
{
    return state.joints.size();
}

std::vector<uint> modelBoundedJointIndices(
  const ArticulusState           &state,
  std::unordered_map<uint, uint> &indices_to_config,
  std::unordered_map<uint, uint> &indices_to_tangent, const bool free_flyer)
{
    uint offset = 1;
    if (free_flyer)
    {
        offset += 1;
    }

    std::vector<uint> indices;

    for (uint i = 1; i < state.joints.size(); ++i)
    {
        const ArticulusJoint &joint = state.joints[i];

        if (joint.type == JointType::Revolute ||
            joint.type == JointType::Prismatic)
        {
            indices.push_back(i - offset);
            indices_to_config[i - offset]  = joint.q;
            indices_to_tangent[i - offset] = joint.v;
        }
    }

    return indices;
}

std::pair<VecX, VecX> modelBounds(
  const ArticulusState &state, const std::vector<uint> &bounded_joint_indices,
  const std::unordered_map<uint, uint> &indices_to_config,
  const bool free_flyer, const bool skip_velocities, const bool skip_torques)
{
    uint nv_reduced = state.nv;
    if (free_flyer)
    {
        nv_reduced -= 6;
    }

    uint nbounds = bounded_joint_indices.size() +
                   (!skip_velocities + !skip_torques) * nv_reduced;
    VecX lb(nbounds), ub(nbounds);

    for (uint i = 0; i < bounded_joint_indices.size(); ++i)
    {
        lb[i] = state.lower_q[indices_to_config.at(bounded_joint_indices[i])];
        ub[i] = state.upper_q[indices_to_config.at(bounded_joint_indices[i])];
    }

    if (!skip_velocities)
    {
        lb.segment(bounded_joint_indices.size(), nv_reduced) =
          -state.velocity_limit.tail(nv_reduced);
        ub.segment(bounded_joint_indices.size(), nv_reduced) =
          state.velocity_limit.tail(nv_reduced);
    }

    if (!skip_torques)
    {
        lb.segment(bounded_joint_indices.size() + nv_reduced, nv_reduced) =
          -state.effort_limit.tail(nv_reduced);
        ub.segment(bounded_joint_indices.size() + nv_reduced, nv_reduced) =
          state.effort_limit.tail(nv_reduced);
    }

    return { lb, ub };
}

std::pair<VecX, VecX> modelEffortLimits(const ArticulusState &state)
{
    return { -state.effort_limit, state.effort_limit };
}

void integrate(ArticulusState &state, ConstVecXRef q, ConstVecXRef v,
               VecXRef out)
{
    configurationToArticulus(state, q, state.q);
    tangentToArticulus(state, v, state.v);
    state.q1.resize(state.model.nq());

    articulus::integrate(state.model,
                         state.q.data(),
                         state.v.data(),
                         1.0,
                         state.q1.data());

    configurationFromArticulus(state, state.q1.data(), out);

    // Articulus keeps exp(w) in the w >= 0 hemisphere before multiplying,
    // which Pinocchio does not
    for (const ArticulusJoint &joint : state.joints)
    {
        if (joint.layout != ArticulusLayout::Spherical &&
            joint.layout != ArticulusLayout::FreeFlyer)
        {
            continue;
        }

        const uint offset  = joint.layout == ArticulusLayout::FreeFlyer ? 3 : 0;
        const double angle = v.segment<3>(joint.v + offset).norm();
        if (std::cos(0.5 * angle) < 0.0)
        {
            out.segment<4>(joint.q + offset) *= -1.0;
        }
    }
}

void difference(ArticulusState &state, ConstVecXRef q0, ConstVecXRef q1,
                VecXRef out)
{
    configurationToArticulus(state, q0, state.q);
    configurationToArticulus(state, q1, state.q1);
    state.v.resize(state.nv);

    articulus::difference(state.model,
                          state.q.data(),
                          state.q1.data(),
                          state.v.data());

    tangentFromArticulus(state, state.v.data(), out);
}

void getFramejMfMatrix(const ArticulusState &state, const uint frame_id,
                       uint &joint_id, Mat3 &rotation, Vec3 &translation)
{
    const ArticulusFrame &frame = state.frames[frame_id];
    joint_id                    = frame.joint;
    rotation                    = toEigen(frame.placement.rotation.matrix());
    translation                 = toEigen(frame.placement.translation);
}

Vec6 framejMfAct(const ArticulusState &state, const uint frame_id,
                 const Vec3 &force, uint &joint_id)
{
    const ArticulusFrame &frame = state.frames[frame_id];
    joint_id                    = frame.joint;

    const Vec3 linear = toEigen(frame.placement.rotation.matrix()) * force;

    Vec6 res;
    res << linear, toEigen(frame.placement.translation).cross(linear);
    return res;
}

Vec6 framejMfActWrench(const ArticulusState &state, const uint frame_id,
                       const Vec6 &wrench, uint &joint_id)
{
    const ArticulusFrame &frame = state.frames[frame_id];
    joint_id                    = frame.joint;

    const Mat3 rotation = toEigen(frame.placement.rotation.matrix());
    const Vec3 linear   = rotation * wrench.head<3>();

    Vec6 res;
    res << linear, rotation * wrench.tail<3>() +
                     toEigen(frame.placement.translation).cross(linear);
    return res;
}

void crba(ArticulusState &state, const uint cache_index, ConstVecXRef q,
          MatX &M, bool local)
{
    ArticulusCache &cache = *state.caches[cache_index];

    configurationToArticulus(state, q, state.q);
    state.m0.resize(state.nv * state.nv);

    articulus::crba(state.model,
                    cache.dynamics,
                    state.q.data(),
                    state.m0.data());

    squareFromArticulus(state, state.m0.data(), M);
}

void aba(ArticulusState &state, const uint cache_index, ConstVecXRef q,
         ConstVecXRef v, ConstVecXRef tau, const std::vector<Vec6> &fext,
         VecXRef ddq)
{
    ArticulusCache &cache = *state.caches[cache_index];

    configurationToArticulus(state, q, state.q);
    tangentToArticulus(state, v, state.v);
    tangentToArticulus(state, tau, state.a);
    forcesToArticulus(state, fext);
    state.out.resize(state.nv);

    articulus::aba(state.model,
                   cache.dynamics,
                   state.q.data(),
                   state.v.data(),
                   state.a.data(),
                   state.fext.data(),
                   state.out.data());

    tangentFromArticulus(state, state.out.data(), ddq);
}

void aba(ArticulusState &state, const uint cache_index, ConstVecXRef q,
         ConstVecXRef v, ConstVecXRef tau, VecXRef ddq)
{
    ArticulusCache &cache = *state.caches[cache_index];

    configurationToArticulus(state, q, state.q);
    tangentToArticulus(state, v, state.v);
    tangentToArticulus(state, tau, state.a);
    state.out.resize(state.nv);

    articulus::aba(state.model,
                   cache.dynamics,
                   state.q.data(),
                   state.v.data(),
                   state.a.data(),
                   state.out.data());

    tangentFromArticulus(state, state.out.data(), ddq);
}

void computeABADerivatives(ArticulusState &state, const uint cache_index,
                           ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
                           MatX &aba_partial_dq, MatX &aba_partial_dv,
                           MatX &Minv)
{
    ArticulusCache &cache = *state.caches[cache_index];

    configurationToArticulus(state, q, state.q);
    tangentToArticulus(state, v, state.v);
    tangentToArticulus(state, tau, state.a);
    state.m0.resize(state.nv * state.nv);
    state.m1.resize(state.nv * state.nv);
    state.m2.resize(state.nv * state.nv);

    articulus::aba_derivatives(
      state.model,
      cache.dynamics,
      cache.derivatives,
      state.q.data(),
      state.v.data(),
      state.a.data(),
      static_cast<const articulus::SpatialForce<double> *>(nullptr),
      state.m0.data(),
      state.m1.data(),
      state.m2.data());

    squareFromArticulus(state, state.m0.data(), aba_partial_dq);
    squareFromArticulus(state, state.m1.data(), aba_partial_dv);
    squareFromArticulus(state, state.m2.data(), Minv);
}

void computeABADerivatives(ArticulusState &state, const uint cache_index,
                           ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
                           const std::vector<Vec6> &fext, MatX &aba_partial_dq,
                           MatX &aba_partial_dv, MatX &Minv)
{
    ArticulusCache &cache = *state.caches[cache_index];

    configurationToArticulus(state, q, state.q);
    tangentToArticulus(state, v, state.v);
    tangentToArticulus(state, tau, state.a);
    forcesToArticulus(state, fext);
    state.m0.resize(state.nv * state.nv);
    state.m1.resize(state.nv * state.nv);
    state.m2.resize(state.nv * state.nv);

    articulus::aba_derivatives(state.model,
                               cache.dynamics,
                               cache.derivatives,
                               state.q.data(),
                               state.v.data(),
                               state.a.data(),
                               state.fext.data(),
                               state.m0.data(),
                               state.m1.data(),
                               state.m2.data());

    squareFromArticulus(state, state.m0.data(), aba_partial_dq);
    squareFromArticulus(state, state.m1.data(), aba_partial_dv);
    squareFromArticulus(state, state.m2.data(), Minv);
}

void rnea(ArticulusState &state, const uint cache_index, ConstVecXRef q,
          ConstVecXRef v, ConstVecXRef a, VecXRef tau)
{
    ArticulusCache &cache = *state.caches[cache_index];

    configurationToArticulus(state, q, state.q);
    tangentToArticulus(state, v, state.v);
    tangentToArticulus(state, a, state.a);
    state.out.resize(state.nv);

    articulus::rnea(state.model,
                    cache.dynamics,
                    state.q.data(),
                    state.v.data(),
                    state.a.data(),
                    state.out.data());

    tangentFromArticulus(state, state.out.data(), tau);
}

void rnea(ArticulusState &state, const uint cache_index, ConstVecXRef q,
          ConstVecXRef v, ConstVecXRef a, const std::vector<Vec6> &fext,
          VecXRef tau)
{
    ArticulusCache &cache = *state.caches[cache_index];

    configurationToArticulus(state, q, state.q);
    tangentToArticulus(state, v, state.v);
    tangentToArticulus(state, a, state.a);
    forcesToArticulus(state, fext);
    state.out.resize(state.nv);

    articulus::rnea(state.model,
                    cache.dynamics,
                    state.q.data(),
                    state.v.data(),
                    state.a.data(),
                    state.fext.data(),
                    state.out.data());

    tangentFromArticulus(state, state.out.data(), tau);
}

void computeRNEADerivatives(ArticulusState &state, const uint cache_index,
                            ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
                            MatX &rnea_partial_dq, MatX &rnea_partial_dv,
                            MatX &rnea_partial_da)
{
    ArticulusCache &cache = *state.caches[cache_index];

    configurationToArticulus(state, q, state.q);
    tangentToArticulus(state, v, state.v);
    tangentToArticulus(state, a, state.a);
    state.m0.resize(state.nv * state.nv);
    state.m1.resize(state.nv * state.nv);
    state.m2.resize(state.nv * state.nv);

    articulus::rnea_derivatives(
      state.model,
      cache.dynamics,
      cache.derivatives,
      state.q.data(),
      state.v.data(),
      state.a.data(),
      static_cast<const articulus::SpatialForce<double> *>(nullptr),
      state.m0.data(),
      state.m1.data(),
      state.m2.data());

    squareFromArticulus(state, state.m0.data(), rnea_partial_dq);
    squareFromArticulus(state, state.m1.data(), rnea_partial_dv);
    squareFromArticulus(state, state.m2.data(), rnea_partial_da);
}

void computeRNEADerivatives(ArticulusState &state, const uint cache_index,
                            ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
                            const std::vector<Vec6> &fext,
                            MatX &rnea_partial_dq, MatX &rnea_partial_dv,
                            MatX &rnea_partial_da)
{
    ArticulusCache &cache = *state.caches[cache_index];

    configurationToArticulus(state, q, state.q);
    tangentToArticulus(state, v, state.v);
    tangentToArticulus(state, a, state.a);
    forcesToArticulus(state, fext);
    state.m0.resize(state.nv * state.nv);
    state.m1.resize(state.nv * state.nv);
    state.m2.resize(state.nv * state.nv);

    articulus::rnea_derivatives(state.model,
                                cache.dynamics,
                                cache.derivatives,
                                state.q.data(),
                                state.v.data(),
                                state.a.data(),
                                state.fext.data(),
                                state.m0.data(),
                                state.m1.data(),
                                state.m2.data());

    squareFromArticulus(state, state.m0.data(), rnea_partial_dq);
    squareFromArticulus(state, state.m1.data(), rnea_partial_dv);
    squareFromArticulus(state, state.m2.data(), rnea_partial_da);
}

bool hasFrame(const ArticulusState &state, const std::string &frame)
{
    return state.frame_ids.count(frame) > 0;
}

uint getFrameId(const ArticulusState &state, const std::string &frame)
{
    const auto it = state.frame_ids.find(frame);
    if (it == state.frame_ids.end())
    {
        throw std::invalid_argument("Unknown frame " + frame);
    }
    return it->second;
}

void printFramesAndJoints(const ArticulusState &state)
{
    std::cout << "Number of joints: " << state.joints.size() << std::endl;
    for (uint i = 0; i < state.joints.size(); ++i)
    {
        std::cout << "[" << i << "] " << state.joints[i].name << std::endl;
    }

    std::cout << "\nNumber of frames: " << state.frames.size() << std::endl;
    for (uint i = 0; i < state.frames.size(); ++i)
    {
        std::cout << "[" << i << "] " << state.frames[i].name << std::endl;
    }
}

std::vector<std::string> getOrderedBodyFrames(const ArticulusState &state)
{
    std::vector<std::string> names;
    names.reserve(state.frames.size());

    for (const ArticulusFrame &frame : state.frames)
    {
        if (frame.frame >= 0 || frame.name == state.model.body_name(frame.body))
        {
            names.push_back(frame.name);
        }
    }

    return names;
}

std::vector<JointType> getOrderedJointTypes(const ArticulusState &state)
{
    std::vector<JointType> types;
    types.reserve(state.joints.size());

    for (const ArticulusJoint &joint : state.joints)
    {
        if (joint.nv == 0 || joint.layout == ArticulusLayout::FreeFlyer)
        {
            continue;
        }

        types.push_back(joint.type);
    }

    return types;
}

std::vector<std::string> getOrderedActuatedJoints(
  const ArticulusState &state, const std::vector<uint> &actuated_joints)
{
    std::vector<std::string> names;
    names.reserve(state.joints.size());

    uint joint_idx     = 0;
    uint act_joint_idx = 0;
    for (const ArticulusJoint &joint : state.joints)
    {
        if (joint.nv == 0 || joint.layout == ArticulusLayout::FreeFlyer)
        {
            continue;
        }

        if (actuated_joints.empty() ||
            actuated_joints[act_joint_idx] == joint_idx)
        {
            names.push_back(joint.name);
            if (++act_joint_idx == actuated_joints.size())
            {
                break;
            }
        }

        ++joint_idx;
    }

    return names;
}

uint getTotalActuatedJoints(const ArticulusState &state)
{
    uint total = 0;

    for (const ArticulusJoint &joint : state.joints)
    {
        if (joint.nv > 0 && joint.layout != ArticulusLayout::FreeFlyer)
        {
            ++total;
        }
    }

    return total;
}

VecX neutralPose(const ArticulusState &state)
{
    // Articulus moves the neutral pose inside the joint limits, Pinocchio
    // keeps it at zero
    VecX q = VecX::Zero(state.nq);

    for (const ArticulusJoint &joint : state.joints)
    {
        switch (joint.layout)
        {
        case ArticulusLayout::Copy:
            break;
        case ArticulusLayout::Continuous:
            q[joint.q] = 1.0;
            break;
        case ArticulusLayout::Spherical:
            q[joint.q + 3] = 1.0;
            break;
        case ArticulusLayout::FreeFlyer:
            q[joint.q + 6] = 1.0;
            break;
        }
    }

    return q;
}

void dIntegrate(ArticulusState &state, ConstVecXRef q, ConstVecXRef v, MatX &J,
                const uint arg_pos)
{
    configurationToArticulus(state, q, state.q);
    tangentToArticulus(state, v, state.v);
    state.m0.resize(state.nv * state.nv);
    state.m1.resize(state.nv * state.nv);

    articulus::integrate_derivatives(state.model,
                                     state.q.data(),
                                     state.v.data(),
                                     1.0,
                                     state.m0.data(),
                                     state.m1.data());

    squareFromArticulus(state,
                        arg_pos == 0 ? state.m0.data() : state.m1.data(),
                        J);
}

void dDifference(ArticulusState &state, ConstVecXRef q0, ConstVecXRef q1,
                 MatX &J, const uint arg_pos)
{
    configurationToArticulus(state, q0, state.q);
    configurationToArticulus(state, q1, state.q1);
    state.m0.resize(state.nv * state.nv);
    state.m1.resize(state.nv * state.nv);

    articulus::difference_derivatives(state.model,
                                      state.q.data(),
                                      state.q1.data(),
                                      state.m0.data(),
                                      state.m1.data());

    squareFromArticulus(state,
                        arg_pos == 0 ? state.m0.data() : state.m1.data(),
                        J);
}

void integrateCoeffWiseJacobian(const ArticulusState &state, ConstVecXRef q,
                                MatX &J)
{
    J.setZero();

    // Coefficients of quaternion q times exp(d) by d at d = 0
    auto quaternionBlock = [&](const uint row, const uint col)
    {
        const Vec3   xyz = q.segment<3>(row);
        const double w   = q[row + 3];

        Mat3 skew;
        skew << 0.0, -xyz.z(), xyz.y(), xyz.z(), 0.0, -xyz.x(), -xyz.y(),
          xyz.x(), 0.0;

        J.block<3, 3>(row, col)     = 0.5 * (w * Mat3::Identity() + skew);
        J.block<1, 3>(row + 3, col) = -0.5 * xyz.transpose();
    };

    for (const ArticulusJoint &joint : state.joints)
    {
        switch (joint.layout)
        {
        case ArticulusLayout::Copy:
            for (uint k = 0; k < joint.nq; ++k)
            {
                J(joint.q + k, joint.v + k) = 1.0;
            }
            break;
        case ArticulusLayout::Continuous:
            J(joint.q, joint.v)     = -q[joint.q + 1];
            J(joint.q + 1, joint.v) = q[joint.q];
            break;
        case ArticulusLayout::Spherical:
            quaternionBlock(joint.q, joint.v);
            break;
        case ArticulusLayout::FreeFlyer:
            J.block<3, 3>(joint.q, joint.v) =
              Eigen::Quaterniond(q.segment<4>(joint.q + 3)).toRotationMatrix();
            quaternionBlock(joint.q + 3, joint.v + 3);
            break;
        }
    }
}

std::pair<Vec3, Mat3> forwardKinematics(ArticulusState &state,
                                        const uint cache_index, ConstVecXRef q,
                                        const uint frame_id)
{
    const articulus::SE3<double> pose =
      framePose(state, ensurePlacements(state, cache_index, q), frame_id);

    return { toEigen(pose.translation), toEigen(pose.rotation.matrix()) };
}

std::pair<Vec3, Mat3> forwardKinematics(ArticulusState &state,
                                        const uint cache_index, ConstVecXRef q,
                                        ConstVecXRef v, const uint frame_id)
{
    const articulus::SE3<double> pose =
      framePose(state, ensureVelocities(state, cache_index, q, v), frame_id);

    return { toEigen(pose.translation), toEigen(pose.rotation.matrix()) };
}

Mat4 forwardKinematicsSE3(ArticulusState &state, const uint cache_index,
                          ConstVecXRef q, const uint frame_id)
{
    const articulus::SE3<double> pose =
      framePose(state, ensurePlacements(state, cache_index, q), frame_id);

    Mat4 out                   = Mat4::Identity();
    out.topLeftCorner<3, 3>()  = toEigen(pose.rotation.matrix());
    out.topRightCorner<3, 1>() = toEigen(pose.translation);
    return out;
}

Vec6 frameVelocity(const ArticulusState &state, const uint cache_index,
                   const uint frame_id, bool local)
{
    const ArticulusFrame               &frame = state.frames[frame_id];
    const articulus::Workspace<double> &workspace =
      state.caches[cache_index]->kinematics;

    if (frame.frame >= 0)
    {
        return toEigen(articulus::frame_velocity(state.model,
                                                 workspace,
                                                 frame.frame,
                                                 referenceFrame(local)));
    }

    Vec6 velocity = toEigen(workspace.v[frame.body]);
    if (!local)
    {
        const Mat3 rotation =
          toEigen(workspace.pose[frame.body].rotation.matrix());
        velocity.head<3>() = rotation * velocity.head<3>();
        velocity.tail<3>() = rotation * velocity.tail<3>();
    }
    return velocity;
}

void frameVelocityDerivatives(ArticulusState &state, const uint cache_index,
                              ConstVecXRef q, ConstVecXRef v,
                              const uint frame_id, MatXRef dVdq, MatXRef dVdv,
                              bool local)
{
    ArticulusCache       &cache = ensureVelocities(state, cache_index, q, v);
    const ArticulusFrame &frame = state.frames[frame_id];

    state.m0.resize(6 * state.nv);
    state.m1.resize(6 * state.nv);

    if (frame.frame >= 0)
    {
        articulus::frame_velocity_derivatives(state.model,
                                              cache.kinematics,
                                              frame.frame,
                                              state.m0.data(),
                                              state.m1.data(),
                                              referenceFrame(local));
    }
    else
    {
        articulus::body_velocity_derivatives(state.model,
                                             cache.kinematics,
                                             frame.body,
                                             state.m0.data(),
                                             state.m1.data(),
                                             referenceFrame(local));
    }

    motionsFromArticulus(state, state.m0.data(), dVdq);
    motionsFromArticulus(state, state.m1.data(), dVdv);
}

void frameJacobian(ArticulusState &state, const uint cache_index,
                   ConstVecXRef q, const uint frame_id, MatXRef J, bool local)
{
    ensurePlacements(state, cache_index, q);
    frameJacobian(state, cache_index, frame_id, J, local);
}

void computeJointJacobians(ArticulusState &state, const uint cache_index,
                           ConstVecXRef q)
{
    // Frame Jacobians follow from the placements alone
    ensurePlacements(state, cache_index, q);
}

void frameJacobian(ArticulusState &state, const uint cache_index,
                   const uint frame_id, MatXRef J, bool local)
{
    ArticulusCache       &cache = *state.caches[cache_index];
    const ArticulusFrame &frame = state.frames[frame_id];

    state.m0.resize(6 * state.nv);

    if (frame.frame >= 0)
    {
        articulus::frame_jacobian(state.model,
                                  cache.kinematics,
                                  frame.frame,
                                  state.m0.data(),
                                  referenceFrame(local));
    }
    else
    {
        articulus::body_jacobian(state.model,
                                 cache.kinematics,
                                 frame.body,
                                 state.m0.data(),
                                 referenceFrame(local));
    }

    motionsFromArticulus(state, state.m0.data(), J);
}

Vec3 centerOfMass(ArticulusState &state, ConstVecXRef q)
{
    configurationToArticulus(state, q, state.q);

    articulus::Vec3<double> com;
    articulus::center_of_mass(state.model,
                              *state.workspace,
                              state.q.data(),
                              &com);

    return toEigen(com);
}

void jacobianCenterOfMass(ArticulusState &state, ConstVecXRef q, MatXRef J)
{
    configurationToArticulus(state, q, state.q);
    state.m0.resize(3 * state.nv);

    articulus::center_of_mass_jacobian(state.model,
                                       *state.workspace,
                                       state.q.data(),
                                       state.m0.data());

    for (uint i = 0; i < state.nv; ++i)
    {
        for (uint r = 0; r < 3; ++r)
        {
            J(r, i) = state.m0[3 * state.v_index[i] + r];
        }
    }
}

VecX randomConfiguration(ArticulusState &state)
{
    state.q.resize(state.model.nq());
    articulus::random_configuration(state.model,
                                    state.generator,
                                    state.q.data());

    VecX q(state.nq);
    configurationFromArticulus(state, state.q.data(), q);
    return q;
}

VecX getAllDynamicParameters(const ArticulusState &state)
{
    VecX parameters(10 * (state.joints.size() - 1));

    for (uint j = 1; j < state.joints.size(); ++j)
    {
        articulus::inertial_parameters_from_spatial(
          state.model.inertia()[state.joints[j].body],
          parameters.data() + 10 * (j - 1));
    }

    return parameters;
}

void setAllDynamicParameters(ArticulusState &state, const VecX &parameters)
{
    std::vector<articulus::SpatialInertia<double>> inertias =
      state.model.inertia();

    for (uint j = 1; j < state.joints.size(); ++j)
    {
        inertias[state.joints[j].body] =
          articulus::spatial_from_inertial_parameters(parameters.data() +
                                                      10 * (j - 1));
    }

    state.model = state.model.with_inertias(inertias, false);

    // Workspaces are made for one model
    state.workspace =
      std::make_unique<articulus::Workspace<double>>(state.model);
    makeKinematicsCaches(state, state.caches.size());
}

MatX computeJointTorqueRegressor(ArticulusState &state, ConstVecXRef q,
                                 ConstVecXRef v, ConstVecXRef a)
{
    configurationToArticulus(state, q, state.q);
    tangentToArticulus(state, v, state.v);
    tangentToArticulus(state, a, state.a);

    const uint columns = 10 * state.model.num_bodies();
    state.m0.resize(state.nv * columns);

    articulus::joint_torque_regressor(state.model,
                                      *state.workspace,
                                      state.q.data(),
                                      state.v.data(),
                                      state.a.data(),
                                      state.m0.data());

    MatX regressor(state.nv, 10 * (state.joints.size() - 1));
    for (uint j = 1; j < state.joints.size(); ++j)
    {
        const uint body_column = 10 * state.joints[j].body;
        for (uint k = 0; k < 10; ++k)
        {
            for (uint i = 0; i < state.nv; ++i)
            {
                regressor(i, 10 * (j - 1) + k) =
                  state.m0[state.v_index[i] * columns + body_column + k];
            }
        }
    }

    return regressor;
}
}
}
