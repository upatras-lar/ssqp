// The go2 dynamic walk controller of examples/real_mpc/go2/dynamic_walk_model.py
// (create_controller), in C++. It follows the Python code step by step, with
// the same names where it can, and takes its constants from that module when
// it is built, so changes to them carry over

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/optional.h>
#include <nanobind/eigen/dense.h>

#include "types.hpp"
#include "model/Model.hpp"
#include "model/stagewise/predefined/Costs.hpp"
#include "model/stagewise/predefined/Constraints.hpp"
#include "model/terrain/Terrain.hpp"
#include "model/terrain/predefined/HeightmapTerrain.hpp"
#include "model/terrain/predefined/SlopeTerrain.hpp"

#include "edge_grid.hpp"
#include "python_semantics.hpp"

namespace ssqp
{
namespace python
{
namespace nb = nanobind;

namespace go2
{

using model::Model;
using model::stagewise::predefined::ReferenceFrame;
using model::stagewise::predefined::constraints::ContactConstraint;
using model::stagewise::predefined::constraints::FrameLinearVelocityBound;
using model::stagewise::predefined::constraints::FrameTranslationBound;
using model::stagewise::predefined::costs::FloatingBaseSquaredVelocityErrorCost;
using model::stagewise::predefined::costs::FrameSquaredPoseErrorCost;
using model::stagewise::predefined::costs::FrameSquaredTerrainHeightErrorCost;
using model::stagewise::predefined::costs::FrameSquaredTranslationErrorCost;
using model::stagewise::predefined::costs::SquaredConfigurationErrorCost;
using model::stagewise::predefined::costs::SquaredControlCost;
using model::stagewise::predefined::costs::SquaredForceCost;
using model::stagewise::predefined::costs::SquaredJointVelocityCost;
using model::terrain::Terrain;
using model::terrain::predefined::HeightmapTerrain;
using model::terrain::predefined::SlopeTerrain;
using solvers::FlatVec;

using Vec12        = Eigen::Vector<double, 12>;
using StageCostPtr = std::shared_ptr<model::stagewise::StageCost>;

constexpr int    NFEET = 4;
constexpr double INF   = std::numeric_limits<double>::infinity();

enum class GroundMode
{
    Normal,
    Lifted,
    Airborne,
    SetDown
};

struct Gait
{
    std::string                   name;
    std::vector<std::vector<int>> groups;
    double                        speed, duty;
    int                           period;
};

// Constants of dynamic_walk_model, read from the module
struct Params
{
    double MPC_DT;
    int    MPC_H;
    double T_WGT, R_WGT, C_WGT, V_WGT, U_WGT, F_WGT, W_WGT, Z_WGT;
    double CONTACT_MU, MAX_FOOT_FORCE, CONTACT_PATCH, CONTACT_EDGE_GAP,
      MAX_CONTACT_TILT, FOOT_PLANE_WGT, STANCE_VEL_TOL;
    double FOOTHOLD_VEL_GAIN, FOOTHOLD_MAX_SHIFT;
    int    FOOTHOLD_FREEZE_STAGES;
    double FREE_FOOTHOLD_XY_WGT;
    Vec2   FREE_FOOTHOLD_BOX;
    double FREE_FOOTHOLD_MIN_BOX, FREE_FOOTHOLD_EDGE_RANGE,
      FOOTHOLD_EDGE_MARGIN;
    Vec3   FOOT_SPHERE_OFFSET;
    double CALF_SLOPE, CALF_REACH, LEG_CLEARANCE, FOOTHOLD_SEARCH,
      FOOTHOLD_SIDE_SEARCH, FOOTHOLD_SEARCH_STEP, FOOTHOLD_LEVEL_CHANGE,
      FOOTHOLD_KEEP_SLACK, FOOTHOLD_STICK_RANGE, FOOTHOLD_AHEAD_COST;
    int    IDLE_STAGES;
    double MOVE_THRESHOLD;
    int    GAIT_START_STAGES;
    double PUSH_SPEED;
    int    PUSH_SETTLE_STAGES;
    double MAX_ACC, MAX_YAW_ACC, LAND_HOLD, MAX_TURN_ACC;
    double FILTER_ACC_STD, FILTER_VEL_STD, FILTER_POS_STD, FILTER_GATE;
    Vec3   GRAVITY;
    double BASE_HEIGHT, MIN_BASE_HEIGHT, MAX_BASE_HEIGHT, HEIGHT_RATE;
    double STEP_HEIGHT, MIN_STEP_HEIGHT, MAX_STEP_HEIGHT, STEP_HEIGHT_RATE;
    double SWING_ROUGH_HEIGHT;
    int    SWING_PATH_SAMPLES;
    double SWING_CLEARANCE, SWING_END_REACH, MAX_SWING_LIFT;
    double MAX_BASE_PITCH, PITCH_RATE, MAX_BASE_ROLL, ROLL_RATE, MAX_BASE_YAW,
      YAW_RATE, MAX_TERRAIN_PITCH, MAX_TERRAIN_ROLL, MIN_TERRAIN_TILT;
    bool JUMP_ENABLED;
    int  JUMP_STAGES, JUMP_CROUCH_STAGES, JUMP_PUSH_STAGES, JUMP_FLIGHT_STAGES,
      JUMP_LAND_STAGES;
    double JUMP_TAKEOFF_HEIGHT, JUMP_CONFIG_WGT, JUMP_TUCK, JUMP_FLIGHT_VEL_WGT,
      JUMP_LAND_FORCE;
    int    JUMP_TOUCH_STAGES, JUMP_TROT_DELAY, JUMP_TROT_MAX_DELAY;
    double JUMP_TROT_SPEED;
    int    JUMP_TROT_NOTICE, JUMP_TROT_CYCLES;
    double FORWARD_JUMP_DISTANCE, FORWARD_JUMP_RISE, FORWARD_JUMP_EDGE_MARGIN,
      FORWARD_JUMP_MAX_DISTANCE, FORWARD_JUMP_PUSH_HEIGHT,
      FORWARD_JUMP_CROUCH_HEIGHT, FORWARD_JUMP_TAKEOFF_HEIGHT,
      FORWARD_JUMP_LAND_HEIGHT, FORWARD_JUMP_LAND_FORCE, FORWARD_JUMP_BRAKE,
      FORWARD_JUMP_TUCK, FORWARD_JUMP_HEIGHT, FORWARD_JUMP_CLEARANCE,
      FORWARD_JUMP_MAX_SPEED, FORWARD_JUMP_FOOT_WGT, FORWARD_JUMP_SPEED_GAIN,
      FORWARD_JUMP_RISE_GAIN;
    double GROUND_MODE_SWITCH_DELAY, LIFT_MIN_ACC, LIFT_PENDING_TIME;
    double JUMP_SPEED;
    double TICK_KP, TICK_KD, JOINT_ARMATURE, SIM_JOINT_ARMATURE;
    Vec12  TORQUE_LIMITS;
    int    PLAN_STAGES;
    double THIGH_LENGTH, CALF_LENGTH;
    std::array<std::string, NFEET> FOOT_NAMES;
    std::vector<Gait>              GAITS;
    int                            GAIT;
    std::vector<int>               MAP_FREE_GAITS;

    explicit Params(nb::handle dwm);
};

using Mask = unsigned;

inline bool has(const Mask mask, const int foot)
{
    return (mask >> foot) & 1u;
}

constexpr Mask ALL_FEET = (1u << NFEET) - 1;

// A foot's next foothold, how much its height follows that foothold's
// contact plane and the gait period of the swing that lands on it
struct NextFoothold
{
    Vec3               foothold;
    double             share;
    std::optional<int> period;
};

struct TouchdownBox
{
    ReferenceFrame frame;
    Vec3           lower, upper;
};

// The commands to play a plan back with, as prepare_mpc_playback_plan
// returns them
struct PlaybackPlan
{
    std::vector<VecX> states, controls;
    std::vector<Mask> stance;
    bool              airborne;
};

class WalkController
{
  public:
    WalkController(nb::handle dwm, Model &model, Model &filter_model,
                   Model &torque_model, const VecX &init_config,
                   const bool simulation, std::shared_ptr<Terrain> terrain,
                   nb::object get_edge_distance, const bool use_map);

    // update_controller
    VecX update(const Vec3 &v_cmd_in, const double dpad_x_in,
                const double dpad_y_in, const Vec3 &orientation_in,
                const bool jump_in, const bool switch_gait, const VecX &config,
                const VecX                             &vel,
                const std::optional<std::vector<bool>> &contacts,
                const bool forward_jump_in, const double dt);

    // prepare_mpc_playback_plan
    PlaybackPlan prepare_mpc_playback_plan(const FlatVec &x, const FlatVec &u);

    // compute_joint_torque_commands
    Vec12 compute_joint_torque_commands(const std::vector<VecX> &states,
                                        const std::vector<VecX> &controls,
                                        const std::vector<Mask> &stance,
                                        const double             elapsed,
                                        const VecX              &config,
                                        const VecX              &vel) const;

    // update_state_estimator
    std::pair<Vec6, Mat3> update_state_estimator(const VecX  &config,
                                                 const VecX  &vel,
                                                 const Vec3  &acc,
                                                 const double t);

    std::optional<double> get_flat_ground_height() const;

    bool is_jump_active() const;

    nb::list get_stance_foot_mask() const;

    bool is_robot_lifted() const;

    bool is_robot_set_down() const;

    bool is_lift_pending() const;

    int get_stage() const;

    // The Python callable get_edge_distance was given as
    const nb::object &get_edge_distance() const;

    const Params P;

  private:
    struct FootFuncs
    {
        std::shared_ptr<FrameSquaredTranslationErrorCost>   foot_cost;
        std::shared_ptr<FrameSquaredTerrainHeightErrorCost> plane_cost;
        std::shared_ptr<ContactConstraint>                  contact;
        std::shared_ptr<FrameLinearVelocityBound>           vel_bound;
        std::shared_ptr<FrameTranslationBound>              box;
    };

    static void py_print(const std::string &message);

    Vec3 compute_nominal_leg_joint_angles(const double height) const;

    double edge_distance(const double x, const double y) const;

    double terrain_height(const double x, const double y) const;

    Vec3 project_point_to_terrain(const Vec3 &p) const;

    Vec2 compute_foot_sphere_center_xy(const Vec3 &p, const double yaw) const;

    bool is_foothold_clear_of_edges(const Vec3 &p, const double yaw,
                                    const double margin) const;

    bool is_foothold_clear_of_edges(const Vec3 &p, const double yaw) const;

    bool is_foothold_safe_at_height(const Vec3 &p, const double yaw,
                                    const double level,
                                    const double margin) const;

    Vec3 find_safe_foothold(const int foot, const Vec3 &p, const double yaw,
                            const std::optional<double> level = {}) const;

    double get_max_terrain_height_along_path(const Vec3 &start,
                                             const Vec3 &end) const;

    double compute_swing_apex_height(const Vec3 &liftoff_p,
                                     const Vec3 &landing_p) const;

    double estimate_terrain_height_under_base(const double x, const double y,
                                              const double yaw) const;

    Vec3 compute_leg_ik(const Vec3 &foot, const int side) const;

    VecX compute_stance_joint_configuration(const double height,
                                            const double pitch,
                                            const double roll, const double yaw,
                                            const double ahead = 0.0) const;

    Mat3 compute_walk_frame_base_rotation(const VecX &config) const;

    std::array<Vec3, NFEET> get_foot_positions_in_base_frame(
      const VecX &config, const Model &kinematics,
      const std::array<uint, NFEET> &ids) const;

    void estimate_base_motion_from_stance_feet(
      const VecX &config, const VecX &vel, const Model &kinematics,
      const std::array<uint, NFEET> &ids, Mat3 &R,
      std::array<Vec3, NFEET> &positions,
      std::array<Vec3, NFEET> &velocities) const;

    VecX estimate_robot_state(const VecX &config, const VecX &vel, Mat3 &R,
                              std::array<Vec3, NFEET> &feet) const;

    std::vector<Vec3> predict_future_base_poses(const Vec3 &pose,
                                                const int   count) const;

    const Vec3 &pose_at(int i) const;

    std::optional<int> get_jump_stage(const int k) const;

    int get_takeoff_stage() const;

    int get_landing_stage() const;

    double compute_jump_crouch_height(const double speed) const;

    double get_jump_base_height(const int j) const;

    double compute_jump_forward_speed() const;

    double compute_jump_forward_displacement(const int  j,
                                             const bool landed_jump) const;

    bool is_robot_airborne(const int k) const;

    bool is_foot_descending_during_landing(const int foot, const int k) const;

    const Gait &get_active_gait() const;

    int get_gait_period_stages() const;

    int get_gait_cycle_length_stages() const;

    int get_swing_duration_stages() const;

    int get_gait_stop_stage() const;

    double get_gait_base_height(const int k) const;

    int get_last_swing_period(const int foot, const int period) const;

    int latest_swing(const int foot, const int k) const;

    std::optional<std::pair<int, double>> get_foot_swing_phase(
      const int foot, const int k) const;

    Mask get_swinging_feet(const int k) const;

    Vec3 plan_foothold(const int foot, const int period);

    std::optional<NextFoothold> get_next_foothold(const int foot, const int k);

    const std::pair<Vec3, bool> &get_foot_reference(const int foot,
                                                    const int k);

    Vec3 get_planned_touchdown(const int foot, const int lands,
                               const Vec3 &foothold) const;

    std::pair<Vec3, bool> compute_foot_reference(const int foot, const int k);

    std::pair<double, double> estimate_terrain_pitch_roll(
      const double x, const double y, const double yaw) const;

    std::shared_ptr<SlopeTerrain> fit_terrain_plane_at_foothold(const Vec3 &p);

    GroundMode update_ground_mode(const bool has_contacts, const Mask contacts,
                                  const double dt);

    std::vector<VecX> compute_jump_flight_configurations() const;

    VecX get_jump_flight_configuration(const int k) const;

    VecX compute_landing_tilt_correction(const Mat3 &R) const;

    bool plan_forward_jump_trajectory();

    std::optional<std::pair<Vec3, int>> get_free_touchdown(
      const Vec3 &foothold, const std::optional<int> period) const;

    void place_touchdown_box(FrameTranslationBound &box, const int foot,
                             const Vec3 &foothold, const int lands);

    TouchdownBox compute_touchdown_box(const Vec3 &foothold, const int lands);

    void update_motion_references();

    Model                   &model, &filter_model, &torque_model;
    std::shared_ptr<Terrain> terrain;
    nb::object               edge_distance_fn;
    // The edge grid get_edge_distance is, if it is one, which is looked up
    // without calling into Python
    const EdgeGrid *edge_grid = nullptr;
    const bool      use_map;

    int                                  nq, nv;
    double                               armature;
    std::array<uint, NFEET>              foot_ids, filter_foot_ids;
    VecX                                 nominal_config, init_state;
    std::array<Vec3, NFEET>              foot_offsets, hip_offsets;
    double                               hip_length, initial_yaw;
    std::vector<Vec3>                    tilt_offsets;
    MatX                                 tilt_fit_pinv;
    std::array<std::vector<Vec3>, NFEET> foothold_offsets;
    std::vector<double>                  calf_samples;
    double                               slack_margin;
    // Points of the patch around a foothold, relative to it
    std::vector<Vec2> patch_offsets = [this]
    {
        std::vector<Vec2> out;
        const auto        steps =
          arange(-P.CONTACT_PATCH, P.CONTACT_PATCH + 1e-9, 0.02);
        for (double dx : steps)
        {
            for (double dy : steps)
            {
                if (std::hypot(dx, dy) <= P.CONTACT_PATCH + 1e-9)
                {
                    out.emplace_back(dx, dy);
                }
            }
        }
        return out;
    }();
    double max_contact_slope = std::tan(P.MAX_CONTACT_TILT);

    std::shared_ptr<SquaredConfigurationErrorCost>              config_cost;
    std::shared_ptr<SquaredJointVelocityCost>                   v_cost;
    std::shared_ptr<SquaredControlCost>                         u_cost;
    std::shared_ptr<SquaredForceCost>                           f_cost;
    std::shared_ptr<FloatingBaseSquaredVelocityErrorCost>       w_cost;
    std::vector<std::shared_ptr<FrameSquaredPoseErrorCost>>     base_costs;
    std::vector<std::shared_ptr<SquaredConfigurationErrorCost>> flight_costs;
    std::vector<std::shared_ptr<SquaredJointVelocityCost>> flight_vel_costs;
    std::vector<std::array<FootFuncs, NFEET>>              foot_funcs;
    Vec3                          stance_vel_tol, held_vel_tol;
    std::set<std::pair<int, int>> held_vel_bounds;

    // Estimation, command and reference state, as the est dictionary of the
    // Python controller
    int    stage;
    Vec3   v_cmd;
    double base_height, step_height;
    // Positive pitch tilts the front of the base up, positive roll tilts the
    // base to the right, and positive yaw turns the front to the left
    double                    base_pitch, base_roll, base_yaw;
    int                       pose_stage;
    std::vector<Vec3>         poses;
    std::array<Vec3, NFEET>   landed, liftoff;
    Mask                      unlanded = 0;
    std::array<double, NFEET> foot_heights {};
    Vec3                      foothold_shift;
    std::array<std::optional<std::pair<int, Vec3>>, NFEET> frozen;
    std::map<std::pair<int, int>, Vec3>                    footholds;
    std::map<std::pair<int, int>, std::optional<double>>   swing_tops;
    std::map<std::pair<int, int>, std::pair<Vec3, bool>>   foot_references;
    std::map<std::pair<int, int>, std::pair<Vec3, Vec3>>   placed_footholds;
    std::array<std::optional<int>, NFEET>                  touchdowns;
    std::map<std::pair<int, int>, Vec2>                    planned_touchdowns;
    std::map<std::pair<int, int>, TouchdownBox>            touchdown_boxes;
    std::map<std::array<double, 3>, std::shared_ptr<SlopeTerrain>>
                       contact_planes;
    int                gait;
    bool               gait_held = false;
    std::optional<int> gait_start, gait_stop;
    int                stand_stage = 0, idle_stages = 0;
    std::optional<int> jump_start;
    bool               jump_held = false, forward_jump_held = false;
    double             jump_distance;
    int                jump_push, jump_flight, jump_land, jump_brake;
    std::optional<int> takeoff_at;
    double jump_takeoff, jump_rise, jump_land_height, jump_land_force,
      jump_tuck;
    std::optional<VecX>                      landing_tilt;
    std::vector<VecX>                        flight_configs;
    std::optional<double>                    jump_ground;
    std::optional<std::array<Vec3, NFEET>>   jump_landing;
    std::optional<double>                    flat_ground_height;
    std::optional<std::pair<double, double>> touchdown;
    Mask                                     falling_feet = 0;
    std::optional<int>                       all_landed;
    bool                                     trot_waiting    = false;
    bool                                     touchdown_reset = false;
    int                                      touch_stage     = 0;
    GroundMode                               ground_mode = GroundMode::Normal;
    double                 no_contact_time = 0.0, stable_contact_time = 0.0;
    std::pair<double, int> vertical_acc { 0.0, 0 }, off_ground_acc { 0.0, 0 };
    bool                   held = false;
    std::optional<double>  filter_time, filter_reset;
    Vec6                   filter_x;
    Mat6                   filter_P;
    Mask                   stance_feet    = ALL_FEET;
    bool                   falling_freely = false;
    std::vector<Mask>      plan_stance;
};

}
}
}
