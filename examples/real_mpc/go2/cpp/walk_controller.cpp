#include "walk_controller.hpp"

namespace ssqp
{
namespace python
{
namespace go2
{

double clip(const double x, const double lo, const double hi)
{
    return std::min(std::max(x, lo), hi);
}

Mat3 rotation_matrix_from_z(const double yaw)
{
    const double c = std::cos(yaw), s = std::sin(yaw);
    Mat3         R;
    R << c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0;
    return R;
}

Mat3 rotation_matrix_from_y(const double angle)
{
    const double c = std::cos(angle), s = std::sin(angle);
    Mat3         R;
    R << c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c;
    return R;
}

Mat3 rotation_matrix_from_x(const double angle)
{
    const double c = std::cos(angle), s = std::sin(angle);
    Mat3         R;
    R << 1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c;
    return R;
}

Mat3 compute_base_rotation_matrix(const double pitch, const double roll,
                                  const double yaw)
{
    // Base orientation relative to the walking direction
    return rotation_matrix_from_z(yaw) * rotation_matrix_from_y(-pitch) *
           rotation_matrix_from_x(roll);
}

Mat3 quat_xyzw_to_rotation_matrix(const Eigen::Ref<const VecX> &q)
{
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    Mat3         R;
    R << 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
      2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
      2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y);
    return R;
}

Vec4 rotation_matrix_to_quat_xyzw(const Mat3 &R)
{
    // Returns the xyzw quaternion of a rotation matrix
    const double w = 0.5 * std::sqrt(std::max(1.0 + R.trace(), 1e-12));
    if (w > 0.1)
    {
        return Vec4((R(2, 1) - R(1, 2)) / (4 * w),
                    (R(0, 2) - R(2, 0)) / (4 * w),
                    (R(1, 0) - R(0, 1)) / (4 * w),
                    w);
    }

    // Near a half turn, extract the quaternion from the largest diagonal term
    int i = 0;
    for (int a = 1; a < 3; ++a)
    {
        if (R(a, a) > R(i, i))
        {
            i = a;
        }
    }
    const int j = (i + 1) % 3, k = (i + 2) % 3;
    Vec4      q = Vec4::Zero();
    q[i] = 0.5 * std::sqrt(std::max(1.0 + R(i, i) - R(j, j) - R(k, k), 1e-12));
    q[j] = (R(j, i) + R(i, j)) / (4 * q[i]);
    q[k] = (R(k, i) + R(i, k)) / (4 * q[i]);
    q[3] = (R(k, j) - R(j, k)) / (4 * q[i]);
    return q;
}

// The plan's state at the given time since it started, as
// interpolate_planned_state
VecX interpolate_planned_state(const std::vector<VecX> &states,
                               const double elapsed, const double dt)
{
    const double progress =
      std::min(std::max(elapsed / dt, 0.0), states.size() - 1 - 1e-6);
    const int    k     = static_cast<int>(progress);
    const double blend = progress - k;

    // q and -q are the same rotation, so blend toward the one nearer the
    // current stage's
    VecX after = states[k + 1];
    if (states[k].segment<4>(3).dot(after.segment<4>(3)) < 0)
    {
        after.segment<4>(3) *= -1;
    }

    VecX state           = (1 - blend) * states[k] + blend * after;
    state.segment<4>(3) /= state.segment<4>(3).norm();
    return state;
}

Params::Params(nb::handle dwm)
{
    auto f = [&](const char *name) { return nb::cast<double>(dwm.attr(name)); };
    auto i = [&](const char *name) { return nb::cast<int>(dwm.attr(name)); };
    auto v = [&](const char *name)
    {
        return nb::cast<VecX>(nb::module_::import_("numpy").attr(
          "asarray")(dwm.attr(name), "float64"));
    };

    MPC_DT                      = f("MPC_DT");
    MPC_H                       = i("MPC_H");
    T_WGT                       = f("T_WGT");
    R_WGT                       = f("R_WGT");
    C_WGT                       = f("C_WGT");
    V_WGT                       = f("V_WGT");
    U_WGT                       = f("U_WGT");
    F_WGT                       = f("F_WGT");
    W_WGT                       = f("W_WGT");
    Z_WGT                       = f("Z_WGT");
    CONTACT_MU                  = f("CONTACT_MU");
    MAX_FOOT_FORCE              = f("MAX_FOOT_FORCE");
    CONTACT_PATCH               = f("CONTACT_PATCH");
    CONTACT_EDGE_GAP            = f("CONTACT_EDGE_GAP");
    MAX_CONTACT_TILT            = f("MAX_CONTACT_TILT");
    FOOT_PLANE_WGT              = f("FOOT_PLANE_WGT");
    STANCE_VEL_TOL              = f("STANCE_VEL_TOL");
    FOOTHOLD_VEL_GAIN           = f("FOOTHOLD_VEL_GAIN");
    FOOTHOLD_MAX_SHIFT          = f("FOOTHOLD_MAX_SHIFT");
    FOOTHOLD_FREEZE_STAGES      = i("FOOTHOLD_FREEZE_STAGES");
    FREE_FOOTHOLD_XY_WGT        = f("FREE_FOOTHOLD_XY_WGT");
    FREE_FOOTHOLD_BOX           = v("FREE_FOOTHOLD_BOX");
    FREE_FOOTHOLD_MIN_BOX       = f("FREE_FOOTHOLD_MIN_BOX");
    FREE_FOOTHOLD_EDGE_RANGE    = f("FREE_FOOTHOLD_EDGE_RANGE");
    FOOTHOLD_EDGE_MARGIN        = f("FOOTHOLD_EDGE_MARGIN");
    FOOT_SPHERE_OFFSET          = v("FOOT_SPHERE_OFFSET");
    CALF_SLOPE                  = f("CALF_SLOPE");
    CALF_REACH                  = f("CALF_REACH");
    LEG_CLEARANCE               = f("LEG_CLEARANCE");
    FOOTHOLD_SEARCH             = f("FOOTHOLD_SEARCH");
    FOOTHOLD_SIDE_SEARCH        = f("FOOTHOLD_SIDE_SEARCH");
    FOOTHOLD_SEARCH_STEP        = f("FOOTHOLD_SEARCH_STEP");
    FOOTHOLD_LEVEL_CHANGE       = f("FOOTHOLD_LEVEL_CHANGE");
    FOOTHOLD_KEEP_SLACK         = f("FOOTHOLD_KEEP_SLACK");
    FOOTHOLD_STICK_RANGE        = f("FOOTHOLD_STICK_RANGE");
    FOOTHOLD_AHEAD_COST         = f("FOOTHOLD_AHEAD_COST");
    IDLE_STAGES                 = i("IDLE_STAGES");
    MOVE_THRESHOLD              = f("MOVE_THRESHOLD");
    GAIT_START_STAGES           = i("GAIT_START_STAGES");
    PUSH_SPEED                  = f("PUSH_SPEED");
    PUSH_SETTLE_STAGES          = i("PUSH_SETTLE_STAGES");
    MAX_ACC                     = f("MAX_ACC");
    MAX_YAW_ACC                 = f("MAX_YAW_ACC");
    LAND_HOLD                   = f("LAND_HOLD");
    MAX_TURN_ACC                = f("MAX_TURN_ACC");
    FILTER_ACC_STD              = f("FILTER_ACC_STD");
    FILTER_VEL_STD              = f("FILTER_VEL_STD");
    FILTER_POS_STD              = f("FILTER_POS_STD");
    FILTER_GATE                 = f("FILTER_GATE");
    GRAVITY                     = v("GRAVITY");
    BASE_HEIGHT                 = f("BASE_HEIGHT");
    MIN_BASE_HEIGHT             = f("MIN_BASE_HEIGHT");
    MAX_BASE_HEIGHT             = f("MAX_BASE_HEIGHT");
    HEIGHT_RATE                 = f("HEIGHT_RATE");
    STEP_HEIGHT                 = f("STEP_HEIGHT");
    MIN_STEP_HEIGHT             = f("MIN_STEP_HEIGHT");
    MAX_STEP_HEIGHT             = f("MAX_STEP_HEIGHT");
    STEP_HEIGHT_RATE            = f("STEP_HEIGHT_RATE");
    SWING_ROUGH_HEIGHT          = f("SWING_ROUGH_HEIGHT");
    SWING_PATH_SAMPLES          = i("SWING_PATH_SAMPLES");
    SWING_CLEARANCE             = f("SWING_CLEARANCE");
    SWING_END_REACH             = f("SWING_END_REACH");
    MAX_SWING_LIFT              = f("MAX_SWING_LIFT");
    MAX_BASE_PITCH              = f("MAX_BASE_PITCH");
    PITCH_RATE                  = f("PITCH_RATE");
    MAX_BASE_ROLL               = f("MAX_BASE_ROLL");
    ROLL_RATE                   = f("ROLL_RATE");
    MAX_BASE_YAW                = f("MAX_BASE_YAW");
    YAW_RATE                    = f("YAW_RATE");
    MAX_TERRAIN_PITCH           = f("MAX_TERRAIN_PITCH");
    MAX_TERRAIN_ROLL            = f("MAX_TERRAIN_ROLL");
    MIN_TERRAIN_TILT            = f("MIN_TERRAIN_TILT");
    JUMP_ENABLED                = nb::cast<bool>(dwm.attr("JUMP_ENABLED"));
    JUMP_STAGES                 = i("JUMP_STAGES");
    JUMP_CROUCH_STAGES          = i("JUMP_CROUCH_STAGES");
    JUMP_PUSH_STAGES            = i("JUMP_PUSH_STAGES");
    JUMP_FLIGHT_STAGES          = i("JUMP_FLIGHT_STAGES");
    JUMP_LAND_STAGES            = i("JUMP_LAND_STAGES");
    JUMP_TAKEOFF_HEIGHT         = f("JUMP_TAKEOFF_HEIGHT");
    JUMP_CONFIG_WGT             = f("JUMP_CONFIG_WGT");
    JUMP_TUCK                   = f("JUMP_TUCK");
    JUMP_FLIGHT_VEL_WGT         = f("JUMP_FLIGHT_VEL_WGT");
    JUMP_LAND_FORCE             = f("JUMP_LAND_FORCE");
    JUMP_TOUCH_STAGES           = i("JUMP_TOUCH_STAGES");
    JUMP_TROT_DELAY             = i("JUMP_TROT_DELAY");
    JUMP_TROT_MAX_DELAY         = i("JUMP_TROT_MAX_DELAY");
    JUMP_TROT_SPEED             = f("JUMP_TROT_SPEED");
    JUMP_TROT_NOTICE            = i("JUMP_TROT_NOTICE");
    JUMP_TROT_CYCLES            = i("JUMP_TROT_CYCLES");
    FORWARD_JUMP_DISTANCE       = f("FORWARD_JUMP_DISTANCE");
    FORWARD_JUMP_RISE           = f("FORWARD_JUMP_RISE");
    FORWARD_JUMP_EDGE_MARGIN    = f("FORWARD_JUMP_EDGE_MARGIN");
    FORWARD_JUMP_MAX_DISTANCE   = f("FORWARD_JUMP_MAX_DISTANCE");
    FORWARD_JUMP_PUSH_HEIGHT    = f("FORWARD_JUMP_PUSH_HEIGHT");
    FORWARD_JUMP_CROUCH_HEIGHT  = f("FORWARD_JUMP_CROUCH_HEIGHT");
    FORWARD_JUMP_TAKEOFF_HEIGHT = f("FORWARD_JUMP_TAKEOFF_HEIGHT");
    FORWARD_JUMP_LAND_HEIGHT    = f("FORWARD_JUMP_LAND_HEIGHT");
    FORWARD_JUMP_LAND_FORCE     = f("FORWARD_JUMP_LAND_FORCE");
    FORWARD_JUMP_BRAKE          = f("FORWARD_JUMP_BRAKE");
    FORWARD_JUMP_TUCK           = f("FORWARD_JUMP_TUCK");
    FORWARD_JUMP_HEIGHT         = f("FORWARD_JUMP_HEIGHT");
    FORWARD_JUMP_CLEARANCE      = f("FORWARD_JUMP_CLEARANCE");
    FORWARD_JUMP_MAX_SPEED      = f("FORWARD_JUMP_MAX_SPEED");
    FORWARD_JUMP_FOOT_WGT       = f("FORWARD_JUMP_FOOT_WGT");
    FORWARD_JUMP_SPEED_GAIN     = f("FORWARD_JUMP_SPEED_GAIN");
    FORWARD_JUMP_RISE_GAIN      = f("FORWARD_JUMP_RISE_GAIN");
    GROUND_MODE_SWITCH_DELAY    = f("GROUND_MODE_SWITCH_DELAY");
    LIFT_MIN_ACC                = f("LIFT_MIN_ACC");
    LIFT_PENDING_TIME           = f("LIFT_PENDING_TIME");
    JUMP_SPEED                  = f("JUMP_SPEED");
    TICK_KP                     = f("TICK_KP");
    TICK_KD                     = f("TICK_KD");
    JOINT_ARMATURE              = f("JOINT_ARMATURE");
    SIM_JOINT_ARMATURE          = f("SIM_JOINT_ARMATURE");
    TORQUE_LIMITS               = v("TORQUE_LIMITS");
    PLAN_STAGES                 = i("PLAN_STAGES");
    THIGH_LENGTH                = f("THIGH_LENGTH");
    CALF_LENGTH                 = f("CALF_LENGTH");

    const auto names =
      nb::cast<std::vector<std::string>>(dwm.attr("FOOT_NAMES"));
    for (int n = 0; n < NFEET; ++n)
    {
        FOOT_NAMES[n] = names.at(n);
    }
    auto foot_index = [&](const std::string &name)
    {
        for (int n = 0; n < NFEET; ++n)
        {
            if (FOOT_NAMES[n] == name)
            {
                return n;
            }
        }
        throw std::runtime_error("Unknown foot " + name);
    };

    nb::dict gaits = nb::cast<nb::dict>(dwm.attr("GAITS"));
    for (auto [key, value] : gaits)
    {
        Gait gait;
        gait.name = nb::cast<std::string>(key);
        for (nb::handle group : value.attr("groups"))
        {
            std::vector<int> feet;
            for (nb::handle name : group)
            {
                feet.push_back(foot_index(nb::cast<std::string>(name)));
            }
            gait.groups.push_back(feet);
        }
        gait.speed  = nb::cast<double>(value.attr("speed"));
        gait.duty   = nb::cast<double>(value.attr("duty"));
        gait.period = nb::cast<int>(value.attr("period"));
        GAITS.push_back(gait);
    }
    auto gait_index = [&](const std::string &name)
    {
        for (size_t g = 0; g < GAITS.size(); ++g)
        {
            if (GAITS[g].name == name)
            {
                return static_cast<int>(g);
            }
        }
        return -1;
    };
    GAIT = gait_index(nb::cast<std::string>(dwm.attr("GAIT")));
    for (nb::handle name : dwm.attr("MAP_FREE_GAITS"))
    {
        MAP_FREE_GAITS.push_back(gait_index(nb::cast<std::string>(name)));
    }
}

WalkController::WalkController(nb::handle dwm, Model &model,
                               Model &filter_model, Model &torque_model,
                               const VecX &init_config, const bool simulation,
                               std::shared_ptr<Terrain> terrain,
                               nb::object get_edge_distance, const bool use_map)
  : P(dwm)
  , model(model)
  , filter_model(filter_model)
  , torque_model(torque_model)
  , terrain(std::move(terrain))
  , edge_distance_fn(std::move(get_edge_distance))
  , use_map(use_map)
{
    if (nb::isinstance<EdgeGrid>(edge_distance_fn))
    {
        edge_grid = nb::cast<const EdgeGrid *>(edge_distance_fn);
    }

    nq       = model.nq();
    nv       = model.nv();
    armature = simulation ? P.SIM_JOINT_ARMATURE : P.JOINT_ARMATURE;
    for (int n = 0; n < NFEET; ++n)
    {
        foot_ids[n]        = model.frameId(P.FOOT_NAMES[n]);
        filter_foot_ids[n] = filter_model.frameId(P.FOOT_NAMES[n]);
    }

    // Foot positions relative to the base at the nominal configuration,
    // on the ground
    nominal_config    = VecX::Zero(nq);
    nominal_config[6] = 1.0;
    const Vec3 leg    = compute_nominal_leg_joint_angles(P.BASE_HEIGHT);
    for (int n = 0; n < NFEET; ++n)
    {
        nominal_config.segment<3>(7 + 3 * n) = leg;
    }
    for (int n = 0; n < NFEET; ++n)
    {
        foot_offsets[n] =
          model.forwardKinematics(nominal_config, P.FOOT_NAMES[n]).first;
        foot_offsets[n][2] = 0.0;
    }

    // Points on a grid between the feet's nominal positions, where the
    // terrain is sampled for its tilt, and the matrix fitting a plane to
    // them
    double xmin = INF, xmax = -INF, ymin = INF, ymax = -INF;
    for (const auto &p : foot_offsets)
    {
        xmin = std::min(xmin, p[0]);
        xmax = std::max(xmax, p[0]);
        ymin = std::min(ymin, p[1]);
        ymax = std::max(ymax, p[1]);
    }
    for (double dx : linspace(xmin, xmax, 5))
    {
        for (double dy : linspace(ymin, ymax, 3))
        {
            tilt_offsets.emplace_back(dx, dy, 0.0);
        }
    }
    MatX tilt_fit(tilt_offsets.size(), 3);
    for (size_t r = 0; r < tilt_offsets.size(); ++r)
    {
        tilt_fit.row(r) << 1.0, tilt_offsets[r][0], tilt_offsets[r][1];
    }
    tilt_fit_pinv = tilt_fit.completeOrthogonalDecomposition().pseudoInverse();

    // Spots to try for each foot's foothold near an edge, relative to
    // the heading, nearest first
    for (int n = 0; n < NFEET; ++n)
    {
        const double ahead_cost =
          P.FOOT_NAMES[n][0] == 'R' ? P.FOOTHOLD_AHEAD_COST : 1.0;
        std::vector<Vec3> offsets;
        for (double dx : arange(-P.FOOTHOLD_SEARCH,
                                P.FOOTHOLD_SEARCH + 1e-9,
                                P.FOOTHOLD_SEARCH_STEP))
        {
            for (double dy : arange(-P.FOOTHOLD_SIDE_SEARCH,
                                    P.FOOTHOLD_SIDE_SEARCH + 1e-9,
                                    P.FOOTHOLD_SEARCH_STEP))
            {
                offsets.emplace_back(dx, dy, 0.0);
            }
        }
        std::stable_sort(
          offsets.begin(),
          offsets.end(),
          [&](const Vec3 &a, const Vec3 &b)
          {
              return std::hypot(a[0] * (a[0] > 0 ? ahead_cost : 1.0), a[1]) <
                     std::hypot(b[0] * (b[0] > 0 ? ahead_cost : 1.0), b[1]);
          });
        foothold_offsets[n] = offsets;
    }

    calf_samples = arange(0.02, P.CALF_REACH + 1e-9, 0.02);
    slack_margin = P.FOOTHOLD_EDGE_MARGIN + P.FOOTHOLD_KEEP_SLACK;

    // Hip joint positions relative to the base, and the sideways offset
    // from each hip joint to its thigh joint
    for (int n = 0; n < NFEET; ++n)
    {
        std::string hip = P.FOOT_NAMES[n];
        hip.replace(hip.find("foot"), 4, "hip");
        hip_offsets[n] = model.forwardKinematics(nominal_config, hip).first;
    }
    hip_length =
      std::abs(model.forwardKinematics(nominal_config, "FL_thigh").first[1] -
               hip_offsets[0][1]);

    initial_yaw = [&]
    {
        const Mat3 R = quat_xyzw_to_rotation_matrix(init_config.segment<4>(3));
        return std::atan2(R(1, 0), R(0, 0));
    }();

    // Estimation, command and reference state
    stage       = 0;
    v_cmd       = Vec3::Zero();
    base_height = P.BASE_HEIGHT;
    step_height = P.STEP_HEIGHT;
    base_pitch = base_roll = base_yaw = 0.0;
    pose_stage                        = 0;
    poses                             = { Vec3::Zero() };
    foothold_shift                    = Vec3::Zero();
    gait                              = P.GAIT;
    jump_distance                     = 0.0;
    jump_push                         = P.JUMP_PUSH_STAGES;
    jump_flight                       = P.JUMP_FLIGHT_STAGES;
    jump_land                         = P.JUMP_LAND_STAGES;
    jump_brake                        = P.JUMP_LAND_STAGES;
    jump_takeoff                      = P.JUMP_TAKEOFF_HEIGHT;
    jump_rise                         = P.JUMP_SPEED;
    jump_land_height                  = P.JUMP_TAKEOFF_HEIGHT;
    jump_land_force                   = P.JUMP_LAND_FORCE;
    jump_tuck                         = P.JUMP_TUCK;

    // Start with every foot on the ground where it currently is
    const Mat3 R0 = compute_walk_frame_base_rotation(init_config);
    const auto feet0 =
      get_foot_positions_in_base_frame(init_config, model, foot_ids);
    double height0 = 0.0;
    {
        double sum = 0.0;
        for (int n = 0; n < NFEET; ++n)
        {
            sum += (R0 * feet0[n])[2];
        }
        height0 = -(sum / NFEET);
    }
    for (int n = 0; n < NFEET; ++n)
    {
        landed[n]  = project_point_to_terrain(R0 * feet0[n]);
        liftoff[n] = landed[n];
    }
    {
        double sum = 0.0;
        for (int n = 0; n < NFEET; ++n)
        {
            sum += landed[n][2];
        }
        height0 += sum / NFEET;
    }

    init_state          = VecX::Zero(nq + nv);
    init_state.head(nq) = init_config.head(nq);
    init_state.head<3>() << 0.0, 0.0, height0;
    init_state.segment<4>(3) = rotation_matrix_to_quat_xyzw(R0);

    filter_x << 0.0, 0.0, height0, 0.0, 0.0, 0.0;
    filter_P    = 1e-4 * Mat6::Identity();
    stance_feet = ALL_FEET;

    config_cost = std::make_shared<SquaredConfigurationErrorCost>(
      model,
      VecX(nominal_config.tail(nq - 7)),
      P.C_WGT);
    v_cost = std::make_shared<SquaredJointVelocityCost>(model, P.V_WGT);
    u_cost = std::make_shared<SquaredControlCost>(model, P.U_WGT);
    f_cost = std::make_shared<SquaredForceCost>(model, P.F_WGT);
    Vec6 w_weight;
    w_weight << 0.0, 0.0, 0.0, P.W_WGT, P.W_WGT, 0.0;
    w_cost =
      std::make_shared<FloatingBaseSquaredVelocityErrorCost>(model,
                                                             Vec6::Zero(),
                                                             w_weight);

    flight_configs = compute_jump_flight_configurations();

    for (const StageCostPtr &cost : { StageCostPtr(config_cost),
                                      StageCostPtr(v_cost),
                                      StageCostPtr(u_cost),
                                      StageCostPtr(f_cost),
                                      StageCostPtr(w_cost) })
    {
        model.addRunningCost(cost);
    }

    const int H = P.MPC_H;
    foot_funcs.resize(H);
    for (int k = 0; k < H; ++k)
    {
        base_costs.push_back(std::make_shared<FrameSquaredPoseErrorCost>(
          model,
          "base_link",
          Vec3(init_state.head<3>()),
          Mat3::Identity(),
          P.T_WGT,
          P.R_WGT));
        flight_costs.push_back(
          std::make_shared<SquaredConfigurationErrorCost>(model,
                                                          flight_configs[0],
                                                          P.JUMP_CONFIG_WGT));
        flight_vel_costs.push_back(
          std::make_shared<SquaredJointVelocityCost>(model,
                                                     P.JUMP_FLIGHT_VEL_WGT));
        model.addCost(k, base_costs.back());
        model.addCost(k, flight_costs.back());
        model.addCost(k, flight_vel_costs.back());

        for (int n = 0; n < NFEET; ++n)
        {
            const std::string &name  = P.FOOT_NAMES[n];
            FootFuncs         &funcs = foot_funcs[k][n];
            funcs.foot_cost =
              std::make_shared<FrameSquaredTranslationErrorCost>(model,
                                                                 name,
                                                                 landed[n],
                                                                 P.T_WGT);
            // The contact constraint leaves the foot's height free, so
            // that a foot the plan has in stance while it is off the
            // terrain, like one landing late, cannot make the plan
            // infeasible
            funcs.contact = std::static_pointer_cast<ContactConstraint>(
              model.addConstraints<ContactConstraint>(k,
                                                      model,
                                                      name,
                                                      P.CONTACT_MU,
                                                      P.MAX_FOOT_FORCE,
                                                      INF,
                                                      false,
                                                      true,
                                                      std::string()));

            model.addCost(k, funcs.foot_cost);
            funcs.plane_cost =
              std::make_shared<FrameSquaredTerrainHeightErrorCost>(model,
                                                                   name,
                                                                   0.0,
                                                                   0.0);
            model.addCost(k, funcs.plane_cost);

            // The contact constraint lets stance feet move, so bound
            // their velocity as well. The first stage's velocity is
            // measured, so it is left free
            if (k > 0)
            {
                funcs.vel_bound = std::make_shared<FrameLinearVelocityBound>(
                  model,
                  name,
                  Vec3::Constant(-P.STANCE_VEL_TOL),
                  Vec3::Constant(P.STANCE_VEL_TOL));
                model.addConstraints(k, funcs.vel_bound);
            }

            // The box a free foot's touchdown stays in, placed with the
            // references
            if (k > 0)
            {
                funcs.box =
                  std::make_shared<FrameTranslationBound>(model,
                                                          name,
                                                          Vec3::Constant(-INF),
                                                          Vec3::Constant(INF));
                model.addConstraints(k, funcs.box);
            }
        }
    }

    stance_vel_tol = Vec3::Constant(P.STANCE_VEL_TOL);
    held_vel_tol << 0.0, 0.0, P.STANCE_VEL_TOL;

    update_motion_references();

    model.addCost(H, v_cost);

    Model::Config config;
    config.init_states = { init_state };
    model.finalize(config);

    // The torques are computed alongside the solver, so they use their
    // own model, which is never solved. Its contacts give its controls
    // the feet's forces, as the plan's have, and it only has costs since
    // a model cannot be finalized without them
    for (int n = 0; n < NFEET; ++n)
    {
        torque_model.addConstraints<ContactConstraint>(0,
                                                       torque_model,
                                                       P.FOOT_NAMES[n],
                                                       P.CONTACT_MU);
    }
    torque_model.addCost(
      0,
      std::make_shared<SquaredControlCost>(torque_model, P.U_WGT));
    torque_model.addCost(
      1,
      std::make_shared<SquaredJointVelocityCost>(torque_model, P.V_WGT));
    Model::Config torque_config;
    torque_config.init_states = { init_state };
    torque_model.finalize(torque_config);
}

VecX WalkController::update(const Vec3 &v_cmd_in, const double dpad_x_in,
                            const double dpad_y_in, const Vec3 &orientation_in,
                            const bool jump_in, const bool switch_gait,
                            const VecX &config, const VecX &vel,
                            const std::optional<std::vector<bool>> &contacts,
                            const bool forward_jump_in, const double dt)
{
    Vec3   v_cmd_arg    = v_cmd_in;
    double dpad_x       = dpad_x_in;
    double dpad_y       = dpad_y_in;
    Vec3   orientation  = orientation_in;
    bool   jump         = jump_in;
    bool   forward_jump = forward_jump_in;

    const int current_stage = stage;
    bool      moving = v_cmd_arg.cwiseAbs().maxCoeff() > P.MOVE_THRESHOLD;

    Mask contact_mask = 0;
    if (contacts)
    {
        for (int n = 0; n < NFEET; ++n)
        {
            if ((*contacts).at(n))
            {
                contact_mask |= 1u << n;
            }
        }
    }

    const GroundMode mode =
      update_ground_mode(contacts.has_value(), contact_mask, dt);
    if (mode == GroundMode::Lifted || mode == GroundMode::SetDown)
    {
        moving       = false;
        v_cmd_arg    = Vec3::Zero();
        dpad_x       = 0;
        dpad_y       = 0;
        orientation  = Vec3::Zero();
        jump         = false;
        forward_jump = false;
        stance_feet  = 0;
        // The velocity estimate drifts in the air, which must not count
        // as a push that starts the gait
        stand_stage = current_stage;
    }

    // Jump in place or forward on each new press of the jump or forward
    // jump button while standing still with the base level and facing
    // straight, and ignore move and tilt commands until the jump is over
    const bool level = !orientation.any() && base_pitch == 0.0 &&
                       base_roll == 0.0 && base_yaw == 0.0;
    if (jump_start && current_stage >= *jump_start + P.JUMP_STAGES)
    {
        jump_start.reset();
    }
    const bool pressed = jump && !jump_held;
    const bool forward = forward_jump && !forward_jump_held;
    if (P.JUMP_ENABLED && (pressed || forward) && !jump_start && !gait_start &&
        !moving && !v_cmd.any() && level)
    {
        if (pressed)
        {
            jump_distance    = 0.0;
            jump_push        = P.JUMP_PUSH_STAGES;
            jump_flight      = P.JUMP_FLIGHT_STAGES;
            jump_land        = P.JUMP_LAND_STAGES;
            jump_brake       = P.JUMP_LAND_STAGES;
            jump_takeoff     = P.JUMP_TAKEOFF_HEIGHT;
            jump_rise        = P.JUMP_SPEED;
            jump_land_height = P.JUMP_TAKEOFF_HEIGHT;
            jump_land_force  = P.JUMP_LAND_FORCE;
            jump_tuck        = P.JUMP_TUCK;
            jump_ground.reset();
            jump_landing.reset();
            touchdown = std::make_pair(P.JUMP_TAKEOFF_HEIGHT, -P.JUMP_SPEED);
        }
        if (pressed || plan_forward_jump_trajectory())
        {
            jump_start      = current_stage + 1;
            takeoff_at      = *jump_start + get_takeoff_stage();
            falling_feet    = 0;
            flight_configs  = compute_jump_flight_configurations();
            touchdown_reset = false;
            all_landed.reset();
        }
    }
    jump_held         = jump;
    forward_jump_held = forward_jump;

    // Start the landing as soon as a foot touches down, and follow the
    // other feet down as they touch down too. Nothing measures the base's
    // height in the air, so it is reset from the feet that touched down.
    // Their joints have yet to move on impact, so they are no good for
    // the velocity
    std::optional<int> j       = get_jump_stage(current_stage);
    const int          takeoff = get_takeoff_stage();
    const int          land_at = get_landing_stage();

    auto reset_height_at_touchdown = [&](const Mask touching)
    {
        // The base's height from the feet that touched down
        touchdown_reset = true;
        Mat3                    R;
        std::array<Vec3, NFEET> positions, velocities;
        estimate_base_motion_from_stance_feet(config,
                                              vel,
                                              model,
                                              foot_ids,
                                              R,
                                              positions,
                                              velocities);
        double sum   = 0.0;
        int    count = 0;
        for (int n = 0; n < NFEET; ++n)
        {
            if (has(touching, n))
            {
                sum += positions[n][2];
                ++count;
            }
        }
        double reset = sum / count;
        // Forward jumps land away from where the feet took off, so the
        // height comes from the terrain where they touch down
        if (jump_landing)
        {
            Mat3                    R2;
            std::array<Vec3, NFEET> feet;
            estimate_robot_state(config, vel, R2, feet);
            sum = 0.0;
            for (int n = 0; n < NFEET; ++n)
            {
                if (has(touching, n))
                {
                    const Vec3 rf  = R2 * feet[n];
                    sum           += project_point_to_terrain(
                             Vec3(filter_x.head<3>() + rf))[2] -
                           rf[2];
                }
            }
            reset = sum / count;
        }
        // The filter runs alongside, so it takes the reset as well
        filter_x[2]  = reset;
        filter_reset = reset;
    };

    if (contacts && j)
    {
        const Mask touching = contact_mask;
        if (takeoff + 1 < *j && *j < land_at && touching)
        {
            jump_start   = current_stage - land_at;
            falling_feet = ALL_FEET & ~touching;
            reset_height_at_touchdown(touching);
        }
        else if (land_at <= *j && *j < land_at + jump_land)
        {
            // A touchdown after the landing started on schedule resets
            // the height as well
            if (touching && !touchdown_reset)
            {
                reset_height_at_touchdown(touching);
            }
            falling_feet &= ~touching;
        }
        else
        {
            falling_feet = 0;
        }
        touch_stage = current_stage + P.JUMP_TOUCH_STAGES;
    }

    // The feet land out of place, so they step back under the hips once
    // they are all down, which also catches the robot if it landed
    // unsteadily. Without foot contacts, they are down on schedule
    j = get_jump_stage(current_stage);
    if (j && land_at <= *j && *j <= land_at + jump_land && !falling_feet &&
        !all_landed)
    {
        all_landed   = current_stage;
        trot_waiting = true;
    }
    if (trot_waiting)
    {
        const int  waited = current_stage - *all_landed;
        const bool slow   = filter_x.segment<2>(3).norm() < P.JUMP_TROT_SPEED;
        if (slow || waited + P.JUMP_TROT_NOTICE >= P.JUMP_TROT_MAX_DELAY)
        {
            trot_waiting = false;
            gait_start =
              current_stage + 1 +
              std::max(P.JUMP_TROT_DELAY - waited, P.JUMP_TROT_NOTICE);
            gait_stop =
              *gait_start + P.JUMP_TROT_CYCLES * get_gait_cycle_length_stages();
        }
    }
    if (jump_start)
    {
        moving      = false;
        orientation = Vec3::Zero();
    }

    // Switch to the next gait on each new press of the gait button while
    // standing
    if (switch_gait && !gait_held && !gait_start && !jump_start && !moving)
    {
        gait = (gait + 1) % static_cast<int>(P.GAITS.size());
        py_print("Switched to the " + P.GAITS[gait].name + " gait");
    }
    gait_held = switch_gait;

    // The map is left out while jumping in place and in MAP_FREE_GAITS,
    // taking the terrain to be flat at its height under the feet from
    // then on
    const bool in_place = jump_start && !jump_ground;
    const bool map_free =
      std::find(P.MAP_FREE_GAITS.begin(), P.MAP_FREE_GAITS.end(), gait) !=
      P.MAP_FREE_GAITS.end();
    if (!in_place && !map_free)
    {
        flat_ground_height.reset();
    }
    else if (!flat_ground_height)
    {
        double sum = 0.0;
        for (int n = 0; n < NFEET; ++n)
        {
            sum += landed[n][2];
        }
        flat_ground_height = sum / NFEET;
    }

    // Start stepping on a move command or a push, and stop at the end of
    // the current period once the command has been at rest for a while,
    // counting from when the base's reference has slowed to rest or from
    // the push. With no foot on the ground, the velocity estimate follows
    // the accelerometer alone, so it takes no push then
    const bool pushed = !gait_start && !jump_start &&
                        current_stage >= stand_stage + P.PUSH_SETTLE_STAGES &&
                        filter_x.segment<2>(3).norm() > P.PUSH_SPEED &&
                        (!contacts || contact_mask);
    const bool slowing = v_cmd.cwiseAbs().maxCoeff() > P.MOVE_THRESHOLD;
    idle_stages        = (moving || slowing || pushed) ? 0 : idle_stages + 1;
    if (moving || pushed)
    {
        if (!gait_start)
        {
            gait_start = current_stage + P.GAIT_START_STAGES;
        }
        gait_stop.reset();
    }
    else if (idle_stages >= P.IDLE_STAGES && gait_start && !gait_stop)
    {
        const int periods =
          -floordiv(-(current_stage - *gait_start), get_gait_period_stages());
        gait_stop =
          *gait_start + std::max(periods, 0) * get_gait_period_stages();
    }

    // Stay in place while not stepping
    const bool stepping =
      gait_start && current_stage >= *gait_start && !gait_stop;
    if (!stepping)
    {
        v_cmd_arg = Vec3::Zero();
    }
    const double factor      = get_active_gait().speed;
    const double capped      = std::min(factor, 1.0);
    const double forward_fac = v_cmd_arg[0] > 0 ? factor : capped;
    v_cmd_arg = v_cmd_arg.cwiseProduct(Vec3(forward_fac, capped, capped));
    const double speed = v_cmd.head<2>().norm();
    if (speed > 0.0)
    {
        const double max_yaw = P.MAX_TURN_ACC / speed;
        v_cmd_arg[2]         = clip(v_cmd_arg[2], -max_yaw, max_yaw);
    }

    const Vec3 max_change =
      Vec3(P.MAX_ACC, P.MAX_ACC, P.MAX_YAW_ACC) * P.MPC_DT;
    for (int a = 0; a < 3; ++a)
    {
        v_cmd[a] +=
          clip(v_cmd_arg[a] - v_cmd[a], -max_change[a], max_change[a]);
    }

    // The D-pad reports -1 while held up
    base_height = clip(base_height - dpad_y * P.HEIGHT_RATE * P.MPC_DT,
                       P.MIN_BASE_HEIGHT,
                       P.MAX_BASE_HEIGHT);
    step_height = clip(step_height + dpad_x * P.STEP_HEIGHT_RATE * P.MPC_DT,
                       P.MIN_STEP_HEIGHT,
                       P.MAX_STEP_HEIGHT);

    {
        double      *keys[3]   = { &base_pitch, &base_roll, &base_yaw };
        const double limits[3] = { P.MAX_BASE_PITCH,
                                   P.MAX_BASE_ROLL,
                                   P.MAX_BASE_YAW };
        const double rates[3]  = { P.PITCH_RATE, P.ROLL_RATE, P.YAW_RATE };
        for (int a = 0; a < 3; ++a)
        {
            *keys[a] += clip(orientation[a] * limits[a] - *keys[a],
                             -rates[a] * P.MPC_DT,
                             rates[a] * P.MPC_DT);
        }
    }

    // The feet that were in stance during the last stage, which are all
    // still on the ground
    const Mask              last_swing = get_swinging_feet(current_stage - 1);
    const Mask              stance_before = ALL_FEET & ~last_swing;
    Mat3                    R;
    std::array<Vec3, NFEET> feet;
    VecX                    state = estimate_robot_state(config, vel, R, feet);
    for (int n = 0; n < NFEET; ++n)
    {
        foot_heights[n] = (state.head<3>() + R * feet[n])[2];
    }

    // In the air of a jump, the legs land level for however the base has
    // tilted
    landing_tilt.reset();
    if (jump_start && is_robot_airborne(current_stage))
    {
        landing_tilt = compute_landing_tilt_correction(R);
    }

    // In the air, the landing moves to when the lowest foot is predicted
    // to reach the ground, so that the plan never reaches for the ground
    // before the feet can get there. The feet are taken as stretched out
    // for the landing, since the tuck would otherwise put it off
    j = get_jump_stage(current_stage);
    if (j && takeoff + 1 < *j && *j < land_at)
    {
        const double g    = -P.GRAVITY[2];
        const double rise = (R * state.segment<3>(nq))[2];
        const Vec3   reach(0.0, 0.0, jump_land_height);
        double       lowest = INF;
        for (int n = 0; n < NFEET; ++n)
        {
            Vec3 p = state.head<3>() + R * (foot_offsets[n] - reach);
            // A jump tilts the legs to keep the feet level below the
            // base, at the landing height
            if (landing_tilt)
            {
                p[2] = state[2] - jump_land_height;
            }
            // Forward jumps land on the terrain at their landing spots,
            // rather than on the terrain below the feet
            const double below = jump_landing ? (*jump_landing)[n][2]
                                              : project_point_to_terrain(p)[2];
            lowest             = std::min(lowest, p[2] - below);
        }
        const double drop = std::max(lowest, 0.0);
        const double fall_time =
          (rise + std::sqrt(std::pow(rise, 2) + 2 * g * drop)) / g;
        int stages = pyround(fall_time / P.MPC_DT);
        // With foot contacts measured, a jump's landing starts at the
        // first stage after the feet are predicted to touch down, since a
        // landing that starts early stops the feet in the air and folds
        // the legs, while touching down early starts it anyway
        if (landing_tilt && contacts)
        {
            stages = static_cast<int>(std::ceil(fall_time / P.MPC_DT));
        }
        stages     = std::min(std::max(stages, 1), land_at - takeoff - 2);
        jump_start = current_stage + stages - land_at;
    }

    // Feet finishing their swing keep the spot they actually landed on.
    // Without a map, the spot is where the foot is measured to be when it
    // touches the ground, which a foot that is late reaches only after its
    // swing has ended
    const Mask swinging_now = get_swinging_feet(current_stage);
    for (int n = 0; n < NFEET; ++n)
    {
        if (has(swinging_now, n) || !(has(last_swing, n) || has(unlanded, n)))
        {
            continue;
        }
        Vec3 p = state.head<3>() + R * feet[n];
        if (use_map)
        {
            p = project_point_to_terrain(p);
        }
        else
        {
            const bool touching = !contacts || has(contact_mask, n);
            if (!touching)
            {
                unlanded |= 1u << n;
                continue;
            }
            unlanded &= ~(1u << n);
        }
        if (std::abs(p[2] - landed[n][2]) < P.LAND_HOLD)
        {
            p[2] = landed[n][2];
        }
        landed[n] = p;
    }

    // Without a map, the walk plans on a horizontal plane at the height
    // its stance feet last touched down at, kept while no foot is down. A
    // foot that has yet to touch down counts at its previous landing
    if (!use_map && stance_before)
    {
        double sum   = 0.0;
        int    count = 0;
        for (int n = 0; n < NFEET; ++n)
        {
            if (has(stance_before, n))
            {
                sum += landed[n][2];
                ++count;
            }
        }
        auto heightmap = std::dynamic_pointer_cast<HeightmapTerrain>(terrain);
        heightmap->set_heights(MatX::Constant(2, 2, sum / count));
    }

    // Feet in stance may have slipped from where they landed, so their
    // next swings start from where they are measured to be. Swinging feet
    // keep the spot their swing started from
    for (int n = 0; n < NFEET; ++n)
    {
        if (!has(swinging_now, n))
        {
            liftoff[n] = state.head<3>() + R * feet[n];
        }
    }

    // The feet land from the jump away from where they took off, so the
    // base's reference moves to stand centered over them again
    if (is_robot_airborne(current_stage - 1) &&
        !is_robot_airborne(current_stage))
    {
        const Vec3 pose   = pose_at(current_stage - pose_stage);
        Vec3       center = Vec3::Zero(), offset = Vec3::Zero();
        for (int n = 0; n < NFEET; ++n)
        {
            center += landed[n];
            offset += foot_offsets[n];
        }
        center           /= NFEET;
        offset           /= NFEET;
        const double yaw  = pose[2];
        const Vec3   xy   = center - rotation_matrix_from_z(yaw) * offset;
        poses             = { Vec3(xy[0], xy[1], yaw) };
        pose_stage        = current_stage;

        // The landing starts from the base's measured height above the
        // terrain and its fall
        const double fall = std::min((R * state.segment<3>(nq))[2], 0.0);
        touchdown         = std::make_pair(
          state[2] - estimate_terrain_height_under_base(xy[0], xy[1], yaw),
          fall);
    }

    // Once every foot has landed after the gait stops, the robot stands
    if (gait_stop && current_stage >= get_gait_stop_stage())
    {
        gait_start.reset();
        gait_stop.reset();
        stand_stage = current_stage;
    }

    // The filter runs until the next stage's update, while the robot may
    // still be in either stage, so it takes the feet in stance in both.
    // Right after a gait switch there are none, and it follows the
    // accelerometer alone. With foot contacts measured, feet that have
    // yet to touch down are left out as well
    const Mask swinging_after = get_swinging_feet(current_stage);
    stance_feet               = 0;
    for (int n = 0; n < NFEET; ++n)
    {
        if (has(stance_before, n) && !has(swinging_after, n) &&
            (!contacts || has(contact_mask, n)))
        {
            stance_feet |= 1u << n;
        }
    }
    falling_freely = jump_ground && is_robot_airborne(current_stage) &&
                     (!contacts || !contact_mask);

    update_motion_references();

    // Feet in stance over the stages the plan is played back for
    plan_stance.assign(P.PLAN_STAGES, 0);
    for (int k = 0; k < P.PLAN_STAGES; ++k)
    {
        for (int n = 0; n < NFEET; ++n)
        {
            if (!get_foot_reference(n, current_stage + k).second)
            {
                plan_stance[k] |= 1u << n;
            }
        }
    }
    ++stage;

    return state;
}

PlaybackPlan WalkController::prepare_mpc_playback_plan(const FlatVec &x,
                                                       const FlatVec &u)
{
    // Where the plan touches down for each free touchdown, which the swing
    // paths end at from then on, for the touchdowns yet to happen
    for (auto it = planned_touchdowns.begin(); it != planned_touchdowns.end();)
    {
        it = it->first.second <= pose_stage ? planned_touchdowns.erase(it)
                                            : std::next(it);
    }
    for (int n = 0; n < NFEET; ++n)
    {
        if (!touchdowns[n])
        {
            continue;
        }
        const int  lands = *touchdowns[n];
        const VecX q     = x.stage(lands - pose_stage).head(nq);
        planned_touchdowns[{ n, lands }] =
          model.forwardKinematics(q, foot_ids[n]).first.head<2>();
    }

    PlaybackPlan plan;
    for (int k = 0; k <= P.PLAN_STAGES; ++k)
    {
        plan.states.emplace_back(x.stage(k));
    }
    for (int k = 0; k < P.PLAN_STAGES; ++k)
    {
        plan.controls.emplace_back(u.stage(k));
    }
    plan.stance   = plan_stance;
    plan.airborne = jump_ground.has_value() && is_robot_airborne(stage);
    return plan;
}

Vec12 WalkController::compute_joint_torque_commands(
  const std::vector<VecX> &states, const std::vector<VecX> &controls,
  const std::vector<Mask> &stance, const double elapsed, const VecX &config,
  const VecX &vel) const
{
    // Inverse dynamics at the measured orientation, joints and angular
    // velocity. The base position does not enter it, and the base linear
    // velocity estimate jumps at touchdown, so the plan's is kept
    const VecX planned  = interpolate_planned_state(states, elapsed, P.MPC_DT);
    VecX       state    = planned;
    state.segment<4>(3) = config.segment<4>(3);
    state.segment(7, nq - 7)      = config.segment(7, nq - 7);
    state.segment(nq + 3, nv - 3) = vel.segment(3, nv - 3);

    // The plan's forces, and its joint accelerations pulled toward its
    // joint positions and velocities
    const int k = std::min(static_cast<int>(std::max(elapsed, 0.0) / P.MPC_DT),
                           P.PLAN_STAGES - 1);
    VecX      u = controls[k];
    u.head(nv - 6) +=
      P.TICK_KP * (planned.segment(7, nq - 7) - state.segment(7, nq - 7)) +
      P.TICK_KD *
        (planned.segment(nq + 6, nv - 6) - state.segment(nq + 6, nv - 6));

    // Swinging feet carry no force
    for (int n = 0; n < NFEET; ++n)
    {
        if (!has(stance[k], n))
        {
            u.segment<3>(nv - 6 + 3 * n).setZero();
        }
    }

    VecX torques =
      torque_model.getActuatedTorqueVector(state,
                                           u,
                                           torque_model.stageForces(0));
    torques += armature * u.head(nv - 6);
    Vec12 out;
    for (int a = 0; a < 12; ++a)
    {
        out[a] = clip(torques[a], -P.TORQUE_LIMITS[a], P.TORQUE_LIMITS[a]);
    }
    return out;
}

std::pair<Vec6, Mat3> WalkController::update_state_estimator(const VecX &config,
                                                             const VecX &vel,
                                                             const Vec3 &acc,
                                                             const double t)
{
    if (filter_reset)
    {
        filter_x[2] = *filter_reset;
        filter_reset.reset();
    }
    Vec6 x  = filter_x;
    Mat6 Pm = filter_P;

    Mat3                    R;
    std::array<Vec3, NFEET> positions, velocities;
    estimate_base_motion_from_stance_feet(config,
                                          vel,
                                          filter_model,
                                          filter_foot_ids,
                                          R,
                                          positions,
                                          velocities);
    vertical_acc.first  += (R * acc)[2];
    vertical_acc.second += 1;

    // Predict with the accelerometer, which measures the base
    // acceleration minus gravity. In the air of a forward jump the base
    // falls freely, while the accelerometer also picks up the legs
    // swinging around it and the base's turning, so it is left out
    if (filter_time)
    {
        const double dt = std::min(std::max(t - *filter_time, 0.0), 0.05);
        const Vec3   a = falling_freely ? P.GRAVITY : Vec3(R * acc + P.GRAVITY);
        x.head<3>() += dt * x.tail<3>() + 0.5 * std::pow(dt, 2) * a;
        x.tail<3>() += dt * a;
        Mat6 F       = Mat6::Identity();
        F.topRightCorner<3, 3>()    = dt * Mat3::Identity();
        Mat6 Q                      = Mat6::Zero();
        Q.topLeftCorner<3, 3>()     = std::pow(dt, 3) / 3 * Mat3::Identity();
        Q.topRightCorner<3, 3>()    = std::pow(dt, 2) / 2 * Mat3::Identity();
        Q.bottomLeftCorner<3, 3>()  = std::pow(dt, 2) / 2 * Mat3::Identity();
        Q.bottomRightCorner<3, 3>() = dt * Mat3::Identity();
        Pm = F * Pm * F.transpose() + std::pow(P.FILTER_ACC_STD, 2) * Q;
    }

    // Correct with the odometry of each stance foot that agrees with the
    // prediction
    std::vector<int>    rows;
    std::vector<Vec3>   residuals;
    std::vector<double> stds;
    for (int n = 0; n < NFEET; ++n)
    {
        if (!has(stance_feet, n))
        {
            continue;
        }
        const Vec3   values[2]  = { positions[n], R * velocities[n] };
        const int    offsets[2] = { 0, 3 };
        const double sds[2]     = { P.FILTER_POS_STD, P.FILTER_VEL_STD };
        for (int m = 0; m < 2; ++m)
        {
            const Vec3 residual = values[m] - x.segment<3>(offsets[m]);
            const Mat3 S        = Pm.block<3, 3>(offsets[m], offsets[m]) +
                           std::pow(sds[m], 2) * Mat3::Identity();
            if (residual.dot(S.partialPivLu().solve(residual)) <=
                std::pow(P.FILTER_GATE, 2))
            {
                rows.push_back(offsets[m]);
                residuals.push_back(residual);
                stds.push_back(sds[m]);
            }
        }
    }
    if (!rows.empty())
    {
        const int m = 3 * rows.size();
        MatX      H = MatX::Zero(m, 6);
        VecX      r(m), noise(m);
        for (size_t i = 0; i < rows.size(); ++i)
        {
            H.block<3, 3>(3 * i, rows[i]) = Mat3::Identity();
            r.segment<3>(3 * i)           = residuals[i];
            noise.segment<3>(3 * i).setConstant(std::pow(stds[i], 2));
        }
        const MatX HP  = H * Pm;
        MatX       S   = HP * H.transpose();
        S.diagonal()  += noise;
        const MatX K   = S.partialPivLu().solve(HP).transpose();
        x              = x + K * r;
        Pm             = (Mat6::Identity() - K * H) * Pm;
    }

    filter_time = t;
    filter_x    = x;
    filter_P    = Pm;
    return { x, R };
}

std::optional<double> WalkController::get_flat_ground_height() const
{
    return flat_ground_height;
}

bool WalkController::is_jump_active() const
{
    return jump_start.has_value();
}

nb::list WalkController::get_stance_foot_mask() const
{
    nb::list out;
    for (int n = 0; n < NFEET; ++n)
    {
        out.append(has(stance_feet, n));
    }
    return out;
}

bool WalkController::is_robot_lifted() const
{
    return ground_mode == GroundMode::Lifted;
}

bool WalkController::is_robot_set_down() const
{
    return ground_mode == GroundMode::SetDown;
}

bool WalkController::is_lift_pending() const
{
    // Whether the robot is held up with no foot touching, for
    // LIFT_PENDING_TIME while walking, while it has not been taken to be
    // lifted yet, outside of jumps, whose feet leave the ground anyway
    const double wait = gait_start ? P.LIFT_PENDING_TIME : 0.0;
    return ground_mode == GroundMode::Normal && held &&
           no_contact_time > wait && !jump_start;
}

int WalkController::get_stage() const
{
    return stage;
}

const nb::object &WalkController::get_edge_distance() const
{
    return edge_distance_fn;
}

void WalkController::py_print(const std::string &message)
{
    nb::module_::import_("builtins").attr("print")(message);
}

Vec3 WalkController::compute_nominal_leg_joint_angles(const double height) const
{
    // Hip, thigh and calf angles placing the foot straight below the hip
    const double T = P.THIGH_LENGTH, C = P.CALF_LENGTH;
    const double calf = -std::acos(
      (std::pow(height, 2) - std::pow(T, 2) - std::pow(C, 2)) / (2 * T * C));
    const double thigh = std::asin(-C * std::sin(calf) / height);
    return Vec3(0.0, thigh, calf);
}

double WalkController::edge_distance(const double x, const double y) const
{
    if (edge_grid != nullptr)
    {
        return edge_grid->at(x, y);
    }
    if (edge_distance_fn.is_none())
    {
        return INF;
    }
    return nb::cast<double>(edge_distance_fn(x, y));
}

double WalkController::terrain_height(const double x, const double y) const
{
    return terrain->at(x, y).height;
}

Vec3 WalkController::project_point_to_terrain(const Vec3 &p) const
{
    // The point on the terrain below p
    return Vec3(p[0], p[1], terrain_height(p[0], p[1]));
}

Vec2 WalkController::compute_foot_sphere_center_xy(const Vec3  &p,
                                                   const double yaw) const
{
    // Where the foot's sphere centre is, horizontally, when its frame is
    // at p
    return (p + rotation_matrix_from_z(yaw) * P.FOOT_SPHERE_OFFSET).head<2>();
}

bool WalkController::is_foothold_clear_of_edges(const Vec3 &p, const double yaw,
                                                const double margin) const
{
    // Whether a foothold at p is margin from any edge, with the terrain
    // behind it clear of the lower leg
    const Vec2   center   = compute_foot_sphere_center_xy(p, yaw);
    const double distance = edge_distance(center[0], center[1]);
    if (distance < margin)
    {
        return false;
    }
    if (distance > P.CALF_REACH)
    {
        return true;
    }
    const Vec2   back = rotation_matrix_from_z(yaw).block<2, 1>(0, 0);
    const double foot = terrain_height(p[0], p[1]);
    for (double s : calf_samples)
    {
        const Vec2 q = p.head<2>() - s * back;
        if (terrain_height(q[0], q[1]) >
            foot + P.CALF_SLOPE * s - P.LEG_CLEARANCE)
        {
            return false;
        }
    }
    return true;
}

bool WalkController::is_foothold_clear_of_edges(const Vec3  &p,
                                                const double yaw) const
{
    return is_foothold_clear_of_edges(p, yaw, P.FOOTHOLD_EDGE_MARGIN);
}

bool WalkController::is_foothold_safe_at_height(const Vec3 &p, const double yaw,
                                                const double level,
                                                const double margin) const
{
    // Whether a foothold at p is clear, and within FOOTHOLD_LEVEL_CHANGE
    // of the given level
    return is_foothold_clear_of_edges(p, yaw, margin) &&
           std::abs(project_point_to_terrain(p)[2] - level) <=
             P.FOOTHOLD_LEVEL_CHANGE;
}

Vec3 WalkController::find_safe_foothold(const int foot, const Vec3 &p,
                                        const double                yaw,
                                        const std::optional<double> level) const
{
    // The nearest clear spot to p, at the given level if there is one
    // there, or p if there is none within the search
    const Mat3          R = rotation_matrix_from_z(yaw);
    std::optional<Vec3> nearest;
    for (const Vec3 &offset : foothold_offsets[foot])
    {
        const Vec3 q = p + R * offset;
        if (!is_foothold_clear_of_edges(q, yaw))
        {
            continue;
        }
        const double change =
          level ? std::abs(project_point_to_terrain(q)[2] - *level) : 0.0;
        if (change <= P.FOOTHOLD_LEVEL_CHANGE)
        {
            return q;
        }
        if (!nearest)
        {
            nearest = q;
        }
    }
    return nearest ? *nearest : p;
}

double WalkController::get_max_terrain_height_along_path(const Vec3 &start,
                                                         const Vec3 &end) const
{
    // The highest terrain on the way from start to end
    double top = -INF;
    for (double s : linspace(0.0, 1.0, P.SWING_PATH_SAMPLES))
    {
        const Vec3 p = (1 - s) * start + s * end;
        top          = std::max(top, terrain_height(p[0], p[1]));
    }
    return top;
}

double WalkController::compute_swing_apex_height(const Vec3 &liftoff_p,
                                                 const Vec3 &landing_p) const
{
    // Height of the middle control points of a swing curve over rough
    // terrain, which lie above the footholds, so that the foot clears the
    // terrain on the way. The curve's height is linear in it, so each
    // sample gives the least height it needs directly
    const double z0 = liftoff_p[2], z1 = landing_p[2];
    double       apex = std::max(z0, z1) + P.SWING_CLEARANCE / 0.75;
    const double span = (landing_p - liftoff_p).head<2>().norm();
    const auto   ts   = linspace(0.0, 1.0, P.SWING_PATH_SAMPLES + 2);
    for (size_t i = 1; i + 1 < ts.size(); ++i)
    {
        const double t = ts[i];
        const double s = t * t * (3 - 2 * t);
        if (std::min(s, 1 - s) * span < P.SWING_END_REACH)
        {
            continue;
        }
        const Vec3   q    = (1 - s) * liftoff_p + s * landing_p;
        const double h    = terrain_height(q[0], q[1]);
        const double ends = std::pow(1 - t, 3) * z0 + std::pow(t, 3) * z1;
        const double needed =
          (h + P.SWING_CLEARANCE - ends) / (3 * t * (1 - t));
        apex = std::max(apex, needed);
    }
    return std::min(apex, std::max(z0, z1) + P.MAX_SWING_LIFT);
}

double WalkController::estimate_terrain_height_under_base(
  const double x, const double y, const double yaw) const
{
    // Terrain height under the base with the given pose, averaged over
    // the feet's nominal positions so that it changes smoothly over edges
    const Vec3 base(x, y, 0.0);
    const Mat3 R   = rotation_matrix_from_z(yaw);
    double     sum = 0.0;
    for (int n = 0; n < NFEET; ++n)
    {
        const Vec3 p  = base + R * foot_offsets[n];
        sum          += terrain_height(p[0], p[1]);
    }
    return sum / NFEET;
}

Vec3 WalkController::compute_leg_ik(const Vec3 &foot, const int side) const
{
    // Hip, thigh and calf angles placing the foot at the given position
    // relative to the hip joint, in the base frame. side is 1 for the
    // left legs and -1 for the right ones. Feet out of reach get a
    // straight leg pointing at them
    const double x = foot[0], y = foot[1], z = foot[2];
    const double T = P.THIGH_LENGTH, C = P.CALF_LENGTH;
    const double length =
      std::sqrt(std::pow(y, 2) + std::pow(z, 2) - std::pow(hip_length, 2));
    double hip = std::atan2(z, y) - std::atan2(-length, side * hip_length);
    hip        = pyfmod(hip + M_PI, 2 * M_PI) - M_PI;
    const double calf  = -std::acos(clip(
      (std::pow(x, 2) + std::pow(length, 2) - std::pow(T, 2) - std::pow(C, 2)) /
        (2 * T * C),
      -1.0,
      1.0));
    const double thigh = std::atan2(-x, length) -
                         std::atan2(C * std::sin(calf), T + C * std::cos(calf));
    return Vec3(hip, thigh, calf);
}

VecX WalkController::compute_stance_joint_configuration(
  const double height, const double pitch, const double roll, const double yaw,
  const double ahead) const
{
    // Joint angles keeping each foot on its nominal spot on the ground,
    // moved ahead by the given distance, with the base at the given
    // height and orientation
    const Mat3 R = compute_base_rotation_matrix(pitch, roll, yaw);
    const Vec3 base(-ahead, 0.0, height);
    VecX       out(3 * NFEET);
    for (int n = 0; n < NFEET; ++n)
    {
        out.segment<3>(3 * n) = compute_leg_ik(
          R.transpose() * (foot_offsets[n] - base) - hip_offsets[n],
          foot_offsets[n][1] > 0 ? 1 : -1);
    }
    return out;
}

Mat3 WalkController::compute_walk_frame_base_rotation(const VecX &config) const
{
    // The base rotation of a configuration in the walk's frame, whose x
    // axis lies along the initial heading
    return rotation_matrix_from_z(-initial_yaw) *
           quat_xyzw_to_rotation_matrix(config.segment<4>(3));
}

std::array<Vec3, NFEET> WalkController::get_foot_positions_in_base_frame(
  const VecX &config, const Model &kinematics,
  const std::array<uint, NFEET> &ids) const
{
    // Foot positions relative to the base, in the base frame
    VecX local = config.head(nq);
    local.head<7>() << 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0;
    std::array<Vec3, NFEET> out;
    for (int n = 0; n < NFEET; ++n)
    {
        out[n] = kinematics.forwardKinematics(local, ids[n]).first;
    }
    return out;
}

void WalkController::estimate_base_motion_from_stance_feet(
  const VecX &config, const VecX &vel, const Model &kinematics,
  const std::array<uint, NFEET> &ids, Mat3 &R,
  std::array<Vec3, NFEET> &positions, std::array<Vec3, NFEET> &velocities) const
{
    // The base position and linear velocity (in the base frame) each
    // foot implies, if it stays where it landed
    R               = compute_walk_frame_base_rotation(config);
    const auto feet = get_foot_positions_in_base_frame(config, kinematics, ids);
    for (int n = 0; n < NFEET; ++n)
    {
        positions[n] = landed[n] - R * feet[n];
    }

    // Stance feet stay still, so the base moves opposite to how they move
    // relative to it, through the joints and the base's rotation
    const double step   = 1e-4;
    VecX         moved  = config.head(nq);
    moved.tail(nq - 7) += step * vel.segment(6, nv - 6);
    const auto feet_moved =
      get_foot_positions_in_base_frame(moved, kinematics, ids);
    const Vec3 w = vel.segment<3>(3);
    for (int n = 0; n < NFEET; ++n)
    {
        velocities[n] = -(feet_moved[n] - feet[n]) / step - w.cross(feet[n]);
    }
}

VecX WalkController::estimate_robot_state(const VecX &config, const VecX &vel,
                                          Mat3                    &R,
                                          std::array<Vec3, NFEET> &feet) const
{
    // Replaces the base pose and linear velocity with the filter's
    // estimate
    R    = compute_walk_frame_base_rotation(config);
    feet = get_foot_positions_in_base_frame(config, model, foot_ids);
    VecX state(nq + nv);
    state.head<3>()               = filter_x.head<3>();
    state.segment<4>(3)           = rotation_matrix_to_quat_xyzw(R);
    state.segment(7, nq - 7)      = config.segment(7, nq - 7);
    state.segment<3>(nq)          = R.transpose() * filter_x.tail<3>();
    state.segment(nq + 3, nv - 3) = vel.segment(3, nv - 3);
    return state;
}

std::vector<Vec3> WalkController::predict_future_base_poses(
  const Vec3 &pose, const int count) const
{
    std::vector<Vec3> out(count + 1);
    const double      dyaw = v_cmd[2] * P.MPC_DT;
    double            x = pose[0], y = pose[1], yaw = pose[2];
    out[0] = pose;
    for (int i = 1; i <= count; ++i)
    {
        const double c = std::cos(yaw), s = std::sin(yaw);
        x      += (c * v_cmd[0] - s * v_cmd[1]) * P.MPC_DT;
        y      += (s * v_cmd[0] + c * v_cmd[1]) * P.MPC_DT;
        yaw    += dyaw;
        out[i]  = Vec3(x, y, yaw);
    }
    return out;
}

const Vec3 &WalkController::pose_at(int i) const
{
    // Indexed like a Python list
    if (i < 0)
    {
        i += poses.size();
    }
    return poses.at(i);
}

std::optional<int> WalkController::get_jump_stage(const int k) const
{
    // Stage k's index within the jump, or none outside of it
    if (!jump_start)
    {
        return std::nullopt;
    }
    const int j = k - *jump_start;
    if (0 <= j && j < P.JUMP_STAGES)
    {
        return j;
    }
    return std::nullopt;
}

int WalkController::get_takeoff_stage() const
{
    // Stage of the jump where the flight starts
    return P.JUMP_CROUCH_STAGES + jump_push;
}

int WalkController::get_landing_stage() const
{
    // Stage of the jump where the landing starts
    return get_takeoff_stage() + jump_flight;
}

double WalkController::compute_jump_crouch_height(const double speed) const
{
    // Base height the push starts from to take off at the given speed
    return jump_takeoff - speed * jump_push * P.MPC_DT / 2;
}

double WalkController::get_jump_base_height(const int j) const
{
    // Base reference height at stage j of the jump. In the air, it is
    // taken from the terrain the jump took off from
    const double height  = base_height;
    const int    push    = P.JUMP_CROUCH_STAGES;
    const int    flight  = get_takeoff_stage();
    const int    land    = get_landing_stage();
    const int    recover = land + jump_land;
    const double speed   = jump_rise;
    const double crouch  = compute_jump_crouch_height(speed);

    if (j < push)
    {
        const double blend =
          0.5 * (1 - std::cos(M_PI * j / P.JUMP_CROUCH_STAGES));
        return (1 - blend) * height + blend * crouch;
    }
    if (j < flight)
    {
        const double t   = (j - push) * P.MPC_DT;
        const double acc = speed / (jump_push * P.MPC_DT);
        return crouch + 0.5 * acc * std::pow(t, 2);
    }
    if (j < land)
    {
        const double t    = (j - flight) * P.MPC_DT;
        const double rise = speed * t + 0.5 * P.GRAVITY[2] * std::pow(t, 2);
        return jump_takeoff + rise;
    }
    // The landing stops the base's fall evenly, from where it touched
    // down
    const auto [land_height, land_speed] = *touchdown;
    const double duration                = jump_land * P.MPC_DT;
    if (j < recover)
    {
        const double t   = (j - land) * P.MPC_DT;
        const double acc = -land_speed / duration;
        return land_height + land_speed * t + 0.5 * acc * std::pow(t, 2);
    }
    const double phase    = double(j - recover) / (P.JUMP_STAGES - recover);
    const double blend    = 0.5 * (1 - std::cos(M_PI * phase));
    const double landed_h = land_height + land_speed * duration / 2;
    return (1 - blend) * landed_h + blend * height;
}

double WalkController::compute_jump_forward_speed() const
{
    // Forward speed of the jump in the air. The feet take off a quarter
    // of the push's travel behind the base, and land half of the travel
    // to stop ahead of it, so that the base comes to rest over them
    const double stages = jump_flight + jump_push / 4.0 + jump_brake / 2.0;
    const double speed  = jump_distance / (stages * P.MPC_DT);
    return P.FORWARD_JUMP_SPEED_GAIN * speed;
}

double WalkController::compute_jump_forward_displacement(
  const int j, const bool landed_jump) const
{
    // How far ahead the base's reference is at stage j of the jump, from
    // where it started the jump, or once the feet have landed, from where
    // it stands over them
    const double speed     = compute_jump_forward_speed();
    const double push_time = jump_push * P.MPC_DT;
    const double land_time = jump_brake * P.MPC_DT;
    const double back      = speed * push_time / 4;
    const int    takeoff   = get_takeoff_stage();
    const int    land      = get_landing_stage();
    const double start     = landed_jump ? 0.0 : jump_distance;
    if (j < P.JUMP_CROUCH_STAGES)
    {
        const double blend =
          0.5 * (1 - std::cos(M_PI * j / P.JUMP_CROUCH_STAGES));
        return -blend * back;
    }
    if (j < takeoff)
    {
        const double t = (j - P.JUMP_CROUCH_STAGES) * P.MPC_DT;
        return -back + 0.5 * speed / push_time * std::pow(t, 2);
    }
    if (j < land)
    {
        const double t = (j - takeoff) * P.MPC_DT;
        return back + speed * t;
    }
    if (j < land + jump_brake)
    {
        const double t = (j - land) * P.MPC_DT;
        const double slow =
          speed * t - 0.5 * speed / land_time * std::pow(t, 2);
        return start - speed * land_time / 2 + slow;
    }
    return start;
}

bool WalkController::is_robot_airborne(const int k) const
{
    // Whether all feet are in the air at stage k
    const auto j = get_jump_stage(k);
    return j && get_takeoff_stage() <= *j && *j < get_landing_stage();
}

bool WalkController::is_foot_descending_during_landing(const int foot,
                                                       const int k) const
{
    // Whether the foot is still coming down at stage k of the landing
    return has(falling_feet, foot) && k < touch_stage;
}

const Gait &WalkController::get_active_gait() const
{
    // The gait the robot walks in
    return P.GAITS[gait];
}

int WalkController::get_gait_period_stages() const
{
    // Stages between the swing starts of consecutive groups of feet
    return get_active_gait().period;
}

int WalkController::get_gait_cycle_length_stages() const
{
    // Stages in one cycle of the gait
    return get_active_gait().groups.size() * get_gait_period_stages();
}

int WalkController::get_swing_duration_stages() const
{
    // Stages each foot swings for in the gait
    return pyround((1 - get_active_gait().duty) *
                   get_gait_cycle_length_stages());
}

int WalkController::get_gait_stop_stage() const
{
    // The stage where the last swing of the stopping gait lands
    return *gait_stop +
           std::max(get_swing_duration_stages() - get_gait_period_stages(), 0);
}

double WalkController::get_gait_base_height(const int k) const
{
    // The base's reference height at stage k. When the swings overlap,
    // each gait period starts with all feet in the air, and the base
    // flies on a ballistic arc, then falls and rises back on the ground
    // with constant acceleration in time for the next flight. The arc is
    // offset to keep the base at its height on average. Before the first
    // flight and after the last one, the base stays at its height
    const double height        = base_height;
    const int    groups        = get_active_gait().groups.size();
    const int    period_stages = get_gait_period_stages();
    const int    flight =
      get_swing_duration_stages() - (groups - 1) * period_stages;
    if (!gait_start || k < *gait_start || flight <= 0)
    {
        return height;
    }

    // Flights start every period from the one where every group has
    // started swinging until the last one to start a swing
    const int  period  = floordiv(k - *gait_start, period_stages);
    const int  stg     = pymod(k - *gait_start, period_stages);
    const bool bounded = gait_stop.has_value();
    const int  last =
      bounded ? floordiv(*gait_stop - *gait_start, period_stages) - 1 : 0;
    if (stg < flight)
    {
        if (!(groups - 1 <= period && (!bounded || period <= last)))
        {
            return height;
        }
    }
    else if (!(groups - 1 <= period && (!bounded || period < last)))
    {
        return height;
    }

    const double g         = -P.GRAVITY[2];
    const double t_flight  = flight * P.MPC_DT;
    const double t_stance  = (period_stages - flight) * P.MPC_DT;
    const double liftoff_h = height - g * t_flight * (t_flight - t_stance) / 12;
    const double speed     = g * t_flight / 2;
    if (stg < flight)
    {
        const double t = stg * P.MPC_DT;
        return liftoff_h + speed * t - 0.5 * g * std::pow(t, 2);
    }
    const double t   = (stg - flight) * P.MPC_DT;
    const double acc = g * t_flight / t_stance;
    return liftoff_h - speed * t + 0.5 * acc * std::pow(t, 2);
}

int WalkController::get_last_swing_period(const int foot,
                                          const int period) const
{
    // The latest gait period up to the given one where the foot starts a
    // swing
    const auto &groups = get_active_gait().groups;
    int         group  = 0;
    for (size_t g = 0; g < groups.size(); ++g)
    {
        if (std::find(groups[g].begin(), groups[g].end(), foot) !=
            groups[g].end())
        {
            group = g;
            break;
        }
    }
    return period - pymod(period - group, groups.size());
}

int WalkController::latest_swing(const int foot, const int k) const
{
    // The gait period of the foot's latest swing to start by stage k. No
    // swings start once the gait stops
    int period = floordiv(k - *gait_start, get_gait_period_stages());
    if (gait_stop)
    {
        period = std::min(
          period,
          floordiv(*gait_stop - *gait_start, get_gait_period_stages()) - 1);
    }
    return get_last_swing_period(foot, period);
}

std::optional<std::pair<int, double>> WalkController::get_foot_swing_phase(
  const int foot, const int k) const
{
    // The foot's swing period and how far it is through it at stage k, or
    // none while it stands
    if (!gait_start || k < *gait_start)
    {
        return std::nullopt;
    }
    const int period = latest_swing(foot, k);
    const int stg    = k - *gait_start - period * get_gait_period_stages();
    if (period < 0 || stg >= get_swing_duration_stages())
    {
        return std::nullopt;
    }
    return std::make_pair(period, double(stg) / get_swing_duration_stages());
}

Mask WalkController::get_swinging_feet(const int k) const
{
    // The feet swinging at stage k
    if (is_robot_airborne(k))
    {
        return ALL_FEET;
    }
    Mask landing = 0;
    for (int n = 0; n < NFEET; ++n)
    {
        if (is_foot_descending_during_landing(n, k))
        {
            landing |= 1u << n;
        }
    }
    if (landing)
    {
        return landing;
    }
    Mask out = 0;
    for (int n = 0; n < NFEET; ++n)
    {
        if (get_foot_swing_phase(n, k))
        {
            out |= 1u << n;
        }
    }
    return out;
}

Vec3 WalkController::plan_foothold(const int foot, const int period)
{
    // Where the foot lands at the end of its swing in the given period of
    // the gait, placed so that the base passes over the foot's nominal
    // position mid-stance, then shifted for the base velocity error. Feet
    // that are yet to swing, or have landed already, stay where they are
    const int stg = *gait_start - pose_stage;
    const int land =
      period * get_gait_period_stages() + get_swing_duration_stages();
    if (period < 0 || stg + land <= 0)
    {
        return landed[foot];
    }
    if (auto it = footholds.find({ foot, period }); it != footholds.end())
    {
        return it->second;
    }
    if (frozen[foot] && frozen[foot]->first == *gait_start + land)
    {
        return frozen[foot]->second;
    }
    const int middle = static_cast<int>(
      land +
      (get_gait_cycle_length_stages() - get_swing_duration_stages()) / 2.0);
    const Vec3  &pose    = pose_at(stg + middle);
    const double yaw     = pose[2];
    Vec3         nominal = Vec3(pose[0], pose[1], 0.0) +
                   rotation_matrix_from_z(yaw) * foot_offsets[foot];
    nominal = project_point_to_terrain(nominal + foothold_shift);
    const std::pair<int, int> key { foot, *gait_start + land };
    Vec3                      p;
    auto                      placed = placed_footholds.find(key);
    if (placed == placed_footholds.end())
    {
        p = project_point_to_terrain(find_safe_foothold(foot, nominal, yaw));
    }
    else
    {
        const Vec3   spot       = placed->second.first;
        const Vec3   correction = placed->second.second;
        const double level      = spot[2];
        const Vec3   kept = project_point_to_terrain(nominal + correction);
        const bool   near =
          (spot - nominal).head<2>().norm() <= P.FOOTHOLD_STICK_RANGE;
        if (is_foothold_safe_at_height(nominal, yaw, level, slack_margin))
        {
            p = nominal;
        }
        else if (is_foothold_safe_at_height(kept,
                                            yaw,
                                            level,
                                            P.FOOTHOLD_EDGE_MARGIN))
        {
            p = kept;
        }
        else if (near && is_foothold_safe_at_height(spot,
                                                    yaw,
                                                    level,
                                                    P.FOOTHOLD_EDGE_MARGIN))
        {
            p = project_point_to_terrain(spot);
        }
        else
        {
            p = project_point_to_terrain(
              find_safe_foothold(foot, nominal, yaw, level));
            if (stg + land <= get_swing_duration_stages() &&
                std::abs(p[2] - level) > P.FOOTHOLD_LEVEL_CHANGE &&
                is_foothold_clear_of_edges(spot, yaw))
            {
                p = project_point_to_terrain(spot);
            }
        }
    }
    Vec3 correction        = p - nominal;
    correction[2]         *= 0.0;
    placed_footholds[key]  = { p, correction };
    for (auto it = placed_footholds.begin(); it != placed_footholds.end();)
    {
        it =
          it->first.second < stage ? placed_footholds.erase(it) : std::next(it);
    }
    if (stg + land <= P.FOOTHOLD_FREEZE_STAGES)
    {
        frozen[foot] = std::make_pair(*gait_start + land, p);
    }
    footholds[{ foot, period }] = p;
    return p;
}

std::optional<NextFoothold> WalkController::get_next_foothold(const int foot,
                                                              const int k)
{
    // The foothold the foot stands on at stage k, or lands on at the end
    // of its swing, how much its height follows that foothold's contact
    // plane, from 0 at liftoff to 1 at touchdown and through stance, and
    // the gait period of the swing that lands on it, none before the gait
    // starts. None while the foot's height does not follow a plane
    if (is_robot_airborne(k) || is_foot_descending_during_landing(foot, k))
    {
        return std::nullopt;
    }
    if (!gait_start || k < *gait_start)
    {
        return NextFoothold { landed[foot], 1.0, std::nullopt };
    }
    const auto swing = get_foot_swing_phase(foot, k);
    if (!swing)
    {
        const int period = latest_swing(foot, k);
        return NextFoothold { plan_foothold(foot, period), 1.0, period };
    }
    const auto [period, phase] = *swing;
    const double share         = 0.5 * (1 - std::cos(M_PI * phase));
    return NextFoothold { plan_foothold(foot, period), share, period };
}

const std::pair<Vec3, bool> &WalkController::get_foot_reference(const int foot,
                                                                const int k)
{
    // Returns the foot's reference position at stage k and whether it
    // swings, computing each once per update of the references
    auto it = foot_references.find({ foot, k });
    if (it == foot_references.end())
    {
        it =
          foot_references
            .emplace(std::make_pair(foot, k), compute_foot_reference(foot, k))
            .first;
    }
    return it->second;
}

Vec3 WalkController::get_planned_touchdown(const int foot, const int lands,
                                           const Vec3 &foothold) const
{
    // The foothold moved to where the last plan touched down on it, if it
    // did
    auto it = planned_touchdowns.find({ foot, lands });
    if (it == planned_touchdowns.end())
    {
        return foothold;
    }
    Vec3 out      = foothold;
    out.head<2>() = it->second;
    return out;
}

std::pair<Vec3, bool> WalkController::compute_foot_reference(const int foot,
                                                             const int k)
{
    if (is_robot_airborne(k) || is_foot_descending_during_landing(foot, k))
    {
        return { landed[foot], true };
    }
    if (!gait_start || k < *gait_start)
    {
        return { landed[foot], false };
    }

    const auto swing = get_foot_swing_phase(foot, k);
    if (!swing)
    {
        return { plan_foothold(foot, latest_swing(foot, k)), false };
    }

    const auto [period, phase] = *swing;
    // A swing that follows the foot's last landing starts from where the
    // foot is, rather than where it landed. Swings end where the last plan
    // touched down, and the swing after one starts there too
    const int groups   = get_active_gait().groups.size();
    const int cycle    = groups * get_gait_period_stages();
    const int previous = period - groups;
    const int lands    = *gait_start + previous * get_gait_period_stages() +
                      get_swing_duration_stages();
    Vec3 start_p;
    if (previous < 0 || lands <= pose_stage)
    {
        start_p = liftoff[foot];
    }
    else
    {
        start_p =
          get_planned_touchdown(foot, lands, plan_foothold(foot, previous));
    }
    const Vec3 end_p =
      get_planned_touchdown(foot, lands + cycle, plan_foothold(foot, period));
    if (swing_tops.find({ foot, period }) == swing_tops.end())
    {
        const double top = get_max_terrain_height_along_path(start_p, end_p);
        const bool   rough =
          top - std::min(start_p[2], end_p[2]) > P.SWING_ROUGH_HEIGHT;
        swing_tops[{ foot, period }] =
          rough
            ? std::optional<double>(compute_swing_apex_height(start_p, end_p))
            : std::nullopt;
    }

    // Ease in and out of the swing, so that the foot lifts off and
    // touches down without sliding. Over smooth terrain, midway, the foot
    // is step_height above the higher of its footholds
    const std::optional<double> apex  = swing_tops[{ foot, period }];
    const double                blend = 0.5 * (1 - std::cos(M_PI * phase));
    if (!apex)
    {
        Vec3         p     = (1 - blend) * start_p + blend * end_p;
        const double lift  = step_height + std::abs(end_p[2] - start_p[2]) / 2;
        p[2]              += lift * std::pow(std::sin(M_PI * phase), 2);
        return { p, true };
    }

    // Over rough terrain, the foot follows a Bezier curve whose middle
    // control points are at the apex height above the footholds, so that
    // it moves across high and comes down onto its foothold from above
    const double s = blend * blend * (3 - 2 * blend);
    Vec3         p = (1 - s) * start_p + s * end_p;
    p[2]           = std::pow(1 - blend, 3) * start_p[2] +
           3 * blend * (1 - blend) * *apex + std::pow(blend, 3) * end_p[2];
    return { p, true };
}

std::pair<double, double> WalkController::estimate_terrain_pitch_roll(
  const double x, const double y, const double yaw) const
{
    // Pitch and roll of the plane fit to the terrain between the feet's
    // nominal positions, for the base pose with the given heading yaw
    const Mat3 R = rotation_matrix_from_z(yaw);
    VecX       heights(tilt_offsets.size());
    for (size_t i = 0; i < tilt_offsets.size(); ++i)
    {
        const Vec3 p = Vec3(x, y, 0.0) + R * tilt_offsets[i];
        heights[i]   = terrain_height(p[0], p[1]);
    }
    const Vec3 slope = tilt_fit_pinv * heights;
    const auto ignore_small_tilt = [this](const double a)
    {
        const double size =
          std::min(std::abs(a),
                   2.0 * std::max(std::abs(a) - P.MIN_TERRAIN_TILT, 0.0));
        return std::copysign(size, a);
    };
    return {
        ignore_small_tilt(
          clip(std::atan(slope[1]), -P.MAX_TERRAIN_PITCH, P.MAX_TERRAIN_PITCH)),
        ignore_small_tilt(
          clip(std::atan(slope[2]), -P.MAX_TERRAIN_ROLL, P.MAX_TERRAIN_ROLL))
    };
}

std::shared_ptr<SlopeTerrain> WalkController::fit_terrain_plane_at_foothold(
  const Vec3 &p)
{
    // The plane through foothold p fit to the terrain around it, leaving
    // out points near edges, as the terrain for the foot's contact
    const std::array<double, 3> key { p[0], p[1], p[2] };
    auto                        it = contact_planes.find(key);
    if (it != contact_planes.end())
    {
        return it->second;
    }
    std::vector<Vec2> points;
    for (const Vec2 &offset : patch_offsets)
    {
        const Vec2 q = p.head<2>() + offset;
        if (edge_distance(q[0], q[1]) >= P.CONTACT_EDGE_GAP)
        {
            points.push_back(q);
        }
    }
    Vec2 slope = Vec2::Zero();
    if (points.size() >= 3)
    {
        MatX fit(points.size(), 3);
        VecX heights(points.size());
        for (size_t i = 0; i < points.size(); ++i)
        {
            const Vec2 d = points[i] - p.head<2>();
            fit.row(i) << 1.0, d[0], d[1];
            heights[i] = terrain_height(points[i][0], points[i][1]);
        }
        slope = fit.completeOrthogonalDecomposition().solve(heights).tail<2>();
    }
    const double size = slope.norm();
    if (size > max_contact_slope)
    {
        slope *= max_contact_slope / size;
    }
    auto plane = std::make_shared<SlopeTerrain>(slope[0],
                                                slope[1],
                                                p[2] - slope.dot(p.head<2>()));
    contact_planes.emplace(key, plane);
    return plane;
}

GroundMode WalkController::update_ground_mode(const bool   has_contacts,
                                              const Mask   contacts,
                                              const double dt)
{
    // Updates the ground mode of the robot
    const auto [total, count] = vertical_acc;
    vertical_acc              = { 0.0, 0 };
    if (!has_contacts)
    {
        return ground_mode;
    }

    if (is_robot_airborne(stage))
    {
        ground_mode = GroundMode::Airborne;
        return ground_mode;
    }

    if (ground_mode == GroundMode::Airborne)
    {
        ground_mode     = GroundMode::Normal;
        no_contact_time = 0.0;
        return ground_mode;
    }

    // With no foot on the ground, a standing robot is held up. While
    // walking, it is held up only if the accelerometer has read close to
    // gravity since the feet left the ground, and is falling or stepping
    // down otherwise. The legs swinging in the air shake the base, but
    // cannot move it on average
    if (ground_mode == GroundMode::Normal)
    {
        if (!contacts)
        {
            off_ground_acc.first              += total;
            off_ground_acc.second             += count;
            const auto [off_total, off_count]  = off_ground_acc;
            held                               = !gait_start ||
                   (off_count > 0 && off_total / off_count > P.LIFT_MIN_ACC);
            no_contact_time += dt;
            if (no_contact_time >= P.GROUND_MODE_SWITCH_DELAY && held)
            {
                ground_mode         = GroundMode::Lifted;
                stable_contact_time = 0.0;
                py_print("The robot was lifted");

                // Stop any gait or jump, so that nothing resumes when the
                // robot is set down
                gait_start.reset();
                gait_stop.reset();
                jump_start.reset();
                jump_ground.reset();
                falling_feet = 0;
                stand_stage  = stage;
            }
        }
        else
        {
            no_contact_time = 0.0;
            off_ground_acc  = { 0.0, 0 };
            held            = false;
        }
    }
    else if (ground_mode == GroundMode::Lifted)
    {
        if (contacts == ALL_FEET)
        {
            stable_contact_time += dt;
            if (stable_contact_time >= P.GROUND_MODE_SWITCH_DELAY)
            {
                ground_mode = GroundMode::SetDown;
                py_print("The robot was set down");
            }
        }
        else
        {
            stable_contact_time = 0.0;
        }
    }

    return ground_mode;
}

std::vector<VecX> WalkController::compute_jump_flight_configurations() const
{
    // Leg configuration through each stage of the flight and at its end,
    // pulling the feet in and out smoothly, and moving them from where
    // they take off to where they land relative to the base
    const double      speed   = compute_jump_forward_speed();
    const double      takeoff = -speed * jump_push * P.MPC_DT / 4;
    const double      landing = speed * jump_brake * P.MPC_DT / 2;
    const double      stretch = jump_land_height - jump_takeoff;
    std::vector<VecX> configs;
    const int         stages = jump_flight;
    for (int i = 0; i <= stages; ++i)
    {
        const double blend = 0.5 * (1 - std::cos(M_PI * i / stages));
        configs.push_back(compute_stance_joint_configuration(
          jump_takeoff + blend * stretch -
            jump_tuck * std::pow(std::sin(M_PI * i / stages), 2),
          0.0,
          0.0,
          0.0,
          (1 - blend) * takeoff + blend * landing));
    }
    return configs;
}

VecX WalkController::get_jump_flight_configuration(const int k) const
{
    // The legs' configuration at stage k of the flight, following how far
    // it is from takeoff to the landing, so that the legs move smoothly
    // when the landing moves
    const int    takeoff = *takeoff_at;
    const int    land    = *jump_start + get_landing_stage();
    const double i       = double(k - takeoff) * jump_flight / (land - takeoff);
    const int    low     = static_cast<int>(i);
    const double share   = i - low;
    VecX         config;
    if (share == 0.0)
    {
        config = flight_configs.at(low);
    }
    else
    {
        config = (1 - share) * flight_configs.at(low) +
                 share * flight_configs.at(low + 1);
    }
    if (landing_tilt)
    {
        const double blend = 0.5 * (1 - std::cos(M_PI * i / jump_flight));
        config             = config + blend * *landing_tilt;
    }
    return config;
}

VecX WalkController::compute_landing_tilt_correction(const Mat3 &R) const
{
    // Change to the legs' landing configuration that keeps the feet
    // landing level and where planned relative to the base, with the
    // base tilted as R
    const double yaw   = std::atan2(R(1, 0), R(0, 0));
    const Mat3   local = rotation_matrix_from_z(-yaw) * R;
    const double pitch = std::asin(clip(local(2, 0), -1.0, 1.0));
    const double roll  = std::atan2(local(2, 1), local(2, 2));
    const double ahead =
      compute_jump_forward_speed() * jump_brake * P.MPC_DT / 2;
    const double height = jump_land_height;
    return compute_stance_joint_configuration(height, pitch, roll, 0.0, ahead) -
           compute_stance_joint_configuration(height, 0.0, 0.0, 0.0, ahead);
}

bool WalkController::plan_forward_jump_trajectory()
{
    // Plans a forward jump from where the feet stand, returning whether
    // the robot can make it. With the terrain rising ahead of the front
    // feet within reach, the jump lands on it, and otherwise
    // FORWARD_JUMP_DISTANCE ahead. Each foot lands on the clear spot
    // nearest to where the jump would take it
    const double yaw     = pose_at(stage - pose_stage)[2];
    const Vec3   heading = rotation_matrix_from_z(yaw).col(0);
    const auto  &feet    = landed;
    double       start   = 0.0;
    for (int n = 0; n < NFEET; ++n)
    {
        start += feet[n][2];
    }
    start               /= NFEET;
    const Vec3   front   = (feet[0] + feet[1]) / 2;
    const Vec3   rear    = (feet[2] + feet[3]) / 2;
    const double length  = (front - rear).dot(heading);
    const double reach =
      P.FORWARD_JUMP_MAX_DISTANCE - length - P.FORWARD_JUMP_EDGE_MARGIN;
    double distance = P.FORWARD_JUMP_DISTANCE;
    for (double ahead : arange(0.02, reach + 1e-9, 0.02))
    {
        if (project_point_to_terrain(Vec3(front + ahead * heading))[2] >
            start + P.FORWARD_JUMP_RISE)
        {
            distance = ahead + length + P.FORWARD_JUMP_EDGE_MARGIN;
            break;
        }
    }
    std::array<Vec3, NFEET> landing;
    double                  hmax = -INF, hmin = INF, hsum = 0.0;
    for (int n = 0; n < NFEET; ++n)
    {
        landing[n] = project_point_to_terrain(
          find_safe_foothold(n, Vec3(feet[n] + distance * heading), yaw));
        hmax  = std::max(hmax, landing[n][2]);
        hmin  = std::min(hmin, landing[n][2]);
        hsum += landing[n][2];
    }
    if (hmax - hmin > P.FORWARD_JUMP_RISE)
    {
        py_print(
          "Not jumping forward, the feet would land on different levels");
        return false;
    }

    // The base rises at least FORWARD_JUMP_HEIGHT, and
    // FORWARD_JUMP_CLEARANCE above where it lands, over a whole number of
    // stages in the air until it touches down. The push takes it from the
    // crouch to its takeoff height at a constant acceleration
    const double g    = -P.GRAVITY[2];
    double       rise = hsum / NFEET - start;
    const double apex =
      std::max(P.FORWARD_JUMP_HEIGHT, rise + P.FORWARD_JUMP_CLEARANCE);
    double speed   = std::sqrt(2 * g * apex);
    rise          += P.FORWARD_JUMP_LAND_HEIGHT - P.FORWARD_JUMP_TAKEOFF_HEIGHT;
    double flight  = (speed + std::sqrt(std::pow(speed, 2) - 2 * g * rise)) / g;
    const int stages = pyround(flight / P.MPC_DT);
    flight           = stages * P.MPC_DT;
    speed            = (rise + g * std::pow(flight, 2) / 2) / flight;
    if (speed > P.FORWARD_JUMP_MAX_SPEED)
    {
        char message[100];
        std::snprintf(message,
                      sizeof(message),
                      "Not jumping forward, %.2f m up is too high",
                      rise);
        py_print(message);
        return false;
    }
    const double travel =
      P.FORWARD_JUMP_TAKEOFF_HEIGHT - P.FORWARD_JUMP_PUSH_HEIGHT;
    speed *= P.FORWARD_JUMP_RISE_GAIN;

    double dsum = 0.0;
    for (int n = 0; n < NFEET; ++n)
    {
        dsum += (landing[n] - feet[n]).dot(heading);
    }
    jump_distance    = dsum / NFEET;
    jump_push        = std::max(pyround(2 * travel / (speed * P.MPC_DT)), 1);
    jump_flight      = stages;
    jump_takeoff     = P.FORWARD_JUMP_TAKEOFF_HEIGHT;
    jump_rise        = speed;
    jump_land_height = P.FORWARD_JUMP_LAND_HEIGHT;
    jump_land_force  = P.FORWARD_JUMP_LAND_FORCE;
    jump_tuck        = P.FORWARD_JUMP_TUCK;
    jump_ground      = start;
    jump_landing     = landing;
    touchdown = std::make_pair(P.FORWARD_JUMP_LAND_HEIGHT, speed - g * flight);

    // The landing stops the fall evenly by the crouch height, taking at
    // most as long as the jump in place
    const double depth =
      P.FORWARD_JUMP_LAND_HEIGHT - P.FORWARD_JUMP_CROUCH_HEIGHT;
    const double land = std::ceil(2 * depth / (g * flight - speed) / P.MPC_DT);
    jump_land         = std::min(static_cast<int>(land), P.JUMP_LAND_STAGES);

    // Stopping the forward speed at FORWARD_JUMP_BRAKE takes longer than
    // stopping the fall. The speed depends on how long that takes, since
    // the feet land half of its travel ahead
    const double begin = (stages + jump_push / 4.0) * P.MPC_DT;
    const double brake = P.FORWARD_JUMP_BRAKE;
    const double forward =
      brake *
      (std::sqrt(std::pow(begin, 2) + 2 * jump_distance / brake) - begin);
    jump_brake =
      std::max(static_cast<int>(std::ceil(forward / (brake * P.MPC_DT))), 1);
    return true;
}

std::optional<std::pair<Vec3, int>> WalkController::get_free_touchdown(
  const Vec3 &foothold, const std::optional<int> period) const
{
    // The foothold and landing stage of the touchdown on the foothold by
    // the swing of the given gait period, while that touchdown has yet to
    // happen
    if (!period || *period < 0)
    {
        return std::nullopt;
    }
    const int lands = *gait_start + *period * get_gait_period_stages() +
                      get_swing_duration_stages();
    if (lands <= pose_stage)
    {
        return std::nullopt;
    }
    return std::make_pair(foothold, lands);
}

void WalkController::place_touchdown_box(FrameTranslationBound &box,
                                         const int foot, const Vec3 &foothold,
                                         const int lands)
{
    // The box on the foothold's contact plane, turned with the base's yaw
    // at touchdown and shrunk near edges, found once per touchdown
    auto it = touchdown_boxes.find({ foot, lands });
    if (it == touchdown_boxes.end())
    {
        it = touchdown_boxes
               .emplace(std::make_pair(foot, lands),
                        compute_touchdown_box(foothold, lands))
               .first;
    }
    const TouchdownBox &b = it->second;
    box.set_reference_frame(b.frame);
    box.set_center(foothold);
    box.set_lower_bound(b.lower);
    box.set_upper_bound(b.upper);
}

TouchdownBox WalkController::compute_touchdown_box(const Vec3 &foothold,
                                                   const int   lands)
{
    const double yaw =
      pose_at(std::min(lands - pose_stage, int(poses.size()) - 1))[2];
    const Vec2   center   = compute_foot_sphere_center_xy(foothold, yaw);
    const double distance = edge_distance(center[0], center[1]);
    const double share =
      clip((distance - P.FOOTHOLD_EDGE_MARGIN) /
             (P.FREE_FOOTHOLD_EDGE_RANGE - P.FOOTHOLD_EDGE_MARGIN),
           0.0,
           1.0);
    const Vec2 half =
      Vec2::Constant(P.FREE_FOOTHOLD_MIN_BOX) +
      share * (P.FREE_FOOTHOLD_BOX - Vec2::Constant(P.FREE_FOOTHOLD_MIN_BOX));
    const Vec3 normal = fit_terrain_plane_at_foothold(foothold)
                          ->at(foothold[0], foothold[1])
                          .normal;
    return { ReferenceFrame::normal(normal, yaw),
             Vec3(-half[0], -half[1], -INF),
             Vec3(half[0], half[1], INF) };
}

void WalkController::update_motion_references()
{
    const int current_stage = stage;

    // Look far enough ahead for the footholds of every swing in the
    // horizon. While stepping, start from the measured base position
    Vec3       pose     = pose_at(current_stage - pose_stage);
    const bool stepping = gait_start && current_stage >= *gait_start;
    if (stepping)
    {
        pose.head<2>() = filter_x.head<2>();
    }
    poses      = predict_future_base_poses(pose,
                                      P.MPC_H +
                                        (get_active_gait().groups.size() + 1) *
                                          get_gait_period_stages());
    pose_stage = current_stage;

    Vec3 shift = Vec3::Zero();
    if (stepping)
    {
        const Vec3 v_ref =
          rotation_matrix_from_z(pose[2]) * Vec3(v_cmd[0], v_cmd[1], 0.0);
        shift.head<2>() =
          P.FOOTHOLD_VEL_GAIN * (filter_x.segment<2>(3) - v_ref.head<2>());

        // While turning, the feet land outside the turn, so that the base
        // leans into it
        const Vec3 turn    = v_ref.cross(Vec3(0.0, 0.0, v_cmd[2]));
        shift.head<2>()   += 0.5 * base_height / -P.GRAVITY[2] * turn.head<2>();
        const double size  = shift.norm();
        if (size > P.FOOTHOLD_MAX_SHIFT)
        {
            shift *= P.FOOTHOLD_MAX_SHIFT / size;
        }
    }
    foothold_shift = shift;
    footholds.clear();
    foot_references.clear();
    swing_tops.clear();
    contact_planes.clear();
    touchdowns.fill(std::nullopt);
    touchdown_boxes.clear();

    config_cost->set_desired_configuration(
      compute_stance_joint_configuration(base_height,
                                         base_pitch,
                                         base_roll,
                                         base_yaw));

    const Mat3 tilt =
      compute_base_rotation_matrix(base_pitch, base_roll, base_yaw);
    const auto current     = get_jump_stage(current_stage);
    const bool landed_jump = current && *current >= get_landing_stage();
    Vec6       base_weight;
    base_weight << P.T_WGT, P.T_WGT, P.Z_WGT, P.R_WGT, P.R_WGT, P.R_WGT;
    for (int idx = 0; idx < P.MPC_H; ++idx)
    {
        const int    k   = current_stage + idx;
        double       x   = poses[idx][0];
        double       y   = poses[idx][1];
        const double yaw = poses[idx][2];

        // Through a forward jump, the base moves ahead of its pose
        const auto j = get_jump_stage(k);
        if (j)
        {
            const double ahead =
              compute_jump_forward_displacement(*j, landed_jump);
            x += ahead * std::cos(yaw);
            y += ahead * std::sin(yaw);
        }

        // Outside of jumps, the base follows the terrain's tilt, keeping
        // its height along the tilted base's up axis
        double height = j ? get_jump_base_height(*j) : get_gait_base_height(k);
        double pitch = 0.0, roll = 0.0;
        if (!j)
        {
            std::tie(pitch, roll) = estimate_terrain_pitch_roll(x, y, yaw);
        }
        height /= std::cos(pitch) * std::cos(roll);
        if (j && jump_ground && *j < get_landing_stage())
        {
            height += *jump_ground;
        }
        else
        {
            height += estimate_terrain_height_under_base(x, y, yaw);
        }
        const Mat3 terrain_rotation =
          rotation_matrix_from_y(-pitch) * rotation_matrix_from_x(roll);
        base_costs[idx]->set_desired_translation(Vec3(x, y, height));
        base_costs[idx]->set_desired_rotation(rotation_matrix_from_z(yaw) *
                                              terrain_rotation * tilt);

        // In the air, the legs hold their configuration rather than
        // following the feet's references. Before takeoff, the base's
        // reference through the flight sets the takeoff speed, but once
        // in the air its path can no longer be steered
        const bool flight   = is_robot_airborne(k);
        const bool airborne = flight && is_robot_airborne(current_stage);
        base_costs[idx]->set_weight(airborne ? Vec6(Vec6::Zero())
                                             : base_weight);
        flight_costs[idx]->set_enabled(flight);
        if (flight)
        {
            flight_costs[idx]->set_desired_configuration(
              get_jump_flight_configuration(k));
        }
        flight_vel_costs[idx]->set_enabled(flight);

        const int  land    = get_landing_stage();
        const bool landing = j && land <= *j && *j < land + jump_land;
        const bool pushing = j && jump_ground && P.JUMP_CROUCH_STAGES <= *j &&
                             *j < get_takeoff_stage();
        const Vec3   foot_weight(1.0,
                               1.0,
                               pushing ? P.FORWARD_JUMP_FOOT_WGT : 1.0);
        const double max_force = landing ? jump_land_force : P.MAX_FOOT_FORCE;

        for (int n = 0; n < NFEET; ++n)
        {
            const auto [ref_pos, swinging] = get_foot_reference(n, k);
            Vec3       foot_pos            = ref_pos;
            FootFuncs &funcs               = foot_funcs[idx][n];
            funcs.contact->set_max_normal_force(max_force);

            // Swinging feet track their swing trajectory, while stance
            // feet stay in contact. The contact constraint only bounds
            // the foot's force, so the tracking cost and the velocity
            // bound keep stance feet in place
            funcs.contact->set_enabled(!swinging);
            if (!swinging)
            {
                funcs.contact->set_terrain(
                  fit_terrain_plane_at_foothold(foot_pos));
            }
            if (funcs.vel_bound)
            {
                funcs.vel_bound->set_enabled(!swinging);
            }
            funcs.foot_cost->set_enabled(!flight);
            if (pushing && !swinging)
            {
                foot_pos[2] = foot_heights[n];
            }
            funcs.foot_cost->set_desired_translation(foot_pos);

            // Outside of jumps, the foot's height is taken relative to
            // the contact plane of its next foothold, which shares the
            // weight on it with the foot's own height by the share it
            // follows the plane. Wherever the plan puts a stance foot,
            // its height is then on the plane. On a horizontal plane the
            // two costs add up to the foot's own height cost alone
            std::optional<NextFoothold> next_foothold;
            if (!j)
            {
                next_foothold = get_next_foothold(n, k);
            }
            double share = 0.0;
            if (next_foothold)
            {
                share = next_foothold->share;
                auto plane =
                  fit_terrain_plane_at_foothold(next_foothold->foothold);
                funcs.plane_cost->set_terrain(plane);
                funcs.plane_cost->set_desired_height(
                  foot_pos[2] - plane->at(foot_pos[0], foot_pos[1]).height);
                funcs.plane_cost->set_weight(std::sqrt(share) *
                                             P.FOOT_PLANE_WGT);
            }
            funcs.plane_cost->set_enabled(share > 0.0);
            Vec3 weight  = foot_weight;
            weight[2]   *= std::sqrt(1.0 - share);

            // A foot heading for a touchdown that has yet to happen
            // follows its horizontal position less and less through the
            // swing, and is left free in the planned stance after it
            std::optional<std::pair<Vec3, int>> free;
            if (next_foothold)
            {
                free = get_free_touchdown(next_foothold->foothold,
                                          next_foothold->period);
            }
            if (free)
            {
                weight.head<2>() *=
                  swinging
                    ? std::sqrt(1.0 -
                                share *
                                  (1.0 - std::pow(P.FREE_FOOTHOLD_XY_WGT, 2)))
                    : 0.0;
            }
            funcs.foot_cost->set_weight(weight);

            // With its position left free, a stance foot stays where it
            // touches down, inside the box around its planned foothold,
            // while its height may still settle
            const bool held_foot = free && !swinging;
            if (funcs.vel_bound &&
                held_foot != held_vel_bounds.count({ n, idx }))
            {
                const Vec3 &tol = held_foot ? held_vel_tol : stance_vel_tol;
                funcs.vel_bound->set_lower_bound(-tol);
                funcs.vel_bound->set_upper_bound(tol);
                if (held_foot)
                {
                    held_vel_bounds.insert({ n, idx });
                }
                else
                {
                    held_vel_bounds.erase({ n, idx });
                }
            }
            if (funcs.box)
            {
                funcs.box->set_enabled(held_foot);
                if (held_foot)
                {
                    place_touchdown_box(*funcs.box,
                                        n,
                                        free->first,
                                        free->second);
                    if (!touchdowns[n])
                    {
                        touchdowns[n] = free->second;
                    }
                }
            }
        }
    }
}

}
}
}
