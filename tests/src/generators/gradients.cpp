#include "generators/gradients.hpp"

namespace ssqp
{
namespace tests
{
namespace generators
{
void setup_model(std::shared_ptr<model::Model> &model)
{
    model::Dimensions dims = model->dims();
    for (uint k = 0; k <= dims.horizon; ++k)
    {
        model->addCost<
          model::stagewise::predefined::costs::SquaredJointVelocityCost>(
          k,
          *model.get(),
          1.0);
    }
}

void add_forces_to_model(std::shared_ptr<model::Model> &model,
                         std::mt19937                  &rng)
{
    const std::vector<std::string> ordered_body_frames =
      model->orderedBodyFrames();

    std::uniform_int_distribution<std::mt19937::result_type> dist_f(
      1,
      ordered_body_frames.size());

    uint total_forces = dist_f(rng);

    for (uint f = 0; f < total_forces; ++f)
    {
        model->addForce(0, ordered_body_frames[dist_f(rng) - 1]);
    }
}

void set_model_unactuated_joints(std::shared_ptr<model::Model> &model,
                                 std::mt19937                  &rng)
{
    std::uniform_int_distribution<std::mt19937::result_type> dist_bin(0, 1);

    const std::vector<std::string> ordered_actuated_joints =
      model->orderedActuatedJoints();

    std::vector<uint> actuated_joints;

    for (uint i = 0; i < ordered_actuated_joints.size(); ++i)
    {
        if (dist_bin(rng))
        {
            actuated_joints.push_back(i);
        }
    }

    model->setActuatedJoints(actuated_joints);
}

std::shared_ptr<Test> generate_dynamics_gradient_test(
  const std::string &urdf_path, const bool floating_base,
  const model::SolverMode &sm, const model::IntegrationScheme &is,
  const bool forces, const bool unactuated_joints, const uint seed)
{
    std::mt19937 rng(seed);

    model::Model::Structure model_structure;
    model_structure.urdf_path   = urdf_path;
    model_structure.free_flyer  = floating_base;
    model_structure.solver_mode = sm;
    model_structure.integration = is;

    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    setup_model(model);

    if (forces)
    {
        add_forces_to_model(model, rng);
    }

    if (unactuated_joints)
    {
        set_model_unactuated_joints(model, rng);
    }

    model->finalize();

    std::stringstream test_name_ss;

    switch (sm)
    {
    default:
    case model::SolverMode::Kinematics:
        test_name_ss << "Kin";
        break;
    case model::SolverMode::ForwardDynamics:
        test_name_ss << "Fwdyn";
        break;
    case model::SolverMode::InverseDynamics:
        test_name_ss << "Invdyn";
        break;
    case model::SolverMode::ReducedInverseDynamics:
        test_name_ss << "ReducedInvdyn";
        break;
    }

    {
        switch (is)
        {
        default:
        case model::IntegrationScheme::SemiImplicitEuler:
            test_name_ss << "SemiImplicitEuler";
            break;
        case model::IntegrationScheme::ExplicitEuler:
            test_name_ss << "ExplicitEuler";
            break;
        }
    }

    if (floating_base)
    {
        test_name_ss << "FloatingBase";
    }

    if (forces)
    {
        test_name_ss << "WithForces";
    }

    if (unactuated_joints)
    {
        test_name_ss << "WithUnactuatedJoints";
    }

    std::filesystem::path p(urdf_path);
    test_name_ss << "_" << p.stem().string() << "_";

    test_name_ss << "DynamicsGradTest";

    return std::make_shared<FDGradDynamics>(test_name_ss.str(),
                                            model,
                                            0,
                                            100,
                                            1e-4);
}

std::shared_ptr<Test> generate_innate_constraint_gradient_test(
  const std::string &urdf_path, const bool floating_base,
  const model::SolverMode &sm, const bool forces, const bool unactuated_joints,
  const uint seed)
{
    std::mt19937 rng(seed);

    model::Model::Structure model_structure;
    model_structure.urdf_path   = urdf_path;
    model_structure.free_flyer  = floating_base;
    model_structure.solver_mode = sm;

    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    setup_model(model);

    if (forces)
    {
        add_forces_to_model(model, rng);
    }

    if (unactuated_joints)
    {
        set_model_unactuated_joints(model, rng);
    }

    model->finalize();

    std::stringstream test_name_ss;

    switch (sm)
    {
    case model::SolverMode::Kinematics:
        test_name_ss << "Kin";
        break;
    default:
    case model::SolverMode::ForwardDynamics:
        test_name_ss << "Fwdyn";
        break;
    case model::SolverMode::InverseDynamics:
        test_name_ss << "Invdyn";
        break;
    case model::SolverMode::ReducedInverseDynamics:
        test_name_ss << "ReducedInvdyn";
        break;
    }

    if (floating_base)
    {
        test_name_ss << "FloatingBase";
    }

    if (forces)
    {
        test_name_ss << "WithForces";
    }

    if (unactuated_joints)
    {
        test_name_ss << "WithUnactuatedJoints";
    }

    std::filesystem::path p(urdf_path);
    test_name_ss << "_" << p.stem().string() << "_";

    test_name_ss << "InnateConstraintGradTest";

    return std::make_shared<FDGradConstraints>(test_name_ss.str(),
                                               model,
                                               0,
                                               100,
                                               1e-4);
}

std::shared_ptr<Test> generate_reconfigured_actuated_joints_dynamics_grad_test(
  const std::string &urdf_path, const bool floating_base, const uint seed)
{
    std::mt19937 rng(seed);

    model::Model::Structure model_structure;
    model_structure.urdf_path   = urdf_path;
    model_structure.free_flyer  = floating_base;
    model_structure.solver_mode = model::SolverMode::ReducedInverseDynamics;

    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    // Reconfigure twice: only the final selection should determine the
    // actuated/unactuated split used once the model is finalized.
    set_model_unactuated_joints(model, rng);
    set_model_unactuated_joints(model, rng);

    setup_model(model);
    model->finalize();

    std::filesystem::path p(urdf_path);
    std::stringstream     test_name_ss;
    test_name_ss << "ReconfiguredActuatedJoints_" << p.stem().string()
                 << "_DynamicsGradTest";

    return std::make_shared<FDGradDynamics>(test_name_ss.str(), model, 0);
}

std::shared_ptr<Test> get_joint_angle_constraint_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path = "examples/assets/urdf/panda/panda.urdf";
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::JointAngleConstraint>(
      0,
      *model.get(),
      VecX::Zero(9),
      VecX::Zero(9));

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>("JointAngleConstraintGradTest",
                                          model,
                                          0);

    return constraints_test;
}

std::shared_ptr<Test> get_joint_velocity_constraint_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path = "examples/assets/urdf/panda/panda.urdf";
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::JointVelocityConstraint>(
      0,
      *model.get(),
      VecX::Zero(9),
      VecX::Zero(9));

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>("JointVelocityConstraintGradTest",
                                          model,
                                          0);

    return constraints_test;
}
std::shared_ptr<Test> get_joint_control_constraint_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path = "examples/assets/urdf/panda/panda.urdf";
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::JointControlConstraint>(
      0,
      *model.get(),
      VecX::Zero(9),
      VecX::Zero(9));

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>("JointControlConstraintGradTest",
                                          model,
                                          0);

    return constraints_test;
}

std::shared_ptr<Test> get_floating_base_position_bound_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FloatingBaseTranslationBound>(
      0,
      *model.get(),
      Vec3::Zero(),
      Vec3::Zero());

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>(
        "FloatingBaseTranslationBoundGradTest",
        model,
        0);

    return constraints_test;
}

std::shared_ptr<Test> get_floating_base_rotation_bound_grad_test()

{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FloatingBaseRotationBound>(
      0,
      *model.get(),
      MatX::Identity(3, 3),
      Vec3::Zero(),
      Vec3::Zero());

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>("FloatingBaseRotationBoundGradTest",
                                          model,
                                          0,
                                          100,
                                          1e-5);

    return constraints_test;
}

std::shared_ptr<Test> get_floating_base_pose_bound_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FloatingBasePoseBound>(
      0,
      *model.get(),
      Vec3::Zero(),
      MatX::Identity(3, 3),
      Vec6::Zero(),
      Vec6::Zero());

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>("FloatingBasePoseBoundGradTest",
                                          model,
                                          0,
                                          100,
                                          1e-5);

    return constraints_test;
}

std::shared_ptr<Test> get_floating_base_linear_velocity_bound_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<model::stagewise::predefined::constraints::
                            FloatingBaseLinearVelocityBound>(0,
                                                             *model.get(),
                                                             Vec3::Zero(),
                                                             Vec3::Zero());

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>(
        "FloatingBaseLinearVelocityBoundGradTest",
        model,
        0);

    return constraints_test;
}

std::shared_ptr<Test> get_floating_base_angular_velocity_bound_grad_test()
{
    {
        model::Model::Structure model_structure;
        model_structure.ignore_innate_constraints = true;
        model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
        model_structure.free_flyer = true;
        std::shared_ptr<model::Model> model =
          std::make_shared<model::Model>(2, 0.01, model_structure);
        setup_model(model);

        model->addConstraints<model::stagewise::predefined::constraints::
                                FloatingBaseAngularVelocityBound>(0,
                                                                  *model.get(),
                                                                  Vec3::Zero(),
                                                                  Vec3::Zero());

        model->finalize();

        std::shared_ptr<FDGradConstraints> constraints_test =
          std::make_shared<FDGradConstraints>(
            "FloatingBaseAngularVelocityBoundGradTest",
            model,
            0);

        return constraints_test;
    }
}

std::shared_ptr<Test> get_frame_translation_bound_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FrameTranslationBound>(
      0,
      *model.get(),
      "trunk",
      Vec3::Zero(),
      Vec3::Zero());

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>("FrameTranslationBoundGradTest",
                                          model,
                                          0);

    return constraints_test;
}

std::shared_ptr<Test> get_frame_rotation_bound_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FrameRotationBound>(
      0,
      *model.get(),
      "trunk",
      MatX::Identity(3, 3),
      Vec3::Zero(),
      Vec3::Zero());

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>("FrameRotationBoundGradTest",
                                          model,
                                          0,
                                          100,
                                          1e-5);

    return constraints_test;
}

std::shared_ptr<Test> get_frame_pose_bound_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FramePoseBound>(
      0,
      *model.get(),
      "trunk",
      Vec3::Zero(),
      MatX::Identity(3, 3),
      Vec6::Zero(),
      Vec6::Zero());

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>("FramePoseBoundGradTest",
                                          model,
                                          0,
                                          100,
                                          1e-5);

    return constraints_test;
}

std::shared_ptr<Test> get_frame_linear_velocity_bound_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FrameLinearVelocityBound>(
      0,
      *model.get(),
      "trunk",
      Vec3::Zero(),
      Vec3::Zero(),
      model::stagewise::predefined::ReferenceFrame::Local);

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>("FrameLinearVelocityBoundGradTest",
                                          model,
                                          0);

    return constraints_test;
}

std::shared_ptr<Test> get_frame_angular_velocity_bound_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FrameAngularVelocityBound>(
      0,
      *model.get(),
      "trunk",
      Vec3::Zero(),
      Vec3::Zero());

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>("FrameAngularVelocityBoundGradTest",
                                          model,
                                          0);

    return constraints_test;
}

std::shared_ptr<Test> get_center_of_mass_bound_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::CenterOfMassBound>(
      0,
      *model.get(),
      Vec3::Zero(),
      Vec3::Zero());

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>("CenterOfMassBoundTest", model, 0);

    return constraints_test;
}

std::shared_ptr<Test> get_floating_base_position_bound_fixed_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FloatingBaseTranslationBound>(
      0,
      *model.get(),
      Vec3::Zero(),
      Vec3::Zero(),
      model::stagewise::predefined::ReferenceFrame::normal(Vec3(0.3, -0.2, 1.0),
                                                           0.7),
      Vec3(0.4, -0.1, 0.2));

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>(
        "FloatingBaseTranslationBoundFixedFrameGradTest",
        model,
        0);

    return constraints_test;
}

std::shared_ptr<Test> get_frame_translation_bound_fixed_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FrameTranslationBound>(
      0,
      *model.get(),
      "FL_foot",
      Vec3::Zero(),
      Vec3::Zero(),
      model::stagewise::predefined::ReferenceFrame::normal(Vec3(0.3, -0.2, 1.0),
                                                           0.7),
      Vec3(0.4, -0.1, 0.2));

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>(
        "FrameTranslationBoundFixedFrameGradTest",
        model,
        0);

    return constraints_test;
}

std::shared_ptr<Test> get_frame_linear_velocity_bound_world_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FrameLinearVelocityBound>(
      0,
      *model.get(),
      "FL_foot",
      Vec3::Zero(),
      Vec3::Zero(),
      model::stagewise::predefined::ReferenceFrame::World);

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>(
        "FrameLinearVelocityBoundWorldFrameGradTest",
        model,
        0);

    return constraints_test;
}

std::shared_ptr<Test> get_frame_linear_velocity_bound_fixed_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FrameLinearVelocityBound>(
      0,
      *model.get(),
      "FL_foot",
      Vec3::Zero(),
      Vec3::Zero(),
      model::stagewise::predefined::ReferenceFrame::normal(Vec3(0.3, -0.2, 1.0),
                                                           0.7));

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>(
        "FrameLinearVelocityBoundFixedFrameGradTest",
        model,
        0);

    return constraints_test;
}

std::shared_ptr<Test> get_frame_angular_velocity_bound_world_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FrameAngularVelocityBound>(
      0,
      *model.get(),
      "FL_foot",
      Vec3::Zero(),
      Vec3::Zero(),
      model::stagewise::predefined::ReferenceFrame::World);

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>(
        "FrameAngularVelocityBoundWorldFrameGradTest",
        model,
        0);

    return constraints_test;
}

std::shared_ptr<Test> get_frame_angular_velocity_bound_fixed_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FrameAngularVelocityBound>(
      0,
      *model.get(),
      "FL_foot",
      Vec3::Zero(),
      Vec3::Zero(),
      model::stagewise::predefined::ReferenceFrame::normal(Vec3(0.3, -0.2, 1.0),
                                                           0.7));

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>(
        "FrameAngularVelocityBoundFixedFrameGradTest",
        model,
        0);

    return constraints_test;
}

std::shared_ptr<Test> get_center_of_mass_bound_fixed_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::CenterOfMassBound>(
      0,
      *model.get(),
      Vec3::Zero(),
      Vec3::Zero(),
      model::stagewise::predefined::ReferenceFrame::normal(Vec3(0.3, -0.2, 1.0),
                                                           0.7),
      Vec3(0.4, -0.1, 0.2));

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>("CenterOfMassBoundFixedFrameGradTest",
                                          model,
                                          0);

    return constraints_test;
}

std::shared_ptr<Test>
get_floating_base_linear_velocity_bound_fixed_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<model::stagewise::predefined::constraints::
                            FloatingBaseLinearVelocityBound>(
      0,
      *model.get(),
      Vec3::Zero(),
      Vec3::Zero(),
      model::stagewise::predefined::ReferenceFrame::normal(Vec3(0.3, -0.2, 1.0),
                                                           0.7));

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>(
        "FloatingBaseLinearVelocityBoundFixedFrameGradTest",
        model,
        0);

    return constraints_test;
}

std::shared_ptr<Test>
get_floating_base_angular_velocity_bound_fixed_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<model::stagewise::predefined::constraints::
                            FloatingBaseAngularVelocityBound>(
      0,
      *model.get(),
      Vec3::Zero(),
      Vec3::Zero(),
      model::stagewise::predefined::ReferenceFrame::normal(Vec3(0.3, -0.2, 1.0),
                                                           0.7));

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>(
        "FloatingBaseAngularVelocityBoundFixedFrameGradTest",
        model,
        0);

    return constraints_test;
}

std::shared_ptr<Test> get_frame_translation_bound_local_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FrameTranslationBound>(
      0,
      *model.get(),
      "FL_foot",
      Vec3::Zero(),
      Vec3::Zero(),
      model::stagewise::predefined::ReferenceFrame::Local,
      Vec3(0.4, -0.1, 0.2));

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>(
        "FrameTranslationBoundLocalFrameGradTest",
        model,
        0);

    return constraints_test;
}

std::shared_ptr<Test> get_frame_translation_bound_base_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FrameTranslationBound>(
      0,
      *model.get(),
      "FL_foot",
      Vec3::Zero(),
      Vec3::Zero(),
      model::stagewise::predefined::ReferenceFrame::Base,
      Vec3(0.4, -0.1, 0.2));

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>(
        "FrameTranslationBoundBaseFrameGradTest",
        model,
        0);

    return constraints_test;
}

std::shared_ptr<Test> get_floating_base_position_bound_local_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FloatingBaseTranslationBound>(
      0,
      *model.get(),
      Vec3::Zero(),
      Vec3::Zero(),
      model::stagewise::predefined::ReferenceFrame::Local,
      Vec3(0.4, -0.1, 0.2));

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>(
        "FloatingBaseTranslationBoundLocalFrameGradTest",
        model,
        0);

    return constraints_test;
}

std::shared_ptr<Test> get_frame_linear_velocity_bound_base_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FrameLinearVelocityBound>(
      0,
      *model.get(),
      "FL_foot",
      Vec3::Zero(),
      Vec3::Zero(),
      model::stagewise::predefined::ReferenceFrame::Base);

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>(
        "FrameLinearVelocityBoundBaseFrameGradTest",
        model,
        0);

    return constraints_test;
}

std::shared_ptr<Test> get_frame_angular_velocity_bound_base_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FrameAngularVelocityBound>(
      0,
      *model.get(),
      "FL_foot",
      Vec3::Zero(),
      Vec3::Zero(),
      model::stagewise::predefined::ReferenceFrame::Base);

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>(
        "FrameAngularVelocityBoundBaseFrameGradTest",
        model,
        0);

    return constraints_test;
}

std::shared_ptr<Test> get_center_of_mass_bound_base_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::CenterOfMassBound>(
      0,
      *model.get(),
      Vec3::Zero(),
      Vec3::Zero(),
      model::stagewise::predefined::ReferenceFrame::Base,
      Vec3(0.4, -0.1, 0.2));

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>("CenterOfMassBoundBaseFrameGradTest",
                                          model,
                                          0);

    return constraints_test;
}

std::shared_ptr<Test> get_contact_constraint_grad_test(
  const std::string                              &name,
  const std::shared_ptr<model::terrain::Terrain> &terrain)
{
    model::Model::Structure model_structure;
    model_structure.terrain                   = terrain;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::ContactConstraint>(
      0,
      *model.get(),
      "FL_foot",
      0.6);

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>(name, model, 0);

    return constraints_test;
}

std::shared_ptr<model::terrain::Terrain> get_test_heightmap_terrain()
{
    MatX heights(25, 25);
    for (int i = 0; i < heights.rows(); ++i)
    {
        for (int j = 0; j < heights.cols(); ++j)
        {
            heights(i, j) =
              0.1 * std::sin(0.7 * i) * std::cos(0.5 * j) + 0.02 * i;
        }
    }

    return model::terrain::make_terrain<
      model::terrain::predefined::HeightmapTerrain>(heights, 0.25, -3.0, -3.0);
}

std::shared_ptr<Test> get_frame_terrain_height_bound_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.terrain                   = get_test_heightmap_terrain();
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addConstraints<
      model::stagewise::predefined::constraints::FrameTerrainHeightBound>(
      0,
      *model.get(),
      "FL_foot",
      0.0,
      std::numeric_limits<double>::infinity());

    model->finalize();

    std::shared_ptr<FDGradConstraints> constraints_test =
      std::make_shared<FDGradConstraints>("FrameTerrainHeightBoundGradTest",
                                          model,
                                          0);

    return constraints_test;
}

std::shared_ptr<Test> get_frame_squared_terrain_height_error_cost_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.terrain    = get_test_heightmap_terrain();
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::
                         FrameSquaredTerrainHeightErrorCost>(k,
                                                             *model.get(),
                                                             "FL_foot",
                                                             0.1,
                                                             3.58);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("FrameSquaredTerrainHeightErrorCostGradTest",
                                   model,
                                   0);

    return cost_test;
}

std::shared_ptr<Test>
get_frame_squared_terrain_height_error_cost_own_terrain_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.terrain    = get_test_heightmap_terrain();
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    // A tilted plane of the cost's own, in place of the model's heightmap
    std::shared_ptr<model::terrain::Terrain> plane =
      std::make_shared<model::terrain::predefined::SlopeTerrain>(0.3,
                                                                 -0.2,
                                                                 0.1);
    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        std::shared_ptr<model::stagewise::StageCost> cost =
          model->addCost<model::stagewise::predefined::costs::
                           FrameSquaredTerrainHeightErrorCost>(k,
                                                               *model.get(),
                                                               "FL_foot",
                                                               0.1,
                                                               3.58);
        std::static_pointer_cast<model::stagewise::predefined::costs::
                                   FrameSquaredTerrainHeightErrorCost>(cost)
          ->set_terrain(plane);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      "FrameSquaredTerrainHeightErrorCostOwnTerrainGradTest",
      model,
      0);

    return cost_test;
}

std::shared_ptr<Test> get_squared_joint_angle_cost_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path = "examples/assets/urdf/panda/panda.urdf";
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model
          ->addCost<model::stagewise::predefined::costs::SquaredJointAngleCost>(
            k,
            *model.get(),
            9.94);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("SquaredJointAngleCostGradTest", model, 0);

    return cost_test;
}

std::shared_ptr<Test> get_squared_joint_angle_cost_floating_base_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model
          ->addCost<model::stagewise::predefined::costs::SquaredJointAngleCost>(
            k,
            *model.get(),
            0.58);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("SquaredJointAngleCostFloatingBaseGradTest",
                                   model,
                                   0);

    return cost_test;
}

std::shared_ptr<Test> get_squared_joint_velocity_cost_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path = "examples/assets/urdf/panda/panda.urdf";
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<
          model::stagewise::predefined::costs::SquaredJointVelocityCost>(
          k,
          *model.get(),
          5.72);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("SquaredJointVelocityCostGradTest",
                                   model,
                                   0);

    return cost_test;
}

std::shared_ptr<Test> get_squared_joint_velocity_cost_floating_base_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<
          model::stagewise::predefined::costs::SquaredJointVelocityCost>(
          k,
          *model.get(),
          9.43);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      "SquaredJointVelocityCostFloatingBaseGradTest",
      model,
      0);

    return cost_test;
}

std::shared_ptr<Test> get_squared_control_cost_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k < model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::SquaredControlCost>(
          k,
          *model.get(),
          0.47);
    }

    model
      ->addCost<model::stagewise::predefined::costs::SquaredJointVelocityCost>(
        2,
        *model.get(),
        1.0);

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("SquaredControlCostGradTest", model, 0);

    return cost_test;
}

std::shared_ptr<Test> get_squared_torque_cost_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path   = "examples/assets/urdf/panda/panda.urdf";
    model_structure.free_flyer  = false;
    model_structure.solver_mode = model::SolverMode::InverseDynamics;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k < model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::SquaredTorqueCost>(
          k,
          *model.get(),
          0.74);
    }

    model
      ->addCost<model::stagewise::predefined::costs::SquaredJointVelocityCost>(
        2,
        *model.get(),
        1.0);

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("SquaredTorqueCostGradTest",
                                   model,
                                   0,
                                   100,
                                   1e-5);

    return cost_test;
}

std::shared_ptr<Test> get_squared_torque_cost_reduced_grad_test(const uint seed)
{
    std::mt19937 rng(seed);

    model::Model::Structure model_structure;
    model_structure.urdf_path   = "examples/assets/urdf/panda/panda.urdf";
    model_structure.free_flyer  = false;
    model_structure.solver_mode = model::SolverMode::ReducedInverseDynamics;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    set_model_unactuated_joints(model, rng);

    for (uint k = 0; k < model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::SquaredTorqueCost>(
          k,
          *model.get(),
          0.74);
    }

    model
      ->addCost<model::stagewise::predefined::costs::SquaredJointVelocityCost>(
        2,
        *model.get(),
        1.0);

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("SquaredTorqueCostReducedGradTest",
                                   model,
                                   0,
                                   100,
                                   1e-5);

    return cost_test;
}

std::shared_ptr<Test> get_squared_torque_cost_floating_base_grad_test(
  const uint seed)
{
    std::mt19937 rng(seed);

    model::Model::Structure model_structure;
    model_structure.urdf_path   = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer  = true;
    model_structure.solver_mode = model::SolverMode::InverseDynamics;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    add_forces_to_model(model, rng);

    for (uint k = 0; k < model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::SquaredTorqueCost>(
          k,
          *model.get(),
          0.74);
    }

    model
      ->addCost<model::stagewise::predefined::costs::SquaredJointVelocityCost>(
        2,
        *model.get(),
        1.0);

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("SquaredTorqueCostFloatingBaseGradTest",
                                   model,
                                   0,
                                   100,
                                   1e-4);

    return cost_test;
}

std::shared_ptr<Test> get_squared_torque_cost_reduced_floating_base_grad_test(
  const uint seed)
{
    std::mt19937 rng(seed);

    model::Model::Structure model_structure;
    model_structure.urdf_path   = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer  = true;
    model_structure.solver_mode = model::SolverMode::ReducedInverseDynamics;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    add_forces_to_model(model, rng);
    set_model_unactuated_joints(model, rng);

    for (uint k = 0; k < model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::SquaredTorqueCost>(
          k,
          *model.get(),
          0.74);
    }

    model
      ->addCost<model::stagewise::predefined::costs::SquaredJointVelocityCost>(
        2,
        *model.get(),
        1.0);

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      "SquaredTorqueCostReducedFloatingBaseGradTest",
      model,
      0,
      100,
      1e-4);

    return cost_test;
}

std::shared_ptr<Test> get_squared_torque_cost_forward_grad_test(const uint seed)
{
    std::mt19937 rng(seed);

    model::Model::Structure model_structure;
    model_structure.urdf_path   = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer  = true;
    model_structure.solver_mode = model::SolverMode::ForwardDynamics;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    add_forces_to_model(model, rng);
    set_model_unactuated_joints(model, rng);

    for (uint k = 0; k < model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::SquaredTorqueCost>(
          k,
          *model.get(),
          0.74);
    }

    model
      ->addCost<model::stagewise::predefined::costs::SquaredJointVelocityCost>(
        2,
        *model.get(),
        1.0);

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("SquaredTorqueCostForwardGradTest",
                                   model,
                                   0,
                                   100,
                                   1e-4);

    return cost_test;
}

std::shared_ptr<Test> get_squared_force_cost_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    model->addForce(0, "FL_foot");

    for (uint k = 0; k < model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::SquaredForceCost>(
          k,
          *model.get(),
          9.78);
    }

    model
      ->addCost<model::stagewise::predefined::costs::SquaredJointVelocityCost>(
        2,
        *model.get(),
        1.0);

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("SquaredForceCostGradTest", model, 0);

    return cost_test;
}

// Same as get_squared_force_cost_grad_test, but with a wrench (ForceDim::Wrench)
// instead of a linear force, checking that SquaredForceCost's gradient is
// still correct over the wider (6, not 3) force block
std::shared_ptr<Test> get_squared_wrench_cost_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    model->addWrench(0, "FL_foot");

    for (uint k = 0; k < model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::SquaredForceCost>(
          k,
          *model.get(),
          9.78);
    }

    model
      ->addCost<model::stagewise::predefined::costs::SquaredJointVelocityCost>(
        2,
        *model.get(),
        1.0);

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("SquaredWrenchCostGradTest", model, 0);

    return cost_test;
}

// Checks the dynamics gradient when a wrench (not a linear force) is applied
// at a free-flying body's own base frame, i.e. zero lever arm: any resulting
// angular acceleration must come from the wrench's moment, so this is the
// one case that could not be produced by a ForceDim::Linear force at the
// same frame, isolating the new 6D wrench dynamics path
std::shared_ptr<Test> get_wrench_dynamics_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path =
      "examples/assets/urdf/floating_body/floating_body.urdf";
    model_structure.free_flyer  = true;
    model_structure.solver_mode = model::SolverMode::ForwardDynamics;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    setup_model(model);
    model->addWrench(0, "base_link");
    model->finalize();

    return std::make_shared<FDGradDynamics>("WrenchDynamicsGradTest",
                                            model,
                                            0,
                                            100,
                                            1e-4);
}

namespace
{
// Aerial manipulator with a thrust on each rotor, spinning in alternate
// directions, and a linear force and a wrench on the end effector, so the
// thrusts come after both other kinds of forces in the controls
std::shared_ptr<model::Model> thrust_model(const model::SolverMode sm)
{
    model::Model::Structure model_structure;
    model_structure.urdf_path =
      "examples/assets/urdf/aerial_manipulator/aerial_manipulator.urdf";
    model_structure.free_flyer  = true;
    model_structure.solver_mode = sm;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    setup_model(model);
    model->addForce(0, "end_effector");
    model->addWrench(0, "end_effector");
    for (uint i = 0; i < 4; ++i)
    {
        model->addThrust(0,
                         "rotor_" + std::to_string(i),
                         i % 2 ? 0.0152 : -0.0152);
    }
    model->finalize();

    return model;
}

std::string solver_mode_name(const model::SolverMode sm)
{
    switch (sm)
    {
    case model::SolverMode::ForwardDynamics:
        return "Fwdyn";
    case model::SolverMode::InverseDynamics:
        return "Invdyn";
    case model::SolverMode::ReducedInverseDynamics:
        return "ReducedInvdyn";
    default:
        return "Kin";
    }
}
}

std::shared_ptr<Test> get_thrust_dynamics_grad_test(const model::SolverMode sm)
{
    return std::make_shared<FDGradDynamics>(solver_mode_name(sm) +
                                              "ThrustDynamicsGradTest",
                                            thrust_model(sm),
                                            0,
                                            100,
                                            1e-4);
}

std::shared_ptr<Test> get_thrust_innate_constraint_grad_test(
  const model::SolverMode sm)
{
    return std::make_shared<FDGradConstraints>(
      solver_mode_name(sm) + "ThrustInnateConstraintGradTest",
      thrust_model(sm),
      0,
      100,
      1e-4);
}

std::shared_ptr<Test> get_squared_acceleration_cost_grad_test(
  const model::SolverMode sm, const uint seed)
{
    std::mt19937 rng(seed);

    model::Model::Structure model_structure;
    model_structure.urdf_path   = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer  = true;
    model_structure.solver_mode = sm;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    add_forces_to_model(model, rng);

    // Inverse Dynamics controls every joint's acceleration
    if (sm != model::SolverMode::InverseDynamics)
    {
        set_model_unactuated_joints(model, rng);
    }

    // Random torques give large accelerations, so a small weight keeps the
    // finite differences' roundoff within the tolerance
    for (uint k = 0; k < model->dims().horizon; ++k)
    {
        model->addCost<
          model::stagewise::predefined::costs::SquaredAccelerationCost>(
          k,
          *model.get(),
          0.01);
    }

    model
      ->addCost<model::stagewise::predefined::costs::SquaredJointVelocityCost>(
        2,
        *model.get(),
        1.0);

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      solver_mode_name(sm) + "SquaredAccelerationCostGradTest",
      model,
      0,
      100,
      1e-4);

    return cost_test;
}

// Bounds one of a linear force, a wrench and a thrust on the same stage
std::shared_ptr<Test> get_force_bound_grad_test(const model::ForceDim dim)
{
    model::Model::Structure model_structure;
    model_structure.ignore_innate_constraints = true;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);
    setup_model(model);

    model->addForce(0, "FL_foot");
    model->addWrench(0, "FR_foot");
    model->addThrust(0, "RL_foot", 0.01);

    const std::string frame = dim == model::ForceDim::Linear   ? "FL_foot"
                              : dim == model::ForceDim::Wrench ? "FR_foot"
                                                               : "RL_foot";
    model
      ->addConstraints<model::stagewise::predefined::constraints::ForceBound>(
        0,
        *model.get(),
        frame,
        dim,
        VecX::Constant(dim, -1.0),
        VecX::Constant(dim, 1.0));

    model->finalize();

    return std::make_shared<FDGradConstraints>(
      "ForceBoundDim" + std::to_string(dim) + "GradTest",
      model,
      0);
}

std::shared_ptr<Test> get_squared_configuration_error_cost_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path = "examples/assets/urdf/panda/panda.urdf";
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<
          model::stagewise::predefined::costs::SquaredConfigurationErrorCost>(
          k,
          *model.get(),
          VecX::Zero(9),
          9.17);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("SquaredConfigurationErrorCostGradTest",
                                   model,
                                   0);

    return cost_test;
}

std::shared_ptr<Test>
get_squared_configuration_error_cost_floating_base_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<
          model::stagewise::predefined::costs::SquaredConfigurationErrorCost>(
          k,
          *model.get(),
          VecX::Zero(12),
          3.27);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      "SquaredConfigurationErrorCostFloatingBaseGradTest",
      model,
      0);

    return cost_test;
}

std::shared_ptr<Test>
get_floating_base_squared_translation_error_cost_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::
                         FloatingBaseSquaredTranslationErrorCost>(k,
                                                                  *model.get(),
                                                                  Vec3::Zero(),
                                                                  3.58);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      "FloatingBaseSquaredTranslationErrorCostGradTest",
      model,
      0);

    return cost_test;
}

std::shared_ptr<Test> get_floating_base_squared_rotation_error_cost_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        // Unequal weights, which the gradient has to apply per axis of the
        // error
        model->addCost<model::stagewise::predefined::costs::
                         FloatingBaseSquaredRotationErrorCost>(
          k,
          *model.get(),
          Mat3::Identity(),
          Vec3(3.58, 1.2, 5.1));
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      "FloatingBaseSquaredRotationErrorCostGradTest",
      model,
      0);

    return cost_test;
}

std::shared_ptr<Test> get_floating_base_squared_pose_error_cost_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::
                         FloatingBaseSquaredPoseErrorCost>(k,
                                                           *model.get(),
                                                           Vec3::Zero(),
                                                           Mat3::Identity(),
                                                           3.58);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("FloatingBaseSquaredPoseErrorCostGradTest",
                                   model,
                                   0);

    return cost_test;
}

std::shared_ptr<Test> get_floating_base_squared_velocity_error_cost_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    Vec6 vd(1.0, 1.0, 0.1, 0.5, 0.3, -0.1);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::
                         FloatingBaseSquaredVelocityErrorCost>(k,
                                                               *model.get(),
                                                               vd,
                                                               5.87);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      "FloatingBaseSquaredVelocityErrorCostGradTest",
      model,
      0);

    return cost_test;
}

std::shared_ptr<Test> get_frame_squared_translation_error_cost_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::
                         FrameSquaredTranslationErrorCost>(k,
                                                           *model.get(),
                                                           "trunk",
                                                           Vec3::Zero(),
                                                           3.58);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("FrameSquaredTranslationErrorCostGradTest",
                                   model,
                                   0);

    return cost_test;
}

std::shared_ptr<Test> get_frame_squared_rotation_error_cost_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        // Unequal weights, which the gradient has to apply per axis of the
        // error
        model->addCost<
          model::stagewise::predefined::costs::FrameSquaredRotationErrorCost>(
          k,
          *model.get(),
          "trunk",
          Mat3::Identity(),
          Vec3(6.59, 2.3, 0.8));
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("FrameSquaredRotationErrorCostGradTest",
                                   model,
                                   0);

    return cost_test;
}

std::shared_ptr<Test> get_frame_squared_pose_error_cost_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<
          model::stagewise::predefined::costs::FrameSquaredPoseErrorCost>(
          k,
          *model.get(),
          "root_joint",
          Vec3::Zero(),
          Mat3::Identity(),
          9.41,
          0.86);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("FrameSquaredPoseErrorCostGradTest",
                                   model,
                                   0);

    return cost_test;
}

std::shared_ptr<Test> get_frame_squared_velocity_error_cost_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    Vec6 vd(1.0, 1.0, 0.1, 0.5, 0.3, -0.1);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<
          model::stagewise::predefined::costs::FrameSquaredVelocityErrorCost>(
          k,
          *model.get(),
          "FR_foot",
          vd,
          5.87,
          model::stagewise::predefined::ReferenceFrame::Local);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("FrameSquaredVelocityErrorCostGradTest",
                                   model,
                                   0);

    return cost_test;
}

std::shared_ptr<Test> get_center_of_mass_tracking_cost_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<
          model::stagewise::predefined::costs::CenterOfMassTrackingCost>(
          k,
          *model.get(),
          (Eigen::Vector3d() << 2.1, 3.2, -1.3).finished(),
          4.13);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("CenterOfMassTrackingCostGradTest",
                                   model,
                                   0);

    return cost_test;
}

std::shared_ptr<Test> get_frames_inverse_squared_distance_cost_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/go2/go2.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    std::vector<std::string> frames { "FL_foot",
                                      "FR_foot",
                                      "RL_foot",
                                      "RR_foot" };

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::
                         FramesInverseSquaredDistanceCost>(
          k,
          *model.get(),
          frames,
          5.67,
          (Eigen::Vector3d() << 10.0, 100.0, 0.1).finished());
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("FramesInverseSquaredDistanceCostGradTest",
                                   model,
                                   0,
                                   100,
                                   1e-6);

    return cost_test;
}

std::shared_ptr<Test>
get_floating_base_squared_translation_error_cost_fixed_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::
                         FloatingBaseSquaredTranslationErrorCost>(
          k,
          *model.get(),
          Vec3(0.4, -0.1, 0.2),
          Vec3(1.2, 3.4, 0.7),
          model::stagewise::predefined::ReferenceFrame::normal(
            Vec3(0.3, -0.2, 1.0),
            0.7));
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      "FloatingBaseSquaredTranslationErrorCostFixedFrameGradTest",
      model,
      0);

    return cost_test;
}

std::shared_ptr<Test>
get_frame_squared_translation_error_cost_fixed_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::
                         FrameSquaredTranslationErrorCost>(
          k,
          *model.get(),
          "FL_foot",
          Vec3(0.4, -0.1, 0.2),
          Vec3(1.2, 3.4, 0.7),
          model::stagewise::predefined::ReferenceFrame::normal(
            Vec3(0.3, -0.2, 1.0),
            0.7));
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      "FrameSquaredTranslationErrorCostFixedFrameGradTest",
      model,
      0);

    return cost_test;
}

std::shared_ptr<Test>
get_frame_squared_velocity_error_cost_world_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    Vec6 vd(1.0, 1.0, 0.1, 0.5, 0.3, -0.1);
    Vec6 weight(1.2, 3.4, 0.7, 2.1, 0.5, 1.6);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<
          model::stagewise::predefined::costs::FrameSquaredVelocityErrorCost>(
          k,
          *model.get(),
          "FR_foot",
          vd,
          weight,
          model::stagewise::predefined::ReferenceFrame::World);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      "FrameSquaredVelocityErrorCostWorldFrameGradTest",
      model,
      0);

    return cost_test;
}

std::shared_ptr<Test>
get_frame_squared_velocity_error_cost_fixed_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    Vec6 vd(1.0, 1.0, 0.1, 0.5, 0.3, -0.1);
    Vec6 weight(1.2, 3.4, 0.7, 2.1, 0.5, 1.6);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<
          model::stagewise::predefined::costs::FrameSquaredVelocityErrorCost>(
          k,
          *model.get(),
          "FR_foot",
          vd,
          weight,
          model::stagewise::predefined::ReferenceFrame::normal(
            Vec3(0.3, -0.2, 1.0),
            0.7));
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      "FrameSquaredVelocityErrorCostFixedFrameGradTest",
      model,
      0);

    return cost_test;
}

std::shared_ptr<Test> get_center_of_mass_tracking_cost_fixed_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<
          model::stagewise::predefined::costs::CenterOfMassTrackingCost>(
          k,
          *model.get(),
          Vec3(2.1, 3.2, -1.3),
          Vec3(1.2, 3.4, 0.7),
          model::stagewise::predefined::ReferenceFrame::normal(
            Vec3(0.3, -0.2, 1.0),
            0.7));
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("CenterOfMassTrackingCostFixedFrameGradTest",
                                   model,
                                   0);

    return cost_test;
}

std::shared_ptr<Test>
get_frames_inverse_squared_distance_cost_fixed_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/go2/go2.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    std::vector<std::string> frames { "FL_foot",
                                      "FR_foot",
                                      "RL_foot",
                                      "RR_foot" };

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::
                         FramesInverseSquaredDistanceCost>(
          k,
          *model.get(),
          frames,
          5.67,
          Vec3(10.0, 100.0, 0.1),
          model::stagewise::predefined::ReferenceFrame::normal(
            Vec3(0.3, -0.2, 1.0),
            0.7));
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      "FramesInverseSquaredDistanceCostFixedFrameGradTest",
      model,
      0,
      100,
      1e-6);

    return cost_test;
}

std::shared_ptr<Test>
get_floating_base_squared_velocity_error_cost_fixed_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    Vec6 vd(1.0, 1.0, 0.1, 0.5, 0.3, -0.1);
    Vec6 weight(1.2, 3.4, 0.7, 2.1, 0.5, 1.6);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::
                         FloatingBaseSquaredVelocityErrorCost>(
          k,
          *model.get(),
          vd,
          weight,
          model::stagewise::predefined::ReferenceFrame::normal(
            Vec3(0.3, -0.2, 1.0),
            0.7));
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      "FloatingBaseSquaredVelocityErrorCostFixedFrameGradTest",
      model,
      0);

    return cost_test;
}

std::shared_ptr<Test>
get_frame_squared_translation_error_cost_local_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::
                         FrameSquaredTranslationErrorCost>(
          k,
          *model.get(),
          "FL_foot",
          Vec3(0.4, -0.1, 0.2),
          Vec3(1.2, 3.4, 0.7),
          model::stagewise::predefined::ReferenceFrame::Local);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      "FrameSquaredTranslationErrorCostLocalFrameGradTest",
      model,
      0);

    return cost_test;
}

std::shared_ptr<Test>
get_frame_squared_translation_error_cost_base_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::
                         FrameSquaredTranslationErrorCost>(
          k,
          *model.get(),
          "FL_foot",
          Vec3(0.4, -0.1, 0.2),
          Vec3(1.2, 3.4, 0.7),
          model::stagewise::predefined::ReferenceFrame::Base);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      "FrameSquaredTranslationErrorCostBaseFrameGradTest",
      model,
      0);

    return cost_test;
}

std::shared_ptr<Test>
get_floating_base_squared_translation_error_cost_base_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::
                         FloatingBaseSquaredTranslationErrorCost>(
          k,
          *model.get(),
          Vec3(0.4, -0.1, 0.2),
          Vec3(1.2, 3.4, 0.7),
          model::stagewise::predefined::ReferenceFrame::Base);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      "FloatingBaseSquaredTranslationErrorCostBaseFrameGradTest",
      model,
      0);

    return cost_test;
}

std::shared_ptr<Test>
get_frame_squared_velocity_error_cost_base_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    Vec6 vd(1.0, 1.0, 0.1, 0.5, 0.3, -0.1);
    Vec6 weight(1.2, 3.4, 0.7, 2.1, 0.5, 1.6);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<
          model::stagewise::predefined::costs::FrameSquaredVelocityErrorCost>(
          k,
          *model.get(),
          "FR_foot",
          vd,
          weight,
          model::stagewise::predefined::ReferenceFrame::Base);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      "FrameSquaredVelocityErrorCostBaseFrameGradTest",
      model,
      0);

    return cost_test;
}

std::shared_ptr<Test> get_center_of_mass_tracking_cost_base_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/a1/a1.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<
          model::stagewise::predefined::costs::CenterOfMassTrackingCost>(
          k,
          *model.get(),
          Vec3(2.1, 3.2, -1.3),
          Vec3(1.2, 3.4, 0.7),
          model::stagewise::predefined::ReferenceFrame::Base);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test =
      std::make_shared<FDGradCost>("CenterOfMassTrackingCostBaseFrameGradTest",
                                   model,
                                   0);

    return cost_test;
}

std::shared_ptr<Test>
get_frames_inverse_squared_distance_cost_base_frame_grad_test()
{
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/go2/go2.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(2, 0.01, model_structure);

    std::vector<std::string> frames { "FL_foot",
                                      "FR_foot",
                                      "RL_foot",
                                      "RR_foot" };

    for (uint k = 0; k <= model->dims().horizon; ++k)
    {
        model->addCost<model::stagewise::predefined::costs::
                         FramesInverseSquaredDistanceCost>(
          k,
          *model.get(),
          frames,
          5.67,
          Vec3(10.0, 100.0, 0.1),
          model::stagewise::predefined::ReferenceFrame::Base);
    }

    model->finalize();

    std::shared_ptr<FDGradCost> cost_test = std::make_shared<FDGradCost>(
      "FramesInverseSquaredDistanceCostBaseFrameGradTest",
      model,
      0,
      100,
      1e-6);

    return cost_test;
}

std::shared_ptr<Test> get_lf_grad_test()
{
    const uint              horizon = 40;
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/go2/go2.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(horizon, 0.01, model_structure);

    for (uint k = 0; k < horizon; ++k)
    {
        model->addCost<
          model::stagewise::predefined::costs::SquaredJointVelocityCost>(
          k,
          *model.get(),
          2.98);
        model->addCost<model::stagewise::predefined::costs::SquaredControlCost>(
          k,
          *model.get(),
          7.07);
    }

    model
      ->addCost<model::stagewise::predefined::costs::SquaredJointVelocityCost>(
        horizon,
        *model.get(),
        6.33);

    VecX init_state = VecX::Zero(37);
    init_state[6]   = 1.0;

    model::Model::Config config;
    config.init_states = { init_state };
    model->finalize(config);

    std::shared_ptr<FDGradFullTrajectoryCost> lf_test =
      std::make_shared<FDGradFullTrajectoryCost>("lfGradTest", model);

    return lf_test;
}

std::shared_ptr<Test> get_gammaf_grad_test()
{
    const uint              horizon = 40;
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/go2/go2.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(horizon, 0.01, model_structure);

    for (uint k = 0; k < horizon; ++k)
    {
        model->addCost<
          model::stagewise::predefined::costs::SquaredJointVelocityCost>(
          k,
          *model.get(),
          8.13);
        model->addCost<model::stagewise::predefined::costs::SquaredControlCost>(
          k,
          *model.get(),
          0.66);
    }

    model
      ->addCost<model::stagewise::predefined::costs::SquaredJointVelocityCost>(
        horizon,
        *model.get(),
        8.72);

    VecX init_state = VecX::Zero(37);
    init_state[6]   = 1.0;

    model::Model::Config config;
    config.init_states = { init_state };
    model->finalize(config);

    std::shared_ptr<FDGradFullTrajectoryStageGap> gammaf_test =
      std::make_shared<FDGradFullTrajectoryStageGap>("gammafGradTest",
                                                     model,
                                                     10);

    return gammaf_test;
}

std::shared_ptr<Test> get_cf_grad_test()
{
    const uint              horizon = 40;
    model::Model::Structure model_structure;
    model_structure.urdf_path  = "examples/assets/urdf/go2/go2.urdf";
    model_structure.free_flyer = true;
    std::shared_ptr<model::Model> model =
      std::make_shared<model::Model>(horizon, 0.01, model_structure);

    Vec3 lb(-std::numeric_limits<double>::infinity(), 0.1, -3.2);
    Vec3 ub(5.2, std::numeric_limits<double>::infinity(), -1.0);

    for (uint k = 0; k < horizon; ++k)
    {
        model->addCost<
          model::stagewise::predefined::costs::SquaredJointVelocityCost>(
          k,
          *model.get(),
          8.37);
        model->addCost<model::stagewise::predefined::costs::SquaredControlCost>(
          k,
          *model.get(),
          7.53);

        model->addConstraints<
          model::stagewise::predefined::constraints::FrameTranslationBound>(
          k,
          *model.get(),
          "FL_foot",
          lb,
          ub);
    }

    model
      ->addCost<model::stagewise::predefined::costs::SquaredJointVelocityCost>(
        horizon,
        *model.get(),
        2.16);

    model->addConstraints<
      model::stagewise::predefined::constraints::FrameTranslationBound>(
      horizon,
      *model.get(),
      "FL_foot",
      lb,
      ub);

    VecX init_state = VecX::Zero(37);
    init_state[6]   = 1.0;

    model::Model::Config config;
    config.init_states = { init_state };
    model->finalize(config);

    std::shared_ptr<FDGradFullTrajectoryConstraintViolation> cf_test =
      std::make_shared<FDGradFullTrajectoryConstraintViolation>("cfGradTest",
                                                                model,
                                                                10);

    return cf_test;
}

}
}
}
