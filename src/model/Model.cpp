#include "model/Model.hpp"

#include "model/presets/Presets.hpp"

namespace ssqp
{
namespace model
{
auto to_compile_time(bool b)
{
    using T = std::integral_constant<bool, true>;
    using F = std::integral_constant<bool, false>;
    using V = std::variant<T, F>;
    return b ? V { T {} } : V { F {} };
}

auto to_compile_time(SolverMode sm)
{
    using DMK = std::integral_constant<SolverMode, SolverMode::Kinematics>;
    using DMF = std::integral_constant<SolverMode, SolverMode::ForwardDynamics>;
    using DMI = std::integral_constant<SolverMode, SolverMode::InverseDynamics>;
    using DMRI =
      std::integral_constant<SolverMode, SolverMode::ReducedInverseDynamics>;
    using V = std::variant<DMK, DMF, DMI, DMRI>;

    switch (sm)
    {
    case SolverMode::Kinematics:
        return V { DMK {} };
    case SolverMode::ForwardDynamics:
        return V { DMF {} };
    case SolverMode::InverseDynamics:
        return V { DMI {} };
    case SolverMode::ReducedInverseDynamics:
        return V { DMRI {} };
    default:
        throw std::invalid_argument("Unknown dynamics mode");
    }
}

auto to_compile_time(IntegrationScheme is)
{
    using ISEE  = std::integral_constant<IntegrationScheme,
                                         IntegrationScheme::ExplicitEuler>;
    using ISSIE = std::integral_constant<IntegrationScheme,
                                         IntegrationScheme::SemiImplicitEuler>;
    using V     = std::variant<ISEE, ISSIE>;

    switch (is)
    {
    case IntegrationScheme::ExplicitEuler:
        return V { ISEE {} };
    case IntegrationScheme::SemiImplicitEuler:
        return V { ISSIE {} };
    default:
        throw std::invalid_argument("Unknown integration scheme");
    }
}

Model::Model(uint horizon, double dt, const Model::Structure &structure)
  : _dt(dt)
  , _terrain(structure.terrain == nullptr
               ? terrain::make_terrain<terrain::predefined::FlatTerrain>()
               : structure.terrain)
  , _free_flyer(structure.free_flyer)
  , _costs(horizon + 1)
  , _constraints(horizon + 1)
  , _dynamics(horizon + 1) //H+1 to keep init_states for final stage
  , _stage_forces(horizon + 1)
  , _solver_mode(structure.solver_mode)
  , _integration(structure.integration)
  , _ignore_innate(structure.ignore_innate_constraints)
{
    _dims.horizon     = horizon;
    _lin_dims.horizon = horizon;

    _dims.state      = 0;
    _dims.control    = 0;
    _dims.constraint = 0;

    _lin_dims.state      = 0;
    _lin_dims.control    = 0;
    _lin_dims.constraint = 0;

    _dims.stage_state.resize(horizon + 1);
    _dims.stage_control.resize(horizon);
    _dims.stage_constraint.resize(horizon + 1);

    _lin_dims.stage_state.resize(_lin_dims.horizon + 1);
    _lin_dims.stage_control.resize(_lin_dims.horizon);
    _lin_dims.stage_constraint.resize(_lin_dims.horizon + 1);

    if (structure.from_preset != presets::Preset::None &&
        (!structure.urdf_path.empty() || !structure.mjcf_path.empty() ||
         structure.free_flyer))
    {
        throw std::invalid_argument(
          "Structure::from_preset is mutually exclusive with urdf_path, "
          "mjcf_path and free_flyer");
    }

    _xml = !structure.urdf_path.empty() || !structure.mjcf_path.empty() ||
           structure.from_preset != presets::Preset::None;

    if (_xml)
    {
        _impl = pinocchio_wrapper::makeImpl();

        if (structure.from_preset != presets::Preset::None)
        {
            _free_flyer = presets::freeFlyer(structure.from_preset);
            pinocchio_wrapper::buildModelFromUrdfXML(
              std::string(presets::urdf(structure.from_preset)),
              _impl,
              _free_flyer);
        }
        else if (!structure.urdf_path.empty())
        {
            pinocchio_wrapper::buildModelFromUrdf(structure.urdf_path,
                                                  _impl,
                                                  _free_flyer);
        }
        else
        {
            pinocchio_wrapper::buildModelFromMjcf(structure.mjcf_path,
                                                  _impl,
                                                  _free_flyer);
        }

        // One kinematics and one dynamics cache per stage, next to the default
        // ones
        pinocchio_wrapper::makeStageCaches(_impl, horizon + 1);

        std::tie(_dims.nq, _dims.nv) =
          pinocchio_wrapper::modelDimensions(_impl);
        _dims.nu = _dims.nv;
        if ((_solver_mode == SolverMode::ForwardDynamics ||
             _solver_mode == SolverMode::ReducedInverseDynamics) &&
            _free_flyer)
        {
            _dims.nu -= 6;
        }

        _dims.njoints      = pinocchio_wrapper::getTotalActuatedJoints(_impl);
        _dims.total_joints = pinocchio_wrapper::modelJoints(_impl);

        _bounded_joint_indices = pinocchio_wrapper::modelBoundedJointIndices(
          _impl,
          _bounded_joint_indices_to_config,
          _bounded_joint_indices_to_tangent,
          _free_flyer);

        setActuatedJoints(structure.actuated_joints);
    }
}

Model::Model(uint horizon, double dt, const Config &config) : Model(horizon, dt)
{
    finalize(config);
}

Model::Model(uint horizon, double dt, const Structure &structure,
             const Config &config)
  : Model(horizon, dt, structure)
{
    finalize(config);
}

Model::StageScope::StageScope(const Model &model, const uint k) : _model(model)
{
    if (!_model._impl)
    {
        return;
    }

    _previous = pinocchio_wrapper::activeCacheIndex(_model._impl);
    pinocchio_wrapper::setActiveCacheIndex(_model._impl, k + 1);
}

Model::StageScope::~StageScope()
{
    if (_model._impl)
    {
        pinocchio_wrapper::setActiveCacheIndex(_model._impl, _previous);
    }
}

void Model::finalize(const Config &config)
{
    if (_finalized)
    {
        throw std::runtime_error("Model is already finalized");
    }

    // Add innate constraints if model comes from XML
    if (_xml)
    {
        if (config.custom_lower_position_bounds.size() &&
              config.custom_lower_position_bounds.size() !=
                _bounded_joint_indices.size() ||
            config.custom_upper_position_bounds.size() &&
              config.custom_upper_position_bounds.size() !=
                _bounded_joint_indices.size())
        {
            throw std::runtime_error(
              "Invalid custom position "
              "bound sizes (expected " +
              std::to_string(_bounded_joint_indices.size()) + ")");
        }

        if (config.custom_velocity_bounds.size() &&
            config.custom_velocity_bounds.size() != _dims.njoints)
        {
            throw std::runtime_error("Invalid custom velocity "
                                     "bound size (expected " +
                                     std::to_string(_dims.njoints) + ")");
        }

        if (config.custom_torque_bounds.size() &&
            config.custom_torque_bounds.size() != _actuated_joints.size())
        {
            throw std::runtime_error("Invalid torque bound size "
                                     "(expected " +
                                     std::to_string(_actuated_joints.size()) +
                                     ")");
        }

        if (!_ignore_innate)
        {
            _buildXMLInnateConstraints(config);
        }

        if (_solver_mode == SolverMode::InverseDynamics ||
            _solver_mode == SolverMode::ReducedInverseDynamics)
        {
            _buildXMLIDTorqueConstraints(config);
        }
    }

    // Setup dynamics
    if (!(!_xml ^ config.dynamics.empty()))
    {
        throw std::runtime_error("Expected either an XML description or "
                                 "custom dynamics");
    }

    if (!(config.init_states.empty() || config.init_states.size() == 1 ||
          config.init_states.size() == _dims.horizon + 1))
    {
        throw std::runtime_error("Invalid init_states size");
    }

    if (!(config.init_controls.empty() || config.init_controls.size() == 1 ||
          config.init_controls.size() == _dims.horizon))
    {
        throw std::runtime_error("Invalid init_controls size");
    }

    // Build dynamics from XML
    if (config.dynamics.empty())
    {
        _buildXMLDynamics(config);
    }
    // Use custom dynamics
    else
    {
        if (!(config.dynamics.size() == _dims.horizon + 1))
        {
            throw std::runtime_error("Invalid stage dynamics "
                                     "vector size for custom "
                                     "dynamics");
        }

        std::unordered_set<stagewise::StageDynamics *> dyn_set;
        for (uint k = 0; k <= _dims.horizon; ++k)
        {
            if (dyn_set.find(config.dynamics[k].get()) != dyn_set.end())
            {
                logln_at(LogLevel::Warning,
                         "Warning: "
                         "multiple "
                         "uses of the "
                         "same "
                         "StageDynamic"
                         "s "
                         "object is "
                         "discouraged "
                         "and can "
                         "result in "
                         "undefined "
                         "behavior if "
                         "different "
                         "initial "
                         "states are "
                         "expected "
                         "(e.g. in "
                         "MPC)");
                break;
            }
            dyn_set.emplace(config.dynamics[k].get());
        }

        if (config.init_states.size() == 1)
        {
            for (uint k = 0; k <= _dims.horizon; ++k)
            {
                config.dynamics[k]->set_init_state(config.init_states[0]);
            }
        }
        else if (config.init_states.size() == _dims.horizon + 1)
        {
            for (uint k = 0; k <= _dims.horizon; ++k)
            {
                config.dynamics[k]->set_init_state(config.init_states[k]);
            }
        }

        if (config.init_controls.size() == 1)
        {
            for (uint k = 0; k < _dims.horizon; ++k)
            {
                config.dynamics[k]->set_init_control(config.init_controls[0]);
            }
        }
        else if (config.init_controls.size() == _dims.horizon)
        {
            for (uint k = 0; k < _dims.horizon; ++k)
            {
                config.dynamics[k]->set_init_control(config.init_controls[k]);
            }
        }

        _dynamics = config.dynamics;
        _functions.insert(_functions.end(),
                          config.dynamics.begin(),
                          config.dynamics.end());
    }

    // Setup costs
    if (config.stage_cost == nullptr && !config.costs.empty() &&
        config.costs.size() != _dims.horizon + 1)
    {
        throw std::runtime_error("Costs size mismatch");
    }

    if (!config.constraints.empty() &&
        config.constraints.size() != _dims.horizon + 1)
    {
        throw std::runtime_error("Constraints size mismatch");
    }

    if (config.stage_cost != nullptr)
    {
        for (uint k = 0; k < _dims.horizon; ++k)
        {
            addCost(k, config.stage_cost);
        }
    }

    if (!config.costs.empty())
    {
        for (uint k = 0; k < _dims.horizon; ++k)
        {
            if (config.costs[k] != nullptr)
            {
                addCost(k, config.costs[k]);
            }
        }
    }

    if (config.terminal_cost != nullptr)
    {
        addCost(_dims.horizon, config.terminal_cost);
    }

    // Setup constraints
    if (!config.constraints.empty())
    {
        for (uint k = 0; k < _dims.horizon; ++k)
        {
            if (config.constraints[k] != nullptr)
            {
                addConstraints(k, config.constraints[k]);
            }
        }

        if (config.constraints[_dims.horizon] != nullptr)
        {
            addConstraints(_dims.horizon, config.constraints[_dims.horizon]);
        }
    }

    // Setup stagewise dimension data
    for (uint k = 0; k < _dims.horizon; ++k)
    {
        if (_dynamics[k] == nullptr)
        {
            throw std::runtime_error("Stage " + std::to_string(k) +
                                     " dynamics are undefined");
        }

        if (_costs[k] == nullptr)
        {
            throw std::runtime_error("Stage " + std::to_string(k) +
                                     " costs are undefined");
        }

        _dims.stage_state[k]   = _dynamics[k]->state_size();
        _dims.stage_control[k] = _dynamics[k]->control_size();
        _dims.stage_constraint[k] =
          (_constraints[k] != nullptr) ? _constraints[k]->output_size() : 0;

        _lin_dims.stage_state[k]   = _dynamics[k]->state_diff_size();
        _lin_dims.stage_control[k] = _dims.stage_control[k];
        _lin_dims.stage_constraint[k] =
          (_constraints[k] != nullptr) ? _constraints[k]->constraint_diff_size()
                                       : 0;

        if (k > 0)
        {
            if (_dynamics[k - 1]->output_size() != _dims.stage_state[k])
            {
                throw std::runtime_error("Dynamics "
                                         "function "
                                         "stage " +
                                         std::to_string(k - 1) +
                                         " output "
                                         "and "
                                         "state " +
                                         std::to_string(k) +
                                         " dimension"
                                         " mismatc"
                                         "h");
            }
        }

        _dims.state      += _dims.stage_state[k];
        _dims.control    += _dims.stage_control[k];
        _dims.constraint += _dims.stage_constraint[k];

        _lin_dims.state      += _lin_dims.stage_state[k];
        _lin_dims.control    += _lin_dims.stage_control[k];
        _lin_dims.constraint += _lin_dims.stage_constraint[k];
    }

    if (_dynamics[_dims.horizon] == nullptr)
    {
        throw std::runtime_error("No dynamics for terminal stage passed "
                                 "(required for initial state)");
    }

    if (_costs[_dims.horizon] == nullptr)
    {
        throw std::runtime_error("Terminal stage costs are undefined");
    }

    // Costs and constraints see the forces of their stage
    for (uint k = 0; k <= _dims.horizon; ++k)
    {
        _costs[k]->set_stage_forces(_stage_forces[k]);
    }

    for (uint k = 0; k <= _dims.horizon; ++k)
    {
        if (_constraints[k] != nullptr)
        {
            _constraints[k]->set_stage_forces(_stage_forces[k]);
        }
    }

    _dims.stage_state[_dims.horizon] = _dynamics[_dims.horizon]->state_size();
    _dims.stage_constraint[_dims.horizon] =
      (_constraints[_dims.horizon] != nullptr)
        ? _constraints[_dims.horizon]->output_size()
        : 0;

    _lin_dims.stage_state[_lin_dims.horizon] =
      _dynamics[_dims.horizon]->state_diff_size();
    _lin_dims.stage_constraint[_lin_dims.horizon] =
      (_constraints[_lin_dims.horizon] != nullptr)
        ? _constraints[_lin_dims.horizon]->constraint_diff_size()
        : 0;

    _dims.state      += _dims.stage_state[_dims.horizon];
    _dims.constraint += _dims.stage_constraint[_dims.horizon];

    _lin_dims.state      += _lin_dims.stage_state[_lin_dims.horizon];
    _lin_dims.constraint += _lin_dims.stage_constraint[_lin_dims.horizon];

    _finalized = true;
}

void Model::_buildXMLInnateConstraints(const Config &config)
{
    _StageInnateConstraintsContext ctx;
    ctx.nq              = _dims.nq;
    ctx.nv              = _dims.nv;
    ctx.nu              = _dims.nu;
    ctx.njoints         = _dims.njoints;
    ctx.lower_pos_bound = config.custom_lower_position_bounds;
    ctx.upper_pos_bound = config.custom_upper_position_bounds;
    ctx.vel_bound       = config.custom_velocity_bounds;

    if (config.custom_torque_bounds.size() &&
        _actuated_joints.size() != _dims.nu)
    {
        ctx.tau_bound =
          VecX::Constant(_dims.nu, std::numeric_limits<double>::infinity());

        for (uint j = 0; j < _actuated_joints.size(); ++j)
        {
            ctx.tau_bound[_actuated_joints[j]] = config.custom_torque_bounds[j];
        }
    }
    else
    {
        ctx.tau_bound = config.custom_torque_bounds;
    }

    auto ct_floating_base = to_compile_time(_free_flyer);
    auto ct_true          = to_compile_time(true);
    auto ct_false         = to_compile_time(false);
    auto ct_sm            = to_compile_time(_solver_mode);

    for (uint k = 0; k <= _dims.horizon; ++k)
    {
        ctx.stage_constraints_name =
          "StageInnateConstraints" + std::to_string(k);
        ctx.force_width = _stage_forces[k].width();

        auto ctx_ptr =
          std::make_shared<const _StageInnateConstraintsContext>(ctx);

        std::shared_ptr<stagewise::StageConstraints> innate_constraints =
          std::visit(
            [this, ctx_ptr](auto fb, auto it, auto dm)
            {
                return _makeStageInnateConstraints<fb.value,
                                                   it.value,
                                                   dm.value>(ctx_ptr);
            },
            ct_floating_base,
            k == _dims.horizon ? ct_true : ct_false,
            ct_sm);

        if (_constraints[k] == nullptr)
        {
            _constraints[k] =
              std::make_shared<stagewise::MergedStageConstraints>();
        }

        _constraints[k]->add(innate_constraints);
    }
}

void Model::_buildXMLIDTorqueConstraints(const Config &config)
{
    _StageInnateConstraintsContext ctx;
    ctx.nq                = _dims.nq;
    ctx.nv                = _dims.nv;
    ctx.nu                = _dims.nu;
    ctx.njoints           = _dims.njoints;
    ctx.actuated_joints   = _actuated_joints;
    ctx.unactuated_joints = _unactuated_joints;

    if (config.custom_torque_bounds.size() &&
        _actuated_joints.size() != _dims.nu)
    {
        ctx.tau_bound =
          VecX::Constant(_dims.nu, std::numeric_limits<double>::infinity());

        for (uint j = 0; j < _actuated_joints.size(); ++j)
        {
            ctx.tau_bound[_actuated_joints[j]] = config.custom_torque_bounds[j];
        }
    }
    else
    {
        ctx.tau_bound = config.custom_torque_bounds;
    }

    auto ct_floating_base = to_compile_time(_free_flyer);
    auto ct_true          = to_compile_time(true);
    auto ct_false         = to_compile_time(false);
    auto ct_sm            = to_compile_time(_solver_mode);

    for (uint k = 0; k < _dims.horizon; ++k)
    {
        ctx.stage_constraints_name =
          "StageIDTorqueConstraints" + std::to_string(k);
        ctx.stage_forces = _stage_forces[k];
        ctx.force_width  = _stage_forces[k].width();

        auto ctx_ptr =
          std::make_shared<const _StageInnateConstraintsContext>(ctx);

        std::shared_ptr<stagewise::StageConstraints> innate_constraints =
          std::visit(
            [this, ctx_ptr](auto fb, auto sm, auto wf)
            {
                return _makeStageIDTorqueConstraints<fb.value,
                                                     sm.value,
                                                     wf.value>(ctx_ptr);
            },
            ct_floating_base,
            ct_sm,
            ctx.force_width == 0 ? ct_false : ct_true);

        if (_constraints[k] == nullptr)
        {
            _constraints[k] =
              std::make_shared<stagewise::MergedStageConstraints>();
        }

        _constraints[k]->add(innate_constraints);
    }
}

void Model::_buildXMLDynamics(const Config &config)
{
    uint nv_act = _dims.nv;

    if (_free_flyer)
    {
        nv_act -= 6;
    }

    // Dynamics generation below maps the controls to the joints directly from
    // _actuated_joints (via the stage context)
    if (_actuated_joints.size() != _dims.njoints)
    {
        if (_actuated_joints.size() > nv_act)
        {
            throw std::runtime_error("Invalid actuated_joints "
                                     "passed (size " +
                                     std::to_string(_actuated_joints.size()) +
                                     " > " + std::to_string(nv_act) + ")");
        }

        for (uint i = 0; i < _actuated_joints.size(); ++i)
        {
            if (_actuated_joints[i] >= nv_act)
            {
                throw std::runtime_error("Invalid "
                                         "actuated_"
                                         "joints "
                                         "value (" +
                                         std::to_string(_actuated_joints[i]) +
                                         " >= " + std::to_string(nv_act) + ")");
            }
        }
    }

    VecX init_state;

    if (config.init_states.empty())
    {
        const std::vector<pinocchio_wrapper::JointType> joint_types =
          pinocchio_wrapper::getOrderedJointTypes(_impl);

        uint nx;

        if (_solver_mode == SolverMode::Kinematics)
        {
            nx = _dims.nq;
        }
        else
        {
            nx = _dims.nq + _dims.nv;
        }

        init_state.setZero(nx);

        uint offset = 0;
        if (_free_flyer)
        {
            init_state[6] = 1.0;
            offset        = 7;
        }

        for (uint i = 0; i < joint_types.size(); ++i)
        {
            switch (joint_types[i])
            {
            case pinocchio_wrapper::JointType::Revolute:
            case pinocchio_wrapper::JointType::Prismatic:
            default:
                ++offset;
                break;
            case pinocchio_wrapper::JointType::Continuous:
                init_state[offset]  = 1.0;
                offset             += 2;
                break;
            case pinocchio_wrapper::JointType::Spherical:
                init_state[offset + 3]  = 1.0;
                offset                 += 4;
                break;
            case pinocchio_wrapper::JointType::SphericalEuler:
                offset += 3;
                break;
            }
        }
    }
    else if (config.init_states.size() == 1)
    {
        init_state = config.init_states[0];
    }

    _StageDynamicsContext ctx {};
    ctx.nq                = _dims.nq;
    ctx.nv                = _dims.nv;
    ctx.nu                = _dims.nu;
    ctx.actuated_joints   = _actuated_joints;

    auto ct_floating_base = to_compile_time(_free_flyer);
    auto ct_true          = to_compile_time(true);
    auto ct_false         = to_compile_time(false);
    auto ct_sm            = to_compile_time(_solver_mode);
    auto ct_is            = to_compile_time(_integration);

    for (uint k = 0; k < _dynamics.size(); ++k)
    {
        ctx.stage_dynamics_name = "StageDynamics" + std::to_string(k);
        ctx.stage_forces        = _stage_forces[k];
        ctx.force_width         = _stage_forces[k].width();

        ctx.init_state =
          init_state.size() != 0 ? init_state : config.init_states[k];

        ctx.init_control =
          (config.init_controls.size() == 0 || k == _dims.horizon)
            ? VecX::Zero(ctx.nu + ctx.force_width)
            : (config.init_controls.size() == 1 ? config.init_controls[0]
                                                : config.init_controls[k]);

        auto ctx_ptr = std::make_shared<const _StageDynamicsContext>(ctx);

        _dynamics[k] = std::visit(
          [this, ctx_ptr](auto fb, auto wf, auto dm, auto is)
          {
              return _makeStageDynamics<fb.value, wf.value, dm.value, is.value>(
                ctx_ptr);
          },
          ct_floating_base,
          ctx.force_width == 0 ? ct_false : ct_true,
          ct_sm,
          ct_is);
    }
}

bool Model::finalized() const
{
    return _finalized;
}

bool Model::xml() const
{
    return _xml;
}

const uint Model::horizon() const
{
    return _dims.horizon;
}

const Dimensions &Model::dims() const noexcept
{
    return _dims;
}

const Dimensions &Model::linear_dims() const noexcept
{
    return _lin_dims;
}

void Model::updateDimensions()
{
    _dims.constraint     = 0;
    _lin_dims.constraint = 0;

    for (uint k = 0; k < _dims.horizon; ++k)
    {
        _dims.stage_constraint[k] =
          (_constraints[k] != nullptr) ? _constraints[k]->output_size() : 0;
        _lin_dims.stage_constraint[k] =
          (_constraints[k] != nullptr) ? _constraints[k]->constraint_diff_size()
                                       : 0;

        _dims.constraint     += _dims.stage_constraint[k];
        _lin_dims.constraint += _lin_dims.stage_constraint[k];
    }

    _dims.stage_constraint[_dims.horizon] =
      (_constraints[_dims.horizon] != nullptr)
        ? _constraints[_dims.horizon]->output_size()
        : 0;
    _lin_dims.stage_constraint[_lin_dims.horizon] =
      (_constraints[_lin_dims.horizon] != nullptr)
        ? _constraints[_lin_dims.horizon]->constraint_diff_size()
        : 0;

    _dims.constraint     += _dims.stage_constraint[_dims.horizon];
    _lin_dims.constraint += _lin_dims.stage_constraint[_lin_dims.horizon];
}

const CostsContainer &Model::costs() const
{
    return _costs;
}

const DynamicsContainer &Model::dynamics() const
{
    return _dynamics;
}

const ConstraintsContainer &Model::constraints() const
{
    return _constraints;
}

const std::vector<std::shared_ptr<stagewise::Function>> &Model::functions()
  const
{
    return _functions;
}

const std::shared_ptr<terrain::Terrain> Model::terrain() const
{
    return _terrain;
}

void Model::setInitState(const uint k, const VecX &init_state)
{
    if (!_finalized)
    {
        throw std::runtime_error("Cannot set initial state for an unfinalized "
                                 "model");
    }

    if (init_state.size() != _dynamics[k]->state_size())
    {
        throw std::runtime_error("Invalid initial state size for stage " +
                                 std::to_string(k));
    }

    _dynamics[k]->set_init_state(init_state);
}

void Model::setInitControl(const uint k, const VecX &init_control)
{
    if (!_finalized)
    {
        throw std::runtime_error("Cannot set initial controls for unfinalized "
                                 "model");
    }

    if (init_control.size() != _dynamics[k]->control_size())
    {
        throw std::runtime_error("Invalid initial controls size for stage " +
                                 std::to_string(k));
    }

    _dynamics[k]->set_init_control(init_control);
}

void Model::addCost(const uint                                   k,
                    const std::shared_ptr<stagewise::StageCost> &cost)
{
    _functions.push_back(cost);

    if (_costs[k] == nullptr)
    {
        _costs[k] = std::make_shared<stagewise::MergedStageCost>();
    }

    _costs[k]->add(cost);
}

void Model::addRunningCost(const std::shared_ptr<stagewise::StageCost> &cost)
{
    for (uint k = 0; k < _dims.horizon; ++k)
    {
        addCost(k, cost);
    }
}

void Model::addConstraints(
  const uint k, const std::shared_ptr<stagewise::StageConstraints> &constraints)
{
    // The constraints find the forces they refer to once they see the stage
    // forces, so the ones they ask for only need adding
    for (uint i = 0; i < constraints->required_forces(); ++i)
    {
        _addForce(k, constraints->force_frame(i), constraints->force_dim(i));
    }

    _functions.push_back(constraints);

    if (_constraints[k] == nullptr)
    {
        _constraints[k] = std::make_shared<stagewise::MergedStageConstraints>();
    }

    _constraints[k]->add(constraints);
}

std::shared_ptr<Force> Model::_addForce(const uint k, const std::string &frame,
                                        const ForceDim dim)
{
    if (_finalized)
    {
        throw std::runtime_error("Cannot add a force to a model that is "
                                 "already finalized");
    }

    std::vector<std::shared_ptr<Force>> &list = _stage_forces[k].list(dim);

    std::shared_ptr<Force> force =
      std::make_shared<Force>(frame, list.size(), dim);
    force->frame_id = pinocchio_wrapper::getFrameId(_impl, frame);

    list.push_back(force);
    return list.back();
}

std::shared_ptr<Force> Model::addForce(const uint k, const std::string &frame)
{
    return _addForce(k, frame, ForceDim::Linear);
}

std::shared_ptr<Force> Model::addWrench(const uint k, const std::string &frame)
{
    return _addForce(k, frame, ForceDim::Wrench);
}

std::shared_ptr<Force> Model::addThrust(const uint k, const std::string &frame,
                                        const double torque_coeff)
{
    std::shared_ptr<Force> thrust = _addForce(k, frame, ForceDim::Thrust);
    thrust->torque_coeff          = torque_coeff;
    return thrust;
}

uint Model::nforces(const uint k) const
{
    return _stage_forces[k].forces.size();
}

uint Model::nwrenches(const uint k) const
{
    return _stage_forces[k].wrenches.size();
}

uint Model::nthrusts(const uint k) const
{
    return _stage_forces[k].thrusts.size();
}

const std::vector<std::shared_ptr<Force>> &Model::forces(const uint k) const
{
    return _stage_forces[k].forces;
}

const std::vector<std::shared_ptr<Force>> &Model::wrenches(const uint k) const
{
    return _stage_forces[k].wrenches;
}

const std::vector<std::shared_ptr<Force>> &Model::thrusts(const uint k) const
{
    return _stage_forces[k].thrusts;
}

const StageForces &Model::stageForces(const uint k) const
{
    return _stage_forces[k];
}

std::vector<std::string> Model::orderedForceFrames(const uint k) const
{
    std::vector<std::string> frames;

    for (uint i = 0; i < _stage_forces[k].forces.size(); ++i)
    {
        frames.push_back(_stage_forces[k].forces[i]->frame);
    }

    return frames;
}

std::vector<std::string> Model::orderedWrenchFrames(const uint k) const
{
    std::vector<std::string> frames;

    for (uint i = 0; i < _stage_forces[k].wrenches.size(); ++i)
    {
        frames.push_back(_stage_forces[k].wrenches[i]->frame);
    }

    return frames;
}

std::vector<std::string> Model::orderedThrustFrames(const uint k) const
{
    std::vector<std::string> frames;

    for (uint i = 0; i < _stage_forces[k].thrusts.size(); ++i)
    {
        frames.push_back(_stage_forces[k].thrusts[i]->frame);
    }

    return frames;
}

bool Model::hasFrame(const std::string &frame) const
{
    return pinocchio_wrapper::hasFrame(_impl, frame);
}

uint Model::frameId(const std::string &frame) const
{
    return pinocchio_wrapper::getFrameId(_impl, frame);
}

void Model::printFramesAndJoints() const
{
    pinocchio_wrapper::printFramesAndJoints(_impl);
}

std::vector<std::string> Model::orderedBodyFrames() const
{
    if (_impl == nullptr)
    {
        return {};
    }

    return pinocchio_wrapper::getOrderedBodyFrames(_impl);
}

std::vector<std::string> Model::jointTypes() const
{
    if (_impl == nullptr)
    {
        if (_has_custom_properties)
        {
            return _custom_properties.joint_types;
        }
        return {};
    }

    std::vector<pinocchio_wrapper::JointType> types =
      pinocchio_wrapper::getOrderedJointTypes(_impl);
    std::vector<std::string> types_str(types.size());

    for (uint i = 0; i < types.size(); ++i)
    {
        switch (types[i])
        {
        case pinocchio_wrapper::JointType::Revolute:
            types_str[i] = "revolute";
            break;
        case pinocchio_wrapper::JointType::Continuous:
            types_str[i] = "continuous";
            break;
        case pinocchio_wrapper::JointType::Prismatic:
            types_str[i] = "prismatic";
            break;
        case pinocchio_wrapper::JointType::Spherical:
            types_str[i] = "spherical";
            break;
        case pinocchio_wrapper::JointType::SphericalEuler:
            types_str[i] = "spherical-euler";
            break;
        default:
        case pinocchio_wrapper::JointType::Unknown:
            types_str[i] = "unknown";
            break;
        }
    }

    return types_str;
}

std::vector<std::string> Model::orderedJoints() const
{
    if (_impl == nullptr)
    {
        if (_has_custom_properties)
        {
            return _custom_properties.ordered_joints;
        }

        return {};
    }

    return pinocchio_wrapper::getOrderedActuatedJoints(_impl);
}

std::vector<std::string> Model::orderedActuatedJoints() const
{
    if (_impl == nullptr)
    {
        return {};
    }

    return pinocchio_wrapper::getOrderedActuatedJoints(_impl, _actuated_joints);
}

void Model::setActuatedJoints(const std::vector<uint> &actuated_joints)
{
    _actuated_joints.clear();
    _unactuated_joints.clear();

    // The controls of these modes hold one entry per actuated joint, so their
    // indices count the joints' tangent entries after the base
    const bool reduced_controls =
      _solver_mode == SolverMode::ForwardDynamics ||
      _solver_mode == SolverMode::ReducedInverseDynamics;
    const uint indices =
      reduced_controls ? _dims.nv - (_free_flyer ? 6 : 0) : _dims.njoints;

    if (actuated_joints.empty())
    {
        for (uint j = 0; j < indices; ++j)
        {
            _actuated_joints.push_back(j);
        }
    }
    else
    {
        for (const uint j : actuated_joints)
        {
            if (j >= _dims.njoints)
            {
                throw std::runtime_error(
                  "Model::setActuatedJoints: Invalid actuated joint index");
            }
        }

        _actuated_joints = actuated_joints;
        std::sort(_actuated_joints.begin(), _actuated_joints.end());
        _actuated_joints.erase(
          std::unique(_actuated_joints.begin(), _actuated_joints.end()),
          _actuated_joints.end());
    }

    if (reduced_controls)
    {
        _dims.nu = _actuated_joints.size();
    }

    std::vector<bool> is_actuated(indices, false);

    for (uint i = 0; i < _actuated_joints.size(); ++i)
    {
        is_actuated[_actuated_joints[i]] = true;
    }

    for (uint j = 0; j < indices; ++j)
    {
        if (!is_actuated[j])
        {
            _unactuated_joints.push_back(j);
        }
    }
}

bool Model::floatingBase() const
{
    return _free_flyer;
}

uint Model::nq() const
{
    return _dims.nq;
}

uint Model::nv() const
{
    return _dims.nv;
}

uint Model::nu() const
{
    return _dims.nu;
}

uint Model::njoints() const
{
    return _dims.njoints;
}

uint Model::total_joints() const
{
    return _dims.total_joints;
}

double Model::dt() const
{
    return _dt;
}

SolverMode Model::solverMode() const
{
    return _solver_mode;
}

const VecX Model::neutralPose() const
{
    return pinocchio_wrapper::neutralPose(_impl);
}

const std::pair<Vec3, Mat3> Model::forwardKinematics(
  ConstVecXRef q, const std::string &frame) const
{
    return forwardKinematics(q, pinocchio_wrapper::getFrameId(_impl, frame));
}

const std::pair<Vec3, Mat3> Model::forwardKinematics(ConstVecXRef q,
                                                     const uint frame_id) const
{
    return pinocchio_wrapper::forwardKinematics(_impl, q, frame_id);
}

const Mat4 Model::forwardKinematicsSE3(ConstVecXRef       q,
                                       const std::string &frame) const
{
    return forwardKinematicsSE3(q, pinocchio_wrapper::getFrameId(_impl, frame));
}

const Mat4 Model::forwardKinematicsSE3(ConstVecXRef q,
                                       const uint   frame_id) const
{
    return pinocchio_wrapper::forwardKinematicsSE3(_impl, q, frame_id);
}

const Vec6 Model::frameVelocity(ConstVecXRef q, ConstVecXRef v,
                                const std::string &frame, bool local) const
{
    return frameVelocity(q,
                         v,
                         pinocchio_wrapper::getFrameId(_impl, frame),
                         local);
}

const Vec6 Model::frameVelocity(ConstVecXRef q, ConstVecXRef v,
                                const uint frame_id, bool local) const
{
    pinocchio_wrapper::forwardKinematics(_impl, q, v, frame_id);
    return pinocchio_wrapper::frameVelocity(_impl, frame_id, local);
}

std::pair<MatX, MatX> Model::frameVelocityDerivatives(ConstVecXRef       q,
                                                      ConstVecXRef       v,
                                                      const std::string &frame,
                                                      bool local) const
{
    return frameVelocityDerivatives(q,
                                    v,
                                    pinocchio_wrapper::getFrameId(_impl, frame),
                                    local);
}

std::pair<MatX, MatX> Model::frameVelocityDerivatives(ConstVecXRef q,
                                                      ConstVecXRef v,
                                                      const uint   frame_id,
                                                      bool         local) const
{
    MatX dVdq(6, v.size()), dVdv(6, v.size());

    pinocchio_wrapper::frameVelocityDerivatives(_impl,
                                                q,
                                                v,
                                                frame_id,
                                                dVdq,
                                                dVdv,
                                                local);

    return { dVdq, dVdv };
}

void Model::frameVelocityDerivatives(ConstVecXRef q, ConstVecXRef v,
                                     const std::string &frame, bool local,
                                     MatXRef dVdq, MatXRef dVdv) const
{
    frameVelocityDerivatives(q,
                             v,
                             pinocchio_wrapper::getFrameId(_impl, frame),
                             local,
                             dVdq,
                             dVdv);
}

void Model::frameVelocityDerivatives(ConstVecXRef q, ConstVecXRef v,
                                     const uint frame_id, bool local,
                                     MatXRef dVdq, MatXRef dVdv) const
{
    pinocchio_wrapper::frameVelocityDerivatives(_impl,
                                                q,
                                                v,
                                                frame_id,
                                                dVdq,
                                                dVdv,
                                                local);
}

const VecX Model::forwardDynamics(ConstVecXRef q, ConstVecXRef v,
                                  ConstVecXRef tau) const
{
    VecX ddq(_dims.nv);
    forwardDynamics(q, v, tau, ddq);
    return ddq;
}

const VecX Model::forwardDynamics(
  ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
  const std::unordered_map<std::string, std::vector<Vec3>> &forces) const
{
    VecX ddq(_dims.nv);
    forwardDynamics(q, v, tau, forces, ddq);
    return ddq;
}

const VecX Model::forwardDynamics(ConstVecXRef q, ConstVecXRef v,
                                  ConstVecXRef             tau,
                                  const std::vector<Vec6> &joint_forces) const
{
    VecX ddq(_dims.nv);
    forwardDynamics(q, v, tau, joint_forces, ddq);
    return ddq;
}

void Model::forwardDynamics(ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
                            VecXRef ddq) const
{
    pinocchio_wrapper::aba(_impl, q, v, tau, ddq);
}

void Model::forwardDynamics(
  ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
  const std::unordered_map<std::string, std::vector<Vec3>> &forces,
  VecXRef                                                   ddq) const
{
    std::vector<Vec6> joint_forces(_dims.total_joints, Vec6::Zero());

    for (const std::pair<std::string, std::vector<Vec3>> &pair : forces)
    {
        for (uint i = 0; i < pair.second.size(); ++i)
        {
            Vec3 f = pair.second[i];
            uint joint_id;

            Vec6 F = framejMfAct(_impl, pair.first, f, joint_id);
            joint_forces[joint_id] += F;
        }
    }

    pinocchio_wrapper::aba(_impl, q, v, tau, joint_forces, ddq);
}

void Model::forwardDynamics(ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
                            const std::vector<Vec6> &joint_forces,
                            VecXRef                  ddq) const
{
    pinocchio_wrapper::aba(_impl, q, v, tau, joint_forces, ddq);
}

const VecX Model::inverseDynamics(ConstVecXRef q, ConstVecXRef v,
                                  ConstVecXRef a) const
{
    VecX tau(_dims.nv);
    inverseDynamics(q, v, a, tau);
    return tau;
}

const VecX Model::inverseDynamics(
  ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
  const std::unordered_map<std::string, std::vector<Vec3>> &forces) const
{
    VecX tau(_dims.nv);
    inverseDynamics(q, v, a, forces, tau);
    return tau;
}

const VecX Model::inverseDynamics(ConstVecXRef q, ConstVecXRef v,
                                  ConstVecXRef             a,
                                  const std::vector<Vec6> &joint_forces) const
{
    VecX tau(_dims.nv);
    inverseDynamics(q, v, a, joint_forces, tau);
    return tau;
}

void Model::inverseDynamics(ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
                            VecXRef tau) const
{
    pinocchio_wrapper::rnea(_impl, q, v, a, tau);
}

void Model::inverseDynamics(
  ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
  const std::unordered_map<std::string, std::vector<Vec3>> &forces,
  VecXRef                                                   tau) const
{
    std::vector<Vec6> joint_forces(_dims.total_joints, Vec6::Zero());

    for (const std::pair<std::string, std::vector<Vec3>> &pair : forces)
    {
        for (uint i = 0; i < pair.second.size(); ++i)
        {
            Vec3 f = pair.second[i];
            uint joint_id;

            Vec6 F = framejMfAct(_impl, pair.first, f, joint_id);
            joint_forces[joint_id] += F;
        }
    }

    pinocchio_wrapper::rnea(_impl, q, v, a, joint_forces, tau);
}

void Model::inverseDynamics(ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
                            const std::vector<Vec6> &joint_forces,
                            VecXRef                  tau) const
{
    pinocchio_wrapper::rnea(_impl, q, v, a, joint_forces, tau);
}

const void Model::inverseDynamicsDerivatives(
  const Eigen::VectorXd &q, const Eigen::VectorXd &v, const Eigen::VectorXd &a,
  Eigen::MatrixXd &rnea_partial_dq, Eigen::MatrixXd &rnea_partial_dv,
  Eigen::MatrixXd &rnea_partial_da) const
{
    pinocchio_wrapper::computeRNEADerivatives(_impl,
                                              q,
                                              v,
                                              a,
                                              rnea_partial_dq,
                                              rnea_partial_dv,
                                              rnea_partial_da);
}

const void Model::inverseDynamicsDerivatives(
  const Eigen::VectorXd &q, const Eigen::VectorXd &v, const Eigen::VectorXd &a,
  const std::vector<Eigen::Vector<double, 6>> &fext,
  Eigen::MatrixXd &rnea_partial_dq, Eigen::MatrixXd &rnea_partial_dv,
  Eigen::MatrixXd &rnea_partial_da) const
{
    pinocchio_wrapper::computeRNEADerivatives(_impl,
                                              q,
                                              v,
                                              a,
                                              fext,
                                              rnea_partial_dq,
                                              rnea_partial_dv,
                                              rnea_partial_da);
}

const MatX Model::frameJacobian(ConstVecXRef q, const std::string &frame,
                                bool local) const
{
    return frameJacobian(q, pinocchio_wrapper::getFrameId(_impl, frame), local);
}

const MatX Model::frameJacobian(ConstVecXRef q, const uint frame_id,
                                bool local) const
{
    MatX J6 = MatX::Zero(6, _dims.nv);
    frameJacobian(q, frame_id, local, J6);

    return J6;
}

void Model::frameJacobian(ConstVecXRef q, const std::string &frame, bool local,
                          MatXRef J) const
{
    frameJacobian(q, pinocchio_wrapper::getFrameId(_impl, frame), local, J);
}

void Model::frameJacobian(ConstVecXRef q, const uint frame_id, bool local,
                          MatXRef J) const
{
    // getFrameJacobian relies on J starting fully zeroed
    set_zero(J);
    pinocchio_wrapper::frameJacobian(_impl, q, frame_id, J, local);
}

const MatX Model::frameJacobian(const std::string &frame, bool local) const
{
    return frameJacobian(pinocchio_wrapper::getFrameId(_impl, frame), local);
}

const MatX Model::frameJacobian(const uint frame_id, bool local) const
{
    MatX J6 = MatX::Zero(6, _dims.nv);
    frameJacobian(frame_id, local, J6);

    return J6;
}

void Model::frameJacobian(const std::string &frame, bool local, MatXRef J) const
{
    frameJacobian(pinocchio_wrapper::getFrameId(_impl, frame), local, J);
}

void Model::frameJacobian(const uint frame_id, bool local, MatXRef J) const
{
    // getFrameJacobian relies on J starting fully zeroed
    set_zero(J);
    pinocchio_wrapper::frameJacobian(_impl, frame_id, J, local);
}

const Vec3 Model::centerOfMass(ConstVecXRef q) const
{
    return pinocchio_wrapper::centerOfMass(_impl, q);
}

const MatX Model::jacobianCenterOfMass(ConstVecXRef q) const
{
    return pinocchio_wrapper::jacobianCenterOfMass(_impl, q);
}

void Model::jacobianCenterOfMass(ConstVecXRef q, MatXRef J) const
{
    pinocchio_wrapper::jacobianCenterOfMass(_impl, q, J);
}

const VecX Model::getAllDynamicParameters() const
{
    return pinocchio_wrapper::getAllDynamicParameters(_impl);
}

void Model::setAllDynamicParameters(const VecX &parameters)
{
    pinocchio_wrapper::setAllDynamicParameters(_impl, parameters);
}

const MatX Model::getJointTorqueRegressor(ConstVecXRef q, ConstVecXRef v,
                                          ConstVecXRef a) const
{
    return pinocchio_wrapper::computeJointTorqueRegressor(_impl, q, v, a);
}

VecX Model::difference(ConstVecXRef q0, ConstVecXRef q1) const
{
    VecX out(_xml ? _dims.nv : q0.size());
    difference(q0, q1, out);
    return out;
}

void Model::difference(ConstVecXRef q0, ConstVecXRef q1, VecXRef out) const
{
    if (_xml)
    {
        pinocchio_wrapper::difference(_impl, q1, q0, out);
        return;
    }

    out = q0 - q1;
}

void Model::integrate(ConstVecXRef q, ConstVecXRef v, VecXRef out) const
{
    if (_xml)
    {
        pinocchio_wrapper::integrate(_impl, q, v, out);
        return;
    }

    out = q + v;
}

void Model::dDifference(ConstVecXRef q0, ConstVecXRef q1, MatX &J,
                        const uint arg_pos) const
{
    if (_xml)
    {
        pinocchio_wrapper::dDifference(_impl, q1, q0, J, !arg_pos);
        return;
    }

    J.diagonal().setConstant(arg_pos == 0 ? 1.0 : -1.0);
}

void Model::integrateCoeffWiseJacobian(ConstVecXRef q, MatX &J) const
{
    if (_xml)
    {
        pinocchio_wrapper::integrateCoeffWiseJacobian(_impl, q, J);
        return;
    }

    J.setIdentity();
}

MatX Model::getMatrixActuatedPart(const MatX &M) const
{
    MatX M_act(_dims.nu, _dims.nu);
    getMatrixActuatedPart(M, M_act);

    return M_act;
}

void Model::getMatrixActuatedPart(const MatX &M, MatXRef out) const
{
    assert(M.rows() == _dims.nv && M.cols() == _dims.nv &&
           "Model::getMatrixActuatedPart: Incorrect matrix size passed");

    if (_dims.nu == _dims.nv)
    {
        out = M;
        return;
    }

    uint offset = _free_flyer ? 6 : 0;

    for (uint i = 0; i < _dims.nu; ++i)
    {
        for (uint j = 0; j < _dims.nu; ++j)
        {
            out(i, j) =
              M(offset + _actuated_joints[i], offset + _actuated_joints[j]);
        }
    }
}

VecX Model::getFullAccelerationVector(ConstVecXRef x, ConstVecXRef u,
                                      const StageForces &stage_forces) const
{
    VecX a(_dims.nv);
    getFullAccelerationVector(x, u, a, stage_forces);
    return a;
}

void Model::getFullAccelerationVector(ConstVecXRef x, ConstVecXRef u, VecXRef a,
                                      const StageForces &stage_forces) const
{
    assert(_solver_mode != SolverMode::Kinematics &&
           "There is no acceleration in Kinematics mode");

    auto ct_floating_base = to_compile_time(_free_flyer);
    auto ct_with_forces   = to_compile_time(!stage_forces.empty());

    switch (_solver_mode)
    {
    case SolverMode::ForwardDynamics:
        std::visit(
          [this, &x, &u, &a, &stage_forces](auto fb, auto wf)
          {
              DynamicsCache &cache = _dynamicsCache(x, u, stage_forces);
              _ensureAcceleration<fb.value,
                                  wf.value,
                                  SolverMode::ForwardDynamics>(cache);

              a = cache.ddq;
          },
          ct_floating_base,
          ct_with_forces);
        return;
    default:
    case SolverMode::InverseDynamics:
        a = u.head(_dims.nv);
        return;
    case SolverMode::ReducedInverseDynamics:
        std::visit(
          [this, &x, &u, &a, &stage_forces](auto fb, auto wf)
          {
              DynamicsCache &cache = _dynamicsCache(x, u, stage_forces);
              _ensureAcceleration<fb.value,
                                  wf.value,
                                  SolverMode::ReducedInverseDynamics>(cache);

              a = cache.ddq;
          },
          ct_floating_base,
          ct_with_forces);
    }
}

void Model::getFullAccelerationVectorDerivatives(
  ConstVecXRef x, ConstVecXRef u, MatX &da_dx, MatX &da_du,
  const StageForces &stage_forces) const
{
    assert(_solver_mode != SolverMode::Kinematics &&
           "There is no acceleration in Kinematics mode");

    da_dx.resize(_dims.nv, 2 * _dims.nv);
    da_du.resize(_dims.nv, u.size());

    std::visit(
      [this, &x, &u, &stage_forces, &da_dx, &da_du](auto fb, auto sm, auto wf)
      {
          _getFullAccelerationVectorDerivatives<fb.value, wf.value, sm.value>(
            x,
            u,
            stage_forces,
            da_dx,
            da_du);
      },
      to_compile_time(_free_flyer),
      to_compile_time(_solver_mode),
      to_compile_time(!stage_forces.empty()));
}

VecX Model::getActuatedTorqueVector(ConstVecXRef x, ConstVecXRef u,
                                    const StageForces &stage_forces) const
{
    VecX tau(_solver_mode == SolverMode::InverseDynamics ? _dims.nv : _dims.nu);
    getActuatedTorqueVector(x, u, tau, stage_forces);
    return tau;
}

void Model::getActuatedTorqueVector(ConstVecXRef x, ConstVecXRef u, VecXRef tau,
                                    const StageForces &stage_forces) const
{
    assert(_solver_mode != SolverMode::Kinematics &&
           "There is no torque in Kinematics mode");

    // ForwardDynamics: the controls are the actuated torques
    if (_solver_mode == SolverMode::ForwardDynamics)
    {
        tau = u.head(_dims.nu);
        return;
    }

    auto ct_floating_base = to_compile_time(_free_flyer);
    auto ct_with_forces   = to_compile_time(!stage_forces.empty());

    const VecX &full_tau = std::visit(
      [this, &x, &u, &stage_forces](auto fb, auto wf) -> const VecX &
      {
          DynamicsCache &cache = _dynamicsCache(x, u, stage_forces);

          if (_solver_mode == SolverMode::ReducedInverseDynamics)
          {
              _ensureTorque<fb.value,
                            wf.value,
                            SolverMode::ReducedInverseDynamics>(cache);
          }
          else
          {
              _ensureTorque<fb.value, wf.value, SolverMode::InverseDynamics>(
                cache);
          }

          return cache.tau;
      },
      ct_floating_base,
      ct_with_forces);

    // InverseDynamics (non-reduced): every joint is actuated (nu == nv)
    if (_solver_mode != SolverMode::ReducedInverseDynamics)
    {
        tau = full_tau;
        return;
    }

    uint offset = _free_flyer ? 6 : 0;

    for (uint i = 0; i < _dims.nu; ++i)
    {
        tau[i] = full_tau[offset + _actuated_joints[i]];
    }
}

void Model::getActuatedTorqueVectorDerivatives(
  ConstVecXRef x, ConstVecXRef u, MatX &dtau_dx, MatX &dtau_du,
  const StageForces &stage_forces) const
{
    assert(_solver_mode != SolverMode::Kinematics &&
           "There is no torque in Kinematics mode");

    // ForwardDynamics: the controls are the actuated torques
    if (_solver_mode == SolverMode::ForwardDynamics)
    {
        dtau_dx.setZero(_dims.nu, 2 * _dims.nv);
        dtau_du.setZero(_dims.nu, u.size());
        dtau_du.leftCols(_dims.nu).diagonal().setOnes();
        return;
    }

    auto ct_floating_base = to_compile_time(_free_flyer);
    auto ct_with_forces   = to_compile_time(!stage_forces.empty());

    if (_solver_mode == SolverMode::ReducedInverseDynamics)
    {
        std::visit(
          [this, &x, &u, &stage_forces, &dtau_dx, &dtau_du](auto fb, auto wf)
          {
              _getActuatedTorqueVectorReducedDerivatives<fb.value, wf.value>(
                x,
                u,
                stage_forces,
                dtau_dx,
                dtau_du);
          },
          ct_floating_base,
          ct_with_forces);

        return;
    }

    dtau_dx.resize(_dims.nv, 2 * _dims.nv);
    dtau_du.setZero(_dims.nv, u.size());

    std::visit(
      [this, &x, &u, &stage_forces, &dtau_dx, &dtau_du](auto fb, auto wf)
      {
          DynamicsCache &cache = _dynamicsCache(x, u, stage_forces);
          _ensureTorqueDerivatives<fb.value,
                                   wf.value,
                                   SolverMode::InverseDynamics>(cache);

          dtau_dx.leftCols(_dims.nv)  = cache.dtau_dq;
          dtau_dx.rightCols(_dims.nv) = cache.dtau_dv;
          dtau_du.leftCols(_dims.nv)  = cache.dtau_da;

          if constexpr (wf.value)
          {
              _ensureForceJacobian(cache);

              dtau_du.rightCols(cache.Jf.rows()) = -cache.Jf.transpose();
          }
      },
      ct_floating_base,
      ct_with_forces);
}

VecX Model::randomState(const uint stage) const
{
    // TODO: Velocity limit
    VecX rx(_dynamics[stage]->state_size());

    if (_impl != nullptr)
    {
        rx.head(_dims.nq) = pinocchio_wrapper::randomConfiguration(_impl);
    }
    else
    {
        rx.head(_dims.nq) = _randomVector(_dims.nq);
    }

    if (_solver_mode == SolverMode::ForwardDynamics ||
        _solver_mode == SolverMode::InverseDynamics ||
        _solver_mode == SolverMode::ReducedInverseDynamics)
    {
        rx.tail(_dims.nv) = _randomVector(_dims.nv);
    }

    if (_free_flyer)
    {
        rx.head(3) = _randomVector(3);
    }

    return rx;
}

VecX Model::randomControls(const uint stage) const
{
    // TODO: Effort limit
    VecX ru = _randomVector(_dims.nu + _stage_forces[stage].width());
    return ru;
}

void Model::setCustomProperties(const CustomProperties &custom_properties)
{
    _has_custom_properties = true;
    _custom_properties     = custom_properties;

    _dims.nq      = custom_properties.nq;
    _dims.nv      = custom_properties.nv;
    _dims.nu      = custom_properties.nu;
    _dims.njoints = custom_properties.njoints;
    _free_flyer   = custom_properties.floating_base;
}

bool Model::hasCustomProperties() const
{
    return _has_custom_properties;
}

VecX Model::_randomVector(const uint size, const double start,
                          const double end) const
{
    return start + (end - start) * 0.5 * (VecX::Random(size).array() + 1.0);
}

void Model::_calculateJointForces(ConstVecXRef                      f,
                                  const std::vector<const Force *> &force_data,
                                  const std::vector<const Force *> &wrench_data,
                                  const std::vector<const Force *> &thrust_data,
                                  std::vector<Vec6> &joint_forces) const
{
    std::fill(joint_forces.begin(), joint_forces.end(), Vec6::Zero());

    for (uint i = 0; i < force_data.size(); ++i)
    {
        if (force_data[i]->ignore)
        {
            continue;
        }

        Vec3 fi = f.segment(3 * i, 3);

        uint joint_id;
        Vec6 f_res = pinocchio_wrapper::framejMfAct(_impl,
                                                    force_data[i]->frame_id,
                                                    fi,
                                                    joint_id);

        joint_forces[joint_id] += f_res;
    }

    uint offset = 3 * force_data.size();

    for (uint i = 0; i < wrench_data.size(); ++i)
    {
        if (wrench_data[i]->ignore)
        {
            continue;
        }

        Vec6 wi = f.segment(offset + 6 * i, 6);

        uint joint_id;
        Vec6 f_res =
          pinocchio_wrapper::framejMfActWrench(_impl,
                                               wrench_data[i]->frame_id,
                                               wi,
                                               joint_id);

        joint_forces[joint_id] += f_res;
    }

    offset += 6 * wrench_data.size();

    for (uint i = 0; i < thrust_data.size(); ++i)
    {
        if (thrust_data[i]->ignore)
        {
            continue;
        }

        // The thrust and its reaction torque, both along the frame's z axis
        Vec6 wi = Vec6::Zero();
        wi[2]   = f[offset + i];
        wi[5]   = thrust_data[i]->torque_coeff * f[offset + i];

        uint joint_id;
        Vec6 f_res =
          pinocchio_wrapper::framejMfActWrench(_impl,
                                               thrust_data[i]->frame_id,
                                               wi,
                                               joint_id);

        joint_forces[joint_id] += f_res;
    }
}

void Model::_calculateJointForcesAndJacobian(
  ConstVecXRef q, ConstVecXRef f, const std::vector<const Force *> &force_data,
  const std::vector<const Force *> &wrench_data,
  const std::vector<const Force *> &thrust_data,
  std::vector<Vec6> &joint_forces, MatX &Jf_full, MatX &frame_jac) const
{
    pinocchio_wrapper::computeJointJacobians(_impl, q);

    // Jf_full is reused across calls (unlike a fresh MatX::Zero() every
    // call), so it must be explicitly re-zeroed: a force marked `ignore`
    // skips writing its block below, and must still read as zero rather than
    // keep stale data from a previous call where it was active
    Jf_full.setZero();
    std::fill(joint_forces.begin(), joint_forces.end(), Vec6::Zero());

    frame_jac.resize(6, _dims.nv);

    for (uint i = 0; i < force_data.size(); ++i)
    {
        if (force_data[i]->ignore)
        {
            continue;
        }

        frameJacobian(force_data[i]->frame_id, true, frame_jac);
        Jf_full.block(3 * i, 0, 3, _dims.nv) = frame_jac.topRows<3>();

        Vec3 fi = f.segment(3 * i, 3);

        uint joint_id;
        Vec6 f_res = pinocchio_wrapper::framejMfAct(_impl,
                                                    force_data[i]->frame_id,
                                                    fi,
                                                    joint_id);

        joint_forces[joint_id] += f_res;
    }

    uint offset = 3 * force_data.size();

    for (uint i = 0; i < wrench_data.size(); ++i)
    {
        if (wrench_data[i]->ignore)
        {
            continue;
        }

        frameJacobian(wrench_data[i]->frame_id,
                      true,
                      Jf_full.block(offset + 6 * i, 0, 6, _dims.nv));

        Vec6 wi = f.segment(offset + 6 * i, 6);

        uint joint_id;
        Vec6 f_res =
          pinocchio_wrapper::framejMfActWrench(_impl,
                                               wrench_data[i]->frame_id,
                                               wi,
                                               joint_id);

        joint_forces[joint_id] += f_res;
    }

    offset += 6 * wrench_data.size();

    for (uint i = 0; i < thrust_data.size(); ++i)
    {
        if (thrust_data[i]->ignore)
        {
            continue;
        }

        const double c = thrust_data[i]->torque_coeff;

        // A thrust acts as the wrench (0, 0, 1, 0, 0, c) scaled by itself, so
        // its row is that wrench's combination of the frame Jacobian's rows
        frameJacobian(thrust_data[i]->frame_id, true, frame_jac);
        Jf_full.row(offset + i) = frame_jac.row(2) + c * frame_jac.row(5);

        Vec6 wi = Vec6::Zero();
        wi[2]   = f[offset + i];
        wi[5]   = c * f[offset + i];

        uint joint_id;
        Vec6 f_res =
          pinocchio_wrapper::framejMfActWrench(_impl,
                                               thrust_data[i]->frame_id,
                                               wi,
                                               joint_id);

        joint_forces[joint_id] += f_res;
    }
}

Model::DynamicsCache &Model::_dynamicsCache(
  ConstVecXRef x, ConstVecXRef u, const StageForces &stage_forces) const
{
    DynamicsCache &cache = pinocchio_wrapper::activeDynamicsCache(_impl);

    const std::vector<std::shared_ptr<Force>> &forces   = stage_forces.forces;
    const std::vector<std::shared_ptr<Force>> &wrenches = stage_forces.wrenches;
    const std::vector<std::shared_ptr<Force>> &thrusts  = stage_forces.thrusts;

    // Offset of the thrusts' ignore flags
    const uint thrusts_ignored = forces.size() + wrenches.size();

    bool same = pinocchio_wrapper::sameBits(cache.x, x) &&
                pinocchio_wrapper::sameBits(cache.u, u) &&
                cache.forces.size() == forces.size() &&
                cache.wrenches.size() == wrenches.size() &&
                cache.thrusts.size() == thrusts.size();

    for (uint i = 0; same && i < forces.size(); ++i)
    {
        same = cache.forces[i] == forces[i].get() &&
               cache.ignored[i] == forces[i]->ignore;
    }

    for (uint i = 0; same && i < wrenches.size(); ++i)
    {
        same = cache.wrenches[i] == wrenches[i].get() &&
               cache.ignored[forces.size() + i] == wrenches[i]->ignore;
    }

    for (uint i = 0; same && i < thrusts.size(); ++i)
    {
        same = cache.thrusts[i] == thrusts[i].get() &&
               cache.ignored[thrusts_ignored + i] == thrusts[i]->ignore;
    }

    if (same)
    {
        return cache;
    }

    cache.x           = x;
    cache.u           = u;
    cache.force_width = stage_forces.width();
    cache.forces.resize(forces.size());
    cache.wrenches.resize(wrenches.size());
    cache.thrusts.resize(thrusts.size());
    cache.ignored.resize(thrusts_ignored + thrusts.size());

    for (uint i = 0; i < forces.size(); ++i)
    {
        cache.forces[i]  = forces[i].get();
        cache.ignored[i] = forces[i]->ignore;
    }

    for (uint i = 0; i < wrenches.size(); ++i)
    {
        cache.wrenches[i]                = wrenches[i].get();
        cache.ignored[forces.size() + i] = wrenches[i]->ignore;
    }

    for (uint i = 0; i < thrusts.size(); ++i)
    {
        cache.thrusts[i]                   = thrusts[i].get();
        cache.ignored[thrusts_ignored + i] = thrusts[i]->ignore;
    }

    cache.clear();

    return cache;
}

void Model::_ensureJointForces(DynamicsCache &cache) const
{
    if (cache.joint_forces)
    {
        return;
    }

    cache.fext.resize(_dims.total_joints);
    _calculateJointForces(cache.u.tail(cache.force_width),
                          cache.forces,
                          cache.wrenches,
                          cache.thrusts,
                          cache.fext);
    cache.joint_forces = true;
}

void Model::_ensureForceJacobian(DynamicsCache &cache) const
{
    if (cache.force_jacobian)
    {
        return;
    }

    cache.fext.resize(_dims.total_joints);
    cache.Jf.resize(cache.force_width, _dims.nv);
    _calculateJointForcesAndJacobian(cache.x.head(_dims.nq),
                                     cache.u.tail(cache.force_width),
                                     cache.forces,
                                     cache.wrenches,
                                     cache.thrusts,
                                     cache.fext,
                                     cache.Jf,
                                     cache.frame_jac);
    cache.joint_forces   = true;
    cache.force_jacobian = true;
}
}
}