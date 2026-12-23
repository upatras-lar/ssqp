#include <unordered_set>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/eigen/dense.h>

#include "model/Model.hpp"
#include "model/terrain/Terrain.hpp"
#include "model/stagewise/predefined/Constraints.hpp"
#include "model_reference.hpp"

namespace ssqp
{
namespace python
{
namespace nb = nanobind;

using namespace model;
using namespace model::stagewise;
using namespace model::stagewise::predefined;
using namespace model::stagewise::predefined::constraints;
using namespace model::terrain;
using namespace model::presets;

// Visits the Python objects the model holds a reference to, which are the
// costs, constraints, dynamics and terrain passed to it from Python. Costs and
// constraints keep their model in their instance dictionary, so the garbage
// collector can free a model together with them
int model_tp_traverse(PyObject *self, visitproc visit, void *arg)
{
    Py_VISIT(Py_TYPE(self));

    if (!nb::inst_ready(self))
    {
        return 0;
    }

    Model *model = nb::inst_ptr<Model>(self);

    std::unordered_set<const void *> visited;
    for (const std::shared_ptr<Function> &function : model->functions())
    {
        if (int result = visit_python_reference(function, visited, visit, arg))
        {
            return result;
        }
    }

    return visit_python_reference(model->terrain(), visited, visit, arg);
}

PyType_Slot model_slots[] = {
    { Py_tp_traverse, (void *)model_tp_traverse },
    {              0,                         0 }
};

void bind_Model(nb::module_ &m)
{
    nb::enum_<SolverMode>(m, "SolverMode", R"doc(
        Solver Mode
        The mode the solver uses for the system formulation, corresponding to the
        equality constraint of the NLP
        This can either be full dynamics, or a kinematics formulation
        Options:
         - Kinematics: The solver optimizes in a kinematic mode. This means there are
           no system dynamics. Instead, the generated controls correspond to velocities,
           while the state corresponds to the system configuration.
         - ForwardDynamics: The solver optimizes with a forward dynamics approach. The 
           state corresponds to a stacked vector of the system configuration and velocity.
           The generated controls correspond to torques which, when applied over time
           to the system, generate the output trajectory.
         - InverseDynamics: The solver optimizes with an inverse dynamics approach. The 
           state corresponds to a stacked vector of the system configuration and velocity.
           The generated controls correspond to accelerations. This simplifies the
           LQR formulation and can sometimes lead to more robust solutions. Inverse
           dynamics is used as a constraint, ensuring the torques producing the
           generated acceleration controls are within the required effort limits.
         - ReducedInverseDynamics: This mode is similar to the Inverse dynamics mode. In 
           this mode, the floating base (if present) and/or some subset of the model's
           joints are unactuated. While regular Inverse mode enforces this via
           equality constraints, this mode instead enforces this implicitly through
           state propagation.
        )doc")
      .value("Kinematics", SolverMode::Kinematics)
      .value("ForwardDynamics", SolverMode::ForwardDynamics)
      .value("InverseDynamics", SolverMode::InverseDynamics)
      .value("ReducedInverseDynamics", SolverMode::ReducedInverseDynamics)
      .export_values();

    nb::enum_<IntegrationScheme>(m, "Integration", R"doc(
        The type of integration used for the system dynamics
        Options:
        - ExplicitEuler:
            $\boldsymbol{x}_{n+1}=\boldsymbol{x}_n+\boldsymbol{v}_ndt$
            $\boldsymbol{v}_{n+1}=\boldsymbol{v}_n+\boldsymbol{a}_ndt$
        - SemiImplicitEuler:
            $\boldsymbol{x}_{n+1}=\boldsymbol{x}_n+\boldsymbol{v}_{n+1}dt$
            $\boldsymbol{v}_{n+1}=\boldsymbol{v}_n+\boldsymbol{a}_ndt$
        )doc")
      .value("ExplicitEuler", IntegrationScheme::ExplicitEuler)
      .value("SemiImplicitEuler", IntegrationScheme::SemiImplicitEuler)
      .export_values();

    nb::enum_<DynamicsBackendType>(m, "DynamicsBackend", R"doc(
        Dynamics Backend
        The rigid body dynamics library a model's kinematics and dynamics are
        computed with
        Both give the same state layout, joint order and frame names
        Options:
         - Pinocchio: Pinocchio (default)
         - Articulus: Articulus, available when ssqp is built with
           SSQP_WITH_ARTICULUS
        )doc")
      .value("Pinocchio", DynamicsBackendType::Pinocchio)
      .value("Articulus", DynamicsBackendType::Articulus)
      .export_values();

    nb::enum_<Preset>(m, "Preset", R"doc(
        Preset
        Use a preset urdf instead of supplying a path
        Mutually exclusive with`urdf_path`, `mjcf_path` and `free_flyer`, since 
        each preset fixes those
        Options:
         - NONE: No preset selected (default)
         - Go2: Unitree Go2 quadruped
         - A1: Unitree A1 quadruped
         - Panda: Franka Emika Panda arm
         - G1: Unitree G1 humanoid
         - Talos: Talos humanoid
         - DoublePendulum: Double pendulum
         - Quadrotor: X layout quadrotor with frames rotor_0 to rotor_3
         - AerialManipulator: Quadrotor carrying a 6-DOF arm
        )doc")
      .value("NONE", Preset::None)
      .value("Go2", Preset::Go2)
      .value("A1", Preset::A1)
      .value("Panda", Preset::Panda)
      .value("G1", Preset::G1)
      .value("Talos", Preset::Talos)
      .value("DoublePendulum", Preset::DoublePendulum)
      .value("Quadrotor", Preset::Quadrotor)
      .value("AerialManipulator", Preset::AerialManipulator)
      .export_values();

    nb::enum_<ForceDim>(m, "ForceDim", R"doc(
        The number of control-vector components a Force occupies
        Options:
         - Linear: A pure point force (e.g. ground contact), no moment
         - Wrench: A full spatial force (linear + angular)
         - Thrust: A force along the frame's z axis with a reaction torque
           about it proportional to the force, e.g. a rotor
        )doc")
      .value("Linear", ForceDim::Linear)
      .value("Wrench", ForceDim::Wrench)
      .value("Thrust", ForceDim::Thrust)
      .export_values();

    nb::class_<Force>(m, "Force", R"doc(
        A external force added to a model stage via
        Model.addForce/addWrench/addThrust.
        )doc")
      .def_ro("frame", &Force::frame, "The frame this force is applied at.")
      .def_ro("force_index",
              &Force::force_index,
              "Index of this force among those of the same type "
              "(force/wrench/thrust) added at the same stage.")
      .def_ro("dim", &Force::dim, "The number of components this force has.")
      .def_ro("torque_coeff",
              &Force::torque_coeff,
              "Thrust only: reaction torque about the frame's z axis per unit "
              "of thrust, signed by the rotor's spin direction.");

    nb::class_<StageForces>(m, "StageForces", R"doc(
        The external forces of a stage, one list per dimension, in the order
        they appear in the controls: linear forces, then wrenches, then
        thrusts.
        )doc")
      .def(nb::init<>())
      .def_ro("forces", &StageForces::forces, "The linear forces.")
      .def_ro("wrenches", &StageForces::wrenches, "The wrenches.")
      .def_ro("thrusts", &StageForces::thrusts, "The thrusts.")
      .def("width",
           &StageForces::width,
           "Size of the force part of the controls.")
      .def("offset",
           &StageForces::offset,
           nb::arg("force"),
           "Offset of the given force within the force part of the controls.");

    nb::class_<ReferenceFrame> reference_frame(m, "ReferenceFrame", R"doc(
        Reference frame of a predefined cost or constraint
        Selects the axes that a cost's error, weights and desired value, or a
        constraint's bounds, are expressed along. Only the axes change:
        positions keep the world origin, unless a bound's center moves it
        Options:
         - ReferenceFrame.World: The world axes
         - ReferenceFrame.Local: The axes of the frame the cost or constraint
           acts on, moving with it
         - ReferenceFrame(rotation): Fixed axes given by a rotation matrix $R$,
           whose columns are the axes in world coordinates. A vector
           $\boldsymbol{v}$ in world coordinates is then expressed as
           $R^\top \boldsymbol{v}$. A 3x3 array converts to these implicitly
         - ReferenceFrame.yaw(angle), ReferenceFrame.normal(normal, yaw):
           Fixed axes built from a yaw angle, or from a surface normal and a
           yaw angle
         - ReferenceFrame.Base: The axes of the model's floating base, moving
           with it. On floating base costs and constraints, this is the same as
           Local
        Each cost or constraint documents the options it supports, and raises
        ValueError when given another
        )doc");

    nb::enum_<ReferenceFrame::Type>(reference_frame, "Type", R"doc(
        The type of a reference frame
        Options:
         - World: The world axes
         - Local: The axes of the frame the cost or constraint acts on
         - Fixed: Constant axes given by a rotation matrix
         - Base: The axes of the model's floating base
        )doc")
      .value("World", ReferenceFrame::World)
      .value("Local", ReferenceFrame::Local)
      .value("Fixed", ReferenceFrame::Fixed)
      .value("Base", ReferenceFrame::Base);

    reference_frame
      .def(nb::init_implicit<ReferenceFrame::Type>(),
           nb::arg("type"),
           "World or Local axes. Fixed axes need a rotation, given by the "
           "other constructor.")
      .def(nb::init_implicit<const Mat3 &>(),
           nb::arg("rotation"),
           "Fixed axes, from a rotation matrix whose columns are the axes in "
           "world coordinates.")
      .def_static("yaw",
                  &ReferenceFrame::yaw,
                  nb::arg("angle"),
                  "Fixed axes rotated about the world z axis by the given "
                  "angle.")
      .def_static("normal",
                  &ReferenceFrame::normal,
                  nb::arg("normal"),
                  nb::arg("yaw") = 0.0,
                  "Fixed axes with z along the given normal and x along the "
                  "direction of the given yaw angle, projected onto the plane "
                  "normal to it.")
      .def_prop_ro("type", &ReferenceFrame::type, "The reference frame type.")
      .def_prop_ro("rotation",
                   &ReferenceFrame::rotation,
                   "The rotation of Fixed axes, identity for the other "
                   "types.")
      .def_prop_ro_static(
        "World",
        [](nb::handle) { return ReferenceFrame(ReferenceFrame::World); },
        "The world axes.")
      .def_prop_ro_static(
        "Local",
        [](nb::handle) { return ReferenceFrame(ReferenceFrame::Local); },
        "The axes of the frame the cost or constraint acts on.")
      .def_prop_ro_static(
        "Base",
        [](nb::handle) { return ReferenceFrame(ReferenceFrame::Base); },
        "The axes of the model's floating base.");

    nb::class_<Model::CustomProperties>(
      m,
      "CustomProperties",
      "Optional custom properties for non-XML models.")
      .def(nb::init())
      .def_rw("nq", &Model::CustomProperties::nq, "Joint configuration size.")
      .def_rw("nv", &Model::CustomProperties::nv, "Joint velocity size")
      .def_rw("nu", &Model::CustomProperties::nu, "Control size")
      .def_rw("njoints",
              &Model::CustomProperties::njoints,
              "Number of actuated joints.")
      .def_rw("floating_base",
              &Model::CustomProperties::floating_base,
              "Whether the model has a floating base.")
      .def_rw("ordered_joints",
              &Model::CustomProperties::ordered_joints,
              "Ordered joint names.")
      .def_rw(
        "joint_types",
        &Model::CustomProperties::joint_types,
        "The types of joints corresponding to each of the ordered joints.");

    nb::class_<Model>(m, "Model", nb::type_slots(model_slots), R"doc(
        Defines an SSQP model
        An SSQP model object is a prerequisite to performing optimization using SSQP
        The model contains the following:
         - An optimization horizon, $H$
         - A cost function for each stage of the horizon, $\ell_k(\boldsymbol{x}, \boldsymbol{u}) \in \mathcal{R}$, $0 \leq k \leq H$
         - Dynamics functions for each stage of the horizon, $\boldsymbol{f}_k(\boldsymbol{x}, \boldsymbol{u}) \in \mathcal{R}^n$, $0 \leq k \leq H$
         - Constraint functions for each stage of the horizon, $\boldsymbol{c}_k(\boldsymbol{x}, \boldsymbol{u}) \in \mathcal{R}^c$, $0 \leq k \leq H$

        Of the above, all stage cost and dynamics functions must be defined, but
        constraints may be left empty.

        Note that models optimize for $H$ total steps while considering the initial
        state to be constant, whereas the initial controls can be altered. This means
        that there are $H$ total controls ($\boldsymbol{u}_0$ to $\boldsymbol{u}_{H-1}$) and $H + 1$ total states ($\boldsymbol{x}_0$ to 
        $\boldsymbol{x}_H$), with $\boldsymbol{x}_0$ being constant. At the terminal stage (stage $H$), there are no
        controls and, as such, stagewise functions must be appropriately defined to
        ignore them. Predefined functions all have constructors to account for this.

        Models may be defined either by passing custom function implementations, or
        by using XML description files. Some constructors allow for defining a model
        using an XML file, but without passing the required cost functions. This is 
        done to allow access to robot-related algorithms such as forward dynamics,
        which may be used to define model costs. Note that, if such constructors are
        used, the `finalize` method must be called before attempting to use the model
        for optimization. The user is responsible for either manually assigning all
        required costs, or passing them to the `finalize` method.
        )doc")
      .def(
        "__init__",
        [](Model *self, uint horizon, double dt, nb::kwargs kwargs)
        {
            Model::Structure structure;

            if (kwargs.contains("urdf_path"))
            {
                structure.urdf_path =
                  nb::cast<std::string>(kwargs["urdf_path"]);
            }
            if (kwargs.contains("mjcf_path"))
            {
                structure.mjcf_path =
                  nb::cast<std::string>(kwargs["mjcf_path"]);
            }
            if (kwargs.contains("free_flyer"))
            {
                structure.free_flyer = nb::cast<bool>(kwargs["free_flyer"]);
            }
            if (kwargs.contains("from_preset"))
            {
                structure.from_preset = nb::cast<Preset>(kwargs["from_preset"]);
            }
            if (kwargs.contains("terrain"))
            {
                structure.terrain =
                  nb::cast<std::shared_ptr<Terrain>>(kwargs["terrain"]);
            }
            if (kwargs.contains("backend"))
            {
                structure.backend =
                  nb::cast<DynamicsBackendType>(kwargs["backend"]);
            }
            if (kwargs.contains("solver_mode"))
            {
                structure.solver_mode =
                  nb::cast<SolverMode>(kwargs["solver_mode"]);
            }
            if (kwargs.contains("integration"))
            {
                structure.integration =
                  nb::cast<IntegrationScheme>(kwargs["integration"]);
            }
            if (kwargs.contains("ignore_innate_constraints"))
            {
                structure.ignore_innate_constraints =
                  nb::cast<bool>(kwargs["ignore_innate_constraints"]);
            }
            if (kwargs.contains("actuated_joints"))
            {
                structure.actuated_joints =
                  nb::cast<std::vector<uint>>(kwargs["actuated_joints"]);
            }

            new (self) Model(horizon, dt, structure);
        },
        nb::arg("horizon"),
        nb::arg("dt"),
        nb::arg("kwargs"),
        R"doc(
        Initialize an SSQP Model.

        Positional arguments (required):
            `horizon` (int): Optimization horizon (excluding initial stage)
            `dt` (float): Optimization time step

        Keyword arguments (optional):
            `urdf_path` (str): Path to URDF file to use for the system dynamics
            `mjcf_path` (str): Path to MJCF file to use for the system dynamics
            `free_flyer` (bool): Whether the model has a floating base
            `from_preset` (ssqpy.model.Preset): Use a preset urdf instead of 
                supplying a path; mutually exclusive with`urdf_path`, 
                `mjcf_path` and `free_flyer`
            `backend` (ssqpy.model.DynamicsBackend): The dynamics backend to use
            `solver_mode` (ssqpy.model.SolverMode): The solver mode to solve in
            `integration` (ssqpy.model.Integration): The integration method to use
            `ignore_innate_constraints` (bool): Whether to ignore XML constraints
            `actuated_joints` (list of int): List of joints to apply controls to;
                if non-empty, all joints whose indices are not included will not be
                actuated
           )doc")
      .def(
        "finalize",
        [](Model *self, nb::kwargs kwargs)
        {
            Model::Config config;

            if (kwargs.contains("costs"))
            {
                config.costs =
                  nb::cast<std::vector<std::shared_ptr<StageCost>>>(
                    kwargs["costs"]);
            }
            if (kwargs.contains("stage_cost"))
            {
                config.stage_cost =
                  nb::cast<std::shared_ptr<StageCost>>(kwargs["stage_cost"]);
            }
            if (kwargs.contains("terminal_cost"))
            {
                config.terminal_cost =
                  nb::cast<std::shared_ptr<StageCost>>(kwargs["terminal_cost"]);
            }
            if (kwargs.contains("constraints"))
            {
                config.constraints =
                  nb::cast<std::vector<std::shared_ptr<StageConstraints>>>(
                    kwargs["constraints"]);
            }
            if (kwargs.contains("dynamics"))
            {
                config.dynamics =
                  nb::cast<std::vector<std::shared_ptr<StageDynamics>>>(
                    kwargs["dynamics"]);
            }
            if (kwargs.contains("custom_lower_position_bounds"))
            {
                config.custom_lower_position_bounds =
                  nb::cast<VecX>(kwargs["custom_lower_position_bounds"]);
            }
            if (kwargs.contains("custom_upper_position_bounds"))
            {
                config.custom_upper_position_bounds =
                  nb::cast<VecX>(kwargs["custom_upper_position_bounds"]);
            }
            if (kwargs.contains("custom_velocity_bounds"))
            {
                config.custom_velocity_bounds =
                  nb::cast<VecX>(kwargs["custom_velocity_bounds"]);
            }
            if (kwargs.contains("custom_torque_bounds"))
            {
                config.custom_torque_bounds =
                  nb::cast<VecX>(kwargs["custom_torque_bounds"]);
            }
            if (kwargs.contains("init_states"))
            {
                if (nb::isinstance<std::vector<VecX>>(kwargs["init_states"]))
                {
                    config.init_states =
                      nb::cast<std::vector<VecX>>(kwargs["init_states"]);
                }
                else //if (nb::isinstance<VecX>(kwargs["init_states"]))
                {
                    config.init_states = { nb::cast<VecX>(
                      kwargs["init_states"]) };
                }
            }
            if (kwargs.contains("init_controls"))
            {
                if (nb::isinstance<std::vector<VecX>>(kwargs["init_controls"]))
                {
                    config.init_controls =
                      nb::cast<std::vector<VecX>>(kwargs["init_controls"]);
                }
                else //if (nb::isinstance<VecX>(kwargs["init_controls"]))
                {
                    config.init_controls = { nb::cast<VecX>(
                      kwargs["init_controls"]) };
                }
            }

            self->finalize(config);
        },
        R"doc(
        Finalize the model with the provided configuration.

        Keyword arguments (optional):
            `costs` (list of StageCost): Costs for each optimization stage
            `stage_cost` (StageCost): Cost to add to each non-terminal stage
            `terminal_cost` (StageCost): Cost for the terminal stage
            `constraints` (list of StageConstraints): Constraints for each optimization stage
            `dynamics` (list of StageDynamics): Dynamics for each optimization stage
            `custom_lower_position_bounds` (np.array of float): Lower position bounds to use in place
                of the values read from the XML; default XML values are used if left
                empty; has no effect if innate constraints are ignored
            `custom_upper_position_bounds` (np.array of float): Upper position bounds to use in place
                of the values read from the XML; default XML values are used if left
                empty; has no effect if innate constraints are ignored
            `custom_velocity_bounds` (np.array of float): Velocity bounds to use in place of the 
                values read from the XML; default XML values are used if left empty; 
                has no effect if innate constraints are ignored
            `custom_torque_bounds` (np.array of float): Torque bounds to use in place of the values
                read from the XML; default XML values are used if left empty; has no
                effect if innate constraints are ignored
            `init_states` (np.array or list of np.array): Initial states for each optimization stage;
                if np.array: initial state to use for every stage
            `init_controls` (np.array or list of np.array): Initial controls for each optimization stage;
                if np.array: initial controls to use for every stage
        )doc")
      .def("updateDimensions", &Model::updateDimensions, R"doc(
        Updates the model's dimensions and linear dimensions
        This is required to update constraint sizes, when constraints' enabled
        state changes
        )doc")
      .def(
        "addCost",
        [](Model &self, const uint k, const std::shared_ptr<StageCost> &cost)
        { self.addCost(k, cost); },
        nb::arg("k"),
        nb::arg("cost"),
        "Add a cost to a stage.")
      .def(
        "addRunningCost",
        [](Model &self, const std::shared_ptr<StageCost> &cost)
        { self.addRunningCost(cost); },
        nb::arg("cost"),
        "Add a cost to every non-terminal stage.")
      .def("addConstraints",
           static_cast<void (
             Model::*)(const uint, const std::shared_ptr<StageConstraints> &)>(
             &Model::addConstraints),
           nb::arg("k"),
           nb::arg("constraints"),
           "Add constraints to a stage.")
      .def(
        "addContactConstraint",
        [](Model             &self,
           const uint         k,
           const std::string &frame,
           const double       mu,
           const double       max_normal_force,
           const double       eq_tol,
           const bool         no_slip,
           const bool         add_force,
           const std::string &name)
        {
            return std::static_pointer_cast<ContactConstraint>(
              self.addConstraints<ContactConstraint>(k,
                                                     self,
                                                     frame,
                                                     mu,
                                                     max_normal_force,
                                                     eq_tol,
                                                     no_slip,
                                                     add_force,
                                                     name));
        },
        nb::keep_alive<0, 1>(),
        nb::arg("k"),
        nb::arg("frame"),
        nb::arg("mu")               = 0.6,
        nb::arg("max_normal_force") = std::numeric_limits<double>::infinity(),
        nb::arg("eq_tol")           = 0.0,
        nb::arg("no_slip")          = true,
        nb::arg("add_force")        = true,
        nb::arg("name")             = "",
        R"doc(
        Add a contact constraint for a frame to a stage.
        Unless `add_force` is false, this includes adding a force for the
        contact constraint at that stage; otherwise the stage must already
        have exactly one linear force on the frame, which the contact uses.
        Unless `no_slip` is false, the constraint also bounds the linear velocity
        of the frame to zero so that it does not slip.
        )doc")
      .def_prop_ro(
        "finalized",
        [](Model &self) { return self.finalized(); },
        "Whether the model has been finalized.")
      .def_prop_ro(
        "xml",
        [](Model &self) { return self.xml(); },
        "Whether the model has been loaded from an XML file.")
      .def_prop_ro(
        "horizon",
        [](Model &self) { return self.horizon(); },
        "Get the optimization horizon.")
      .def_prop_ro(
        "dt",
        [](Model &self) { return self.dt(); },
        "Get the optimization time step.")
      .def(
        "getStateSize",
        [](Model &self, const uint k)
        {
            if (!self.finalized())
            {
                throw std::runtime_error("Model is not finalized");
            }

            return self.dims().stage_state[k];
        },
        nb::arg("k"),
        "Get the state size of the model.")
      .def(
        "getLinearStateSize",
        [](Model &self, const uint k)
        {
            if (!self.finalized())
            {
                throw std::runtime_error("Model is not finalized");
            }

            return self.linear_dims().stage_state[k];
        },
        "Get the state size of the model after state linearization.")
      .def(
        "getControlSize",
        [](Model &self, const uint k)
        {
            if (!self.finalized())
            {
                throw std::runtime_error("Model is not finalized");
            }

            return self.dims().stage_control[k];
        },
        nb::arg("k"),
        "Get the control size of the model.")
      .def(
        "getConstraintSize",
        [](Model &self, const uint k)
        {
            if (!self.finalized())
            {
                throw std::runtime_error("Model is not finalized");
            }

            return self.dims().stage_constraint[k];
        },
        nb::arg("k"),
        "Get the constraint size of the model.")
      .def(
        "getLinearConstraintSize",
        [](Model &self, const uint k)
        {
            if (!self.finalized())
            {
                throw std::runtime_error("Model is not finalized");
            }

            return self.linear_dims().stage_constraint[k];
        },
        "Get the constraint size of the model after linearization.")
      .def(
        "getnq",
        [](Model &self)
        {
            if (!self.xml() && !self.hasCustomProperties())
            {
                throw std::runtime_error(
                  "Model was not loaded from XML and has no custom properties");
            }

            return self.nq();
        },
        R"doc(
        Get the configuration size of the model.
        Only defined if the model was initialized using an XML file.
        )doc")
      .def(
        "getnv",
        [](Model &self)
        {
            if (!self.xml() && !self.hasCustomProperties())
            {
                throw std::runtime_error(
                  "Model was not loaded from XML and has no custom properties");
            }

            return self.nv();
        },
        R"doc(
        Get the velocity size of the model.
        Only defined if the model was initialized using an XML file.
        )doc")
      .def(
        "getnu",
        [](Model &self)
        {
            if (!self.xml() && !self.hasCustomProperties())
            {
                throw std::runtime_error(
                  "Model was not loaded from XML and has no custom properties");
            }

            return self.nu();
        },
        R"doc(
        Get the non-force control size of the model.
        Only defined if the model was initialized using an XML file.
        )doc")
      .def(
        "getnjoints",
        [](Model &self)
        {
            if (!self.xml() && !self.hasCustomProperties())
            {
                throw std::runtime_error(
                  "Model was not loaded from XML and has no custom properties");
            }

            return self.njoints();
        },
        R"doc(
        Get the number of actuated joints of the model.
        Only defined if the model was initialized using an XML file.
        )doc")
      .def(
        "hasFloatingBase",
        [](Model &self, const uint k)
        {
            if (!self.xml() && !self.hasCustomProperties())
            {
                throw std::runtime_error(
                  "Model was not loaded from XML and has no custom properties");
            }

            return self.floatingBase();
        },
        R"doc(
        Whether the model has a floating base.
        Only defined if the model was initialized using an XML file.
        )doc")
      .def("getSolverMode",
           &Model::solverMode,
           "Get the solver mode formulation")
      .def(
        "getCost",
        [](Model &self, const uint k) -> std::shared_ptr<StageCost>
        { return self.costs()[k]; },
        nb::arg("k"),
        "Get the current model cost at a stage.")
      .def(
        "getDynamics",
        [](Model &self, const uint k) { return self.dynamics()[k]; },
        nb::arg("k"),
        "Get the current model dynamics at a stage.")
      .def(
        "getConstraints",
        [](Model &self, const uint k) -> std::shared_ptr<StageConstraints>
        { return self.constraints()[k]; },
        nb::arg("k"),
        "Get the current model constraints at a stage.")
      .def_prop_ro(
        "terrain",
        [](Model &self) { return self.terrain(); },
        "Get the model's terrain.")
      .def(
        "setInitState",
        [](Model &self, const uint k, const VecX &init_state)
        {
            if (!self.finalized())
            {
                throw std::runtime_error("Model is not finalized");
            }
            if (init_state.size() != self.dynamics()[k]->state_size())
            {
                throw std::runtime_error("Invalid initial state size");
            }
            self.setInitState(k, init_state);
        },
        nb::arg("k"),
        nb::arg("init_state"),
        "Set initial state for stage k (must be finalized)")
      .def(
        "setInitControl",
        [](Model &self, const uint k, const VecX &init_control)
        {
            if (!self.finalized())
            {
                throw std::runtime_error("Model is not finalized");
            }
            if (init_control.size() != self.dynamics()[k]->control_size())
            {
                throw std::runtime_error("Invalid initial controls size");
            }
            self.setInitControl(k, init_control);
        },
        nb::arg("k"),
        nb::arg("init_state"),
        "Set initial state for stage k (must be finalized)")
      .def(
        "addForce",
        [](Model &self, const uint k, const std::string &frame)
        {
            if (self.finalized())
            {
                throw std::runtime_error("Model is finalized");
            }
            if (!self.xml())
            {
                throw std::runtime_error("Model was not loaded from XML");
            }
            if (!self.hasFrame(frame))
            {
                throw std::runtime_error("Provided frame does not exist");
            }

            return self.addForce(k, frame);
        },
        nb::arg("k"),
        nb::arg("frame"),
        R"doc(
        Add a linear force (ForceDim.Linear) on a frame at a stage.
        Only defined if the model was initialized using an XML file.
        For this method to be called, the model must not be finalized.
        )doc")
      .def(
        "addWrench",
        [](Model &self, const uint k, const std::string &frame)
        {
            if (self.finalized())
            {
                throw std::runtime_error("Model is finalized");
            }
            if (!self.xml())
            {
                throw std::runtime_error("Model was not loaded from XML");
            }
            if (!self.hasFrame(frame))
            {
                throw std::runtime_error("Provided frame does not exist");
            }

            return self.addWrench(k, frame);
        },
        nb::arg("k"),
        nb::arg("frame"),
        R"doc(
        Add a full spatial wrench (ForceDim.Wrench, force plus moment) on a
        frame at a stage.
        Only defined if the model was initialized using an XML file.
        For this method to be called, the model must not be finalized.
        )doc")
      .def(
        "addThrust",
        [](Model &self,
           const uint k,
           const std::string &frame,
           const double torque_coeff)
        {
            if (self.finalized())
            {
                throw std::runtime_error("Model is finalized");
            }
            if (!self.xml())
            {
                throw std::runtime_error("Model was not loaded from XML");
            }
            if (!self.hasFrame(frame))
            {
                throw std::runtime_error("Provided frame does not exist");
            }

            return self.addThrust(k, frame, torque_coeff);
        },
        nb::arg("k"),
        nb::arg("frame"),
        nb::arg("torque_coeff") = 0.0,
        R"doc(
        Add a thrust (ForceDim.Thrust) along a frame's z axis at a stage, e.g.
        a rotor. The thrust also applies `torque_coeff` times itself as a
        torque about the same axis, with the sign of the rotor's reaction
        torque.
        Only defined if the model was initialized using an XML file.
        For this method to be called, the model must not be finalized.
        )doc")
      .def("getTotalForces", &Model::nforces, nb::arg("k"), R"doc(
        Get the current number of forces for a stage.
        Only defined if the model was initialized using an XML file.
        )doc")
      .def("getForces", &Model::forces, nb::arg("k"), R"doc(
        Get the linear forces of a stage, in the order they appear in the
        controls.
        )doc")
      .def("getWrenches", &Model::wrenches, nb::arg("k"), R"doc(
        Get the wrenches of a stage, in the order they appear in the controls
        after the linear forces.
        )doc")
      .def("getThrusts", &Model::thrusts, nb::arg("k"), R"doc(
        Get the thrusts of a stage, in the order they appear in the controls
        after the wrenches.
        )doc")
      .def("getStageForces", &Model::stageForces, nb::arg("k"), R"doc(
        Get every force of a stage, as getFullAccelerationVector and
        getActuatedTorqueVector take them.
        )doc")
      .def("getOrderedForceFrames",
           &Model::orderedForceFrames,
           nb::arg("k"),
           "Vector containing frame names, ordered 1-1 with forces for stage k")
      .def("printFramesAndJoints", &Model::printFramesAndJoints, R"doc(
        Print the frames and joints of the model.
        Only defined if the model was initialized using an XML file.
        )doc")
      .def("getOrderedActuatedJoints", &Model::orderedActuatedJoints, R"doc(
        Get an ordered list of the actuated joints of the model.
        Only defined if the model was initialized using an XML file.
        )doc")
      .def(
        "getJointTypes",
        &Model::jointTypes,
        "Types for each joint that is part of the state (including unactuated)")
      .def("hasFrame",
           &Model::hasFrame,
           nb::arg("frame"),
           "Whether the model has a frame with the given name")
      .def("setActuatedJoints",
           &Model::setActuatedJoints,
           nb::arg("actuated_joints"),
           "Set the actuated joint indices vector")
      .def(
        "forwardKinematics",
        [](Model &self, ConstVecXRef q, const std::string &frame)
        {
            if (!self.xml())
            {
                throw std::runtime_error("Model was not loaded from XML");
            }
            if (!self.hasFrame(frame))
            {
                throw std::runtime_error("Provided frame does not exist");
            }
            return self.forwardKinematics(q, frame);
        },
        nb::arg("q"),
        nb::arg("frame"),
        R"doc(
        Perform forward kinematics on the model.
        Only defined if the model was initialized using an XML file.
        )doc")
      .def(
        "forwardKinematicsSE3",
        [](Model &self, ConstVecXRef q, const std::string &frame)
        {
            if (!self.xml())
            {
                throw std::runtime_error("Model was not loaded from XML");
            }
            if (!self.hasFrame(frame))
            {
                throw std::runtime_error("Provided frame does not exist");
            }
            return self.forwardKinematicsSE3(q, frame);
        },
        nb::arg("q"),
        nb::arg("frame"),
        R"doc(
        Perform forward kinematics on the model and return a transformation matrix.
        Only defined if the model was initialized using an XML file.
        )doc")
      .def(
        "forwardDynamics",
        [](Model &self, ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau)
        {
            if (!self.xml())
            {
                throw std::runtime_error("Model was not loaded from XML");
            }
            return self.forwardDynamics(q, v, tau);
        },
        nb::arg("q"),
        nb::arg("v"),
        nb::arg("a"),
        R"doc(
        Perform forward dynamics on the model.
        Only defined if the model was initialized using an XML file.
        )doc")
      .def(
        "forwardDynamics",
        [](Model &self,
           ConstVecXRef q,
           ConstVecXRef v,
           ConstVecXRef tau,
           const std::unordered_map<std::string, std::vector<Vec3>> &forces)
        {
            if (!self.xml())
            {
                throw std::runtime_error("Model was not loaded from XML");
            }
            return self.forwardDynamics(q, v, tau, forces);
        },
        nb::arg("q"),
        nb::arg("v"),
        nb::arg("tau"),
        nb::arg("forces"),
        R"doc(
        Perform forward dynamics on the model with forces.
        Only defined if the model was initialized using an XML file.
        )doc")

      .def(
        "inverseDynamics",
        [](Model &self, ConstVecXRef q, ConstVecXRef v, ConstVecXRef a)
        {
            if (!self.xml())
            {
                throw std::runtime_error("Model was not loaded from XML");
            }
            return self.inverseDynamics(q, v, a);
        },
        nb::arg("q"),
        nb::arg("v"),
        nb::arg("a"),
        R"doc(
        Perform inverse dynamics on the model.
        Only defined if the model was initialized using an XML file.
        )doc")
      .def(
        "inverseDynamics",
        [](Model &self,
           ConstVecXRef q,
           ConstVecXRef v,
           ConstVecXRef a,
           const std::unordered_map<std::string, std::vector<Vec3>> &forces)
        {
            if (!self.xml())
            {
                throw std::runtime_error("Model was not loaded from XML");
            }
            return self.inverseDynamics(q, v, a, forces);
        },
        nb::arg("q"),
        nb::arg("v"),
        nb::arg("a"),
        nb::arg("forces"),
        R"doc(
        Perform inverse dynamics on the model with forces.
        Only defined if the model was initialized using an XML file.
        )doc")
      .def(
        "centerOfMass",
        [](Model &self, ConstVecXRef q)
        {
            if (!self.xml())
            {
                throw std::runtime_error("Model was not loaded from XML");
            }
            return self.centerOfMass(q);
        },
        nb::arg("q"),
        "Get model center of mass for the given configuration")
      .def(
        "frameJacobian",
        [](Model &self,
           ConstVecXRef q,
           const std::string &frame,
           const bool local)
        {
            if (!self.xml())
            {
                throw std::runtime_error("Model was not loaded from XML");
            }
            return self.frameJacobian(q, frame, local);
        },
        nb::arg("q"),
        nb::arg("frame"),
        nb::arg("local") = false,
        "Get a frame jacobian based on the XML model dynamics")
      .def(
        "jacobianCenterOfMass",
        [](Model &self, ConstVecXRef q)
        {
            if (!self.xml())
            {
                throw std::runtime_error("Model was not loaded from XML");
            }
            return self.jacobianCenterOfMass(q);
        },
        nb::arg("q"),
        "Get model center of mass jacobian for the given configuration")
      .def(
        "getAllDynamicParameters",
        [](Model &self)
        {
            if (!self.xml())
            {
                throw std::runtime_error("Model was not loaded from XML");
            }
            return self.getAllDynamicParameters();
        },
        R"doc(
        Returns a stacked vector of the current values of the loaded model's
        dynamic parameters for every link
        This consist of n vectors of size 10, containing the following:
        $\boldsymbol{v} = [m, m_{c,x}, m_{c,y}, m_{c_z}, I_{xx}, I_{xy}, I_{yy}, I_{xz}, I_{yz}, I_{zz}]^\top$ for each link
        )doc")
      .def(
        "setAllDynamicParameters",
        [](Model &self, const VecX &parameters)
        {
            if (!self.xml())
            {
                throw std::runtime_error("Model was not loaded from XML");
            }
            self.setAllDynamicParameters(parameters);
        },
        nb::arg("parameters"),
        R"doc(
        Sets the dynamic parameters for every link of the loaded model to the
        provided stacked vector
        Input:
         - `parameters`: A stacked vector of the dynamic parameters for each 
            link of the model
           )doc")
      .def(
        "getJointTorqueRegressor",
        [](Model &self, ConstVecXRef q, ConstVecXRef v, ConstVecXRef a)
        {
            if (!self.xml())
            {
                throw std::runtime_error("Model was not loaded from XML");
            }
            return self.getJointTorqueRegressor(q, v, a);
        },
        nb::arg("q"),
        nb::arg("v"),
        nb::arg("a"),
        R"doc(
        Computes and returns the joint torque regressor matrix linking the joint 
        torque to the dynamic parameters of each link for the given 
        configuration, velocity and acceleration
        Input:
         - `q`: The model configuration
         - `v`: The model velocity
         - `a`: The model acceleration
            
        Returns: The joint torque regressor matrix  
           )doc")
      .def(
        "getFullAccelerationVector",
        [](Model &self,
           ConstVecXRef x,
           ConstVecXRef u,
           const StageForces &stage_forces)
        {
            if (!self.xml())
            {
                throw std::runtime_error("Model was not loaded from XML");
            }
            if (self.solverMode() == SolverMode::Kinematics)
            {
                throw std::runtime_error(
                  "There is no acceleration in Kinematics mode");
            }
            return self.getFullAccelerationVector(x, u, stage_forces);
        },
        nb::arg("x"),
        nb::arg("u"),
        nb::arg("stage_forces") = StageForces {},
        R"doc(
        Returns the full acceleration vector
        Input:
         - `x`: The model state
         - `u`: The model controls
         - `stage_forces`: The forces the force part of `u` refers to (see
            `getStageForces`); not used in Inverse mode

        Note: For Inverse dynamics mode, this function is trivial, since it only
        returns the non-force part of the control vector
        Note: Not defined in Kinematics mode
        Note: XML-based function
        )doc")
      .def(
        "getActuatedTorqueVector",
        [](Model &self,
           ConstVecXRef x,
           ConstVecXRef u,
           const StageForces &stage_forces)
        {
            if (!self.xml())
            {
                throw std::runtime_error("Model was not loaded from XML");
            }
            if (self.solverMode() == SolverMode::Kinematics)
            {
                throw std::runtime_error(
                  "There is no torque in Kinematics mode");
            }
            return self.getActuatedTorqueVector(x, u, stage_forces);
        },
        nb::arg("x"),
        nb::arg("u"),
        nb::arg("stage_forces") = StageForces {},
        R"doc(
        Returns the actuated joint torques that realize the given controls
        Input:
         - `x`: The model state
         - `u`: The model controls
         - `stage_forces`: The forces the force part of `u` refers to (see
            `getStageForces`); not used in Forward mode

        In Forward mode, the torques are the non-force part of the controls.
        Otherwise they come from the inverse dynamics, accounting for the given
        forces. In Reduced Inverse mode, the full acceleration
        vector is reconstructed first (see `getFullAccelerationVector`)

        Note: Not defined in Kinematics mode
        Note: XML-based function
        )doc")
      .def(
        "neutralPose",
        [](Model &self)
        {
            if (!self.xml())
            {
                throw std::runtime_error("Model was not loaded from XML");
            }
            return self.neutralPose();
        },
        R"doc(
        Get a configuration for the model.
        Only defined if the model was initialized using an XML file.
        )doc")
      .def("setCustomProperties",
           &Model::setCustomProperties,
           "Set custom properties for non-XML models")
      .def("hasCustomProperties",
           &Model::hasCustomProperties,
           "Whether custom properties have been set");
}
}
}
