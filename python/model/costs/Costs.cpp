#include <nanobind/nanobind.h>
#include <nanobind/trampoline.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/eigen/dense.h>

#include "model/Model.hpp"
#include "../model_reference.hpp"
#include "model/stagewise/StageCost.hpp"
#include "model/stagewise/predefined/Costs.hpp"

namespace ssqp
{
namespace python
{
namespace nb = nanobind;

using namespace model;
using namespace model::stagewise;
using namespace model::stagewise::predefined;
using namespace model::stagewise::predefined::costs;

struct __attribute__((visibility("default"))) PyStageCost : StageCost
{
    NB_TRAMPOLINE(StageCost, 13);

    void evaluate(ConstVecXRef x, ConstVecXRef u, VecX &out) const override
    {
        try
        {
            nanobind::detail::ticket nb_ticket(nb_trampoline, "evaluate", true);
            out.resize(1);
            out[0] =
              nb::cast<double>(nb_trampoline.base().attr(nb_ticket.key)(x, u));
        }
        catch (const nb::cast_error &e)
        {
            throw std::runtime_error("Type mismatch in Python override of "
                                     "`StageCost::evaluate`: expected a float");
        }
    }

    void gradient(ConstVecXRef x, ConstVecXRef u, VecX &dx,
                  VecX &du) const override
    {
        try
        {
            nanobind::detail::ticket nb_ticket(nb_trampoline, "gradient", true);
            std::tie(dx, du) = nb::cast<std::pair<VecX, VecX>>(
              nb_trampoline.base().attr(nb_ticket.key)(x, u));
        }
        catch (const nb::cast_error &e)
        {
            throw std::runtime_error(
              "Type mismatch in Python override of "
              "`StageCost::gradient`: expected a vector (numpy.ndarray)");
        }
    }

    void hessian_xx(ConstVecXRef x, ConstVecXRef u, MatX &Hxx) const override
    {
        try
        {
            nanobind::detail::ticket nb_ticket(nb_trampoline,
                                               "hessian_xx",
                                               true);
            Hxx =
              nb::cast<MatX>(nb_trampoline.base().attr(nb_ticket.key)(x, u));
        }
        catch (const nb::cast_error &e)
        {
            throw std::runtime_error(
              "Type mismatch in Python override of "
              "`StageCost::hessian_xx`: expected a matrix (numpy.ndarray)");
        }
    }

    void hessian_xu(ConstVecXRef x, ConstVecXRef u, MatX &Hxu) const override
    {
        try
        {
            nanobind::detail::ticket nb_ticket(nb_trampoline,
                                               "hessian_xu",
                                               true);
            Hxu =
              nb::cast<MatX>(nb_trampoline.base().attr(nb_ticket.key)(x, u));
        }
        catch (const nb::cast_error &e)
        {
            throw std::runtime_error(
              "Type mismatch in Python override of "
              "`StageCost::hessian_xu`: expected a matrix (numpy.ndarray)");
        }
    }

    void hessian_uu(ConstVecXRef x, ConstVecXRef u, MatX &Huu) const override
    {
        try
        {
            nanobind::detail::ticket nb_ticket(nb_trampoline,
                                               "hessian_uu",
                                               true);
            Huu =
              nb::cast<MatX>(nb_trampoline.base().attr(nb_ticket.key)(x, u));
        }
        catch (const nb::cast_error &e)
        {
            throw std::runtime_error(
              "Type mismatch in Python override of "
              "`StageCost::hessian_uu`: expected a matrix (numpy.ndarray)");
        }
    }

    // A copy of a Python cost, for its deep copy
    PyStageCost(const StageCost &other) : StageCost(other) {}

    // Uses the Python cost's clone if it has one, and a deep copy otherwise
    // The copy must have the cost's own type, so that a subclass whose base
    // defines clone is not copied as that base
    std::shared_ptr<StageCost> clone() const override
    {
        nanobind::detail::ticket nb_ticket(nb_trampoline, "clone", false);
        nb::handle               self = nb_trampoline.base();

        nb::object copy =
          nb_ticket.key.is_valid()
            ? self.attr(nb_ticket.key)()
            : nb::module_::import_("copy").attr("deepcopy")(self);
        if (!copy.type().is(self.type()))
        {
            throw std::runtime_error("Cost " + _names[0] + " cannot be cloned");
        }

        return nb::cast<std::shared_ptr<StageCost>>(copy);
    }

    uint parameter_size() const override
    {
        try
        {
            NB_OVERRIDE(parameter_size);
        }
        catch (const nb::cast_error &e)
        {
            throw std::runtime_error("Type mismatch in Python override of "
                                     "`StageCost::parameter_size`: expected "
                                     "an int");
        }
    }

    uint parameter_diff_size() const override
    {
        try
        {
            NB_OVERRIDE(parameter_diff_size);
        }
        catch (const nb::cast_error &e)
        {
            throw std::runtime_error("Type mismatch in Python override of "
                                     "`StageCost::parameter_diff_size`: "
                                     "expected an int");
        }
    }

    void parameters(VecX &out) const override
    {
        try
        {
            nanobind::detail::ticket nb_ticket(nb_trampoline,
                                               "parameters",
                                               false);
            if (nb_ticket.key.is_valid())
            {
                out =
                  nb::cast<VecX>(nb_trampoline.base().attr(nb_ticket.key)());
            }
            else
            {
                NBBase::parameters(out);
            }
        }
        catch (const nb::cast_error &e)
        {
            throw std::runtime_error(
              "Type mismatch in Python override of "
              "`StageCost::parameters`: expected a vector (numpy.ndarray)");
        }
    }

    void update_parameters(ConstVecXRef theta) override
    {
        nanobind::detail::ticket nb_ticket(nb_trampoline,
                                           "update_parameters",
                                           false);
        if (nb_ticket.key.is_valid())
        {
            nb_trampoline.base().attr(nb_ticket.key)(theta);
        }
        else
        {
            NBBase::update_parameters(theta);
        }
    }

    void parameter_right_plus(ConstVecXRef theta, ConstVecXRef dtheta,
                              VecX &out) const override
    {
        try
        {
            nanobind::detail::ticket nb_ticket(nb_trampoline,
                                               "parameter_right_plus",
                                               false);
            if (nb_ticket.key.is_valid())
            {
                out = nb::cast<VecX>(
                  nb_trampoline.base().attr(nb_ticket.key)(theta, dtheta));
            }
            else
            {
                NBBase::parameter_right_plus(theta, dtheta, out);
            }
        }
        catch (const nb::cast_error &e)
        {
            throw std::runtime_error(
              "Type mismatch in Python override of "
              "`StageCost::parameter_right_plus`: expected a vector "
              "(numpy.ndarray)");
        }
    }

    // The Python override returns the gradient, which is added to out
    void add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                const double step, VecXRef out) override
    {
        try
        {
            nanobind::detail::ticket nb_ticket(nb_trampoline,
                                               "parameter_gradient",
                                               false);
            if (!nb_ticket.key.is_valid())
            {
                NBBase::add_parameter_gradient(x, u, step, out);
                return;
            }

            const VecX gradient = nb::cast<VecX>(
              nb_trampoline.base().attr(nb_ticket.key)(x, u, step));
            if (gradient.size() != out.size())
            {
                throw std::runtime_error("Python override of "
                                         "`StageCost::parameter_gradient` "
                                         "returned the wrong size");
            }
            out += gradient;
        }
        catch (const nb::cast_error &e)
        {
            throw std::runtime_error(
              "Type mismatch in Python override of "
              "`StageCost::parameter_gradient`: expected a vector "
              "(numpy.ndarray)");
        }
    }

    // The Python override returns the product, which is added to out
    void add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                        ConstVecXRef s_x, ConstVecXRef s_u,
                                        const double step, VecXRef out) override
    {
        try
        {
            nanobind::detail::ticket nb_ticket(nb_trampoline,
                                               "parameter_gradient_product",
                                               false);
            if (!nb_ticket.key.is_valid())
            {
                NBBase::add_parameter_gradient_product(x,
                                                       u,
                                                       s_x,
                                                       s_u,
                                                       step,
                                                       out);
                return;
            }

            const VecX product = nb::cast<VecX>(
              nb_trampoline.base().attr(nb_ticket.key)(x, u, s_x, s_u, step));
            if (product.size() != out.size())
            {
                throw std::runtime_error(
                  "Python override of "
                  "`StageCost::parameter_gradient_product` returned the "
                  "wrong size");
            }
            out += product;
        }
        catch (const nb::cast_error &e)
        {
            throw std::runtime_error(
              "Type mismatch in Python override of "
              "`StageCost::parameter_gradient_product`: expected a vector "
              "(numpy.ndarray)");
        }
    }
};

void bind_Costs(nb::module_ &m)
{
    nb::class_<StageCost, PyStageCost>(m,
                                       "StageCost",
                                       R"doc(
        General abstract constraint function for an optimization stage $k$: $\ell_k(\boldsymbol{x}, \boldsymbol{u})$
        Defines the required functions for a stage cost, while providing 
        default implementations for some
        )doc",
                                       nb::dynamic_attr())
      .def(nb::init())
      .def(nb::init<const std::string &>(), nb::arg("name") = "")
      .def("names", &StageCost::names, "Get all cost names for StageCost.")
      .def("set_enabled", &StageCost::set_enabled, nb::arg("enabled"), R"doc(
        Set enabled status for StageCost
        A stage always keeps at least one cost, so this has no effect if every
        cost on the stage is disabled
      )doc")
      .def("enabled", &StageCost::enabled, "Whether this cost is enabled")
      .def(
        "evaluate",
        [](const StageCost &self, ConstVecXRef x, ConstVecXRef u)
        {
            VecX out;
            self.evaluate(x, u, out);
            return out;
        },
        nb::arg("x"),
        nb::arg("u"),
        R"doc(
        Evaluate function $f(\boldsymbol{x}, \boldsymbol{u})$
        Returns: output vector, $n \times 1$
      )doc")
      .def(
        "gradient",
        [](const StageCost &self, ConstVecXRef x, ConstVecXRef u)
        {
            VecX dx, du;
            self.gradient(x, u, dx, du);
            return nb::make_tuple(dx, du);
        },
        nb::arg("x"),
        nb::arg("u"),
        R"doc(
        Get cost Jacobians with respect to $\boldsymbol{x}$ and $\boldsymbol{u}$, evaluated at
        given $(\boldsymbol{x}, \boldsymbol{u})$: $\nabla_x \ell_k(\boldsymbol{x}, \boldsymbol{u})$ and $\nabla_u \ell_k(\boldsymbol{x}, \boldsymbol{u})$
        Returns:
            dx: gradient with respect to $\boldsymbol{x}$, $n_{dx} \times 1$
            du: gradient with respect to $\boldsymbol{u}$, $n_u \times 1$
        )doc")
      .def(
        "hessian_xx",
        [](const StageCost &self, ConstVecXRef x, ConstVecXRef u)
        {
            MatX Hxx;
            self.hessian_xx(x, u, Hxx);
            return Hxx;
        },
        nb::arg("x"),
        nb::arg("u"),
        R"doc(
        Get cost function hessian matrix with respect to $\boldsymbol{xx}$, evaluated at given
        $(\boldsymbol{x}, \boldsymbol{u})$:
        $\nabla_{xx}^2 \ell_k(\boldsymbol{x}, \boldsymbol{u})$
        Returns:
         Hxx: Hessian matrix, $n_{dx} \times n_{dx}$
        )doc")
      .def(
        "hessian_xu",
        [](const StageCost &self, ConstVecXRef x, ConstVecXRef u)
        {
            MatX Hxu;
            self.hessian_xu(x, u, Hxu);
            return Hxu;
        },
        nb::arg("x"),
        nb::arg("u"),
        R"doc(
        Get cost function hessian matrix with respect to $\boldsymbol{xu}$, evaluated at given
        $(\boldsymbol{x}, \boldsymbol{u})$:
        $\nabla_{xu}^2 \ell_k(\boldsymbol{x}, \boldsymbol{u})$
        Returns:
         Hxu: Hessian matrix, $n_{dx} \times n_u$
        )doc")
      .def(
        "hessian_uu",
        [](const StageCost &self, ConstVecXRef x, ConstVecXRef u)
        {
            MatX Huu;
            self.hessian_uu(x, u, Huu);
            return Huu;
        },
        nb::arg("x"),
        nb::arg("u"),
        R"doc(
        Get cost function hessian matrix with respect to $\boldsymbol{uu}$, evaluated at given
        $(\boldsymbol{x}, \boldsymbol{u})$:
        $\nabla_{uu}^2 \ell_k(\boldsymbol{x}, \boldsymbol{u})$
        Returns:
         Huu: Hessian matrix, $n_u \times n_u$
        )doc")
      .def(
        "clone",
        [](nb::handle self)
        {
            const StageCost &cost = nb::cast<const StageCost &>(self);
            nb::object       copy = nb::cast(cost.clone());

            // The copy of a predefined cost refers to the same model
            if (dynamic_cast<const PyStageCost *>(&cost) == nullptr &&
                nb::hasattr(self, "_model"))
            {
                nb::setattr(copy, "_model", self.attr("_model"));
            }

            return copy;
        },
        R"doc(
        A new copy of the cost, with the same parameters and stage forces, that
        changes independently of it
        Predefined costs can be cloned. A cost defined in Python uses its own
        `clone` if it defines one, which must return a new cost of its exact
        type, and a deep copy otherwise
        Raises if the cost cannot be cloned
        )doc")
      .def(
        "__deepcopy__",
        [](nb::handle self, nb::dict memo)
        {
            const StageCost &cost = nb::cast<const StageCost &>(self);
            if (dynamic_cast<const PyStageCost *>(&cost) == nullptr)
            {
                return self.attr("clone")();
            }

            nb::object copy = nb::inst_alloc(self.type());
            new (nb::inst_ptr<PyStageCost>(copy)) PyStageCost(cost);
            nb::inst_mark_ready(copy);

            memo[nb::int_(reinterpret_cast<uintptr_t>(self.ptr()))] = copy;
            copy.attr("__dict__")
              .attr("update")(nb::module_::import_("copy").attr(
                "deepcopy")(self.attr("__dict__"), memo));

            return copy;
        },
        nb::arg("memo"),
        R"doc(
        Deep copy of the cost
        A cost defined in Python copies its attributes deeply, and a predefined
        cost is cloned
        )doc")
      .def("parameter_size",
           &StageCost::parameter_size,
           R"doc(
        Size of the parameter vector $\boldsymbol{\theta}$ of the cost, such as
        its weights and references
        A cost has no parameters by default
        )doc")
      .def("parameter_diff_size",
           &StageCost::parameter_diff_size,
           R"doc(
        Size of the parameter tangent vector, $n_{d\theta}$
        Defaults to `parameter_size`
        )doc")
      .def(
        "parameters",
        [](const StageCost &self)
        {
            VecX out;
            self.parameters(out);
            return out;
        },
        R"doc(
        Get the parameter vector $\boldsymbol{\theta}$ of the cost
        Returns: parameter vector, $n_\theta \times 1$
        )doc")
      .def("update_parameters",
           &StageCost::update_parameters,
           nb::arg("theta"),
           R"doc(
        Set the parameter vector $\boldsymbol{\theta}$ (size $n_\theta$)
        )doc")
      .def(
        "parameter_right_plus",
        [](const StageCost &self, ConstVecXRef theta, ConstVecXRef dtheta)
        {
            VecX out;
            self.parameter_right_plus(theta, dtheta, out);
            return out;
        },
        nb::arg("theta"),
        nb::arg("dtheta"),
        R"doc(
        The right plus operator $\boldsymbol{\theta} \oplus \boldsymbol{d\theta}$ between parameters and a
        parameter tangent vector
        The parameters may lie on a manifold, like a rotation reference
        Defaults to $\boldsymbol{\theta} + \boldsymbol{d\theta}$
        Returns: parameter vector, $n_\theta \times 1$
        )doc")
      .def(
        "parameter_gradient",
        [](StageCost &self, ConstVecXRef x, ConstVecXRef u, const double step)
        {
            VecX out = VecX::Zero(self.parameter_diff_size());
            self.add_parameter_gradient(x, u, step, out);
            return out;
        },
        nb::arg("x"),
        nb::arg("u"),
        nb::arg("step") = 6e-6,
        R"doc(
        Get the parameter gradient of the cost, $\nabla_{\theta} \ell_k$,
        evaluated at given $(\boldsymbol{x}, \boldsymbol{u})$
        Defaults to central differences of the cost with a step of `step` along
        each parameter tangent direction, which set the parameters while they
        run and restore them afterwards. A cost defined in Python may override
        it with the same arguments
        Returns: gradient, $n_{d\theta} \times 1$
        )doc")
      .def(
        "parameter_gradient_product",
        [](StageCost &self,
           ConstVecXRef x,
           ConstVecXRef u,
           ConstVecXRef s_x,
           ConstVecXRef s_u,
           const double step)
        {
            VecX out = VecX::Zero(self.parameter_diff_size());
            self.add_parameter_gradient_product(x, u, s_x, s_u, step, out);
            return out;
        },
        nb::arg("x"),
        nb::arg("u"),
        nb::arg("s_x"),
        nb::arg("s_u"),
        nb::arg("step") = 6e-6,
        R"doc(
        Get the product of the parameter Jacobian of the cost gradient with
        $\boldsymbol{s}$, $\nabla_{\theta} (\boldsymbol{s}_x^\top \nabla_x \ell_k + \boldsymbol{s}_u^\top \nabla_u \ell_k)$, evaluated at given
        $(\boldsymbol{x}, \boldsymbol{u})$
        Defaults to central differences of the gradient with a step of `step`
        along each parameter tangent direction, which set the parameters while
        they run and restore them afterwards. A cost defined in Python may
        override it with the same arguments
        Returns: product, $n_{d\theta} \times 1$
        )doc");

    nb::class_<SquaredJointAngleCost, StageCost>(m,
                                                 "SquaredJointAngleCost",
                                                 R"doc(
        Predefined squared joint angle cost

        Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot \boldsymbol{x}_{ang} \rVert_2^2$

        where:
         - $\boldsymbol{x}_{ang}$ is the angular (position) part of the state
           Note that this will ignore the first 7 elements if the model has a 
           floating base
         - $\boldsymbol{w}$ is the weight on the angular term

        Assumes:
         - The model joint configuration is the first part of the state vector (size 
           `model.nq()`), appearing after the floating base (if present)
            )doc")
      .def(nb::init<const Model &, const double, const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &, const VecX &, const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def("set_weight",
           static_cast<void (SquaredJointAngleCost::*)(const double)>(
             &SquaredJointAngleCost::set_weight),
           nb::arg("weight"),
           "Sets the same weight on every element.")
      .def("set_weight",
           static_cast<void (SquaredJointAngleCost::*)(const VecX &)>(
             &SquaredJointAngleCost::set_weight),
           nb::arg("weight"),
           "Sets the weight of each element.");

    nb::class_<SquaredJointVelocityCost, StageCost>(m,
                                                    "SquaredJointVelocityCost",
                                                    R"doc(
        Predefined squared joint velocity cost

        Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot \boldsymbol{x}_{vel} \rVert_2^2$

        where:
         - $\boldsymbol{x}_{vel}$ is the velocity part of the state
         - $\boldsymbol{w}$ is the weight on the velocity term

        Assumes:
         - The model joint velocity is the final part of the state vector (size
           `model.nv()`)    
                                                    )doc")
      .def(nb::init<const Model &, const double, const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &, const VecX &, const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def("set_weight",
           static_cast<void (SquaredJointVelocityCost::*)(const double)>(
             &SquaredJointVelocityCost::set_weight),
           nb::arg("weight"),
           "Sets the same weight on every element.")
      .def("set_weight",
           static_cast<void (SquaredJointVelocityCost::*)(const VecX &)>(
             &SquaredJointVelocityCost::set_weight),
           nb::arg("weight"),
           "Sets the weight of each element.");

    nb::class_<SquaredControlCost, StageCost>(m, "SquaredControlCost", R"doc(
        Predefined squared control cost

        Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot \boldsymbol{u}_{ctrl} \rVert_2^2$

        where:
         - $\boldsymbol{u}_{ctrl}$ is the control part of the controls
         - $\boldsymbol{w}$ is the weight on the control term

        Assumes:
         - The model control is the first part of the control vector (size 
           `model.nu()`)
        )doc")
      .def(nb::init<const Model &, const double, const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &, const VecX &, const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def("set_weight",
           static_cast<void (SquaredControlCost::*)(const double)>(
             &SquaredControlCost::set_weight),
           nb::arg("weight"),
           "Sets the same weight on every element.")
      .def("set_weight",
           static_cast<void (SquaredControlCost::*)(const VecX &)>(
             &SquaredControlCost::set_weight),
           nb::arg("weight"),
           "Sets the weight of each element.");

    nb::class_<SquaredTorqueCost, StageCost>(m, "SquaredTorqueCost", R"doc(
        Predefined squared torque cost

        Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot \boldsymbol{\tau} \rVert_2^2$

        where:
         - $\boldsymbol{\tau}$ is the actuated-joint torque of the given state
           and controls (see `Model.getActuatedTorqueVector`), of size
           `model.nu()`
         - $\boldsymbol{w}$ is the weight on the torque term

        The torque depends on the model's solver mode:
         - Forward Dynamics: the non-force part of the controls
         - Inverse Dynamics: the inverse dynamics torque of every joint, base
           included
         - Reduced Inverse Dynamics: the inverse dynamics torque of the
           actuated joints

        Assumes:
         - The model is not in Kinematics mode

        The torque accounts for the forces of the stage the cost is added to,
        which the model passes in when it's finalized. A single instance can
        only be added to several stages if they all have the same forces, so
        construct one instance per stage otherwise
        )doc")
      .def(nb::init<const Model &, const double, const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &, const VecX &, const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def("set_weight",
           static_cast<void (SquaredTorqueCost::*)(const double)>(
             &SquaredTorqueCost::set_weight),
           nb::arg("weight"),
           "Sets the same weight on every element.")
      .def("set_weight",
           static_cast<void (SquaredTorqueCost::*)(const VecX &)>(
             &SquaredTorqueCost::set_weight),
           nb::arg("weight"),
           "Sets the weight of each element.");

    nb::class_<SquaredAccelerationCost, StageCost>(m,
                                                   "SquaredAccelerationCost",
                                                   R"doc(
        Predefined squared acceleration cost

        Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot \boldsymbol{a} \rVert_2^2$

        where:
         - $\boldsymbol{a}$ is the full acceleration of the given state and
           controls (see `Model.getFullAccelerationVector`), of size
           `model.nv()`
         - $\boldsymbol{w}$ is the weight on the acceleration term

        The acceleration depends on the model's solver mode:
         - Forward Dynamics: the forward dynamics acceleration
         - Inverse Dynamics: the non-force part of the controls
         - Reduced Inverse Dynamics: the actuated accelerations in the
           controls, along with the base and unactuated accelerations they
           imply

        Assumes:
         - The model is not in Kinematics mode

        The acceleration accounts for the forces of the stage the cost is added
        to, which the model passes in when it's finalized. A single instance
        can only be added to several stages if they all have the same forces,
        so construct one instance per stage otherwise

        The Hessians use the Gauss-Newton approximation, which drops the
        second derivatives of the acceleration
        )doc")
      .def(nb::init<const Model &, const double, const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &, const VecX &, const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def("set_weight",
           static_cast<void (SquaredAccelerationCost::*)(const double)>(
             &SquaredAccelerationCost::set_weight),
           nb::arg("weight"),
           "Sets the same weight on every element.")
      .def("set_weight",
           static_cast<void (SquaredAccelerationCost::*)(const VecX &)>(
             &SquaredAccelerationCost::set_weight),
           nb::arg("weight"),
           "Sets the weight of each element.");

    nb::class_<SquaredForceCost, StageCost>(m, "SquaredForceCost", R"doc(
        Predefined squared force cost

        Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot \boldsymbol{u}_{f} \rVert_2^2$

        where:
         - $\boldsymbol{u}_{f}$ is the force part of the controls
         - $\boldsymbol{w}$ is the weight on the force term

        Assumes:
         - The model forces make up the second and final part of the control vector,
           following the control part of size `model.nu()`, for any remaining
           elements
        )doc")
      .def(nb::init<const Model &, const double, const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &, const VecX &, const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def("set_weight",
           static_cast<void (SquaredForceCost::*)(const double)>(
             &SquaredForceCost::set_weight),
           nb::arg("weight"),
           "Sets the same weight on every element.")
      .def("set_weight",
           static_cast<void (SquaredForceCost::*)(const VecX &)>(
             &SquaredForceCost::set_weight),
           nb::arg("weight"),
           "Sets the weight of each element.");

    nb::class_<SquaredConfigurationErrorCost, StageCost>(
      m,
      "SquaredConfigurationErrorCost",
      R"doc(
        Predefined squared configuration error cost

        Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot (\boldsymbol{q} - \boldsymbol{q}_d)\rVert_2^2$

        where:
         - $\boldsymbol{q}$ is the configuration part of the state
         - $\boldsymbol{q}_d$ is the desired configuration
         - $\boldsymbol{w}$ is the weight for the configuration error

        Assumes:
         - The model joint configuration is the first part of the state vector (size 
           `model.nq()`)
      )doc")
      .def(nb::init<const Model &,
                    const VecX &,
                    const double,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("desired_configuration"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &,
                    const VecX &,
                    const VecX &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("desired_configuration"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def("set_desired_configuration",
           &SquaredConfigurationErrorCost::set_desired_configuration,
           nb::arg("desired_configuration"),
           "Sets the desired configuration.")
      .def("set_weight",
           static_cast<void (SquaredConfigurationErrorCost::*)(const double)>(
             &SquaredConfigurationErrorCost::set_weight),
           nb::arg("weight"),
           "Sets the same weight on every element.")
      .def("set_weight",
           static_cast<void (SquaredConfigurationErrorCost::*)(const VecX &)>(
             &SquaredConfigurationErrorCost::set_weight),
           nb::arg("weight"),
           "Sets the weight of each element.");

    nb::class_<FloatingBaseSquaredTranslationErrorCost, StageCost>(
      m,
      "FloatingBaseSquaredTranslationErrorCost",
      R"doc(
        Predefined squared floating base translation error cost

        Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot R^\top (\boldsymbol{t}_f - \boldsymbol{t}_d)\rVert_2^2$

        where:
        - $\boldsymbol{t}_f$ is the floating base translation (in $\mathcal{R}^3$)
        - $\boldsymbol{t}_d$ is the desired translation of the floating base (in $\mathcal{R}^3$)
        - $\boldsymbol{w}$ is the weight on the translation error
        - $R$ is the rotation of the reference frame the error is expressed in
        (World, Fixed, Local or Base, identity for World, with Local and Base
        both the base's axes)

        Assumes:
        - The model joint configuration is the first part of the state vector (size
        `model.nq()`)
        - The floating base translation is extracted from the base pose of the model
        state representation
      )doc")
      .def(nb::init<const Model &,
                    const Vec3 &,
                    const double,
                    const ReferenceFrame &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("desired_translation"),
           nb::arg("weight"),
           nb::arg("reference_frame") = ReferenceFrame(ReferenceFrame::World),
           nb::arg("name")            = "")
      .def(nb::init<const Model &,
                    const Vec3 &,
                    const Vec3 &,
                    const ReferenceFrame &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("desired_translation"),
           nb::arg("weight"),
           nb::arg("reference_frame") = ReferenceFrame(ReferenceFrame::World),
           nb::arg("name")            = "")
      .def("set_desired_translation",
           &FloatingBaseSquaredTranslationErrorCost::set_desired_translation,
           nb::arg("desired_translation"),
           "Sets the desired translation.")
      .def("set_reference_frame",
           &FloatingBaseSquaredTranslationErrorCost::set_reference_frame,
           nb::arg("reference_frame"),
           "Sets the reference frame the error is expressed in.")
      .def(
        "set_weight",
        static_cast<void (FloatingBaseSquaredTranslationErrorCost::*)(
          const double)>(&FloatingBaseSquaredTranslationErrorCost::set_weight),
        nb::arg("weight"),
        "Sets the same weight on every element.")
      .def(
        "set_weight",
        static_cast<void (FloatingBaseSquaredTranslationErrorCost::*)(
          const Vec3 &)>(&FloatingBaseSquaredTranslationErrorCost::set_weight),
        nb::arg("weight"),
        "Sets the weight of each element.");

    nb::class_<FloatingBaseSquaredRotationErrorCost, StageCost>(
      m,
      "FloatingBaseSquaredRotationErrorCost",
      R"doc(
        Predefined squared floating base rotation error cost

        Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot \log_{SO(3)}(R_f^\top R_d)\rVert_2^2$

        where:
         - $R_f$ is the floating base rotation (in $\mathit{SO3}$)
         - $R_d$ is the desired rotation of the floating base (in $\mathit{SO3}$)
         - $\boldsymbol{w}$ is the weight on the rotation error

        Assumes:
         - The model joint configuration is the first part of the state vector (size
           `model.nq()`)
         - The floating base orientation is extracted from the base pose of the model
           state representation

      )doc")
      .def(nb::init<const Model &,
                    const Mat3 &,
                    const double,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("desired_rotation"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &,
                    const Mat3 &,
                    const Vec3 &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("desired_rotation"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def("set_desired_rotation",
           &FloatingBaseSquaredRotationErrorCost::set_desired_rotation,
           nb::arg("desired_rotation"),
           "Sets the desired rotation.")
      .def("set_weight",
           static_cast<void (FloatingBaseSquaredRotationErrorCost::*)(
             const double)>(&FloatingBaseSquaredRotationErrorCost::set_weight),
           nb::arg("weight"),
           "Sets the same weight on every element.")
      .def("set_weight",
           static_cast<void (FloatingBaseSquaredRotationErrorCost::*)(
             const Vec3 &)>(&FloatingBaseSquaredRotationErrorCost::set_weight),
           nb::arg("weight"),
           "Sets the weight of each element.");

    nb::class_<FloatingBaseSquaredPoseErrorCost, StageCost>(
      m,
      "FloatingBaseSquaredPoseErrorCost",
      R"doc(
        Predefined squared floating base pose error cost

        Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} D^\top W D$

        where:
         - $D = \log_{SE(3)} T^{-1}T_d$
         - $T$ is the floating base pose (in $\mathit{SE3}$)
         - $T_d$ is the desired floating base pose (in $\mathit{SE3}$)
         - $W$ is a weight matrix, made up of parameters $w_p$ for translation and $w_r$
           for rotation

        Assumes:
         - The model joint configuration is the first part of the state vector (size
           `model.nq()`)

        Parameters $\boldsymbol{\theta}$: the diagonal of $W$, then the desired pose $T_d$ as its
        translation and its rotation as a quaternion (x, y, z, w), with the tangent step
        $T_d \operatorname{Exp}(\boldsymbol{\delta})$, linear part first. The tangent is in the
        frame of $T_d$, so the linear part of a parameter gradient is $R_d^\top$ times the
        gradient with respect to the translation in world coordinates

      )doc")
      .def(nb::init<const Model &,
                    const Mat4 &,
                    const double,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("desired_pose"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &,
                    const Mat4 &,
                    const double,
                    const double,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("desired_pose"),
           nb::arg("translation_weight"),
           nb::arg("rotation_weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &,
                    const Mat4 &,
                    const Vec6 &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("desired_pose"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &,
                    const Vec3 &,
                    const Mat3 &,
                    const double,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("desired_translation"),
           nb::arg("desired_rotation"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &,
                    const Vec3 &,
                    const Mat3 &,
                    const double,
                    const double,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("desired_translation"),
           nb::arg("desired_rotation"),
           nb::arg("translation_weight"),
           nb::arg("rotation_weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &,
                    const Vec3 &,
                    const Mat3 &,
                    const Vec6 &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("desired_translation"),
           nb::arg("desired_rotation"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def("set_desired_pose",
           &FloatingBaseSquaredPoseErrorCost::set_desired_pose,
           nb::arg("desired_pose"),
           "Sets the desired pose.")
      .def("set_desired_translation",
           &FloatingBaseSquaredPoseErrorCost::set_desired_translation,
           nb::arg("desired_translation"),
           "Sets the translation of the desired pose.")
      .def("set_desired_rotation",
           &FloatingBaseSquaredPoseErrorCost::set_desired_rotation,
           nb::arg("desired_rotation"),
           "Sets the rotation of the desired pose.")
      .def("set_translation_weight",
           &FloatingBaseSquaredPoseErrorCost::set_translation_weight,
           nb::arg("translation_weight"),
           "Sets the weight on the translation error.")
      .def("set_rotation_weight",
           &FloatingBaseSquaredPoseErrorCost::set_rotation_weight,
           nb::arg("rotation_weight"),
           "Sets the weight on the rotation error.")
      .def(
        "set_weight",
        static_cast<void (FloatingBaseSquaredPoseErrorCost::*)(const double)>(
          &FloatingBaseSquaredPoseErrorCost::set_weight),
        nb::arg("weight"),
        "Sets the same weight on every element.")
      .def(
        "set_weight",
        static_cast<void (FloatingBaseSquaredPoseErrorCost::*)(const Vec6 &)>(
          &FloatingBaseSquaredPoseErrorCost::set_weight),
        nb::arg("weight"),
        "Sets the weight of each element.");

    nb::class_<FloatingBaseSquaredVelocityErrorCost, StageCost>(
      m,
      "FloatingBaseSquaredVelocityErrorCost",
      R"doc(
        Predefined squared floating base velocity error cost

        Defines the cost term
        $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot (\boldsymbol{v}_b - \boldsymbol{v}_d)\rVert_2^2$

        where:
         - $\boldsymbol{v}_b$ is the floating base velocity (in $\mathcal{R}^6$), with
           its linear and angular parts expressed in the reference frame (Local or
           Base by default, both the base frame, World or Fixed)
         - $\boldsymbol{v}_d$ is the desired floating base velocity (in $\mathcal{R}^6$),
           expressed in the same reference frame
         - $\boldsymbol{w}$ is the weight on the velocity error

        Assumes:
         - The model joint configuration is the first part of the state vector (size
           `model.nq()`)
         - The model joint velocity is the final part of the state vector (size
           `model.nv()`)
      )doc")
      .def(nb::init<const Model &,
                    const Vec6 &,
                    const double,
                    const ReferenceFrame &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("desired_velocity"),
           nb::arg("weight"),
           nb::arg("reference_frame") = ReferenceFrame(ReferenceFrame::Local),
           nb::arg("name")            = "")
      .def(nb::init<const Model &,
                    const Vec6 &,
                    const Vec6 &,
                    const ReferenceFrame &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("desired_velocity"),
           nb::arg("weight"),
           nb::arg("reference_frame") = ReferenceFrame(ReferenceFrame::Local),
           nb::arg("name")            = "")
      .def("set_desired_velocity",
           &FloatingBaseSquaredVelocityErrorCost::set_desired_velocity,
           nb::arg("desired_velocity"),
           "Sets the desired velocity, expressed in the reference frame.")
      .def("set_reference_frame",
           &FloatingBaseSquaredVelocityErrorCost::set_reference_frame,
           nb::arg("reference_frame"),
           "Sets the reference frame the error is expressed in.")
      .def("set_weight",
           static_cast<void (FloatingBaseSquaredVelocityErrorCost::*)(
             const double)>(&FloatingBaseSquaredVelocityErrorCost::set_weight),
           nb::arg("weight"),
           "Sets the same weight on every element.")
      .def("set_weight",
           static_cast<void (FloatingBaseSquaredVelocityErrorCost::*)(
             const Vec6 &)>(&FloatingBaseSquaredVelocityErrorCost::set_weight),
           nb::arg("weight"),
           "Sets the weight of each element.");

    nb::class_<FrameSquaredTranslationErrorCost, StageCost>(
      m,
      "FrameSquaredTranslationErrorCost",
      R"doc(
        Predefined squared frame translation error cost

        Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot R^\top (\boldsymbol{t} - \boldsymbol{t}_d)\rVert_2^2$

        where:
         - $\boldsymbol{t}$ is the frame translation for a given frame of the model (in $\mathcal{R}^3$)
         - $\boldsymbol{t}_d$ is the desired translation for that frame (in $\mathcal{R}^3$)
         - $\boldsymbol{w}$ is the weight on the translation error
         - $R$ is the rotation of the reference frame the error is expressed in
           (World, Fixed, Local or Base, identity for World)

        Assumes:
         - The model joint configuration is the first part of the state vector (size
           `model.nq()`)
      )doc")
      .def(nb::init<const Model &,
                    const std::string &,
                    const Vec3 &,
                    const double,
                    const ReferenceFrame &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("frame"),
           nb::arg("desired_translation"),
           nb::arg("weight"),
           nb::arg("reference_frame") = ReferenceFrame(ReferenceFrame::World),
           nb::arg("name")            = "")
      .def(nb::init<const Model &,
                    const std::string &,
                    const Vec3 &,
                    const Vec3 &,
                    const ReferenceFrame &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("frame"),
           nb::arg("desired_translation"),
           nb::arg("weight"),
           nb::arg("reference_frame") = ReferenceFrame(ReferenceFrame::World),
           nb::arg("name")            = "")
      .def("set_desired_translation",
           &FrameSquaredTranslationErrorCost::set_desired_translation,
           nb::arg("desired_translation"),
           "Sets the desired translation.")
      .def("set_reference_frame",
           &FrameSquaredTranslationErrorCost::set_reference_frame,
           nb::arg("reference_frame"),
           "Sets the reference frame the error is expressed in.")
      .def(
        "set_weight",
        static_cast<void (FrameSquaredTranslationErrorCost::*)(const double)>(
          &FrameSquaredTranslationErrorCost::set_weight),
        nb::arg("weight"),
        "Sets the same weight on every element.")
      .def(
        "set_weight",
        static_cast<void (FrameSquaredTranslationErrorCost::*)(const Vec3 &)>(
          &FrameSquaredTranslationErrorCost::set_weight),
        nb::arg("weight"),
        "Sets the weight of each element.");

    nb::class_<FrameSquaredTerrainHeightErrorCost, StageCost>(
      m,
      "FrameSquaredTerrainHeightErrorCost",
      R"doc(
        Predefined squared frame terrain height error cost

        Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} w^2 (p_z - h(p_x, p_y) - d_d)^2$

        where:
         - $\boldsymbol{p}$ is the frame translation for a given frame of the model (in $\mathcal{R}^3$)
         - $h$ is the height of the terrain at the frame's horizontal position, the
           model's terrain unless the cost is given one of its own
         - $d_d$ is the desired height of the frame above the terrain
         - $w$ is the weight on the height error

        Assumes:
         - The model joint configuration is the first part of the state vector (size
           `model.nq()`)
      )doc")
      .def(nb::init<const Model &,
                    const std::string &,
                    const double,
                    const double,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("frame"),
           nb::arg("desired_height"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def("set_desired_height",
           &FrameSquaredTerrainHeightErrorCost::set_desired_height,
           nb::arg("desired_height"),
           "Sets the desired height above the terrain.")
      .def("set_weight",
           &FrameSquaredTerrainHeightErrorCost::set_weight,
           nb::arg("weight"),
           "Sets the weight of each element.")
      .def("set_terrain",
           &FrameSquaredTerrainHeightErrorCost::set_terrain,
           nb::arg("terrain").none(),
           R"doc(
        Sets the terrain this cost measures the frame's height above in place
        of the model's terrain
        Passing `None` restores the model's terrain
        )doc");

    nb::class_<FrameSquaredRotationErrorCost, StageCost>(
      m,
      "FrameSquaredRotationErrorCost",
      R"doc(
        Predefined squared frame rotation error cost

        Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert w \log_{SO(3)}R^\top R_d\rVert_2^2$

        where:
         - $R$ is the frame rotation for a given frame of the model (in $\mathit{SO3}$)
         - $R_d$ is the desired rotation for that frame (in $\mathit{SO3}$)
         - $\boldsymbol{w}$ is the weight on the rotation error

        Assumes:
         - The model joint configuration is the first part of the state vector (size 
           `model.nq()`)
      )doc")
      .def(nb::init<const Model &,
                    const std::string &,
                    const Mat3 &,
                    const double,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("frame"),
           nb::arg("desired_rotation"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &,
                    const std::string &,
                    const Mat3 &,
                    const Vec3 &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("frame"),
           nb::arg("desired_rotation"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def("set_desired_rotation",
           &FrameSquaredRotationErrorCost::set_desired_rotation,
           nb::arg("desired_rotation"),
           "Sets the desired rotation.")
      .def("set_weight",
           static_cast<void (FrameSquaredRotationErrorCost::*)(const double)>(
             &FrameSquaredRotationErrorCost::set_weight),
           nb::arg("weight"),
           "Sets the same weight on every element.")
      .def("set_weight",
           static_cast<void (FrameSquaredRotationErrorCost::*)(const Vec3 &)>(
             &FrameSquaredRotationErrorCost::set_weight),
           nb::arg("weight"),
           "Sets the weight of each element.");

    nb::class_<FrameSquaredPoseErrorCost, StageCost>(
      m,
      "FrameSquaredPoseErrorCost",
      R"doc(
        Predefined squared frame pose error cost

        Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} D^\top W D$

        where:
         - $D = \log_{SE(3)} T^{-1}T_d$
         - $T$ is the frame pose for a given frame of the model (in $\mathit{SE3}$)
         - $T_d$ is the desired pose for that frame (in $\mathit{SE3}$)
         - $W$ is a weight matrix, made up of parameters $w_p$ for translation and $w_r$
           for rotation

        Assumes:
         - The model joint configuration is the first part of the state vector (size
           `model.nq()`)

        Parameters $\boldsymbol{\theta}$: the diagonal of $W$, then the desired pose $T_d$ as its
        translation and its rotation as a quaternion (x, y, z, w), with the tangent step
        $T_d \operatorname{Exp}(\boldsymbol{\delta})$, linear part first. The tangent is in the
        frame of $T_d$, so the linear part of a parameter gradient is $R_d^\top$ times the
        gradient with respect to the translation in world coordinates
      )doc")
      .def(nb::init<const Model &,
                    const std::string &,
                    const Mat4 &,
                    const double,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("frame"),
           nb::arg("desired_pose"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &,
                    const std::string &,
                    const Mat4 &,
                    const double,
                    const double,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("frame"),
           nb::arg("desired_pose"),
           nb::arg("translation_weight"),
           nb::arg("rotation_weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &,
                    const std::string &,
                    const Mat4 &,
                    const Vec6 &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("frame"),
           nb::arg("desired_pose"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &,
                    const std::string &,
                    const Vec3 &,
                    const Mat3 &,
                    const double,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("frame"),
           nb::arg("desired_translation"),
           nb::arg("desired_rotation"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &,
                    const std::string &,
                    const Vec3 &,
                    const Mat3 &,
                    const double,
                    const double,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("frame"),
           nb::arg("desired_translation"),
           nb::arg("desired_rotation"),
           nb::arg("translation_weight"),
           nb::arg("rotation_weight"),
           nb::arg("name") = "")
      .def(nb::init<const Model &,
                    const std::string &,
                    const Vec3 &,
                    const Mat3 &,
                    const Vec6 &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("frame"),
           nb::arg("desired_translation"),
           nb::arg("desired_rotation"),
           nb::arg("weight"),
           nb::arg("name") = "")
      .def("set_desired_pose",
           &FrameSquaredPoseErrorCost::set_desired_pose,
           nb::arg("desired_pose"),
           "Sets the desired pose.")
      .def("set_desired_translation",
           &FrameSquaredPoseErrorCost::set_desired_translation,
           nb::arg("desired_translation"),
           "Sets the translation of the desired pose.")
      .def("set_desired_rotation",
           &FrameSquaredPoseErrorCost::set_desired_rotation,
           nb::arg("desired_rotation"),
           "Sets the rotation of the desired pose.")
      .def("set_translation_weight",
           &FrameSquaredPoseErrorCost::set_translation_weight,
           nb::arg("translation_weight"),
           "Sets the weight on the translation error.")
      .def("set_rotation_weight",
           &FrameSquaredPoseErrorCost::set_rotation_weight,
           nb::arg("rotation_weight"),
           "Sets the weight on the rotation error.")
      .def("set_weight",
           static_cast<void (FrameSquaredPoseErrorCost::*)(const double)>(
             &FrameSquaredPoseErrorCost::set_weight),
           nb::arg("weight"),
           "Sets the same weight on every element.")
      .def("set_weight",
           static_cast<void (FrameSquaredPoseErrorCost::*)(const Vec6 &)>(
             &FrameSquaredPoseErrorCost::set_weight),
           nb::arg("weight"),
           "Sets the weight of each element.");

    nb::class_<FrameSquaredVelocityErrorCost, StageCost>(
      m,
      "FrameSquaredVelocityErrorCost",
      R"doc(
        Predefined squared frame velocity error cost

        Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot (\boldsymbol{v}_f - \boldsymbol{v}_d)\rVert_2^2$

        where:
         - $\boldsymbol{v}_f$ is the frame velocity for a given frame of the model
           (in $\mathcal{R}^6$), with its linear and angular parts expressed in the
           reference frame (World by default, Local, Fixed or Base)
         - $\boldsymbol{v}_d$ is the desired velocity for that frame (in $\mathcal{R}^6$),
           expressed in the same reference frame
         - $\boldsymbol{w}$ is the weight on the velocity error

        Assumes:
         - The model joint configuration is the first part of the state vector (size
           `model.nq()`)
         - The model joint velocity is the final part of the state vector (size
           `model.nv()`)
      )doc")
      .def(nb::init<const Model &,
                    const std::string &,
                    const Vec6 &,
                    const double,
                    const ReferenceFrame &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("frame"),
           nb::arg("desired_velocity"),
           nb::arg("weight"),
           nb::arg("reference_frame") = ReferenceFrame(ReferenceFrame::World),
           nb::arg("name")            = "")
      .def(nb::init<const Model &,
                    const std::string &,
                    const Vec6 &,
                    const Vec6 &,
                    const ReferenceFrame &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("frame"),
           nb::arg("desired_velocity"),
           nb::arg("weight"),
           nb::arg("reference_frame") = ReferenceFrame(ReferenceFrame::World),
           nb::arg("name")            = "")
      .def("set_desired_velocity",
           &FrameSquaredVelocityErrorCost::set_desired_velocity,
           nb::arg("desired_velocity"),
           "Sets the desired velocity, expressed in the reference frame.")
      .def("set_reference_frame",
           &FrameSquaredVelocityErrorCost::set_reference_frame,
           nb::arg("reference_frame"),
           "Sets the reference frame the error is expressed in.")
      .def("set_weight",
           static_cast<void (FrameSquaredVelocityErrorCost::*)(const double)>(
             &FrameSquaredVelocityErrorCost::set_weight),
           nb::arg("weight"),
           "Sets the same weight on every element.")
      .def("set_weight",
           static_cast<void (FrameSquaredVelocityErrorCost::*)(const Vec6 &)>(
             &FrameSquaredVelocityErrorCost::set_weight),
           nb::arg("weight"),
           "Sets the weight of each element.");

    nb::class_<CenterOfMassTrackingCost, StageCost>(m,
                                                    "CenterOfMassTrackingCost",
                                                    R"doc(
        Predefined center of mass (CoM) tracking cost

        Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \frac{1}{2} \lVert \boldsymbol{w} \odot R^\top (\boldsymbol{c} - \boldsymbol{c}_r)\rVert_2^2$

        where:
         - $\boldsymbol{c}$ is the center of mass for the model (in $\mathcal{R}^3$)
         - $\boldsymbol{c}_r$ is the reference point for the center of mass (in $\mathcal{R}^3$)
         - $R$ is the rotation of the reference frame the error is expressed in
           (World, Fixed or Base, identity for World)

        Assumes:
         - The model joint configuration is the first part of the state vector (size
           `model.nq()`)
                                                    )doc")
      .def(nb::init<const Model &,
                    const Vec3 &,
                    const double,
                    const ReferenceFrame &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("cref"),
           nb::arg("weight"),
           nb::arg("reference_frame") = ReferenceFrame(ReferenceFrame::World),
           nb::arg("name")            = "")
      .def(nb::init<const Model &,
                    const Vec3 &,
                    const Vec3 &,
                    const ReferenceFrame &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("cref"),
           nb::arg("weight"),
           nb::arg("reference_frame") = ReferenceFrame(ReferenceFrame::World),
           nb::arg("name")            = "")
      .def("set_reference_frame",
           &CenterOfMassTrackingCost::set_reference_frame,
           nb::arg("reference_frame"),
           "Sets the reference frame the error is expressed in.")
      .def("set_weight",
           static_cast<void (CenterOfMassTrackingCost::*)(const double)>(
             &CenterOfMassTrackingCost::set_weight),
           nb::arg("weight"),
           "Sets the same weight on every element.")
      .def("set_weight",
           static_cast<void (CenterOfMassTrackingCost::*)(const Vec3 &)>(
             &CenterOfMassTrackingCost::set_weight),
           nb::arg("weight"),
           "Sets the weight of each element.")
      .def("set_cref",
           &CenterOfMassTrackingCost::set_cref,
           nb::arg("cref"),
           "Sets the reference point for the center of mass.");

    nb::class_<FramesInverseSquaredDistanceCost, StageCost>(
      m,
      "FramesInverseSquaredDistanceCost",
      R"doc(
        Predefined frames squared inverse distance cost

        Defines the cost term $\ell(\boldsymbol{x}, \boldsymbol{u}) = \sum_{i < j} \frac{w}{2 \lVert \boldsymbol{\sigma} \odot R^\top (\boldsymbol{t}_i - \boldsymbol{t}_j)\rVert_2^2}$

        where:
         - $\boldsymbol{t}_i$ is the frame translation for frame $i$ of the model (in $\mathcal{R}^3$)
         - $w$ is the weight on the translation error
         - $\boldsymbol{\sigma}$ is the distance scale, a per-axis vector (in $\mathcal{R}^3$) determining the
           scaling factor for each axis; the factors work in an inverse manner, i.e.
           larger values place less importance on an axis, while smaller ones place
           more
         - $R$ is the rotation of the reference frame whose axes the distance scale
           applies along (World, Fixed or Base, identity for World)

        Assumes:
         - The model joint configuration is the first part of the state vector (size
           `model.nq()`)
      )doc")
      .def(nb::init<const Model &,
                    const std::vector<std::string> &,
                    const double,
                    const double,
                    const ReferenceFrame &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("frames"),
           nb::arg("weight"),
           nb::arg("distance_scale")  = 100.0,
           nb::arg("reference_frame") = ReferenceFrame(ReferenceFrame::World),
           nb::arg("name")            = "")
      .def(nb::init<const Model &,
                    const std::vector<std::string> &,
                    const double,
                    const Vec3 &,
                    const ReferenceFrame &,
                    const std::string &>(),
           nb::call_policy<keep_model>(),
           nb::arg("model"),
           nb::arg("frames"),
           nb::arg("weight"),
           nb::arg("distance_scale"),
           nb::arg("reference_frame") = ReferenceFrame(ReferenceFrame::World),
           nb::arg("name")            = "")
      .def(
        "set_reference_frame",
        &FramesInverseSquaredDistanceCost::set_reference_frame,
        nb::arg("reference_frame"),
        "Sets the reference frame whose axes the distance scale applies along.")
      .def(
        "set_weight",
        static_cast<void (FramesInverseSquaredDistanceCost::*)(const double)>(
          &FramesInverseSquaredDistanceCost::set_weight),
        nb::arg("weight"),
        "Sets the weight.")
      .def(
        "set_distance_scale",
        static_cast<void (FramesInverseSquaredDistanceCost::*)(const double)>(
          &FramesInverseSquaredDistanceCost::set_distance_scale),
        nb::arg("distance_scale"),
        "Sets the same distance scale on every axis.")
      .def(
        "set_distance_scale",
        static_cast<void (FramesInverseSquaredDistanceCost::*)(const Vec3 &)>(
          &FramesInverseSquaredDistanceCost::set_distance_scale),
        nb::arg("distance_scale"),
        "Sets the distance scale of each axis.");
}
}
}
