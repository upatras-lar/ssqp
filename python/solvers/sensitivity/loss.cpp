#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/pair.h>
#include <nanobind/eigen/dense.h>

#include "solvers/sensitivity/loss.hpp"
#include "../../model/model_reference.hpp"

namespace ssqp
{
namespace python
{
namespace nb = nanobind;

using namespace solvers;
using namespace solvers::sensitivity;

// Visits the costs passed to the loss from Python, or their clones defined in
// Python, so that the garbage collector can free a loss together with them
int loss_tp_traverse(PyObject *self, visitproc visit, void *arg)
{
    Py_VISIT(Py_TYPE(self));

    if (!nb::inst_ready(self))
    {
        return 0;
    }

    const loss *held = nb::inst_ptr<loss>(self);

    std::unordered_set<const void *> visited;
    for (const std::shared_ptr<model::stagewise::MergedStageCost> &stage :
         held->costs())
    {
        if (stage == nullptr)
        {
            continue;
        }

        for (const std::shared_ptr<model::stagewise::StageCost> &cost :
             stage->costs())
        {
            if (int result = visit_python_reference(cost, visited, visit, arg))
            {
                return result;
            }
        }
    }

    return 0;
}

PyType_Slot loss_slots[] = {
    { Py_tp_traverse, (void *)loss_tp_traverse },
    {              0,                        0 }
};

void bind_loss(nb::module_ &m)
{
    nb::class_<loss>(m, "loss", nb::type_slots(loss_slots), R"doc(
        Loss on the solution of an SSQP solve, made of stage costs
        The loss is the sum of its costs over the stages they are added to,
        evaluated at the solution a solver returned, as the costs of a model
        are.

        A frozen loss holds copies of the costs it is given, so that later
        changes to those costs do not reach it. A loss that is not frozen holds
        the costs themselves and follows their changes, so it depends on the
        parameters of any cost it shares with its model.

        The loss gives the seed of its gradient with respect to the solution,
        for `ssqp_sensitivity.adjoint`, and its own gradients with respect to
        the initial state and the parameters of a cost, which add to those of
        `ssqp_sensitivity.initialStateGradient` and
        `ssqp_sensitivity.costGradient`.
        )doc")
      // The model does not refer to the loss, so keeping it alive with the
      // loss forms no cycle
      .def(nb::init<const model::Model &, const bool, const double>(),
           nb::keep_alive<1, 2>(),
           nb::arg("model"),
           nb::arg("frozen"),
           nb::arg("parameter_step") = 6e-6,
           R"doc(
        Initialize a loss on the solutions of a finalized model.
        Parameters:
         - frozen: Whether the loss holds copies of the costs it is given.
         - parameter_step: Step of the central differences that costs without
           an analytic parameter gradient use.
        )doc")
      .def(
        "addCost",
        [](loss &self,
           const uint k,
           const std::shared_ptr<model::stagewise::StageCost> &cost)
        { self.addCost(k, cost); },
        nb::arg("k"),
        nb::arg("cost"),
        R"doc(
        Add a cost for stage k, or a copy of it if the loss is frozen
        Raises if the loss is frozen and the cost cannot be cloned.
        )doc")
      .def(
        "addRunningCost",
        [](loss &self, const std::shared_ptr<model::stagewise::StageCost> &cost)
        { self.addRunningCost(cost); },
        nb::arg("cost"),
        R"doc(
        Add a cost to every non-terminal stage, or a copy of it shared by every
        stage if the loss is frozen
        Raises if the loss is frozen and the cost cannot be cloned.
        )doc")
      .def("frozen",
           &loss::frozen,
           "Whether the loss holds copies of the costs it is given.")
      .def("value",
           &loss::value,
           nb::arg("solver"),
           "Value of the loss at the solution the solver returned.")
      .def(
        "seed",
        [](const loss &self, const ssqp &solver)
        {
            ssqp_sensitivity::KKTVector out(solver.model().dims(),
                                            solver.model().linear_dims());
            self.seed(solver, out);
            return out;
        },
        nb::arg("solver"),
        R"doc(
        Seed of the loss at the solution the solver returned
        Holds the gradient of the loss with respect to the states after
        $\boldsymbol{x}_0$ and the controls, and zero on $\boldsymbol{x}_0$ and the multipliers.
        )doc")
      .def(
        "directInitialStateGradient",
        [](const loss &self, const ssqp &solver)
        {
            VecX out;
            self.directInitialStateGradient(solver, out);
            return out;
        },
        nb::arg("solver"),
        R"doc(
        The loss's own gradient with respect to the initial state $\boldsymbol{x}_0$, at
        the solution the solver returned
        It is with respect to a tangent perturbation of $\boldsymbol{x}_0$, and adds to the
        result of `ssqp_sensitivity.initialStateGradient`.
        )doc")
      .def(
        "directCostGradient",
        [](const loss &self,
           const ssqp &solver,
           model::stagewise::StageCost &cost)
        {
            VecX out;
            self.directCostGradient(solver, cost, out);
            return out;
        },
        nb::arg("solver"),
        nb::arg("cost"),
        R"doc(
        The loss's own gradient with respect to the parameters of a cost, at
        the solution the solver returned
        It sums over every stage the loss holds the cost on, so it is zero
        unless the loss holds the cost itself, which a frozen loss never does.
        It is with respect to a tangent perturbation of the parameters, and
        adds to the result of `ssqp_sensitivity.costGradient`.

        Costs without an analytic parameter gradient use central differences,
        which set their parameters while they run.
        )doc")
      .def(
        "gradient",
        [](const loss &self,
           ssqp_sensitivity &sensitivity,
           const std::vector<std::shared_ptr<model::stagewise::StageCost>>
             &costs,
           const bool update,
           const bool direct)
        {
            VecX         out;
            const double value =
              self.gradient(sensitivity, costs, update, direct, out);
            return std::make_pair(value, out);
        },
        nb::arg("sensitivity"),
        nb::arg("costs"),
        nb::arg("update") = true,
        nb::arg("direct") = true,
        R"doc(
        Value of the loss at the solve the sensitivity reads, and its gradient
        with respect to the parameters of the costs, as a pair
        The gradient of each cost takes `parameter_diff_size()` entries, in
        the order of the costs. It sums over every stage of the model and the
        loss that holds the cost.

        With update, the sensitivity reads the solver's last solve first, and
        raises as `ssqp_sensitivity.update` does. Otherwise it must have read
        the last solve already. `sensitivity.state()` tells how close the
        solve is to a KKT point.

        With direct, the loss's own gradient (see `directCostGradient`) is
        added. It is zero unless the loss holds some of the costs itself.
        )doc");
}
}
}
