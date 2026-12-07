#include <stdexcept>

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/eigen/dense.h>

#include "solvers/sensitivity/ssqp_sensitivity.hpp"
#include "model/Model.hpp"

namespace ssqp
{
namespace python
{
namespace nb = nanobind;

using namespace solvers;
using namespace solvers::sensitivity;

// Call policy for the constructor of a sensitivity, which refers to the solver
// it is built on. The solver is kept in the instance dictionary, as for
// keep_model, so it stays alive as long as the sensitivity does
struct keep_solver
{
    static void precall(PyObject **, size_t, nb::detail::cleanup_list *) {}

    static void postcall(PyObject **args, size_t, nb::handle)
    {
        nb::setattr(args[0], "_solver", args[1]);
    }
};

void bind_ssqp_sensitivity(nb::module_ &m)
{
    nb::class_<ssqp_sensitivity::KKTVector>(m, "KKTVector", R"doc(
        Vector in the space of the KKT system of an SSQP solution
        Holds a seed g or an adjoint a, which share one layout. Each block is a
        `FlatVec` with the stages of the solver's guess, and pairs with a group
        of rows of the KKT conditions:
         - x: stationarity in $\boldsymbol{x}_k$, as tangent perturbations of $\boldsymbol{x}_k$
         - u: stationarity in $\boldsymbol{u}_k$
         - lambda_: the dynamics from stage k to k + 1
         - mu: constraint row i of stage k, for the active rows

        A seed holds the gradient of the loss with respect to each unknown. The
        x blocks are with respect to the tangent perturbation of $\boldsymbol{x}_k$, so a
        loss on the coefficients of the configuration q, with gradient g, gives
        $J^\top g$ for the configuration part, with J from
        `Model.integrateCoeffWiseJacobian`. The lambda_ and mu blocks are with
        respect to the multipliers in the solver's signs, where a positive mu
        holds a row at its lower bound.

        The entries that are not unknowns are zero in an adjoint and ignored in
        a seed. These are x at stage 0, lambda_ at the last stage and mu at the
        inactive rows. Write to a block through the views `stage` returns.
        )doc")
      .def(
        "__init__",
        [](ssqp_sensitivity::KKTVector *self, const model::Model &model)
        {
            if (!model.finalized())
            {
                throw std::runtime_error("KKTVector: the model must be "
                                         "finalized");
            }

            new (self)
              ssqp_sensitivity::KKTVector(model.dims(), model.linear_dims());
        },
        nb::arg("model"),
        "Initialize a zero vector with the dimensions of a finalized model.")
      .def_ro("x",
              &ssqp_sensitivity::KKTVector::x,
              "Block of the stationarity in the states.")
      .def_ro("u",
              &ssqp_sensitivity::KKTVector::u,
              "Block of the stationarity in the controls.")
      .def_ro("lambda_",
              &ssqp_sensitivity::KKTVector::lambda,
              "Block of the dynamics.")
      .def_ro("mu",
              &ssqp_sensitivity::KKTVector::mu,
              "Block of the constraint rows.");

    nb::class_<ssqp_sensitivity> sensitivity(m,
                                             "ssqp_sensitivity",
                                             nb::dynamic_attr(),
                                             R"doc(
        Gradients of a loss on the solution of an SSQP solve, by implicit
        differentiation of its KKT conditions
        A loss on the solution, with seed g, has the adjoint a, the solution of
        $K^\top a = g$, where K is the KKT matrix of the solution. The adjoint
        gives the gradients of the loss with respect to the initial state and
        the parameters of a cost.

        `update` reads the solver's last solve, and must be called after each
        solve before the gradients are taken.
        )doc");

    nb::enum_<ssqp_sensitivity::BoundSide>(sensitivity,
                                           "BoundSide",
                                           "The bound an active row is at.")
      .value("Lower", ssqp_sensitivity::BoundSide::Lower)
      .value("Upper", ssqp_sensitivity::BoundSide::Upper)
      .value("Equality", ssqp_sensitivity::BoundSide::Equality);

    nb::enum_<ssqp_sensitivity::RowIssue>(sensitivity, "RowIssue", R"doc(
        Why a row breaks the KKT conditions.
        Issues:
         - Violated: Past one of its bounds by more than the distance tolerance.
         - FarFromBound: Has a multiplier but is at neither bound.
         - WrongSign: Is at a bound, but its multiplier's sign points at the
           other one.
        )doc")
      .value("Violated", ssqp_sensitivity::RowIssue::Violated)
      .value("FarFromBound", ssqp_sensitivity::RowIssue::FarFromBound)
      .value("WrongSign", ssqp_sensitivity::RowIssue::WrongSign);

    nb::class_<ssqp_sensitivity::ActiveRow>(sensitivity,
                                            "ActiveRow",
                                            "An active constraint row.")
      .def_ro("row",
              &ssqp_sensitivity::ActiveRow::row,
              "Row of the stage's constraint difference vector.")
      .def_ro("side",
              &ssqp_sensitivity::ActiveRow::side,
              "The bound the row is at.")
      .def_ro("mu",
              &ssqp_sensitivity::ActiveRow::mu,
              "Its multiplier, plus those of the duplicate box rows merged "
              "into it.");

    nb::class_<ssqp_sensitivity::FlaggedRow>(
      sensitivity,
      "FlaggedRow",
      "A constraint row that breaks the KKT conditions.")
      .def_ro("stage", &ssqp_sensitivity::FlaggedRow::stage, "Its stage.")
      .def_ro("row",
              &ssqp_sensitivity::FlaggedRow::row,
              "Row of the stage's constraint difference vector.")
      .def_ro("issue",
              &ssqp_sensitivity::FlaggedRow::issue,
              "Why it breaks the KKT conditions.");

    sensitivity
      .def(
        "__init__",
        [](ssqp_sensitivity *self,
           const ssqp       &solver,
           const double      active_multiplier_tolerance,
           const double      active_distance_tolerance,
           const double      parameter_step)
        {
            ssqp_sensitivity::Params params;

            params.active_multiplier_tolerance = active_multiplier_tolerance;
            params.active_distance_tolerance   = active_distance_tolerance;
            params.parameter_step              = parameter_step;

            new (self) ssqp_sensitivity(solver, params);
        },
        nb::call_policy<keep_solver>(),
        nb::arg("solver"),
        nb::kw_only(),
        nb::arg("active_multiplier_tolerance") = 1e-6,
        nb::arg("active_distance_tolerance")   = -1.0,
        nb::arg("parameter_step")              = 6e-6,
        R"doc(
        Initialize the sensitivity of the solutions of an SSQP solver.
        Parameters:
         - active_multiplier_tolerance: Rows whose multiplier is at most this
           large in magnitude are inactive.
         - active_distance_tolerance: Rows farther than this from their bounds
           are inactive. Use -1.0 for the solver's constraint_tolerance.
         - parameter_step: Step along each parameter tangent direction of the
           central differences costs use when they have no analytic parameter
           gradient product.
        )doc")
      .def("update", &ssqp_sensitivity::update, R"doc(
        Read the solver's last solve
        Finds its active set, builds the KKT matrix K and factors it, and
        returns the state the solve returned, which tells how close its guess
        is to a KKT point.

        Raises if there was no solve, if its returned guess was never checked,
        which happens when it reaches max_iter with
        skip_last_termination_check set, or if K is singular.
        )doc")
      .def("state",
           &ssqp_sensitivity::state,
           "State the solve read by the last update returned.")
      .def("activeRows",
           &ssqp_sensitivity::activeRows,
           nb::arg("k"),
           R"doc(
        Active rows of stage k, where stage horizon is the terminal one
        Duplicate box rows bounding the same entry on the same side are merged
        into the first of them.
        )doc")
      .def("flaggedRows",
           &ssqp_sensitivity::flaggedRows,
           "Rows that break the KKT conditions in the last update.")
      .def(
        "adjoint",
        [](const ssqp_sensitivity &self,
           const ssqp_sensitivity::KKTVector &seed)
        {
            ssqp_sensitivity::KKTVector out = seed;
            self.adjoint(seed, out);
            return out;
        },
        nb::arg("seed"),
        R"doc(
        Adjoint a of the loss with seed g, the solution of $K^\top a = g$
        Returns: the adjoint, which is zero on the entries that are not
        unknowns
        )doc")
      .def(
        "initialStateGradient",
        [](const ssqp_sensitivity &self,
           const ssqp_sensitivity::KKTVector &adjoint)
        {
            VecX out;
            self.initialStateGradient(adjoint, out);
            return out;
        },
        nb::arg("adjoint"),
        R"doc(
        Gradient of the loss with respect to the initial state $\boldsymbol{x}_0$, given the
        adjoint a of the loss
        The result accounts only for the solution moving with $\boldsymbol{x}_0$. If the
        loss also reads $\boldsymbol{x}_0$ directly, the caller must add the loss's own
        gradient with respect to $\boldsymbol{x}_0$ to it.

        It is with respect to a tangent perturbation of $\boldsymbol{x}_0$, so it has the
        size of the tangent state. A loss gradient on the coefficients of the
        configuration is converted in the same way as the seed (see
        `KKTVector`) before it is added.
        )doc")
      .def(
        "costGradient",
        [](ssqp_sensitivity &self,
           const ssqp_sensitivity::KKTVector &adjoint,
           model::stagewise::StageCost &cost)
        {
            VecX out;
            self.costGradient(adjoint, cost, out);
            return out;
        },
        nb::arg("adjoint"),
        nb::arg("cost"),
        R"doc(
        Gradient of the loss with respect to the parameters of a cost, given
        the adjoint a of the loss
        The result accounts only for the solution moving with the parameters.
        If the loss also reads the parameters directly, the caller must add the
        loss's own gradient with respect to them to it.

        One cost object can sit on several stages, or more than once on one
        stage, and all of them share its parameters, so the result sums the
        contributions of every place it sits. It is with respect to a tangent
        perturbation of the parameters, so it has `parameter_diff_size`
        entries.

        Costs without an analytic parameter gradient product use central
        differences, which set their parameters while they run.
        )doc");
}
}
}
