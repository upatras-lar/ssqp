#include "Checks.hpp"
#include "LinearProblem.hpp"
#include "Test.hpp"
#include "model/stagewise/predefined/Costs.hpp"
#include "solvers/ssqp_sensitivity.hpp"

namespace ssqp
{
namespace tests
{
namespace
{
using solvers::MAX_ITER_REACHED;
using solvers::ssqp_sensitivity;
using solvers::SUCCESS;

constexpr uint   kHorizon = 8;
constexpr double kInitial = 1.0;
constexpr double kLimit   = 0.2;

// ControlBound declared as a box row, which HPIPM merges with duplicates
class BoxControlBound : public ControlBound
{
  public:
    void box_rows(std::vector<model::BoxRow> &out) const override
    {
        out = {
            { 0, 0, true }
        };
    }
};

// ControlBound whose bounds can be moved after a solve
class MovableControlBound : public ControlBound
{
  public:
    VecX lb = VecX::Constant(1, -kLimit);
    VecX ub = VecX::Constant(1, kLimit);

    const VecX &lower_bound() const override
    {
        return lb;
    }
    const VecX &upper_bound() const override
    {
        return ub;
    }
};

template<class Bound>
std::shared_ptr<model::stagewise::StageConstraints> makeBound(uint)
{
    return std::make_shared<Bound>();
}

// Solver whose QP tests can read after a solve
class QPProbe : public solvers::ssqp
{
  public:
    using solvers::ssqp::ssqp;

    const solvers::QPData &qp() const
    {
        return _qp;
    }
};

// Scalar integrator whose controls start at the bound |u| <= kLimit and leave
// it once the state is small, with the bound made by make_bound(k) and added
// `copies` times per stage
template<class MakeBound>
std::shared_ptr<model::Model> boundedIntegrator(uint      copies,
                                                MakeBound make_bound)
{
    model::Model::Config config;
    for (uint k = 0; k <= kHorizon; ++k)
        config.dynamics.push_back(std::make_shared<Integrator>());
    config.stage_cost    = std::make_shared<Quadratic>();
    config.terminal_cost = std::make_shared<Quadratic>();
    config.init_states   = { VecX::Constant(1, kInitial) };
    auto model           = std::make_shared<model::Model>(kHorizon, 1.0);
    for (uint k = 0; k < kHorizon; ++k)
        for (uint i = 0; i < copies; ++i)
            model->addConstraints(k, make_bound(k));
    model->finalize(config);
    return model;
}

// The active rows are the stages whose control sits at the lower bound, held
// there by a positive multiplier
void activeSetMatchesSolution(solvers::ssqp::QPSolverType backend)
{
    auto                 model = boundedIntegrator(1, makeBound<ControlBound>);
    solvers::ssqp        solver(*model, accurateParams(backend));
    solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
    require(solver.solve(guess) == SUCCESS, "Solve state");

    ssqp_sensitivity sensitivity(solver);
    require(sensitivity.update() == SUCCESS, "Reported state");
    require(sensitivity.state() == SUCCESS, "Stored state");
    require(sensitivity.flaggedRows().empty(), "Flagged rows");

    uint active_stages = 0;
    for (uint k = 0; k < kHorizon; ++k)
    {
        const std::string stage = "stage " + std::to_string(k);
        const bool  at_bound    = std::abs(guess.u.stage(k)[0] + kLimit) < 1e-6;
        const auto &rows        = sensitivity.activeRows(k);

        require(rows.size() == (at_bound ? 1u : 0u), "Active rows of " + stage);
        if (at_bound)
        {
            require(rows[0].row == 0, "Active row index of " + stage);
            require(rows[0].side == ssqp_sensitivity::Lower,
                    "Active side of " + stage);
            require(rows[0].mu == guess.mu.stage(k)[0],
                    "Active multiplier of " + stage);
            require(rows[0].mu > 0.0, "Multiplier sign of " + stage);
            ++active_stages;
        }
    }
    require(sensitivity.activeRows(kHorizon).empty(), "Terminal active rows");
    require(active_stages > 0 && active_stages < kHorizon,
            "Both active and inactive stages");
}

// Two box rows bounding the same control leave one active row per stage,
// whose multiplier is that of the single bound
void duplicateBoxRowsMerge(solvers::ssqp::QPSolverType backend)
{
    auto single_model = boundedIntegrator(1, makeBound<BoxControlBound>);
    auto double_model = boundedIntegrator(2, makeBound<BoxControlBound>);

    solvers::ssqp        single_solver(*single_model, accurateParams(backend));
    solvers::ssqp        double_solver(*double_model, accurateParams(backend));
    solvers::ssqp::Guess single_guess(single_model->dims(),
                                      single_model->linear_dims());
    solvers::ssqp::Guess double_guess(double_model->dims(),
                                      double_model->linear_dims());
    require(single_solver.solve(single_guess) == SUCCESS, "Single solve state");
    require(double_solver.solve(double_guess) == SUCCESS, "Double solve state");

    ssqp_sensitivity single(single_solver);
    ssqp_sensitivity duplicated(double_solver);
    single.update();
    duplicated.update();
    require(duplicated.flaggedRows().empty(), "Flagged rows");

    for (uint k = 0; k < kHorizon; ++k)
    {
        const std::string stage    = "stage " + std::to_string(k);
        const auto       &expected = single.activeRows(k);
        const auto       &actual   = duplicated.activeRows(k);

        require(actual.size() == expected.size(), "Active rows of " + stage);
        if (!expected.empty())
        {
            require(actual[0].side == expected[0].side,
                    "Active side of " + stage);
            requireClose(VecX::Constant(1, actual[0].mu),
                         VecX::Constant(1, expected[0].mu),
                         "Merged multiplier of " + stage,
                         1e-5,
                         1e-5);
        }
    }
}

template<class F>
void requireThrows(F function, const std::string &context)
{
    try
    {
        function();
    }
    catch (const std::runtime_error &)
    {
        return;
    }
    throw std::runtime_error(context + " did not throw");
}

// There is nothing to read before a solve, or after one whose returned guess
// was never checked
void unreadableSolves()
{
    auto          model  = boundedIntegrator(1, makeBound<ControlBound>);
    auto          params = accurateParams(solvers::ssqp::ADMM);
    solvers::ssqp solver(*model, params);

    ssqp_sensitivity before(solver);
    requireThrows([&] { before.update(); }, "Update before a solve");

    params.max_iter                    = 1;
    params.skip_last_termination_check = true;
    solvers::ssqp        unchecked(*model, params);
    solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
    require(unchecked.solve(guess) == MAX_ITER_REACHED,
            "Unchecked solve state");

    ssqp_sensitivity after(unchecked);
    requireThrows([&] { after.update(); }, "Update after an unchecked solve");
}

// Moving the bounds of stage 0 after the solve, where the control sits at the
// lower bound, leaves its multiplier pointing at a bound the control is not at
void flaggedRowsOnMovedBounds()
{
    std::shared_ptr<MovableControlBound> first;
    const auto                           make_bound =
      [&first](uint k) -> std::shared_ptr<model::stagewise::StageConstraints>
    {
        auto bound = std::make_shared<MovableControlBound>();
        if (k == 0) first = bound;
        return bound;
    };

    auto                 model = boundedIntegrator(1, make_bound);
    solvers::ssqp        solver(*model, accurateParams(solvers::ssqp::ADMM));
    solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
    require(solver.solve(guess) == SUCCESS, "Solve state");
    require(std::abs(guess.u.stage(0)[0] + kLimit) < 1e-6 &&
              guess.mu.stage(0)[0] > 0.0,
            "Stage 0 held at the lower bound");

    ssqp_sensitivity sensitivity(solver);

    // Expected flag of stage 0 and whether it stays active
    const auto check = [&](ssqp_sensitivity::RowIssue issue,
                           bool active,
                           const std::string &context)
    {
        sensitivity.update();
        const auto &flagged = sensitivity.flaggedRows();
        require(flagged.size() == 1, context + " flag count");
        require(flagged[0].stage == 0 && flagged[0].row == 0,
                context + " flagged row");
        require(flagged[0].issue == issue, context + " issue");
        require(sensitivity.activeRows(0).size() == (active ? 1u : 0u),
                context + " active rows");
    };

    first->lb[0] = -2.5 * kLimit;
    check(ssqp_sensitivity::FarFromBound, false, "Lower bound moved away");

    first->ub[0] = -kLimit;
    check(ssqp_sensitivity::WrongSign, false, "Upper bound moved onto it");

    first->lb[0] = -0.5 * kLimit;
    first->ub[0] = kLimit;
    check(ssqp_sensitivity::Violated, true, "Lower bound moved past it");
}

// A KKTVector has the stages of a Guess, with tangent states, and starts at
// zero
void requireKKTLayout(const model::Model &model, const std::string &name)
{
    const auto                       &dims     = model.dims();
    const auto                       &lin_dims = model.linear_dims();
    const ssqp_sensitivity::KKTVector vector(dims, lin_dims);

    const auto same_layout = [&name](const solvers::FlatVec &actual,
                                     const std::vector<uint> &expected,
                                     const std::string &block)
    {
        require(actual.stages() == expected.size(),
                name + " " + block + " stages");
        for (uint k = 0; k < actual.stages(); ++k)
            require(actual.stage(k).size() == expected[k],
                    name + " " + block + " size of stage " + std::to_string(k));
        require(actual.vec.isZero(0.0), name + " " + block + " zero");
    };

    same_layout(vector.x, lin_dims.stage_state, "x");
    same_layout(vector.u, dims.stage_control, "u");
    same_layout(vector.lambda, lin_dims.stage_state, "lambda");
    same_layout(vector.mu, lin_dims.stage_constraint, "mu");
}

// Floating body that a wrench on every stage turns towards a terminal rotation
std::shared_ptr<model::Model> rotatingBody(uint horizon, const Mat3 &target)
{
    using namespace model::stagewise::predefined::costs;

    model::Model::Structure structure;
    structure.urdf_path =
      "examples/assets/urdf/floating_body/floating_body.urdf";
    structure.free_flyer  = true;
    structure.solver_mode = model::SolverMode::ForwardDynamics;

    auto model = std::make_shared<model::Model>(horizon, 0.05, structure);
    for (uint k = 0; k < horizon; ++k)
    {
        model->addWrench(k, "base_link");
        model->addCost<SquaredControlCost>(k, *model, 1e-3);
        model->addCost<SquaredForceCost>(k, *model, 1e-3);
    }
    model->addCost<FloatingBaseSquaredRotationErrorCost>(horizon,
                                                         *model,
                                                         target,
                                                         50.0);

    VecX init_state = VecX::Zero(model->nq() + model->nv());
    init_state[6]   = 1.0; // Identity quaternion (x, y, z, w)
    model::Model::Config config;
    config.init_states = { init_state };
    model->finalize(config);
    return model;
}

void kktVectorLayout()
{
    auto integrator = boundedIntegrator(1, makeBound<ControlBound>);
    require(integrator->dims().constraint > 0, "Integrator constraint rows");
    requireKKTLayout(*integrator, "Integrator");

    auto floating = rotatingBody(1, Mat3::Identity());
    require(floating->linear_dims().stage_state[1] <
              floating->dims().stage_state[1],
            "Floating body tangent states smaller than its states");
    requireKKTLayout(*floating, "Floating body");
}

// The Hessian blocks of K are those of the returned guess, while the solver's
// blocks at its return are from the guess before it
void hessiansAtReturnedGuess()
{
    constexpr uint horizon = 10;
    const Mat3     target =
      Eigen::AngleAxisd(M_PI / 2.0, Vec3::UnitZ()).toRotationMatrix();
    auto model = rotatingBody(horizon, target);

    auto params      = accurateParams(solvers::ssqp::ADMM);
    params.max_iter  = 100;
    params.tolerance = 1e-4;

    QPProbe              solver(*model, params);
    solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
    require(solver.solve(guess) == SUCCESS, "Solve state");

    ssqp_sensitivity sensitivity(solver);
    sensitivity.update();

    MatX expected;
    model->costs()[horizon]->hessian_xx(guess.x.stage(horizon),
                                        VecX(),
                                        expected);
    requireClose(sensitivity.kkt().Qxx_t,
                 expected,
                 "Terminal Hessian",
                 1e-12,
                 1e-12);
    require((solver.qp().Qxx_t - expected).norm() > 0.0,
            "Solver's terminal Hessian differs");
}

// The Jacobian blocks of K are the solver's at its return, with D and E cut
// down to the active rows
void jacobiansFromSolver()
{
    auto                 model = boundedIntegrator(1, makeBound<ControlBound>);
    QPProbe              solver(*model, accurateParams(solvers::ssqp::ADMM));
    solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
    require(solver.solve(guess) == SUCCESS, "Solve state");

    ssqp_sensitivity sensitivity(solver);
    sensitivity.update();

    const ssqp_sensitivity::KKTMatrix &kkt = sensitivity.kkt();
    const solvers::QPData             &qp  = solver.qp();
    require(kkt.stages.size() == kHorizon, "Stages");

    for (uint k = 0; k < kHorizon; ++k)
    {
        const std::string name  = "stage " + std::to_string(k);
        const auto       &stage = kkt.stages[k];
        const auto       &rows  = sensitivity.activeRows(k);

        require(stage.A == qp.stages[k].A && stage.B == qp.stages[k].B,
                "Dynamics Jacobians of " + name);
        require(stage.D.rows() == rows.size() && stage.E.rows() == rows.size(),
                "Active rows of " + name);
        for (uint j = 0; j < rows.size(); ++j)
            require(stage.D.row(j) == qp.stages[k].D.row(rows[j].row) &&
                      stage.E.row(j) == qp.stages[k].E.row(rows[j].row),
                    "Active row " + std::to_string(j) + " of " + name);
    }
    require(kkt.Dt.rows() == 0, "Terminal active rows");
}
}

void addSensitivityTests(TestContainer &tests)
{
    std::vector<solvers::ssqp::QPSolverType> backends { solvers::ssqp::ADMM };
#ifdef WITH_HPIPM
    backends.push_back(solvers::ssqp::HPIPM);
#endif
#ifdef WITH_PIQP
    backends.push_back(solvers::ssqp::PIQP);
#endif
    for (auto backend : backends)
    {
        const std::string suffix = solvers::ssqp::QPSolverTypeName(backend);
        tests.addTest(std::make_shared<FunctionTest>(
          "Sensitivity_ActiveSet_" + suffix,
          [=] { activeSetMatchesSolution(backend); }));
        tests.addTest(std::make_shared<FunctionTest>(
          "Sensitivity_ActiveSet_DuplicateBoxRows_" + suffix,
          [=] { duplicateBoxRowsMerge(backend); }));
    }
    tests.addTest(std::make_shared<FunctionTest>("Sensitivity_UnreadableSolves",
                                                 unreadableSolves));
    tests.addTest(std::make_shared<FunctionTest>("Sensitivity_FlaggedRows",
                                                 flaggedRowsOnMovedBounds));
    tests.addTest(std::make_shared<FunctionTest>("Sensitivity_KKTVectorLayout",
                                                 kktVectorLayout));
    tests.addTest(
      std::make_shared<FunctionTest>("Sensitivity_KKTHessiansAtReturnedGuess",
                                     hessiansAtReturnedGuess));
    tests.addTest(
      std::make_shared<FunctionTest>("Sensitivity_KKTJacobiansFromSolver",
                                     jacobiansFromSolver));
}
}
}
