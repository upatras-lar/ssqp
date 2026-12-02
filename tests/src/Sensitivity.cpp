#include "Checks.hpp"
#include "LinearProblem.hpp"
#include "Test.hpp"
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

// Scalar integrator whose controls start at the bound |u| <= kLimit and leave
// it once the state is small, with the bound added `copies` times per stage
std::shared_ptr<model::Model> boundedIntegrator(uint copies, bool box)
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
        {
            if (box) model->addConstraints<BoxControlBound>(k);
            else model->addConstraints<ControlBound>(k);
        }
    model->finalize(config);
    return model;
}

// The active rows are the stages whose control sits at the lower bound, held
// there by a positive multiplier
void activeSetMatchesSolution(solvers::ssqp::QPSolverType backend)
{
    auto                 model = boundedIntegrator(1, false);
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
    auto single_model = boundedIntegrator(1, true);
    auto double_model = boundedIntegrator(2, true);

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
    auto          model  = boundedIntegrator(1, false);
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
}
}
}
