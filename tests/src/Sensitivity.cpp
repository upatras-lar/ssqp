#include "Checks.hpp"
#include "LinearProblem.hpp"
#include "Test.hpp"
#include "model/stagewise/predefined/Costs.hpp"
#include "model/terrain/predefined/SlopeTerrain.hpp"
#include "solvers/mpc.hpp"
#include "solvers/sensitivity/loss.hpp"
#include "solvers/sensitivity/ssqp_sensitivity.hpp"

namespace ssqp
{
namespace tests
{
namespace
{
using model::stagewise::predefined::ReferenceFrame;
using solvers::MAX_ITER_REACHED;
using solvers::SUCCESS;
using solvers::sensitivity::ssqp_sensitivity;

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

// Cost 1/2 w (x - r)^2 + 1/2 (x + u)^2 on the scalar integrator, whose
// parameters (w, r) have no analytic gradient
class TrackingCost : public model::stagewise::StageCost
{
  public:
    double w = 2.0, r = 0.3;

    void evaluate(ConstVecXRef x, ConstVecXRef u, VecX &out) const override
    {
        const double sum = x[0] + u.sum();
        out =
          VecX::Constant(1, 0.5 * w * std::pow(x[0] - r, 2) + 0.5 * sum * sum);
    }
    void gradient(ConstVecXRef x, ConstVecXRef u, VecX &dx,
                  VecX &du) const override
    {
        const double sum = x[0] + u.sum();
        dx               = VecX::Constant(1, w * (x[0] - r) + sum);
        du               = VecX::Constant(u.size(), sum);
    }
    void hessian_xx(ConstVecXRef, ConstVecXRef, MatX &h) const override
    {
        h = MatX::Constant(1, 1, w + 1.0);
    }
    void hessian_xu(ConstVecXRef, ConstVecXRef u, MatX &h) const override
    {
        h = MatX::Ones(1, u.size());
    }
    void hessian_uu(ConstVecXRef, ConstVecXRef u, MatX &h) const override
    {
        h = MatX::Ones(u.size(), u.size());
    }

    std::shared_ptr<model::stagewise::StageCost> clone() const override
    {
        return _clone_as<TrackingCost>();
    }

    uint parameter_size() const override
    {
        return 2;
    }
    void parameters(VecX &out) const override
    {
        out.resize(2);
        out << w, r;
    }
    void update_parameters(ConstVecXRef theta) override
    {
        w = theta[0];
        r = theta[1];
    }
};

// Bound x + u >= kMixedLimit, which holds stage 0 on the integrator
constexpr double kMixedLimit = 0.5;
class MixedBound : public ControlBound
{
  public:
    VecX lb = VecX::Constant(1, kMixedLimit);
    VecX ub = VecX::Constant(1, std::numeric_limits<double>::infinity());

    const VecX &lower_bound() const override
    {
        return lb;
    }
    const VecX &upper_bound() const override
    {
        return ub;
    }
    void evaluate(ConstVecXRef x, ConstVecXRef u, VecX &out) const override
    {
        out = x + u;
    }
    void gradient(ConstVecXRef, ConstVecXRef, MatX &dx, MatX &du) const override
    {
        dx = MatX::Ones(1, 1);
        du = MatX::Ones(1, 1);
    }
};

// Integrator with the tracking cost on every stage, twice on stage 2, and the
// mixed bound on every non-terminal stage, twice on stage 0 if doubled
std::shared_ptr<model::Model> trackingIntegrator(
  std::shared_ptr<TrackingCost> &tracking, const bool doubled = false)
{
    tracking = std::make_shared<TrackingCost>();

    model::Model::Config config;
    for (uint k = 0; k <= kHorizon; ++k)
        config.dynamics.push_back(std::make_shared<Integrator>());
    config.stage_cost    = std::make_shared<Quadratic>();
    config.terminal_cost = std::make_shared<Quadratic>();
    config.init_states   = { VecX::Constant(1, kInitial) };

    auto model = std::make_shared<model::Model>(kHorizon, 1.0);
    model->addRunningCost(tracking);
    model->addCost(2, tracking);
    model->addCost(kHorizon, tracking);
    for (uint k = 0; k < kHorizon; ++k) model->addConstraints<MixedBound>(k);
    if (doubled) model->addConstraints<MixedBound>(0);
    model->finalize(config);
    return model;
}

// Random adjoint, zero on the entries that are not unknowns
ssqp_sensitivity::KKTVector randomAdjoint(const model::Model     &model,
                                          const ssqp_sensitivity &sensitivity)
{
    const uint                  horizon = model.horizon();
    ssqp_sensitivity::KKTVector adjoint(model.dims(), model.linear_dims());
    for (uint k = 0; k < horizon; ++k)
    {
        if (k > 0) adjoint.x.stage(k).setRandom();
        adjoint.u.stage(k).setRandom();
        adjoint.lambda.stage(k).setRandom();
    }
    adjoint.x.stage(horizon).setRandom();
    for (uint k = 0; k <= horizon; ++k)
        for (const auto &row : sensitivity.activeRows(k))
            adjoint.mu.stage(k)[row.row] = VecX::Random(1)[0];
    return adjoint;
}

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
    // Uneven weights make the Gauss-Newton Hessian change to first order with
    // the rotation, while even ones leave it constant near the target up to
    // roundoff
    model->addCost<FloatingBaseSquaredRotationErrorCost>(horizon,
                                                         *model,
                                                         target,
                                                         Vec3(50.0, 20.0, 5.0));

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

// The Jacobian blocks of K are the solver's at its return, with the active
// rows of D and E first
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
        require(stage.D.rows() == qp.stages[k].D.rows() &&
                  stage.E.rows() == qp.stages[k].E.rows(),
                "Rows of " + name);
        for (uint j = 0; j < rows.size(); ++j)
            require(stage.D.row(j) == qp.stages[k].D.row(rows[j].row) &&
                      stage.E.row(j) == qp.stages[k].E.row(rows[j].row),
                    "Active row " + std::to_string(j) + " of " + name);
    }
    require(kkt.Dt.rows() == 0, "Terminal active rows");
}

constexpr double kStep = 1e-6;

// Stationarity rows of F along the adjoint, the only rows the costs enter
double costRowsAlongAdjoint(const model::Model                &model,
                            const solvers::ssqp::Guess        &guess,
                            const ssqp_sensitivity::KKTVector &adjoint)
{
    const uint horizon = model.horizon();
    VecX       dx, du;
    double     sum = 0.0;
    for (uint k = 0; k < horizon; ++k)
    {
        model.costs()[k]->gradient(guess.x.stage(k), guess.u.stage(k), dx, du);
        sum += adjoint.x.stage(k).dot(dx) + adjoint.u.stage(k).dot(du);
    }
    model.costs()[horizon]->gradient(guess.x.stage(horizon), VecX(), dx, du);
    return sum + adjoint.x.stage(horizon).dot(dx);
}

// A cost's gradient is -a^T dF/dtheta, with dF/dtheta from central
// differences of F, summed over every stage the cost is on
void costGradientMatchesResidual()
{
    std::shared_ptr<TrackingCost> tracking;
    auto                          model = trackingIntegrator(tracking);
    solvers::ssqp        solver(*model, accurateParams(solvers::ssqp::ADMM));
    solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
    require(solver.solve(guess) == SUCCESS, "Solve state");

    ssqp_sensitivity sensitivity(solver);
    sensitivity.update();
    const ssqp_sensitivity::KKTVector adjoint =
      randomAdjoint(*model, sensitivity);

    VecX theta, gradient, restored;
    tracking->parameters(theta);
    sensitivity.costGradient(adjoint, *tracking, gradient);
    tracking->parameters(restored);
    require(restored == theta, "Parameters restored");

    VecX expected(theta.size());
    for (uint i = 0; i < theta.size(); ++i)
    {
        const VecX step = kStep * VecX::Unit(theta.size(), i);
        tracking->update_parameters(theta + step);
        const double plus = costRowsAlongAdjoint(*model, guess, adjoint);
        tracking->update_parameters(theta - step);
        const double minus = costRowsAlongAdjoint(*model, guess, adjoint);
        expected[i]        = -(plus - minus) / (2.0 * kStep);
    }
    tracking->update_parameters(theta);

    requireClose(gradient, expected, "Cost gradient", 1e-6, 1e-6);
}

// Stage 0 rows of F along the adjoint with the initial state x0, the only
// rows x_0 enters
double initialRowsAlongAdjoint(const model::Model                &model,
                               const ssqp_sensitivity            &sensitivity,
                               const solvers::ssqp::Guess        &guess,
                               const ssqp_sensitivity::KKTVector &adjoint,
                               ConstVecXRef                       x0)
{
    const auto u0 = guess.u.stage(0);
    VecX       dx, du, f, gap;
    MatX       A, B;
    model.costs()[0]->gradient(x0, u0, dx, du);
    model.dynamics()[0]->gradient(x0, u0, A, B);
    model.dynamics()[0]->evaluate(x0, u0, f);
    model.dynamics()[0]->state_right_minus(f, guess.x.stage(1), gap);

    VecX   stationarity = du + B.transpose() * guess.lambda.stage(0);
    double sum          = adjoint.lambda.stage(0).dot(gap);

    const auto &constraints = model.constraints()[0];
    if (constraints != nullptr)
    {
        VecX c;
        MatX D, E;
        constraints->evaluate(x0, u0, c);
        constraints->gradient(x0, u0, D, E);
        for (const auto &row : sensitivity.activeRows(0))
        {
            stationarity -= row.mu * E.row(row.row).transpose();
            sum          += adjoint.mu.stage(0)[row.row] * c[row.row];
        }
    }
    return sum + adjoint.u.stage(0).dot(stationarity);
}

// -a^T dF/dx_0, with dF/dx_0 from central differences in the tangent space
// at x_0
VecX initialStateDifferences(const model::Model                &model,
                             const ssqp_sensitivity            &sensitivity,
                             const solvers::ssqp::Guess        &guess,
                             const ssqp_sensitivity::KKTVector &adjoint)
{
    const auto &dynamics = model.dynamics()[0];
    const VecX  x0       = guess.x.stage(0);
    const uint  n        = dynamics->state_diff_size();

    VecX expected(n), shifted;
    for (uint i = 0; i < n; ++i)
    {
        const VecX step = kStep * VecX::Unit(n, i);
        dynamics->state_right_plus(x0, step, shifted);
        const double plus =
          initialRowsAlongAdjoint(model, sensitivity, guess, adjoint, shifted);
        dynamics->state_right_plus(x0, -step, shifted);
        const double minus =
          initialRowsAlongAdjoint(model, sensitivity, guess, adjoint, shifted);
        expected[i] = -(plus - minus) / (2.0 * kStep);
    }
    return expected;
}

// The x_0 gradient covers the cross Hessian, the dynamics and an active row of
// stage 0
void initialStateGradientMatchesResidual()
{
    std::shared_ptr<TrackingCost> tracking;
    auto                          model = trackingIntegrator(tracking);
    solvers::ssqp        solver(*model, accurateParams(solvers::ssqp::ADMM));
    solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
    require(solver.solve(guess) == SUCCESS, "Solve state");

    ssqp_sensitivity sensitivity(solver);
    sensitivity.update();
    require(!sensitivity.activeRows(0).empty(), "Stage 0 active row");
    const ssqp_sensitivity::KKTVector adjoint =
      randomAdjoint(*model, sensitivity);

    VecX gradient;
    sensitivity.initialStateGradient(adjoint, gradient);
    requireClose(gradient,
                 initialStateDifferences(*model, sensitivity, guess, adjoint),
                 "Initial state gradient",
                 1e-6,
                 1e-6);
}

// On a floating base the x_0 gradient is in the tangent space at x_0
// Only the dynamics rows are seeded, since K leaves out the dynamics Hessian
// products that the u_0 rows would bring in
void initialStateGradientInTangentSpace()
{
    constexpr uint horizon = 10;
    const Mat3     target =
      Eigen::AngleAxisd(M_PI / 2.0, Vec3::UnitZ()).toRotationMatrix();
    auto model = rotatingBody(horizon, target);

    auto params      = accurateParams(solvers::ssqp::ADMM);
    params.max_iter  = 100;
    params.tolerance = 1e-4;

    solvers::ssqp        solver(*model, params);
    solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
    require(solver.solve(guess) == SUCCESS, "Solve state");

    ssqp_sensitivity sensitivity(solver);
    sensitivity.update();
    ssqp_sensitivity::KKTVector adjoint(model->dims(), model->linear_dims());
    adjoint.lambda.stage(0).setRandom();

    VecX gradient;
    sensitivity.initialStateGradient(adjoint, gradient);
    requireClose(gradient,
                 initialStateDifferences(*model, sensitivity, guess, adjoint),
                 "Initial state gradient",
                 1e-4,
                 1e-4);
}

// Gradients through the adjoint match central differences of re-solves, for a
// loss linear in the states and controls and with stage 0 at its bound
void adjointMatchesResolves()
{
    std::shared_ptr<TrackingCost> tracking;
    auto                          model  = trackingIntegrator(tracking);
    const auto                    params = accurateParams(solvers::ssqp::ADMM);

    solvers::ssqp        solver(*model, params);
    solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
    require(solver.solve(guess) == SUCCESS, "Solve state");

    ssqp_sensitivity sensitivity(solver);
    sensitivity.update();
    require(!sensitivity.activeRows(0).empty(), "Stage 0 active row");

    ssqp_sensitivity::KKTVector seed(model->dims(), model->linear_dims());
    for (uint k = 0; k < kHorizon; ++k)
    {
        seed.x.stage(k + 1).setRandom();
        seed.u.stage(k).setRandom();
    }

    ssqp_sensitivity::KKTVector adjoint(model->dims(), model->linear_dims());
    sensitivity.adjoint(seed, adjoint);

    VecX x0_gradient, cost_gradient;
    sensitivity.initialStateGradient(adjoint, x0_gradient);
    sensitivity.costGradient(adjoint, *tracking, cost_gradient);

    // The loss at a new solve from the model's current initial state and cost
    const auto loss = [&]()
    {
        solvers::ssqp        resolver(*model, params);
        solvers::ssqp::Guess resolved(model->dims(), model->linear_dims());
        require(resolver.solve(resolved) == SUCCESS, "Re-solve state");
        return seed.x.vec.dot(resolved.x.vec) + seed.u.vec.dot(resolved.u.vec);
    };

    constexpr double h        = 1e-4;
    const auto      &dynamics = model->dynamics()[0];
    dynamics->set_init_state(VecX::Constant(1, kInitial + h));
    const double x0_plus = loss();
    dynamics->set_init_state(VecX::Constant(1, kInitial - h));
    const double x0_minus = loss();
    dynamics->set_init_state(VecX::Constant(1, kInitial));
    requireClose(x0_gradient,
                 VecX::Constant(1, (x0_plus - x0_minus) / (2.0 * h)),
                 "Initial state gradient",
                 1e-5,
                 1e-5);

    VecX theta;
    tracking->parameters(theta);
    VecX expected(theta.size());
    for (uint i = 0; i < theta.size(); ++i)
    {
        const VecX step = h * VecX::Unit(theta.size(), i);
        tracking->update_parameters(theta + step);
        const double plus = loss();
        tracking->update_parameters(theta - step);
        const double minus = loss();
        expected[i]        = (plus - minus) / (2.0 * h);
    }
    tracking->update_parameters(theta);
    requireClose(cost_gradient, expected, "Cost gradient", 1e-5, 1e-5);
}

// A sensitivity of the MPC helper's solver reads each step, and gives the
// gradients of a plain solve of the same problem from the same initial state
void mpcSolverGradientsMatchSolve()
{
    std::shared_ptr<TrackingCost> tracking, mpc_tracking;
    auto                          model     = trackingIntegrator(tracking);
    auto                          mpc_model = trackingIntegrator(mpc_tracking);
    const auto                    params = accurateParams(solvers::ssqp::ADMM);

    solvers::MPC::Params mpc_params;
    mpc_params.sqp_iters = params.max_iter;
    mpc_params.qp_iters  = params.admm_params.max_iter;
    solvers::MPC     mpc(*mpc_model, mpc_params, params);
    ssqp_sensitivity mpc_sensitivity(mpc.solver());

    ssqp_sensitivity::KKTVector seed(model->dims(), model->linear_dims());
    for (uint k = 0; k < kHorizon; ++k)
    {
        seed.x.stage(k + 1).setRandom();
        seed.u.stage(k).setRandom();
    }

    ssqp_sensitivity::KKTVector adjoint(model->dims(), model->linear_dims());
    ssqp_sensitivity::KKTVector mpc_adjoint(model->dims(),
                                            model->linear_dims());
    VecX x0_gradient, cost_gradient, mpc_x0_gradient, mpc_cost_gradient;

    for (const double initial : { kInitial, 0.5 * kInitial })
    {
        const std::string context = "from " + std::to_string(initial);
        const VecX        state   = VecX::Constant(1, initial);

        model->dynamics()[0]->set_init_state(state);
        solvers::ssqp        solver(*model, params);
        solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
        require(solver.solve(guess) == SUCCESS, "Solve state " + context);

        ssqp_sensitivity sensitivity(solver);
        sensitivity.update();
        sensitivity.adjoint(seed, adjoint);
        sensitivity.initialStateGradient(adjoint, x0_gradient);
        sensitivity.costGradient(adjoint, *tracking, cost_gradient);

        mpc.step(state);
        require(mpc_sensitivity.update() == SUCCESS, "MPC state " + context);
        mpc_sensitivity.adjoint(seed, mpc_adjoint);
        mpc_sensitivity.initialStateGradient(mpc_adjoint, mpc_x0_gradient);
        mpc_sensitivity.costGradient(mpc_adjoint,
                                     *mpc_tracking,
                                     mpc_cost_gradient);

        requireClose(mpc_x0_gradient,
                     x0_gradient,
                     "Initial state gradient " + context,
                     1e-6,
                     1e-6);
        requireClose(mpc_cost_gradient,
                     cost_gradient,
                     "Cost gradient " + context,
                     1e-6,
                     1e-6);
    }
}

// The full gradients of a loss, through the solution and its own, match
// central differences of the loss over re-solves
// The loss holds the tuned tracking cost on every non-terminal stage, as a
// copy if it is frozen, and a tracking cost of its own on the terminal stage
void lossGradientsMatchResolves(const bool frozen)
{
    std::shared_ptr<TrackingCost> tracking;
    auto                          model  = trackingIntegrator(tracking);
    const auto                    params = accurateParams(solvers::ssqp::ADMM);

    solvers::sensitivity::loss tracking_loss(*model, frozen);
    tracking_loss.addRunningCost(tracking);
    tracking_loss.addCost<TrackingCost>(kHorizon)->update_parameters(
      Eigen::Vector2d(1.0, -0.4));

    solvers::ssqp        solver(*model, params);
    solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
    require(solver.solve(guess) == SUCCESS, "Solve state");

    ssqp_sensitivity sensitivity(solver);
    sensitivity.update();

    ssqp_sensitivity::KKTVector seed(model->dims(), model->linear_dims());
    ssqp_sensitivity::KKTVector adjoint(model->dims(), model->linear_dims());
    tracking_loss.seed(solver, seed);
    sensitivity.adjoint(seed, adjoint);

    VecX x0_gradient, x0_direct, cost_gradient, cost_direct;
    sensitivity.initialStateGradient(adjoint, x0_gradient);
    tracking_loss.directInitialStateGradient(solver, x0_direct);
    sensitivity.costGradient(adjoint, *tracking, cost_gradient);
    tracking_loss.directCostGradient(solver, *tracking, cost_direct);

    // Only a loss that holds the tuned cost itself reads its parameters
    require(cost_direct.isZero(0.0) == frozen, "Direct cost gradient");

    // The loss at a new solve from the model's current initial state and cost
    const auto resolved_loss = [&]()
    {
        solvers::ssqp        resolver(*model, params);
        solvers::ssqp::Guess resolved(model->dims(), model->linear_dims());
        require(resolver.solve(resolved) == SUCCESS, "Re-solve state");
        return tracking_loss.value(resolver);
    };

    constexpr double h        = 1e-4;
    const auto      &dynamics = model->dynamics()[0];
    dynamics->set_init_state(VecX::Constant(1, kInitial + h));
    const double x0_plus = resolved_loss();
    dynamics->set_init_state(VecX::Constant(1, kInitial - h));
    const double x0_minus = resolved_loss();
    dynamics->set_init_state(VecX::Constant(1, kInitial));
    requireClose(x0_gradient + x0_direct,
                 VecX::Constant(1, (x0_plus - x0_minus) / (2.0 * h)),
                 "Initial state gradient",
                 1e-5,
                 1e-5);

    VecX theta;
    tracking->parameters(theta);
    VecX expected(theta.size());
    for (uint i = 0; i < theta.size(); ++i)
    {
        const VecX step = h * VecX::Unit(theta.size(), i);
        tracking->update_parameters(theta + step);
        const double plus = resolved_loss();
        tracking->update_parameters(theta - step);
        const double minus = resolved_loss();
        expected[i]        = (plus - minus) / (2.0 * h);
    }
    tracking->update_parameters(theta);
    requireClose(cost_gradient + cost_direct,
                 expected,
                 "Cost gradient",
                 1e-5,
                 1e-5);
}

void frozenLossGradientsMatchResolves()
{
    lossGradientsMatchResolves(true);
}

void liveLossGradientsMatchResolves()
{
    lossGradientsMatchResolves(false);
}

// The gradient of a loss in one call matches its parts, with and without
// update and the loss's own gradient
// The tuned costs are the model's tracking cost, which only a loss that is not
// frozen holds itself, and the loss's own terminal cost, which the model does
// not hold
void lossGradientMatchesParts(const bool frozen)
{
    std::shared_ptr<TrackingCost> tracking;
    auto                          model  = trackingIntegrator(tracking);
    const auto                    params = accurateParams(solvers::ssqp::ADMM);

    solvers::sensitivity::loss tracking_loss(*model, frozen);
    tracking_loss.addRunningCost(tracking);
    const auto own = tracking_loss.addCost<TrackingCost>(kHorizon);
    own->update_parameters(Eigen::Vector2d(1.0, -0.4));

    solvers::ssqp        solver(*model, params);
    solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
    require(solver.solve(guess) == SUCCESS, "Solve state");

    const std::vector<std::shared_ptr<model::stagewise::StageCost>> costs {
        tracking,
        own
    };

    // The full gradient in one call, which updates the sensitivity
    ssqp_sensitivity sensitivity(solver);
    VecX             full;
    const double     value =
      tracking_loss.gradient(sensitivity, costs, true, true, full);

    require(value == tracking_loss.value(solver), "Value");
    require(sensitivity.state() == SUCCESS, "Sensitivity state");

    // The same gradient from its parts
    ssqp_sensitivity::KKTVector seed(model->dims(), model->linear_dims());
    ssqp_sensitivity::KKTVector adjoint(model->dims(), model->linear_dims());
    tracking_loss.seed(solver, seed);
    sensitivity.adjoint(seed, adjoint);

    VecX through_solution(4), own_gradient(4), part;
    for (uint i = 0; i < costs.size(); ++i)
    {
        sensitivity.costGradient(adjoint, *costs[i], part);
        through_solution.segment(2 * i, 2) = part;
        tracking_loss.directCostGradient(solver, *costs[i], part);
        own_gradient.segment(2 * i, 2) = part;
    }

    // Only the model's cost moves the solution, and only the loss's own
    // costs enter it directly
    require(through_solution.segment(2, 2).isZero(0.0), "Own cost on model");
    require(own_gradient.segment(0, 2).isZero(0.0) == frozen,
            "Direct gradient of the model's cost");

    requireClose(full,
                 through_solution + own_gradient,
                 "Full gradient",
                 1e-12,
                 1e-12);

    // Without update it reads the sensitivity as it is, and without direct it
    // leaves out the loss's own gradient
    VecX without_direct;
    tracking_loss.gradient(sensitivity, costs, false, false, without_direct);
    requireClose(without_direct,
                 through_solution,
                 "Gradient without the loss's own",
                 1e-12,
                 1e-12);
}

void frozenLossGradientMatchesParts()
{
    lossGradientMatchesParts(true);
}

void liveLossGradientMatchesParts()
{
    lossGradientMatchesParts(false);
}

// A frozen loss keeps the costs it was given as they were, while a loss that
// is not frozen follows their changes, and a frozen loss refuses costs that
// cannot be cloned
void lossFollowsCostsOnlyWhenNotFrozen()
{
    std::shared_ptr<TrackingCost> tracking;
    auto                          model = trackingIntegrator(tracking);

    solvers::ssqp        solver(*model, accurateParams(solvers::ssqp::ADMM));
    solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
    require(solver.solve(guess) == SUCCESS, "Solve state");

    solvers::sensitivity::loss frozen(*model, true), live(*model, false);
    frozen.addRunningCost(tracking);
    live.addRunningCost(tracking);

    const double frozen_before = frozen.value(solver);
    const double live_before   = live.value(solver);
    require(frozen_before == live_before, "Values before the change");

    tracking->w += 1.0;
    require(frozen.value(solver) == frozen_before, "Frozen loss after it");
    require(live.value(solver) > live_before,
            "Loss that is not frozen after it");
    tracking->w -= 1.0;

    requireThrows([&] { frozen.addCost(0, std::make_shared<Quadratic>()); },
                  "Frozen loss with a cost that cannot be cloned");
    live.addCost(0, std::make_shared<Quadratic>());

    std::shared_ptr<TrackingCost> other_tracking;
    auto                          other = trackingIntegrator(other_tracking);
    solvers::ssqp other_solver(*other, accurateParams(solvers::ssqp::ADMM));
    requireThrows([&] { frozen.value(other_solver); },
                  "Solver on another model");
}

// Two identical active rows make K singular, which update reports
void duplicateRowsMakeKSingular()
{
    std::shared_ptr<TrackingCost> tracking;
    auto                          model = trackingIntegrator(tracking, true);

    solvers::ssqp        solver(*model, accurateParams(solvers::ssqp::ADMM));
    solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
    require(solver.solve(guess) == SUCCESS, "Solve state");

    ssqp_sensitivity sensitivity(solver);
    requireThrows([&] { sensitivity.update(); }, "Update with duplicate rows");
}

// A clone of cost has its type and evaluates exactly like it, and changing
// the clone's parameters leaves those of cost as they were
void requireIndependentClone(model::stagewise::StageCost &cost, ConstVecXRef x,
                             ConstVecXRef u, const uint ndx,
                             const std::string &name)
{
    const std::shared_ptr<model::stagewise::StageCost> copy   = cost.clone();
    const model::stagewise::StageCost                 &copied = *copy;
    require(typeid(copied) == typeid(cost), name + " clone type");

    VecX value(1), copy_value(1);
    cost.evaluate_into(x, u, value);
    copy->evaluate_into(x, u, copy_value);
    requireClose(copy_value, value, name + " clone value", 0.0, 0.0);

    VecX dx = VecX::Zero(ndx), du = VecX::Zero(u.size());
    VecX copy_dx = dx, copy_du = du;
    cost.add_gradient(x, u, dx, du);
    copy->add_gradient(x, u, copy_dx, copy_du);
    requireClose(copy_dx, dx, name + " clone state gradient", 0.0, 0.0);
    requireClose(copy_du, du, name + " clone control gradient", 0.0, 0.0);

    VecX theta, moved, after;
    cost.parameters(theta);
    copy->parameter_right_plus(theta,
                               VecX::Ones(cost.parameter_diff_size()),
                               moved);
    copy->update_parameters(moved);
    cost.parameters(after);
    requireClose(after,
                 theta,
                 name + " parameters after changing the clone",
                 0.0,
                 0.0);
}

// A cost's clone is independent of it, and its analytic parameter gradient
// and parameter gradient product match the central differences of StageCost,
// the product along a random direction, and those restore the parameters
// A nonnegative leading compares only that many leading entries of the
// product
void requireAnalyticParameterGradient(model::stagewise::StageCost &cost,
                                      ConstVecXRef x, ConstVecXRef u,
                                      const uint ndx, const std::string &name,
                                      const int leading = -1)
{
    requireIndependentClone(cost, x, u, ndx, name);

    const VecX s_x = VecX::Random(ndx);
    const VecX s_u = VecX::Random(u.size());

    VecX theta, restored;
    cost.parameters(theta);
    require(theta.size() == cost.parameter_size(), name + " parameter size");

    VecX analytic    = VecX::Zero(cost.parameter_diff_size());
    VecX differences = VecX::Zero(cost.parameter_diff_size());
    cost.add_parameter_gradient_product(x, u, s_x, s_u, 6e-6, analytic);
    cost.model::stagewise::StageCost::add_parameter_gradient_product(
      x,
      u,
      s_x,
      s_u,
      6e-6,
      differences);

    // Rotations are restored up to roundoff, since they pass through a matrix
    cost.parameters(restored);
    requireClose(restored, theta, name + " parameters restored", 1e-14, 0.0);

    const int compared = leading < 0 ? analytic.size() : leading;
    requireClose(analytic.head(compared),
                 differences.head(compared),
                 name + " parameter gradient product",
                 1e-6,
                 1e-6);

    // The parameter gradient of the cost has no approximation, so every entry
    // is compared
    analytic.setZero();
    differences.setZero();
    cost.add_parameter_gradient(x, u, 6e-6, analytic);
    cost.model::stagewise::StageCost::add_parameter_gradient(x,
                                                             u,
                                                             6e-6,
                                                             differences);

    cost.parameters(restored);
    requireClose(restored,
                 theta,
                 name + " parameters restored after the gradient",
                 1e-14,
                 0.0);
    requireClose(analytic,
                 differences,
                 name + " parameter gradient",
                 1e-6,
                 1e-6);
}

// Go2 model whose costs are evaluated at a random state, with a unit base
// quaternion, and random controls
struct Go2Point
{
    model::Model model;
    VecX         x, u;
    uint         ndx;

    explicit Go2Point(
      const model::SolverMode mode = model::SolverMode::ForwardDynamics)
      : model(1, 0.01, go2Structure(mode))
      , x(VecX::Random(model.nq() + model.nv()))
      , u(VecX::Random(model.nu()))
      , ndx(2 * model.nv())
    {
        x.segment(3, 4).normalize();
    }

    static model::Model::Structure go2Structure(const model::SolverMode mode)
    {
        model::Model::Structure structure;
        structure.from_preset = model::presets::Preset::Go2;
        structure.solver_mode = mode;
        return structure;
    }
};

// Positive weights of the given size
VecX randomWeights(const uint size)
{
    return VecX::Random(size).cwiseAbs() + VecX::Constant(size, 0.5);
}

void controlCostParameters()
{
    using model::stagewise::predefined::costs::SquaredControlCost;

    Go2Point           point;
    SquaredControlCost cost(point.model, randomWeights(point.model.nu()));
    requireAnalyticParameterGradient(cost,
                                     point.x,
                                     point.u,
                                     point.ndx,
                                     "SquaredControlCost");
}

void jointCostParameters()
{
    using namespace model::stagewise::predefined::costs;

    Go2Point              point;
    const uint            njoints = point.model.nv() - 6;
    SquaredJointAngleCost angle(point.model, randomWeights(njoints));
    requireAnalyticParameterGradient(angle,
                                     point.x,
                                     point.u,
                                     point.ndx,
                                     "SquaredJointAngleCost");

    SquaredJointVelocityCost velocity(point.model, randomWeights(njoints));
    requireAnalyticParameterGradient(velocity,
                                     point.x,
                                     point.u,
                                     point.ndx,
                                     "SquaredJointVelocityCost");
}

void torqueCostParameters()
{
    using model::stagewise::predefined::costs::SquaredTorqueCost;

    for (const model::SolverMode mode :
         { model::SolverMode::ForwardDynamics,
           model::SolverMode::InverseDynamics,
           model::SolverMode::ReducedInverseDynamics })
    {
        Go2Point          point(mode);
        SquaredTorqueCost cost(point.model, randomWeights(point.model.nu()));
        requireAnalyticParameterGradient(cost,
                                         point.x,
                                         point.u,
                                         point.ndx,
                                         "SquaredTorqueCost");
    }
}

void accelerationCostParameters()
{
    using model::stagewise::predefined::costs::SquaredAccelerationCost;

    for (const model::SolverMode mode :
         { model::SolverMode::ForwardDynamics,
           model::SolverMode::InverseDynamics,
           model::SolverMode::ReducedInverseDynamics })
    {
        // Random torques give large accelerations, so small weights keep the
        // finite differences' roundoff within the tolerance
        Go2Point                point(mode);
        SquaredAccelerationCost cost(point.model,
                                     0.01 * randomWeights(point.model.nv()));
        requireAnalyticParameterGradient(cost,
                                         point.x,
                                         point.u,
                                         point.ndx,
                                         "SquaredAccelerationCost");
    }
}

// The force part of the controls follows the model's controls
void forceCostParameters()
{
    using model::stagewise::predefined::costs::SquaredForceCost;

    Go2Point   point;
    const uint nf = 6;
    const VecX u  = VecX::Random(point.model.nu() + nf);

    SquaredForceCost single(point.model, 0.7);
    requireAnalyticParameterGradient(single,
                                     point.x,
                                     u,
                                     point.ndx,
                                     "SquaredForceCost single weight");

    SquaredForceCost vector(point.model, randomWeights(nf));
    requireAnalyticParameterGradient(vector,
                                     point.x,
                                     u,
                                     point.ndx,
                                     "SquaredForceCost weight vector");
}

// World, fixed and turning axes, which the reference frame tests cover
const std::vector<std::pair<ReferenceFrame, std::string>> &testFrames()
{
    static const std::vector<std::pair<ReferenceFrame, std::string>> frames = {
        {    ReferenceFrame::World, "world" },
        { ReferenceFrame::yaw(0.7), "fixed" },
        {     ReferenceFrame::Base,  "base" },
    };
    return frames;
}

void baseTranslationCostParameters()
{
    using model::stagewise::predefined::costs::
      FloatingBaseSquaredTranslationErrorCost;

    Go2Point point;
    for (const auto &[frame, frame_name] : testFrames())
    {
        FloatingBaseSquaredTranslationErrorCost cost(point.model,
                                                     Vec3::Random(),
                                                     Vec3(randomWeights(3)),
                                                     frame);
        requireAnalyticParameterGradient(
          cost,
          point.x,
          point.u,
          point.ndx,
          "FloatingBaseSquaredTranslationErrorCost " + frame_name);
    }
}

// Frame costs also take the frame's own axes
std::vector<std::pair<ReferenceFrame, std::string>> testFrameAxes()
{
    auto frames = testFrames();
    frames.emplace_back(ReferenceFrame::Local, "local");
    return frames;
}

void frameTranslationCostParameters()
{
    using model::stagewise::predefined::costs::FrameSquaredTranslationErrorCost;

    Go2Point point;
    for (const auto &[frame, frame_name] : testFrameAxes())
    {
        FrameSquaredTranslationErrorCost cost(point.model,
                                              "FL_foot",
                                              Vec3::Random(),
                                              Vec3(randomWeights(3)),
                                              frame);
        requireAnalyticParameterGradient(cost,
                                         point.x,
                                         point.u,
                                         point.ndx,
                                         "FrameSquaredTranslationErrorCost " +
                                           frame_name);
    }
}

void centerOfMassCostParameters()
{
    using model::stagewise::predefined::costs::CenterOfMassTrackingCost;

    Go2Point point;
    for (const auto &[frame, frame_name] : testFrames())
    {
        CenterOfMassTrackingCost cost(point.model,
                                      Vec3::Random(),
                                      Vec3(randomWeights(3)),
                                      frame);
        requireAnalyticParameterGradient(cost,
                                         point.x,
                                         point.u,
                                         point.ndx,
                                         "CenterOfMassTrackingCost " +
                                           frame_name);
    }
}

void velocityCostParameters()
{
    using namespace model::stagewise::predefined::costs;

    Go2Point point;
    for (const auto &[frame, frame_name] : testFrameAxes())
    {
        FloatingBaseSquaredVelocityErrorCost base(point.model,
                                                  Vec6::Random(),
                                                  Vec6(randomWeights(6)),
                                                  frame);
        requireAnalyticParameterGradient(
          base,
          point.x,
          point.u,
          point.ndx,
          "FloatingBaseSquaredVelocityErrorCost " + frame_name);

        FrameSquaredVelocityErrorCost foot(point.model,
                                           "FL_foot",
                                           Vec6::Random(),
                                           Vec6(randomWeights(6)),
                                           frame);
        requireAnalyticParameterGradient(foot,
                                         point.x,
                                         point.u,
                                         point.ndx,
                                         "FrameSquaredVelocityErrorCost " +
                                           frame_name);
    }
}

// On a slope, so that the terrain's gradient enters
void terrainHeightCostParameters()
{
    using model::stagewise::predefined::costs::
      FrameSquaredTerrainHeightErrorCost;

    Go2Point                           point;
    FrameSquaredTerrainHeightErrorCost cost(point.model, "FL_foot", 0.3, 1.7);
    cost.set_terrain(
      model::terrain::make_terrain<model::terrain::predefined::SlopeTerrain>(
        0.3,
        -0.2,
        0.1));
    requireAnalyticParameterGradient(cost,
                                     point.x,
                                     point.u,
                                     point.ndx,
                                     "FrameSquaredTerrainHeightErrorCost");
}

void inverseDistanceCostParameters()
{
    using model::stagewise::predefined::costs::FramesInverseSquaredDistanceCost;

    Go2Point point;
    for (const auto &[frame, frame_name] : testFrames())
    {
        FramesInverseSquaredDistanceCost cost(
          point.model,
          { "FL_foot", "FR_foot", "RL_foot" },
          1.3,
          Vec3(2.0, 3.0, 0.5),
          frame);
        requireAnalyticParameterGradient(cost,
                                         point.x,
                                         point.u,
                                         point.ndx,
                                         "FramesInverseSquaredDistanceCost " +
                                           frame_name);
    }
}

// The reference part of the gradient is Gauss-Newton, exact only at zero
// error, so away from the reference only the weights are compared
void baseRotationCostParameters()
{
    using model::stagewise::predefined::costs::
      FloatingBaseSquaredRotationErrorCost;

    Go2Point   point;
    const Mat3 rotation =
      Eigen::Quaterniond(point.x[6], point.x[3], point.x[4], point.x[5])
        .toRotationMatrix();

    FloatingBaseSquaredRotationErrorCost away(
      point.model,
      Eigen::Quaterniond::UnitRandom().toRotationMatrix(),
      Vec3(randomWeights(3)));
    requireAnalyticParameterGradient(
      away,
      point.x,
      point.u,
      point.ndx,
      "FloatingBaseSquaredRotationErrorCost away",
      3);

    FloatingBaseSquaredRotationErrorCost reached(point.model,
                                                 rotation,
                                                 Vec3(randomWeights(3)));
    requireAnalyticParameterGradient(
      reached,
      point.x,
      point.u,
      point.ndx,
      "FloatingBaseSquaredRotationErrorCost reached");
}

void frameRotationCostParameters()
{
    using model::stagewise::predefined::costs::FrameSquaredRotationErrorCost;

    Go2Point point;
    Mat3     rotation;
    std::tie(std::ignore, rotation) =
      point.model.forwardKinematics(point.x.head(point.model.nq()),
                                    point.model.frameId("FL_foot"));

    FrameSquaredRotationErrorCost away(
      point.model,
      "FL_foot",
      Eigen::Quaterniond::UnitRandom().toRotationMatrix(),
      Vec3(randomWeights(3)));
    requireAnalyticParameterGradient(away,
                                     point.x,
                                     point.u,
                                     point.ndx,
                                     "FrameSquaredRotationErrorCost away",
                                     3);

    FrameSquaredRotationErrorCost reached(point.model,
                                          "FL_foot",
                                          rotation,
                                          Vec3(randomWeights(3)));
    requireAnalyticParameterGradient(reached,
                                     point.x,
                                     point.u,
                                     point.ndx,
                                     "FrameSquaredRotationErrorCost reached");
}

void basePoseCostParameters()
{
    using model::stagewise::predefined::costs::FloatingBaseSquaredPoseErrorCost;

    Go2Point   point;
    const Mat3 rotation =
      Eigen::Quaterniond(point.x[6], point.x[3], point.x[4], point.x[5])
        .toRotationMatrix();

    FloatingBaseSquaredPoseErrorCost away(
      point.model,
      Vec3::Random(),
      Eigen::Quaterniond::UnitRandom().toRotationMatrix(),
      Vec6(randomWeights(6)));
    requireAnalyticParameterGradient(away,
                                     point.x,
                                     point.u,
                                     point.ndx,
                                     "FloatingBaseSquaredPoseErrorCost away",
                                     6);

    FloatingBaseSquaredPoseErrorCost reached(point.model,
                                             Vec3(point.x.head<3>()),
                                             rotation,
                                             Vec6(randomWeights(6)));
    requireAnalyticParameterGradient(
      reached,
      point.x,
      point.u,
      point.ndx,
      "FloatingBaseSquaredPoseErrorCost reached");
}

void framePoseCostParameters()
{
    using model::stagewise::predefined::costs::FrameSquaredPoseErrorCost;

    Go2Point   point;
    const Mat4 pose =
      point.model.forwardKinematicsSE3(point.x.head(point.model.nq()),
                                       point.model.frameId("FL_foot"));

    FrameSquaredPoseErrorCost away(
      point.model,
      "FL_foot",
      Vec3::Random(),
      Eigen::Quaterniond::UnitRandom().toRotationMatrix(),
      Vec6(randomWeights(6)));
    requireAnalyticParameterGradient(away,
                                     point.x,
                                     point.u,
                                     point.ndx,
                                     "FrameSquaredPoseErrorCost away",
                                     6);

    FrameSquaredPoseErrorCost reached(point.model,
                                      "FL_foot",
                                      pose,
                                      Vec6(randomWeights(6)));
    requireAnalyticParameterGradient(reached,
                                     point.x,
                                     point.u,
                                     point.ndx,
                                     "FrameSquaredPoseErrorCost reached");
}

// Revolute and prismatic joints have a constant difference Jacobian, so the
// Gauss-Newton gradient is exact away from the reference
void configurationCostParameters()
{
    using model::stagewise::predefined::costs::SquaredConfigurationErrorCost;

    Go2Point                      point;
    const uint                    njoints = point.model.nv() - 6;
    SquaredConfigurationErrorCost legs(point.model,
                                       VecX::Random(njoints),
                                       randomWeights(njoints));
    requireAnalyticParameterGradient(
      legs,
      point.x,
      point.u,
      point.ndx,
      "SquaredConfigurationErrorCost floating base");

    model::Model::Structure structure;
    structure.from_preset = model::presets::Preset::Panda;
    model::Model arm(1, 0.01, structure);

    const VecX                    x = VecX::Random(arm.nq() + arm.nv());
    const VecX                    u = VecX::Random(arm.nu());
    SquaredConfigurationErrorCost cost(arm,
                                       VecX::Random(arm.nq()),
                                       randomWeights(arm.nv()));
    requireAnalyticParameterGradient(
      cost,
      x,
      u,
      2 * arm.nv(),
      "SquaredConfigurationErrorCost fixed base");
}

// A predefined cost subclassed without its own clone
class SubclassedControlCost
  : public model::stagewise::predefined::costs::SquaredControlCost
{
  public:
    using SquaredControlCost::SquaredControlCost;
};

// Costs without a clone of their own throw instead of being copied as their
// base, while the costs the factory makes clone
void cloneOnlyCopiesWholeCosts()
{
    Go2Point              point;
    SubclassedControlCost subclassed(point.model, 2.0);
    requireThrows([&] { subclassed.clone(); }, "Clone of a subclass");

    Quadratic quadratic;
    requireThrows([&] { quadratic.clone(); }, "Clone of a cost without one");

    // 1/2 (x^T x + u^T u), with outputs that are set and with outputs that
    // are added to
    const auto set_cost = model::stagewise::factory::make_cost(
      { "set" },
      [](ConstVecXRef x, ConstVecXRef u, VecX &out)
      { out = VecX::Constant(1, 0.5 * (x.squaredNorm() + u.squaredNorm())); },
      [](ConstVecXRef x, ConstVecXRef u, VecX &dx, VecX &du)
      {
          dx = x;
          du = u;
      },
      [](ConstVecXRef x, ConstVecXRef, MatX &h)
      { h = MatX::Identity(x.size(), x.size()); },
      [](ConstVecXRef x, ConstVecXRef u, MatX &h)
      { h = MatX::Zero(x.size(), u.size()); },
      [](ConstVecXRef, ConstVecXRef u, MatX &h)
      { h = MatX::Identity(u.size(), u.size()); });
    requireIndependentClone(*set_cost, point.x, point.u, point.x.size(), "set");

    const auto add_cost = model::stagewise::factory::make_add_cost(
      { "add" },
      point.x.size(),
      [](ConstVecXRef x, ConstVecXRef u, VecXRef out)
      { out[0] = 0.5 * (x.squaredNorm() + u.squaredNorm()); },
      [](ConstVecXRef x, ConstVecXRef u, VecXRef dx, VecXRef du)
      {
          dx += x;
          du += u;
      });
    requireIndependentClone(*add_cost, point.x, point.u, point.x.size(), "add");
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
    tests.addTest(std::make_shared<FunctionTest>("Sensitivity_CostGradient",
                                                 costGradientMatchesResidual));
    tests.addTest(
      std::make_shared<FunctionTest>("Sensitivity_InitialStateGradient",
                                     initialStateGradientMatchesResidual));
    tests.addTest(
      std::make_shared<FunctionTest>("Sensitivity_InitialStateGradientTangent",
                                     initialStateGradientInTangentSpace));
    tests.addTest(
      std::make_shared<FunctionTest>("Sensitivity_AdjointMatchesResolves",
                                     adjointMatchesResolves));
    tests.addTest(
      std::make_shared<FunctionTest>("Sensitivity_MPCSolverMatchesSolve",
                                     mpcSolverGradientsMatchSolve));
    tests.addTest(
      std::make_shared<FunctionTest>("Sensitivity_DuplicateRowsMakeKSingular",
                                     duplicateRowsMakeKSingular));
    tests.addTest(std::make_shared<FunctionTest>(
      "Sensitivity_Loss_FrozenGradientsMatchResolves",
      frozenLossGradientsMatchResolves));
    tests.addTest(std::make_shared<FunctionTest>(
      "Sensitivity_Loss_LiveGradientsMatchResolves",
      liveLossGradientsMatchResolves));
    tests.addTest(std::make_shared<FunctionTest>(
      "Sensitivity_Loss_FrozenGradientMatchesParts",
      frozenLossGradientMatchesParts));
    tests.addTest(std::make_shared<FunctionTest>(
      "Sensitivity_Loss_LiveGradientMatchesParts",
      liveLossGradientMatchesParts));
    tests.addTest(std::make_shared<FunctionTest>(
      "Sensitivity_Loss_FollowsCostsOnlyWhenNotFrozen",
      lossFollowsCostsOnlyWhenNotFrozen));
    tests.addTest(
      std::make_shared<FunctionTest>("Sensitivity_Clone_OnlyCopiesWholeCosts",
                                     cloneOnlyCopiesWholeCosts));
    tests.addTest(std::make_shared<FunctionTest>(
      "Sensitivity_CostParameters_SquaredControlCost",
      controlCostParameters));
    tests.addTest(
      std::make_shared<FunctionTest>("Sensitivity_CostParameters_JointCosts",
                                     jointCostParameters));
    tests.addTest(std::make_shared<FunctionTest>(
      "Sensitivity_CostParameters_SquaredTorqueCost",
      torqueCostParameters));
    tests.addTest(std::make_shared<FunctionTest>(
      "Sensitivity_CostParameters_SquaredAccelerationCost",
      accelerationCostParameters));
    tests.addTest(std::make_shared<FunctionTest>(
      "Sensitivity_CostParameters_SquaredForceCost",
      forceCostParameters));
    tests.addTest(std::make_shared<FunctionTest>(
      "Sensitivity_CostParameters_FloatingBaseTranslation",
      baseTranslationCostParameters));
    tests.addTest(std::make_shared<FunctionTest>(
      "Sensitivity_CostParameters_FrameTranslation",
      frameTranslationCostParameters));
    tests.addTest(
      std::make_shared<FunctionTest>("Sensitivity_CostParameters_CenterOfMass",
                                     centerOfMassCostParameters));
    tests.addTest(
      std::make_shared<FunctionTest>("Sensitivity_CostParameters_Velocity",
                                     velocityCostParameters));
    tests.addTest(
      std::make_shared<FunctionTest>("Sensitivity_CostParameters_TerrainHeight",
                                     terrainHeightCostParameters));
    tests.addTest(std::make_shared<FunctionTest>(
      "Sensitivity_CostParameters_InverseDistance",
      inverseDistanceCostParameters));
    tests.addTest(std::make_shared<FunctionTest>(
      "Sensitivity_CostParameters_FloatingBaseRotation",
      baseRotationCostParameters));
    tests.addTest(
      std::make_shared<FunctionTest>("Sensitivity_CostParameters_FrameRotation",
                                     frameRotationCostParameters));
    tests.addTest(std::make_shared<FunctionTest>(
      "Sensitivity_CostParameters_FloatingBasePose",
      basePoseCostParameters));
    tests.addTest(
      std::make_shared<FunctionTest>("Sensitivity_CostParameters_FramePose",
                                     framePoseCostParameters));
    tests.addTest(
      std::make_shared<FunctionTest>("Sensitivity_CostParameters_Configuration",
                                     configurationCostParameters));
}
}
}
