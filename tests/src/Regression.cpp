#include "Regression.hpp"
#include "LinearProblem.hpp"
#include "solvers/mpc.hpp"
#include "model/stagewise/predefined/Costs.hpp"
#include "model/stagewise/predefined/Constraints.hpp"
#include "model/terrain/predefined/HeightmapTerrain.hpp"
#include "model/terrain/predefined/SlopeTerrain.hpp"
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <tuple>

namespace ssqp
{
namespace tests
{
namespace
{
void solverKnownSolution(solvers::ssqp::QPSolverType backend, uint horizon,
                         bool bounded)
{
    auto                 model  = integratorProblem(horizon, 1.0, bounded);
    auto                 params = accurateParams(backend);
    solvers::ssqp        solver(*model, params);
    solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
    for (double initial : { 1.0, -1.0, 0.7 })
    {
        for (uint k = 0; k <= horizon; ++k)
            model->setInitState(k, VecX::Constant(1, initial));
        for (uint k = 0; k < horizon; ++k)
            model->setInitControl(k, VecX::Constant(1, 0.15));
        solver.reinitialize();
        const auto state = solver.solve(guess);
        require(
          state == solvers::SUCCESS,
          "SSQP must converge (" + solvers::to_string(state) + ", iterations=" +
            std::to_string(solver.convergenceData().iterations) + ", gap=" +
            std::to_string(solver.convergenceData().trajectory_stage_gap) +
            ", constraint=" +
            std::to_string(
              solver.convergenceData().trajectory_constraint_violation) +
            ")");
        auto expected = integratorSolution(horizon, initial);
        if (bounded)
        {
            // H=2: both controls saturate for these initial states.
            double u = initial > 0 ? -0.2 : 0.2;
            expected.second.setConstant(u);
            for (uint k = 0; k <= horizon; ++k)
                expected.first[k] = initial + k * u;
        }
        checkTrajectory(guess.x, guess.u, expected.first, expected.second);
        const auto cd = solver.convergenceData();
        require(std::abs(cd.trajectory_cost -
                         0.5 * (expected.first.squaredNorm() +
                                expected.second.squaredNorm())) < 2e-5,
                "Reported objective");
        require(cd.trajectory_stage_gap < 2e-6 &&
                  cd.trajectory_constraint_violation < 2e-6,
                "Reported feasibility");
        require(cd.iteration_data.size() == cd.iterations,
                "Iteration history must describe this solve");
        require(guess.lambda.vec.allFinite() && guess.mu.vec.allFinite(),
                "Finite multipliers");
    }
}

void mpcKnownSolution(solvers::ssqp::QPSolverType backend, uint horizon,
                      bool parallel = false)
{
    auto                 model  = integratorProblem(horizon, 0.0);
    auto                 params = accurateParams(backend, parallel);
    solvers::MPC::Params mp;
    mp.sqp_iters             = 20;
    mp.qp_iters              = 10000;
    mp.keep_convergence_data = true;
    solvers::MPC mpc(*model, mp, params);
    uint         calls = 0;
    for (double initial : { 1.0, -0.8, 0.4, 1.2 })
    {
        const auto expected = integratorSolution(horizon, initial);
        auto       result   = mpc.step(VecX::Constant(1, initial));
        checkTrajectory(result.first,
                        result.second,
                        expected.first,
                        expected.second);
        require(mpc.getConvergenceData().size() == ++calls,
                "One convergence record per step");
        require(mpc.getConvergenceData().back().iteration_data.size() <=
                  mp.sqp_iters,
                "No accumulated iterations");
    }
    // Exercise all initialization and step overloads with deliberately different
    // nonoptimal guesses. Compare the result to the same independent solution.
    std::vector<VecX> x(horizon + 1, VecX::Constant(1, -0.6));
    std::vector<VecX> u(horizon, VecX::Constant(1, 0.1));
    auto              expected = integratorSolution(horizon, -0.6);
    auto              result   = mpc.step(x, u);
    checkTrajectory(result.first,
                    result.second,
                    expected.first,
                    expected.second);
    solvers::FlatVec fx(horizon + 1, x), fu(horizon, u);
    result = mpc.step(fx, fu);
    checkTrajectory(result.first,
                    result.second,
                    expected.first,
                    expected.second);
    mpc.reinitialize(x, u);
    result = mpc.step();
    checkTrajectory(result.first,
                    result.second,
                    expected.first,
                    expected.second);
    mpc.reinitialize(fx, fu);
    result = mpc.step();
    checkTrajectory(result.first,
                    result.second,
                    expected.first,
                    expected.second);
    mpc.reinitialize(VecX::Constant(1, 0.9));
    result   = mpc.step();
    expected = integratorSolution(horizon, 0.9);
    checkTrajectory(result.first,
                    result.second,
                    expected.first,
                    expected.second);
    require(mpc.getConvergenceData().size() == calls + 5,
            "History for every overload");
}

void mpcFeedbackGains(solvers::ssqp::QPSolverType backend, uint horizon)
{
    auto                 model  = integratorProblem(horizon, 0.0);
    auto                 params = accurateParams(backend);
    solvers::MPC::Params mp;
    mp.sqp_iters = 20;
    mp.qp_iters  = 10000;
    solvers::MPC mpc(*model, mp, params);
    bool         unsolved_throws = false;
    try
    {
        mpc.feedbackGain(0);
    }
    catch (const std::runtime_error &)
    {
        unsolved_throws = true;
    }
    require(unsolved_throws, "No feedback gain before the first step");
    const VecX expected = integratorGains(horizon);
    for (double initial : { 1.0, -0.8 })
    {
        mpc.step(VecX::Constant(1, initial));
        for (uint k = 0; k < horizon; ++k)
        {
            const MatX K = mpc.feedbackGain(k);
            require(K.rows() == 1 && K.cols() == 1, "Feedback gain shape");
            requireClose(K,
                         expected.segment(k, 1),
                         "Feedback gain at stage " + std::to_string(k));
        }
    }
    bool out_of_range = false;
    try
    {
        mpc.feedbackGain(horizon);
    }
    catch (const std::out_of_range &)
    {
        out_of_range = true;
    }
    require(out_of_range, "No feedback gain past the last control stage");
}

#ifdef WITH_PIQP
void piqpFeedbackGainUnavailable()
{
    auto                 model = integratorProblem(2, 0.0);
    solvers::MPC::Params mp;
    mp.sqp_iters = 20;
    mp.qp_iters  = 10000;
    solvers::MPC mpc(*model, mp, accurateParams(solvers::ssqp::PIQP));
    mpc.step(VecX::Ones(1));
    bool threw = false;
    try
    {
        mpc.feedbackGain(0);
    }
    catch (const std::runtime_error &)
    {
        threw = true;
    }
    require(threw, "PIQP has no feedback gain");
}
#endif

#ifdef WITH_HPIPM
void hpipmActiveBoundGains()
{
    // Both controls saturate, so they no longer respond to the state
    auto                 model = integratorProblem(2, 1.0, true);
    solvers::MPC::Params mp;
    mp.sqp_iters = 20;
    mp.qp_iters  = 10000;
    solvers::MPC mpc(*model, mp, accurateParams(solvers::ssqp::HPIPM));
    mpc.step(VecX::Ones(1));
    for (uint k = 0; k < 2; ++k)
        requireClose(mpc.feedbackGain(k),
                     MatX::Zero(1, 1),
                     "Saturated feedback gain at stage " + std::to_string(k),
                     1e-4);
}
#endif

void mpcDimensionChanges(solvers::ssqp::QPSolverType backend)
{
    auto model = integratorProblem(2, 1.0);
    std::vector<std::shared_ptr<model::stagewise::StageConstraints>> bounds;
    // Toggle components of merged constraints, as in robot MPC applications.
    for (uint k = 0; k < 2; ++k)
    {
        bounds.push_back(model->addConstraints<ControlBound>(k));
        model->addConstraints<ControlBound>(k, 2.0);
    }
    model->updateDimensions();
    auto                 params = accurateParams(backend);
    solvers::MPC::Params mp;
    mp.sqp_iters = 20;
    mp.qp_iters  = 10000;
    // Repeated destruction and rebuilding is also exercised under LeakSanitizer.
    for (int lifetime = 0; lifetime < 8; ++lifetime)
    {
        solvers::MPC mpc(*model, mp, params);
        for (int cycle = 0; cycle < 6; ++cycle)
        {
            bool enabled = cycle % 2 == 0;
            for (uint k = 0; k < 2; ++k) bounds[k]->set_enabled(enabled);
            // Cover callers that update dimensions themselves before step().
            if (cycle % 3 == 0) model->updateDimensions();
            mpc.reinitialize(VecX::Ones(1));
            auto result   = mpc.step();
            auto expected = integratorSolution(2, 1.0);
            if (enabled)
            {
                expected.first << 1, 0.8, 0.6;
                expected.second << -0.2, -0.2;
            }
            checkTrajectory(result.first,
                            result.second,
                            expected.first,
                            expected.second);
            require(model->linear_dims().constraint == (enabled ? 4u : 2u),
                    "Constraint dimensions updated");
        }
        require(mpc.getConvergenceData().empty(), "History disabled");
    }
}

void costToggling()
{
    auto a      = std::make_shared<Quadratic>();
    auto b      = std::make_shared<Quadratic>();
    auto c      = std::make_shared<Quadratic>();
    auto merged = std::make_shared<model::stagewise::MergedStageCost>();
    merged->add(a);
    merged->add(b);
    merged->add(c);
    const VecX x = VecX::Constant(1, 2.0), u = VecX::Constant(1, 0.0);
    // Each enabled cost contributes 0.5 * |x|^2 = 2
    auto value = [&]()
    {
        VecX l;
        merged->evaluate(x, u, l);
        return l[0];
    };
    auto grad  = [&]()
    {
        VecX dx, du;
        merged->gradient(x, u, dx, du);
        return dx[0];
    };

    require(std::abs(value() - 6.0) < 1e-12, "Three enabled costs");
    b->set_enabled(false);
    require(std::abs(value() - 4.0) < 1e-12, "Middle cost disabled");
    a->set_enabled(false);
    require(std::abs(value() - 2.0) < 1e-12, "First two costs disabled");
    require(std::abs(grad() - 2.0) < 1e-12,
            "Gradient of the only enabled cost");
    c->set_enabled(false);
    require(value() > 0.0, "One cost is kept when all are disabled");
    b->set_enabled(true);
    require(std::abs(value() - 2.0) < 1e-12, "Re-enabled cost");

    bool threw = false;
    try
    {
        merged->set_enabled(false);
    }
    catch (const std::runtime_error &)
    {
        threw = true;
    }
    require(threw, "Merged costs cannot be toggled directly");
}

void constraintToggling()
{
    auto model = integratorProblem(2, 1.0);
    auto lone  = model->addConstraints<ControlBound>(0);
    lone->set_enabled(false);
    model->updateDimensions();
    require(model->linear_dims().constraint == 0u,
            "Disabling a lone constraint removes it");
    lone->set_enabled(true);
    model->updateDimensions();
    require(model->linear_dims().constraint == 1u,
            "Enabling a lone constraint restores it");

    bool threw = false;
    try
    {
        model->constraints()[0]->set_enabled(false);
    }
    catch (const std::runtime_error &)
    {
        threw = true;
    }
    require(threw, "Combined constraints cannot be toggled directly");
}

// Constraints with n rows, of which the first ndc make up their difference,
// and everything scaled by s, so each one's place in a merged stack shows
class ScaledRows : public model::stagewise::StageConstraints
{
  public:
    ScaledRows(uint n, uint ndc, double s)
      : _n(n)
      , _ndc(ndc)
      , _s(s)
      , _lb(VecX::Constant(n, -s))
      , _ub(VecX::Constant(n, s))
    {
    }
    uint output_size() const override
    {
        return _n;
    }
    uint constraint_diff_size() const override
    {
        return _ndc;
    }
    void right_minus(ConstVecXRef x, ConstVecXRef y, VecX &out) const override
    {
        out = (x - y).head(_ndc);
    }
    const VecX &lower_bound() const override
    {
        return _lb;
    }
    const VecX &upper_bound() const override
    {
        return _ub;
    }
    void evaluate(ConstVecXRef x, ConstVecXRef, VecX &out) const override
    {
        out = _s * x[0] * VecX::LinSpaced(_n, 1.0, _n);
    }
    void gradient(ConstVecXRef, ConstVecXRef, MatX &dx, MatX &du) const override
    {
        dx = _s * VecX::LinSpaced(_ndc, 1.0, _ndc);
        du = MatX::Constant(_ndc, 1, -_s);
    }
    void hessprod_xx(ConstVecXRef, ConstVecXRef, ConstVecXRef mu,
                     MatX &h) const override
    {
        h = MatX::Constant(1, 1, _s * mu.sum());
    }
    void hessprod_xu(ConstVecXRef, ConstVecXRef, ConstVecXRef mu,
                     MatX &h) const override
    {
        h = MatX::Constant(1, 1, 2.0 * _s * mu.sum());
    }
    void hessprod_uu(ConstVecXRef, ConstVecXRef, ConstVecXRef mu,
                     MatX &h) const override
    {
        h = MatX::Constant(1, 1, 3.0 * _s * mu.sum());
    }

  private:
    uint   _n, _ndc;
    double _s;
    VecX   _lb, _ub;
};

void mergedConstraintStacking()
{
    auto a = std::make_shared<ScaledRows>(2, 2, 1.0);
    auto b = std::make_shared<ScaledRows>(3, 1, 10.0);
    auto c = std::make_shared<ScaledRows>(1, 1, 100.0);

    model::stagewise::MergedStageConstraints merged;
    merged.add(a);
    merged.add(b);
    merged.add(c);

    const VecX x = VecX::Constant(1, 2.0), u = VecX::Constant(1, 0.5);
    auto       same = [](const MatX &m1, const MatX &m2)
    {
        return m1.rows() == m2.rows() && m1.cols() == m2.cols() &&
               (m1 - m2).norm() < 1e-12;
    };

    // Compares the merged constraints with the enabled ones stacked by hand
    auto check = [&](const std::string &label)
    {
        uint nc = 0, ndc = 0;
        for (const auto &p : { a, b, c })
        {
            if (p->enabled())
            {
                nc  += p->output_size();
                ndc += p->constraint_diff_size();
            }
        }

        const VecX mu = VecX::LinSpaced(ndc, 1.0, ndc);
        VecX       value(nc), lb(nc), ub(nc), diff(ndc);
        MatX       dX(ndc, 1), dU(ndc, 1);
        MatX       Pxx = MatX::Zero(1, 1), Pxu = MatX::Zero(1, 1),
             Puu = MatX::Zero(1, 1);
        uint row = 0, diff_row = 0;

        for (const auto &p : { a, b, c })
        {
            if (!p->enabled())
            {
                continue;
            }

            const uint n = p->output_size(), nd = p->constraint_diff_size();
            MatX       gx, gu, h;

            p->evaluate_into(x, u, value.segment(row, n));
            lb.segment(row, n) = p->lower_bound();
            ub.segment(row, n) = p->upper_bound();
            p->right_minus_into(value.segment(row, n),
                                p->lower_bound(),
                                diff.segment(diff_row, nd));

            p->gradient(x, u, gx, gu);
            dX.middleRows(diff_row, nd) = gx;
            dU.middleRows(diff_row, nd) = gu;

            p->hessprod_xx(x, u, mu.segment(diff_row, nd), h);
            Pxx += h;
            p->hessprod_xu(x, u, mu.segment(diff_row, nd), h);
            Pxu += h;
            p->hessprod_uu(x, u, mu.segment(diff_row, nd), h);
            Puu += h;

            row      += n;
            diff_row += nd;
        }

        require(merged.output_size() == nc, label + ": output size");
        require(merged.constraint_diff_size() == ndc, label + ": diff size");
        require(same(merged.lower_bound(), lb), label + ": lower bound");
        require(same(merged.upper_bound(), ub), label + ": upper bound");
        VecX mc, md;
        merged.evaluate(x, u, mc);
        merged.right_minus(mc, merged.lower_bound(), md);
        require(same(mc, value), label + ": value");
        require(same(md, diff), label + ": difference");

        MatX mX, mU, P;
        merged.gradient(x, u, mX, mU);
        require(same(mX, dX) && same(mU, dU), label + ": gradient");

        merged.hessprod_xx(x, u, mu, P);
        require(same(P, Pxx), label + ": hessprod_xx");
        merged.hessprod_xu(x, u, mu, P);
        require(same(P, Pxu), label + ": hessprod_xu");
        merged.hessprod_uu(x, u, mu, P);
        require(same(P, Puu), label + ": hessprod_uu");
    };

    check("All enabled");
    b->set_enabled(false);
    check("Middle constraints disabled");
    a->set_enabled(false);
    check("First two constraints disabled");
    c->set_enabled(false);
    require(!merged.enabled(), "Disabled when all constraints are");
    check("All disabled");
    b->set_enabled(true);
    check("Re-enabled constraints");
}

void flatVecOwnership()
{
    const std::vector<uint> sizes { 2, 0, 3, 1 };
    solvers::FlatVec        original(6, sizes);
    original.vec << 1, 2, 3, 4, 5, 6;
    require(original.stage(1).size() == 0, "Empty stage");
    requireClose(original.stage(2),
                 (VecX(3) << 3, 4, 5).finished(),
                 "Stage offsets",
                 0,
                 0);
    solvers::FlatVec copy(original);
    copy.stage(2).setConstant(-1);
    require(original.vec[2] == 3, "Copy must not alias original");
    solvers::FlatVec assigned(1, std::vector<uint> { 1 });
    assigned = original;
    original.vec.setZero();
    require(assigned.stages() == 4 && assigned.stage(3)[0] == 6,
            "Assignment copies shape and storage");
    solvers::FlatVec scratch(assigned, false);
    require(scratch.vec.isZero() && scratch.stages() == 4,
            "Shape-only copy initializes zeros");
    requireClose((-assigned).vec, -assigned.vec, "Negation", 0, 0);
    requireClose((2.0 * assigned).vec, 2.0 * assigned.vec, "Scaling", 0, 0);
}

void quadraticHessians()
{
    model::Model::Structure structure;
    structure.urdf_path = "examples/assets/urdf/double_pendulum/pendubot.urdf";
    auto model          = std::make_shared<model::Model>(2, 0.01, structure);
    using namespace model::stagewise::predefined::costs;
    for (uint k = 0; k <= 2; ++k)
    {
        model->addCost<SquaredJointAngleCost>(k, *model, 2.3);
        model->addCost<SquaredJointVelocityCost>(k, *model, 0.7);
        if (k < 2) model->addCost<SquaredControlCost>(k, *model, 1.9);
    }
    model->finalize();
    for (uint k : { 0u, 2u })
    {
        VecX x    = (VecX(4) << 0.4, -0.7, 1.2, -0.6).finished();
        VecX u    = VecX::Constant(k == 2 ? 0 : model->nu(), 0.3);
        auto cost = model->costs()[k];
        MatX hxx, hxu, huu;
        cost->hessian_xx(x, u, hxx);
        cost->hessian_xu(x, u, hxu);
        cost->hessian_uu(x, u, huu);
        MatX fdxx(x.size(), x.size()), fdxu(x.size(), u.size()),
          fduu(u.size(), u.size());
        constexpr double h = 1e-5;
        for (int j = 0; j < x.size(); ++j)
        {
            VecX xp = x, xm = x, dxp, dxm, dup, dum;
            xp[j] += h;
            xm[j] -= h;
            cost->gradient(xp, u, dxp, dup);
            cost->gradient(xm, u, dxm, dum);
            fdxx.col(j) = (dxp - dxm) / (2 * h);
        }
        for (int j = 0; j < u.size(); ++j)
        {
            VecX up = u, um = u, dxp, dxm, dup, dum;
            up[j] += h;
            um[j] -= h;
            cost->gradient(x, up, dxp, dup);
            cost->gradient(x, um, dxm, dum);
            fdxu.col(j) = (dxp - dxm) / (2 * h);
            fduu.col(j) = (dup - dum) / (2 * h);
        }
        requireClose(hxx, fdxx, "Cost Hxx", 1e-8, 1e-8);
        requireClose(hxu, fdxu, "Cost Hxu", 1e-8, 1e-8);
        requireClose(huu, fduu, "Cost Huu", 1e-8, 1e-8);
        requireClose(hxx, hxx.transpose(), "Hxx symmetry", 1e-12, 0);
    }
}

// Curved row c = x^2 + x u + 2 u^2 on a scalar state and control, whose
// products are the documented mu^T times the Hessian of c
// On the terminal stage u is empty and c = x^2
class CurvedRow : public model::stagewise::StageConstraints
{
  public:
    uint output_size() const override
    {
        return 1;
    }
    void evaluate(ConstVecXRef x, ConstVecXRef u, VecX &out) const override
    {
        const double v = u.size() ? u[0] : 0.0;
        out = VecX::Constant(1, x[0] * x[0] + x[0] * v + 2.0 * v * v);
    }
    void gradient(ConstVecXRef x, ConstVecXRef u, MatX &dx,
                  MatX &du) const override
    {
        const double v = u.size() ? u[0] : 0.0;
        dx             = MatX::Constant(1, 1, 2.0 * x[0] + v);
        du             = MatX::Constant(1, u.size(), x[0] + 4.0 * v);
    }
    void hessprod_xx(ConstVecXRef, ConstVecXRef, ConstVecXRef mu,
                     MatX &h) const override
    {
        h = MatX::Constant(1, 1, 2.0 * mu[0]);
    }
    void hessprod_xu(ConstVecXRef, ConstVecXRef u, ConstVecXRef mu,
                     MatX &h) const override
    {
        h = MatX::Constant(1, u.size(), mu[0]);
    }
    void hessprod_uu(ConstVecXRef, ConstVecXRef u, ConstVecXRef mu,
                     MatX &h) const override
    {
        h = MatX::Constant(u.size(), u.size(), 4.0 * mu[0]);
    }
};

// Exposes the QP setup of an ssqp solver at a chosen guess
class QPSetupProbe : public solvers::ssqp
{
  public:
    using solvers::ssqp::ssqp;

    const solvers::QPData &setup(const solvers::FlatVec &x,
                                 const solvers::FlatVec &u,
                                 const solvers::FlatVec &lambda,
                                 const solvers::FlatVec &mu)
    {
        _guess.x      = x;
        _guess.u      = u;
        _guess.lambda = lambda;
        _guess.mu     = mu;
        _setup_qp<true, false>();
        return _qp;
    }
};

// The QP Hessian blocks must be the Jacobian of the stationarity rows that
// _check_termination uses, grad l + A^T lambda - D^T mu (and the same in u),
// so constraint curvature has to enter with the sign of -mu^T c
void constraintCurvatureSign()
{
    constexpr uint horizon = 2;
    model::Model::Config config;
    for (uint k = 0; k <= horizon; ++k)
        config.dynamics.push_back(std::make_shared<Integrator>());
    config.stage_cost    = std::make_shared<Quadratic>();
    config.terminal_cost = std::make_shared<Quadratic>();
    config.init_states   = { VecX::Constant(1, 0.5) };
    auto model           = std::make_shared<model::Model>(horizon, 1.0);
    model->addConstraints<CurvedRow>(1);
    model->addConstraints<CurvedRow>(horizon);
    model->finalize(config);

    QPSetupProbe         solver(*model);
    solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
    guess.x.vec << 0.5, 0.3, -0.8;
    guess.u.vec << 0.6, -0.2;
    // lambda has a block for every state, and the terminal one is unused
    guess.lambda.vec << 0.9, -1.3, 0.0;
    guess.mu.stage(1).setConstant(0.7);
    guess.mu.stage(horizon).setConstant(-0.4);
    const solvers::QPData &qp =
      solver.setup(guess.x, guess.u, guess.lambda, guess.mu);

    // Stationarity rows of stage k at (x, u), leaving out -lambda_{k-1},
    // which doesn't depend on them
    auto stationarity = [&](uint k, const VecX &x, const VecX &u)
    {
        VecX gx, gu;
        model->costs()[k]->gradient(x, u, gx, gu);
        MatX D, E;
        model->constraints()[k]->gradient(x, u, D, E);
        gx -= D.transpose() * guess.mu.stage(k);
        gu -= E.transpose() * guess.mu.stage(k);
        if (k < horizon)
        {
            MatX A, B;
            model->dynamics()[k]->gradient(x, u, A, B);
            gx += A.transpose() * guess.lambda.stage(k);
            gu += B.transpose() * guess.lambda.stage(k);
        }
        VecX g(gx.size() + gu.size());
        g << gx, gu;
        return g;
    };

    constexpr double h = 1e-6;
    for (uint k : { 1u, horizon })
    {
        const VecX x  = guess.x.stage(k);
        const VecX u  = k < horizon ? VecX(guess.u.stage(k)) : VecX(0);
        const uint nz = x.size() + u.size();
        MatX       fd(nz, nz);
        for (uint j = 0; j < nz; ++j)
        {
            VecX xp = x, xm = x, up = u, um = u;
            if (j < x.size())
            {
                xp[j] += h;
                xm[j] -= h;
            }
            else
            {
                up[j - x.size()] += h;
                um[j - x.size()] -= h;
            }
            fd.col(j) = (stationarity(k, xp, up) - stationarity(k, xm, um)) /
                        (2 * h);
        }

        MatX Q(nz, nz);
        if (k < horizon)
        {
            const auto &s = qp.stages[k];
            Q << s.Qxx, s.Qxu, s.Qxu.transpose(), s.Quu;
        }
        else
        {
            Q = qp.Qxx_t;
        }
        requireClose(Q,
                     fd,
                     "QP Hessian of stage " + std::to_string(k),
                     1e-7,
                     1e-7);
    }
}

// Tests the initialization behavior of Config::init_controls (empty ->
// zero, size 1 -> broadcast to every stage, size horizon -> one per stage)
// against distinct dynamics objects per stage
void finalizeInitControlsContract()
{
    const uint horizon = 3;

    auto build = [&](const std::vector<VecX> &init_controls)
    {
        model::Model::Config config;
        for (uint k = 0; k <= horizon; ++k)
            config.dynamics.push_back(std::make_shared<Integrator>());
        config.stage_cost    = std::make_shared<Quadratic>();
        config.terminal_cost = std::make_shared<Quadratic>();
        config.init_states   = { VecX::Constant(1, 1.0) };
        config.init_controls = init_controls;
        return std::make_shared<model::Model>(horizon, 1.0, config);
    };

    auto zero_model = build({});
    for (uint k = 0; k < horizon; ++k)
        requireClose(zero_model->dynamics()[k]->init_control(),
                     VecX::Zero(1),
                     "An empty init_controls must default to zero at stage " +
                       std::to_string(k),
                     0,
                     0);

    const VecX shared_control  = VecX::Constant(1, 0.42);
    auto       broadcast_model = build({ shared_control });
    for (uint k = 0; k < horizon; ++k)
        requireClose(broadcast_model->dynamics()[k]->init_control(),
                     shared_control,
                     "A single init_controls entry must broadcast to stage " +
                       std::to_string(k),
                     0,
                     0);

    std::vector<VecX> per_stage_controls;
    for (uint k = 0; k < horizon; ++k)
        per_stage_controls.push_back(VecX::Constant(1, 0.1 * (k + 1)));
    auto per_stage_model = build(per_stage_controls);
    for (uint k = 0; k < horizon; ++k)
        requireClose(per_stage_model->dynamics()[k]->init_control(),
                     per_stage_controls[k],
                     "A per-stage init_controls vector must set stage " +
                       std::to_string(k),
                     0,
                     0);
}

// Verify dDifference against numerical differentiation of difference() for both
// a model without an XML description (Euclidean subtraction) and an XML-based
// one (manifold difference via Pinocchio)
void dDifferenceMatchesFiniteDifferenceOfDifference()
{
    auto check = [](const model::Model &model, ConstVecXRef q0, ConstVecXRef q1)
    {
        const uint n  = static_cast<uint>(q0.size());
        MatX       J0 = MatX::Zero(n, n), J1 = MatX::Zero(n, n);
        model.dDifference(q0, q1, J0, 0);
        model.dDifference(q0, q1, J1, 1);

        for (uint j = 0; j < n; ++j)
        {
            VecX fd0 = finiteDifferenceVector(
              [&](double h)
              {
                  VecX q0p = q0, q0m = q0;
                  q0p[j] += h;
                  q0m[j] -= h;
                  return VecX(
                    (model.difference(q0p, q1) - model.difference(q0m, q1)) /
                    (2 * h));
              },
              1e-4);
            VecX fd1 = finiteDifferenceVector(
              [&](double h)
              {
                  VecX q1p = q1, q1m = q1;
                  q1p[j] += h;
                  q1m[j] -= h;
                  return VecX(
                    (model.difference(q0, q1p) - model.difference(q0, q1m)) /
                    (2 * h));
              },
              1e-4);
            requireClose(J0.col(j),
                         fd0,
                         "d(difference)/dq0, column " + std::to_string(j),
                         1e-6,
                         1e-6);
            requireClose(J1.col(j),
                         fd1,
                         "d(difference)/dq1, column " + std::to_string(j),
                         1e-6,
                         1e-6);
        }
    };

    model::Model custom_model(1, 0.01);
    check(custom_model,
          (VecX(3) << 1.0, -2.0, 0.5).finished(),
          (VecX(3) << 0.2, 0.3, -0.7).finished());

    model::Model::Structure structure;
    structure.urdf_path = "examples/assets/urdf/panda/panda.urdf";
    model::Model xml_model(1, 0.01, structure);
    check(xml_model,
          VecX::Constant(xml_model.nq(), 0.3),
          VecX::Constant(xml_model.nq(), -0.2));
}

// Verify integrateCoeffWiseJacobian against central differences of integrate()
// at v = 0 for a model without an XML description, a fixed base and a floating
// base, the latter with both signs of the quaternion
void integrateCoeffWiseJacobianMatchesFiniteDifferenceOfIntegrate()
{
    auto check = [](const model::Model &model,
                    ConstVecXRef q,
                    const uint nv,
                    const std::string &name)
    {
        const uint   nq = static_cast<uint>(q.size());
        const double h  = 1e-5;
        MatX         J(nq, nv);
        model.integrateCoeffWiseJacobian(q, J);

        VecX step(nv), plus(nq), minus(nq);
        for (uint j = 0; j < nv; ++j)
        {
            step.setZero();
            step[j] = h;
            model.integrate(q, step, plus);
            model.integrate(q, -step, minus);
            requireClose(J.col(j),
                         (plus - minus) / (2 * h),
                         name + " d(integrate)/dv, column " + std::to_string(j),
                         1e-8,
                         1e-8);
        }
    };

    model::Model custom_model(1, 0.01);
    check(custom_model, (VecX(3) << 1.0, -2.0, 0.5).finished(), 3, "Custom");

    model::Model::Structure arm_structure;
    arm_structure.from_preset = model::presets::Preset::Panda;
    model::Model arm(1, 0.01, arm_structure);
    check(arm, VecX::Random(arm.nq()), arm.nv(), "Panda");

    model::Model::Structure go2_structure;
    go2_structure.from_preset = model::presets::Preset::Go2;
    model::Model go2(1, 0.01, go2_structure);
    VecX         q = VecX::Random(go2.nq());
    q.segment(3, 4).normalize();
    q[6] = std::abs(q[6]);
    check(go2, q, go2.nv(), "Go2, w > 0");
    q.segment(3, 4) *= -1.0;
    check(go2, q, go2.nv(), "Go2, w < 0");
}

// Evaluate a torque constraint at, just inside, and just outside +-tau_bound
void innateTorqueBoundsAreEnforced()
{
    using namespace model::stagewise::predefined::costs;

    model::Model::Structure structure;
    structure.urdf_path = "examples/assets/urdf/panda/panda.urdf";
    auto model          = std::make_shared<model::Model>(1, 0.01, structure);

    for (uint k = 0; k <= model->dims().horizon; ++k)
        model->addCost<SquaredJointVelocityCost>(k, *model, 1.0);

    // Widen the position and velocity bounds so the zero configuration used
    // below is unconditionally feasible for those parts of the constraint,
    // isolating the check to the torque part
    const double         tau_bound = 3.5;
    model::Model::Config config;
    config.custom_lower_position_bounds =
      VecX::Constant(model->njoints(), -100.0);
    config.custom_upper_position_bounds =
      VecX::Constant(model->njoints(), 100.0);
    config.custom_velocity_bounds = VecX::Constant(model->njoints(), 100.0);
    config.custom_torque_bounds   = VecX::Constant(model->njoints(), tau_bound);
    model->finalize(config);

    auto constraint = model->constraints()[0];
    require(constraint != nullptr, "Non-terminal stage has innate constraints");

    const VecX &lb = constraint->lower_bound();
    const VecX &ub = constraint->upper_bound();
    const VecX  x  = VecX::Zero(model->nq() + model->nv());

    // Whether a constant control of tau on every joint satisfies the constraint
    auto satisfies = [&](double tau)
    {
        VecX c;
        constraint->evaluate(x, VecX::Constant(model->nu(), tau), c);
        return (c.array() >= lb.array() - 1e-9).all() &&
               (c.array() <= ub.array() + 1e-9).all();
    };

    require(satisfies(tau_bound),
            "A control at +tau_bound must satisfy the torque constraint");
    require(satisfies(-tau_bound),
            "A control at -tau_bound must satisfy the torque constraint");
    require(!satisfies(1.1 * tau_bound),
            "A control above +tau_bound must violate the torque constraint");
    require(!satisfies(-1.1 * tau_bound),
            "A control below -tau_bound must violate the torque constraint");
}

// On a floating-base model the joint control constraint must bound the first
// nu controls, and not the contact forces that follow them
void jointControlConstraintBoundsFirstControls()
{
    using namespace model::stagewise::predefined::constraints;

    for (auto mode : { model::SolverMode::ReducedInverseDynamics,
                       model::SolverMode::ForwardDynamics })
    {
        model::Model::Structure structure;
        structure.from_preset = model::presets::Preset::Go2;
        structure.solver_mode = mode;
        model::Model model(1, 0.01, structure);

        const uint             nu = model.nu();
        JointControlConstraint constraint(model,
                                          VecX::Constant(nu, -1.0),
                                          VecX::Constant(nu, 1.0));

        // Joint controls followed by one contact force
        VecX u(nu + 3);
        u.head(nu) = VecX::LinSpaced(nu, 1.0, nu);
        u.tail(3).setConstant(100.0);
        const VecX x = VecX::Zero(model.nq() + model.nv());

        VecX c;
        constraint.evaluate(x, u, c);
        require(c.isApprox(u.head(nu)),
                "The constraint must evaluate to the first nu controls");

        MatX dX, dU;
        constraint.gradient(x, u, dX, dU);
        MatX expected = MatX::Zero(nu, u.size());
        expected.leftCols(nu).setIdentity();
        require(dU.isApprox(expected),
                "The control gradient must select the first nu controls");
    }
}

// Forward dynamics controls hold one torque per actuated joint and apply it to
// that joint, with no entries for the base or the unactuated joints
void forwardDynamicsControlsAreActuatedTorques()
{
    using model::stagewise::predefined::costs::SquaredJointVelocityCost;

    struct Case
    {
        model::presets::Preset preset;
        std::vector<uint>      actuated_joints;
        uint                   nu, offset;
    };

    for (const auto &[preset, actuated_joints, nu, offset] : {
           Case {            model::presets::Preset::Go2,    {}, 12, 6 },
           Case { model::presets::Preset::DoublePendulum, { 1 },  1, 0 }
    })
    {
        model::Model::Structure structure;
        structure.from_preset     = preset;
        structure.solver_mode     = model::SolverMode::ForwardDynamics;
        structure.actuated_joints = actuated_joints;
        model::Model model(1, 0.01, structure);

        require(model.nu() == nu,
                "The controls must hold one torque per actuated joint");

        VecX x(model.nq() + model.nv());
        x.head(model.nq()) = model.neutralPose();
        x.tail(model.nv()) = VecX::LinSpaced(model.nv(), -1.0, 1.0);
        const VecX u       = VecX::LinSpaced(nu, 1.0, 2.0);

        // The joints the controls act on, in order
        std::vector<uint> joints = actuated_joints;
        if (joints.empty())
        {
            for (uint i = 0; i < nu; ++i)
            {
                joints.push_back(i);
            }
        }

        VecX tau = VecX::Zero(model.nv());
        for (uint i = 0; i < nu; ++i)
        {
            tau[offset + joints[i]] = u[i];
        }

        const VecX a = model.getFullAccelerationVector(x, u);
        require(
          a.isApprox(
            model.forwardDynamics(x.head(model.nq()), x.tail(model.nv()), tau)),
          "The controls must act as torques on the actuated joints");

        // Custom torque bounds take one entry per actuated joint and bound the
        // controls in order
        for (uint k = 0; k <= model.dims().horizon; ++k)
        {
            model.addCost<SquaredJointVelocityCost>(k, model, 1.0);
        }
        model::Model::Config config;
        config.custom_torque_bounds = VecX::LinSpaced(nu, 3.0, 4.0);
        model.finalize(config);

        const auto &constraint = model.constraints()[0];
        require(
          constraint->upper_bound().tail(nu) == config.custom_torque_bounds &&
            constraint->lower_bound().tail(nu) == -config.custom_torque_bounds,
          "The torque bounds must be the custom bounds, in order");

        VecX c;
        constraint->evaluate(x, u, c);
        require(c.tail(nu) == u, "The torque rows must hold the controls");
    }
}

// A cost built before the model's forces are added must still see them, since
// the model passes each cost its stage's forces when it's finalized
void costSeesForcesAddedLater()
{
    using model::stagewise::predefined::constraints::ContactConstraint;
    using model::stagewise::predefined::costs::SquaredJointVelocityCost;
    using model::stagewise::predefined::costs::SquaredTorqueCost;

    model::Model::Structure structure;
    structure.from_preset = model::presets::Preset::Go2;
    structure.solver_mode = model::SolverMode::ReducedInverseDynamics;
    model::Model model(1, 0.01, structure);

    std::shared_ptr<SquaredTorqueCost> cost =
      std::make_shared<SquaredTorqueCost>(model, 1.0);
    model.addCost(0, cost);
    model.addConstraints<ContactConstraint>(0, model, "FL_foot");
    model.addCost<SquaredJointVelocityCost>(1, model, 1.0);
    model.finalize();

    VecX x = VecX::Zero(model.nq() + model.nv());
    x[6]   = 1.0;
    for (uint leg = 0; leg < 4; ++leg)
    {
        x[8 + 3 * leg] = 0.8;
        x[9 + 3 * leg] = -1.5;
    }
    VecX u          = VecX::Zero(model.nu() + 3);
    u[u.size() - 1] = 60.0;

    const VecX tau = model.getActuatedTorqueVector(x, u, model.stageForces(0));
    VecX l;
    cost->evaluate(x, u, l);
    require(std::abs(l[0] - 0.5 * tau.squaredNorm()) < 1e-9 * tau.squaredNorm(),
            "The torque cost must include forces added after it was built");
}

// A torque cost shared by stages with different forces can't know which
// forces it's evaluated with, so finalizing the model must reject it
void torqueCostRejectsDifferentStageForces()
{
    using model::stagewise::predefined::constraints::ContactConstraint;
    using model::stagewise::predefined::costs::SquaredJointVelocityCost;
    using model::stagewise::predefined::costs::SquaredTorqueCost;

    model::Model::Structure structure;
    structure.from_preset = model::presets::Preset::Go2;
    structure.solver_mode = model::SolverMode::ReducedInverseDynamics;
    model::Model model(2, 0.01, structure);

    std::shared_ptr<SquaredTorqueCost> cost =
      std::make_shared<SquaredTorqueCost>(model, 1.0);
    model.addRunningCost(cost);
    model.addConstraints<ContactConstraint>(0, model, "FL_foot");
    model.addCost<SquaredJointVelocityCost>(2, model, 1.0);

    bool threw = false;
    try
    {
        model.finalize();
    }
    catch (const std::runtime_error &)
    {
        threw = true;
    }

    require(threw,
            "Finalizing must fail when a torque cost is shared by stages "
            "with different forces");
}

// Force constraints find their force among the stage's forces when the model
// is finalized, either the one they were given or the single force of their
// dimension on their frame, and read it from its place in the controls
void forceConstraintsFindTheirForces()
{
    using namespace model::stagewise::predefined::constraints;
    using model::ForceDim;
    using model::stagewise::predefined::costs::SquaredJointVelocityCost;

    const double inf = std::numeric_limits<double>::infinity();

    model::Model::Structure structure;
    structure.from_preset = model::presets::Preset::Go2;
    structure.solver_mode = model::SolverMode::ReducedInverseDynamics;

    {
        model::Model model(1, 0.01, structure);
        const uint   nu = model.nu();

        model.addForce(0, "FL_foot");
        model.addWrench(0, "FR_foot");
        const std::shared_ptr<model::Force> thrust =
          model.addThrust(0, "RL_foot", 0.01);
        // Adds its own force, the second linear one
        model.addConstraints<ContactConstraint>(0, model, "RR_foot");
        // Shares the force already on FL_foot
        auto contact = std::make_shared<ContactConstraint>(model,
                                                           "FL_foot",
                                                           0.6,
                                                           inf,
                                                           0.0,
                                                           true,
                                                           false);
        model.addConstraints(0, contact);

        // Each bound with the offset of its force after the joint controls
        std::vector<std::pair<std::shared_ptr<ForceBound>, uint>> bounds;

        auto bound_on =
          [&](const std::string &frame, const ForceDim dim, const uint offset)
        {
            bounds.emplace_back(std::make_shared<ForceBound>(model,
                                                             frame,
                                                             dim,
                                                             -VecX::Ones(dim),
                                                             VecX::Ones(dim)),
                                offset);
        };
        bound_on("FL_foot", ForceDim::Linear, 0);
        bound_on("RR_foot", ForceDim::Linear, 3);
        bound_on("FR_foot", ForceDim::Wrench, 6);
        bounds.emplace_back(std::make_shared<ForceBound>(model,
                                                         thrust,
                                                         -VecX::Ones(1),
                                                         VecX::Ones(1)),
                            12);
        for (const auto &[bound, offset] : bounds)
        {
            model.addConstraints(0, bound);
        }
        for (uint k = 0; k <= 1; ++k)
        {
            model.addCost<SquaredJointVelocityCost>(k, model, 1.0);
        }
        model.finalize();

        require(model.stageForces(0).width() == 13,
                "Two linear forces, a wrench and a thrust must take 13 "
                "controls");

        VecX x       = VecX::Zero(model.nq() + model.nv());
        x[6]         = 1.0;
        const VecX u = VecX::LinSpaced(nu + 13, 1.0, nu + 13);
        VecX       c;
        for (const auto &[bound, offset] : bounds)
        {
            bound->evaluate(x, u, c);
            require(c == u.segment(nu + offset, c.size()),
                    "A force bound must read its force at offset " +
                      std::to_string(offset));
        }

        MatX dX, dU;
        contact->gradient(x, u, dX, dU);
        MatX outside = dU;
        outside.middleCols(nu, 3).setZero();
        require(!dU.middleCols(nu, 3).isZero() && outside.isZero(),
                "A contact constraint must depend only on the force it shares");
    }

    auto finalize_throws = [&](const std::string &label, const auto &setup)
    {
        model::Model model(2, 0.01, structure);
        setup(model);
        for (uint k = 0; k <= 2; ++k)
        {
            model.addCost<SquaredJointVelocityCost>(k, model, 1.0);
        }

        bool threw = false;
        try
        {
            model.finalize();
        }
        catch (const std::runtime_error &e)
        {
            threw =
              std::string(e.what()).find("ForceBound") != std::string::npos;
        }
        require(threw, "Finalizing must fail when " + label);
    };

    finalize_throws("a force bound's frame has no force",
                    [](model::Model &model)
                    {
                        model.addForce(0, "FL_foot");
                        model.addConstraints<ForceBound>(0,
                                                         model,
                                                         "FL_foot",
                                                         ForceDim::Wrench,
                                                         -VecX::Ones(6),
                                                         VecX::Ones(6));
                    });
    finalize_throws("a force bound's frame has several forces",
                    [](model::Model &model)
                    {
                        model.addForce(0, "FL_foot");
                        model.addForce(0, "FL_foot");
                        model.addConstraints<ForceBound>(0,
                                                         model,
                                                         "FL_foot",
                                                         ForceDim::Linear,
                                                         -VecX::Ones(3),
                                                         VecX::Ones(3));
                    });
    finalize_throws("a force bound's force belongs to another stage",
                    [](model::Model &model)
                    {
                        const std::shared_ptr<model::Force> force =
                          model.addForce(0, "FL_foot");
                        model.addForce(1, "FL_foot");
                        model.addConstraints<ForceBound>(1,
                                                         model,
                                                         force,
                                                         -VecX::Ones(3),
                                                         VecX::Ones(3));
                    });
}

// Replacing a heightmap's grid must act as if the terrain had been built from
// the new grid, including for constraints built before the change
void heightmapSetHeightsMatchesNewTerrain()
{
    using namespace model::terrain::predefined;
    using model::stagewise::predefined::constraints::ContactConstraint;

    const auto grid = [](int rows, int cols, double scale)
    {
        MatX heights(rows, cols);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                heights(i, j) = scale * std::sin(0.7 * i) * std::cos(0.5 * j);
        return heights;
    };

    const MatX old_heights = grid(6, 8, 0.1);
    auto       terrain =
      std::make_shared<HeightmapTerrain>(old_heights, 0.1, -0.3, -0.4);

    model::Model::Structure structure;
    structure.from_preset = model::presets::Preset::Go2;
    structure.solver_mode = model::SolverMode::ReducedInverseDynamics;
    structure.terrain     = terrain;
    model::Model model(1, 0.01, structure);
    auto contact = model.addConstraints<ContactConstraint>(0, model, "FL_foot");

    // A grid of a different size and origin
    const MatX new_heights = grid(9, 5, 0.2);
    terrain->set_heights(new_heights, -0.1, 0.05);
    const HeightmapTerrain expected(new_heights, 0.1, -0.1, 0.05);

    // Queries inside and outside of the grid
    for (double x = -0.5; x <= 1.0; x += 0.07)
    {
        for (double y = -0.3; y <= 0.7; y += 0.06)
        {
            const auto actual = model.terrain()->at(x, y);
            const auto wanted = expected.at(x, y);
            const Vec6 a(actual.height,
                         actual.dhdx,
                         actual.dhdy,
                         actual.d2hdx2,
                         actual.d2hdxdy,
                         actual.d2hdy2);
            const Vec6 w(wanted.height,
                         wanted.dhdx,
                         wanted.dhdy,
                         wanted.d2hdx2,
                         wanted.d2hdxdy,
                         wanted.d2hdy2);
            require((a - w).cwiseAbs().maxCoeff() < 1e-12,
                    "Terrain points must match a terrain built from the new "
                    "grid");
        }
    }

    // The contact's height residual must follow the new grid at the foot
    VecX x       = VecX::Zero(model.nq() + model.nv());
    x[6]         = 1.0;
    const VecX u = VecX::Zero(model.nu() + 3);
    const Vec3 pos =
      model.forwardKinematics(x.head(model.nq()), "FL_foot").first;
    const HeightmapTerrain old_terrain(old_heights, 0.1, -0.3, -0.4);
    require(std::abs(old_terrain.at(pos[0], pos[1]).height -
                     expected.at(pos[0], pos[1]).height) > 1e-3,
            "The test grids must differ at the foot");
    VecX c;
    contact->evaluate(x, u, c);
    require(std::abs(c[5] - (pos[2] - expected.at(pos[0], pos[1]).height)) <
              1e-12,
            "The contact constraint must use the new heights");
}

// A contact given its own terrain must act as if the model had that terrain,
// and must return to the model's terrain when it is cleared
void contactTerrainOverridesModelTerrain()
{
    using namespace model::terrain::predefined;
    using model::stagewise::predefined::constraints::ContactConstraint;

    const auto slope =
      model::terrain::make_terrain<SlopeTerrain>(0.3, -0.2, 0.1);

    model::Model::Structure flat_structure;
    flat_structure.from_preset = model::presets::Preset::Go2;
    flat_structure.solver_mode = model::SolverMode::ReducedInverseDynamics;
    model::Model flat_model(1, 0.01, flat_structure);
    auto         contact = std::static_pointer_cast<ContactConstraint>(
      flat_model.addConstraints<ContactConstraint>(0, flat_model, "FL_foot"));

    model::Model::Structure slope_structure = flat_structure;
    slope_structure.terrain                 = slope;
    model::Model slope_model(1, 0.01, slope_structure);
    auto         expected =
      slope_model.addConstraints<ContactConstraint>(0, slope_model, "FL_foot");

    VecX x = VecX::Zero(flat_model.nq() + flat_model.nv());
    x[6]   = 1.0;
    for (uint leg = 0; leg < 4; ++leg)
    {
        x[8 + 3 * leg] = 0.8;
        x[9 + 3 * leg] = -1.5;
    }
    x.tail(flat_model.nv()).setConstant(0.1);
    VecX u                     = VecX::Zero(flat_model.nu() + 3);
    u.tail<3>()                = Vec3(5.0, -3.0, 60.0);
    VecX flat_evaluation, c, expected_c;
    contact->evaluate(x, u, flat_evaluation);

    contact->set_terrain(slope);
    MatX dX, dU, expected_dX, expected_dU;
    contact->gradient(x, u, dX, dU);
    expected->gradient(x, u, expected_dX, expected_dU);
    contact->evaluate(x, u, c);
    expected->evaluate(x, u, expected_c);
    require(c.isApprox(expected_c),
            "A contact's own terrain must replace the model's terrain");
    require(dX.isApprox(expected_dX) && dU.isApprox(expected_dU),
            "A contact's own terrain must replace the model's terrain in its "
            "gradient");

    contact->set_terrain(nullptr);
    contact->evaluate(x, u, c);
    require(c.isApprox(flat_evaluation),
            "Clearing a contact's terrain must restore the model's terrain");
}

// A preset must build the same model as loading its URDF by path directly
void modelFromPresetMatchesUrdfPath()
{
    model::Model::Structure preset_structure;
    preset_structure.from_preset = model::presets::Preset::Go2;
    model::Model preset_model(1, 0.01, preset_structure);

    model::Model::Structure path_structure;
    path_structure.urdf_path  = "examples/assets/urdf/go2/go2.urdf";
    path_structure.free_flyer = true;
    model::Model path_model(1, 0.01, path_structure);

    require(preset_model.nq() == path_model.nq(),
            "Preset model nq must match the equivalent urdf_path model");
    require(preset_model.nv() == path_model.nv(),
            "Preset model nv must match the equivalent urdf_path model");
}

// from_preset is mutually exclusive with urdf_path
void modelFromPresetRejectsConflictingFields()
{
    model::Model::Structure structure;
    structure.from_preset = model::presets::Preset::Go2;
    structure.urdf_path   = "examples/assets/urdf/go2/go2.urdf";

    bool threw = false;
    try
    {
        model::Model model(1, 0.01, structure);
    }
    catch (const std::invalid_argument &)
    {
        threw = true;
    }
    require(threw,
            "from_preset combined with urdf_path must throw invalid_argument");
}

// Setting the dynamic parameters the model reports must leave it unchanged,
// and since inverse dynamics are linear in them, scaling them must scale the
// torques by the same factor
void dynamicParametersRoundTrip()
{
    model::Model::Structure structure;
    structure.from_preset = model::presets::Preset::Go2;
    model::Model model(1, 0.01, structure);

    std::mt19937                           rng(3);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);

    auto random_vector = [&](uint size)
    {
        VecX out(size);
        for (uint i = 0; i < size; ++i) out[i] = uniform(rng);
        return out;
    };

    VecX q          = random_vector(model.nq());
    q.segment<4>(3) = q.segment<4>(3).normalized();
    const VecX v    = random_vector(model.nv());
    const VecX a    = random_vector(model.nv());

    const VecX parameters = model.getAllDynamicParameters();
    const VecX tau        = model.inverseDynamics(q, v, a);

    model.setAllDynamicParameters(parameters);
    requireClose(model.getAllDynamicParameters(),
                 parameters,
                 "Setting the reported dynamic parameters must not change them",
                 1e-12,
                 1e-12);
    requireClose(model.inverseDynamics(q, v, a),
                 tau,
                 "Setting the reported dynamic parameters must not change "
                 "the torques",
                 1e-10,
                 1e-10);

    model.setAllDynamicParameters(1.1 * parameters);
    requireClose(model.inverseDynamics(q, v, a),
                 1.1 * tau,
                 "Scaling the dynamic parameters must scale the torques",
                 1e-10,
                 1e-10);
}

// A free-flying body with no joints and no linear forces can only be rotated
// via a wrench's moment; solving to a target orientation is a direct
// end-to-end check that the solver actually exploits wrench dynamics, not
// just that the dynamics gradient is correct in isolation
void wrenchRotatesFloatingBody()
{
    using namespace model::stagewise::predefined::costs;

    const uint   H  = 10;
    const double dt = 0.05;

    model::Model::Structure structure;
    structure.urdf_path =
      "examples/assets/urdf/floating_body/floating_body.urdf";
    structure.free_flyer  = true;
    structure.solver_mode = model::SolverMode::ForwardDynamics;

    auto model = std::make_shared<model::Model>(H, dt, structure);

    for (uint k = 0; k < H; ++k)
    {
        model->addWrench(k, "base_link");
        model->addCost<SquaredControlCost>(k, *model, 1e-3);
        model->addCost<SquaredForceCost>(k, *model, 1e-3);
    }

    Mat3 desired_rotation =
      Eigen::AngleAxisd(M_PI / 2.0, Vec3::UnitZ()).toRotationMatrix();
    model->addCost<FloatingBaseSquaredRotationErrorCost>(H,
                                                         *model,
                                                         desired_rotation,
                                                         50.0);

    VecX init_state = VecX::Zero(model->nq() + model->nv());
    init_state[6]   = 1.0; // Identity quaternion (x, y, z, w)

    model::Model::Config config;
    config.init_states = { init_state };
    model->finalize(config);

    solvers::ssqp::Params params;
    params.max_iter             = 100;
    params.tolerance            = 1e-3;
    params.constraint_tolerance = 1e-4;
    params.loose_success        = true;

    solvers::ssqp        solver(*model, params);
    solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
    solver.reinitialize();

    const auto state = solver.solve(guess);
    require(state == solvers::SUCCESS,
            "SQP must converge for the wrench-only rotation problem (" +
              solvers::to_string(state) + ")");

    const VecX         final_state = guess.x.stage(H);
    Eigen::Quaterniond q_final(final_state[6],
                               final_state[3],
                               final_state[4],
                               final_state[5]);
    Mat3               R_final = q_final.toRotationMatrix();

    double cos_angle =
      ((R_final.transpose() * desired_rotation).trace() - 1.0) / 2.0;
    cos_angle          = std::clamp(cos_angle, -1.0, 1.0);
    double angle_error = std::acos(cos_angle);

    require(angle_error < 0.1,
            "Body must rotate to within ~5.7 degrees of the target "
            "orientation using only wrench torque (no joints, no linear "
            "forces); got " +
              std::to_string(angle_error) + " rad error");
}

// Writing a solver's trajectory to a file and loading it back must give the
// same states and controls. Each test passes its own file name, since the
// tests run in parallel
void requireTrajectoryRoundTrip(model::Model &model, const std::string &label,
                                const std::string &file_name)
{
    solvers::ssqp::Params params;
    params.max_iter = 0;

    solvers::ssqp        solver(model, params);
    solvers::ssqp::Guess guess(model.dims(), model.linear_dims());
    solver.reinitialize();
    solver.solve(guess);

    const std::string path =
      (std::filesystem::temp_directory_path() / file_name).string();
    require(solver.write(path), label + ": the trajectory must be writable");
    const auto [x, u] = solvers::loadTrajectory(path);
    std::filesystem::remove(path);

    const solvers::ssqp::Guess &written = solver.guess();
    const uint                  H       = model.dims().horizon;
    for (uint k = 0; k <= H; ++k)
    {
        require(x.stage(k) == written.x.stage(k),
                label + ": state " + std::to_string(k) +
                  " must load as written");
    }
    for (uint k = 0; k < H; ++k)
    {
        require(u.stage(k) == written.u.stage(k),
                label + ": control " + std::to_string(k) +
                  " must load as written");
    }
}

// Trajectory files keep the states and controls of fixed and floating base
// models, with continuous joints and with every kind of force
void trajectoryFileRoundTrip(const model::SolverMode mode,
                             const std::string      &suffix)
{
    using namespace model::stagewise::predefined::costs;

    // URDF, whether it has a floating base, and the frame of its forces
    const std::vector<std::tuple<std::string, bool, std::string>> robots = {
        {                   "examples/assets/urdf/go2/go2.urdf",  true,    "FL_foot" },
        {               "examples/assets/urdf/panda/panda.urdf", false, "panda_hand" },
        { "examples/assets/urdf/cont_floater/cont_floater.urdf",  true,      "link1" }
    };

    std::mt19937 rng(3);

    for (const auto &[urdf_path, free_flyer, frame] : robots)
    {
        if (!free_flyer && mode == model::SolverMode::ReducedInverseDynamics)
        {
            continue;
        }

        model::Model::Structure structure;
        structure.urdf_path   = urdf_path;
        structure.free_flyer  = free_flyer;
        structure.solver_mode = mode;
        model::Model model(2, 0.01, structure);

        if (mode != model::SolverMode::Kinematics)
        {
            for (uint k = 0; k < 2; ++k)
            {
                model.addForce(k, frame);
                model.addWrench(k, frame);
                model.addThrust(k, frame, 0.01);
            }
        }

        // A configuration error cost, since joint angle costs cannot take
        // continuous joints
        const VecX neutral = model.neutralPose();
        const VecX joints =
          free_flyer ? neutral.tail(model.nq() - 7).eval() : neutral;
        for (uint k = 0; k <= 2; ++k)
        {
            model.addCost<SquaredConfigurationErrorCost>(k, model, joints, 1.0);
            if (k < 2) model.addCost<SquaredControlCost>(k, model, 1.0);
        }

        std::normal_distribution<double> normal;

        auto random = [&](const uint size)
        {
            VecX v(size);
            for (uint i = 0; i < size; ++i) v[i] = normal(rng);
            return v;
        };

        const bool with_velocity = mode != model::SolverMode::Kinematics;
        const uint width         = with_velocity ? 3 + 6 + 1 : 0;

        model::Model::Config config;
        for (uint k = 0; k <= 2; ++k)
        {
            // Stepping away from the neutral pose keeps quaternions and
            // continuous joints normalized
            VecX x(with_velocity ? model.nq() + model.nv() : model.nq());
            model.integrate(neutral, random(model.nv()), x.head(model.nq()));
            if (with_velocity) x.tail(model.nv()) = random(model.nv());
            config.init_states.push_back(x);
        }
        for (uint k = 0; k < 2; ++k)
        {
            VecX u = random(model.nu() + width);
            // Forward dynamics never moves the base with its controls
            if (free_flyer && mode == model::SolverMode::ForwardDynamics)
            {
                u.head(6).setZero();
            }
            config.init_controls.push_back(u);
        }
        model.finalize(config);

        requireTrajectoryRoundTrip(model,
                                   urdf_path,
                                   "ssqp_trajectory_test_" + suffix + ".json");
    }
}

// Trajectory files of a model with custom dynamics keep its plain states
void customTrajectoryFileRoundTrip()
{
    auto model = integratorProblem(3, 0.7);
    requireTrajectoryRoundTrip(*model,
                               "Integrator",
                               "ssqp_trajectory_test_Custom.json");
}

// A drone preset flies from hover at the origin to a point and stops there
// level, driven by a bounded thrust on each of its four rotors, which have to
// tilt the body to move it sideways
void droneFliesToPoint(const model::presets::Preset      preset,
                       const model::SolverMode           mode,
                       const solvers::ssqp::QPSolverType backend)
{
    using namespace model::stagewise::predefined::costs;
    using model::stagewise::predefined::constraints::ForceBound;

    const uint   H          = 40;
    const double dt         = 0.05;
    const double max_thrust = 8.0;
    const Vec3   target(1.0, 0.5, 0.5);

    model::Model::Structure structure;
    structure.from_preset = preset;
    structure.solver_mode = mode;
    auto model            = std::make_shared<model::Model>(H, dt, structure);

    for (uint k = 0; k < H; ++k)
    {
        for (uint i = 0; i < 4; ++i)
        {
            // Rotors 0 and 2 spin counterclockwise
            const std::shared_ptr<model::Force> thrust =
              model->addThrust(k,
                               "rotor_" + std::to_string(i),
                               i % 2 ? 0.0152 : -0.0152);
            model->addConstraints<ForceBound>(k,
                                              *model,
                                              thrust,
                                              VecX::Zero(1),
                                              VecX::Constant(1, max_thrust));
        }
        model->addCost<SquaredForceCost>(k, *model, 1e-2);
        model->addCost<SquaredControlCost>(k, *model, 1e-3);
        model->addCost<SquaredJointAngleCost>(k, *model, 0.1);
        model->addCost<SquaredJointVelocityCost>(k, *model, 1e-2);
        model->addCost<FloatingBaseSquaredVelocityErrorCost>(k,
                                                             *model,
                                                             Vec6::Zero(),
                                                             0.1);
    }

    model->addCost<FloatingBaseSquaredPoseErrorCost>(H,
                                                     *model,
                                                     target,
                                                     Mat3::Identity(),
                                                     100.0);
    model->addCost<FloatingBaseSquaredVelocityErrorCost>(H,
                                                         *model,
                                                         Vec6::Zero(),
                                                         10.0);
    model->addCost<SquaredJointVelocityCost>(H, *model, 10.0);

    // Starts hovering, the thrusts carrying the weight, which is the vertical
    // base force at rest
    VecX init_state   = VecX::Zero(model->nq() + model->nv());
    init_state[6]     = 1.0;
    const VecX   zero = VecX::Zero(model->nv());
    const double weight =
      model->inverseDynamics(init_state.head(model->nq()), zero, zero)[2];
    VecX init_control = VecX::Zero(model->nu() + 4);
    init_control.tail(4).setConstant(weight / 4.0);

    model::Model::Config config;
    config.init_states   = { init_state };
    config.init_controls = { init_control };
    model->finalize(config);

    solvers::ssqp::Params params;
    params.qp_solver_type       = backend;
    params.max_iter             = 100;
    params.tolerance            = 1e-3;
    params.constraint_tolerance = 1e-4;

    solvers::ssqp        solver(*model, params);
    solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
    solver.reinitialize();

    const auto state = solver.solve(guess);
    require(state == solvers::SUCCESS,
            "SQP must converge for the drone flight (" +
              solvers::to_string(state) + ")");

    const VecX final_state = guess.x.stage(H);
    require((final_state.head<3>() - target).norm() < 0.01,
            "The drone must reach the target point");
    require(final_state.tail(model->nv()).norm() < 0.01,
            "The drone must come to rest at the target point");

    for (uint k = 0; k < H; ++k)
    {
        const VecX thrusts = guess.u.stage(k).tail(4);
        require((thrusts.array() >= -1e-4).all() &&
                  (thrusts.array() <= max_thrust + 1e-4).all(),
                "Thrusts must stay within their bounds at stage " +
                  std::to_string(k));
    }
}

// Swinging pendubot, whose nonlinear dynamics need several SQP iterations
std::shared_ptr<model::Model> pendubotSwingProblem()
{
    constexpr uint H = 10;

    model::Model::Structure structure;
    structure.urdf_path = "examples/assets/urdf/double_pendulum/pendubot.urdf";
    structure.solver_mode     = model::SolverMode::ForwardDynamics;
    structure.actuated_joints = { 0 };
    auto model = std::make_shared<model::Model>(H, 0.05, structure);

    using namespace model::stagewise::predefined::costs;
    for (uint k = 0; k <= H; ++k)
    {
        model->addCost<SquaredJointAngleCost>(k, *model, 1.0);
        model->addCost<SquaredJointVelocityCost>(k, *model, 0.1);
        if (k < H) model->addCost<SquaredControlCost>(k, *model, 1e-2);
    }
    model->finalize();

    const VecX state = (VecX(4) << 1.0, -0.5, 0.0, 0.0).finished();
    for (uint k = 0; k <= H; ++k) model->setInitState(k, state);
    for (uint k = 0; k < H; ++k)
        model->setInitControl(k, VecX::Zero(model->nu()));

    return model;
}

void solverTimeLimit(solvers::ssqp::QPSolverType backend)
{
    auto model      = pendubotSwingProblem();
    auto params     = accurateParams(backend);
    params.max_iter = 50;

    const auto solve = [&](double max_time)
    {
        params.max_time = max_time;
        solvers::ssqp        solver(*model, params);
        solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
        const auto           state = solver.solve(guess);
        return std::make_tuple(state, solver.convergenceData(), guess);
    };

    const auto [free_state, free_cd, free_guess] = solve(-1.0);
    require(free_cd.iterations > 1,
            "The test problem must need several iterations");
    require(!free_cd.time_limit_reached, "No time limit without max_time");

    // Only the first iteration runs, since any other would end past the limit
    const auto [capped_state, capped_cd, capped_guess] = solve(1e-9);
    require(capped_state == solvers::TIME_LIMIT_REACHED,
            "A tiny time limit must stop the solve (" +
              solvers::to_string(capped_state) + ")");
    require(capped_cd.time_limit_reached && !capped_cd.max_iter_reached,
            "Convergence data must report the time limit");
    require(capped_cd.iterations == 1 && capped_cd.iteration_data.size() == 1,
            "Exactly the first iteration must run, got " +
              std::to_string(capped_cd.iterations));
    require(capped_guess.x.vec.allFinite() && capped_guess.u.vec.allFinite(),
            "The returned guess must be finite");

    const auto [loose_state, loose_cd, loose_guess] = solve(100.0);
    require(loose_state == free_state &&
              loose_cd.iterations == free_cd.iterations,
            "A generous time limit must not change the solve");
    requireClose(loose_guess.x.vec, free_guess.x.vec, "State trajectory");
    requireClose(loose_guess.u.vec, free_guess.u.vec, "Control trajectory");
}

// Skipping the termination check after the last iteration max_iter allows
// returns the same solution, and only changes the reported state of a solve
// that converges on that iteration
void solverSkipLastTerminationCheck(solvers::ssqp::QPSolverType backend)
{
    auto model  = pendubotSwingProblem();
    auto params = accurateParams(backend);

    const auto solve = [&](uint max_iter, bool skip)
    {
        params.max_iter                    = max_iter;
        params.skip_last_termination_check = skip;
        solvers::ssqp        solver(*model, params);
        solvers::ssqp::Guess guess(model->dims(), model->linear_dims());
        const auto           state = solver.solve(guess);
        return std::make_tuple(state, solver.convergenceData(), guess);
    };

    const auto [free_state, free_cd, free_guess] = solve(50, false);
    require(free_state == solvers::SUCCESS && free_cd.iterations > 1,
            "The test problem must converge after several iterations (" +
              solvers::to_string(free_state) + ")");
    const uint needed = free_cd.iterations;

    for (const uint max_iter : { needed, needed - 1 })
    {
        const auto [state, cd, guess]                = solve(max_iter, false);
        const auto [skip_state, skip_cd, skip_guess] = solve(max_iter, true);

        require(skip_guess.x.vec == guess.x.vec &&
                  skip_guess.u.vec == guess.u.vec,
                "Skipping the last check must return the same trajectory");
        require(skip_cd.trajectory_cost == cd.trajectory_cost &&
                  skip_cd.trajectory_stage_gap == cd.trajectory_stage_gap &&
                  skip_cd.trajectory_constraint_violation ==
                    cd.trajectory_constraint_violation,
                "Skipping the last check must report the same metrics");
        require(skip_state == solvers::MAX_ITER_REACHED &&
                  skip_cd.max_iter_reached && skip_cd.iterations == max_iter,
                "A skipped last check must report reaching max_iter (" +
                  solvers::to_string(skip_state) + ")");
        require(state == (max_iter == needed ? solvers::SUCCESS
                                             : solvers::MAX_ITER_REACHED),
                "Without skipping, the state must follow the last check (" +
                  solvers::to_string(state) + ")");
    }
}

// Bounds the state of the scalar integrator
class StateBound : public model::stagewise::StageConstraints
{
  public:
    StateBound(double lb, double ub)
      : _lb(VecX::Constant(1, lb))
      , _ub(VecX::Constant(1, ub))
    {
    }
    void set_lower_bound(double lb)
    {
        _lb[0] = lb;
    }
    void set_upper_bound(double ub)
    {
        _ub[0] = ub;
    }
    uint output_size() const override
    {
        return 1;
    }
    const VecX &lower_bound() const override
    {
        return _lb;
    }
    const VecX &upper_bound() const override
    {
        return _ub;
    }
    void evaluate(ConstVecXRef x, ConstVecXRef, VecX &out) const override
    {
        out = x;
    }
    void gradient(ConstVecXRef, ConstVecXRef u, MatX &dx,
                  MatX &du) const override
    {
        dx = MatX::Ones(1, 1);
        du = MatX::Zero(1, u.size());
    }
    void hessprod_xx(ConstVecXRef, ConstVecXRef, ConstVecXRef,
                     MatX &h) const override
    {
        h = MatX::Zero(1, 1);
    }
    void hessprod_xu(ConstVecXRef, ConstVecXRef, ConstVecXRef,
                     MatX &h) const override
    {
        h = MatX::Zero(1, 1);
    }
    void hessprod_uu(ConstVecXRef, ConstVecXRef, ConstVecXRef,
                     MatX &h) const override
    {
        h = MatX::Zero(1, 1);
    }

  private:
    VecX _lb, _ub;
};

// From x_0 = 1 with |u| <= 0.2 the terminal state stays above 0.6, so it can
// never reach [-0.1, 0.1]
void solverPrimalInfeasible()
{
    model::Model::Config config;
    for (uint k = 0; k <= 2; ++k)
        config.dynamics.push_back(std::make_shared<Integrator>());
    config.stage_cost    = std::make_shared<Quadratic>();
    config.terminal_cost = std::make_shared<Quadratic>();
    config.init_states   = { VecX::Constant(1, 1.0) };
    model::Model model(2, 1.0);
    for (uint k = 0; k < 2; ++k) model.addConstraints<ControlBound>(k);
    model.addConstraints<StateBound>(2, -0.1, 0.1);
    model.finalize(config);

    auto params = accurateParams(solvers::ssqp::ADMM);

    const auto solve = [&]
    {
        solvers::ssqp        solver(model, params);
        solvers::ssqp::Guess guess(model.dims(), model.linear_dims());
        const auto           state = solver.solve(guess);
        return std::make_tuple(state, solver.convergenceData(), guess);
    };

    const auto [state, cd, guess] = solve();
    require(state == solvers::PRIMAL_INFEASIBLE,
            "SSQP must stop on an infeasible QP (" + solvers::to_string(state) +
              ")");
    require(cd.iterations == 0, "SSQP must stop at the first QP");
    require(guess.x.vec.allFinite() && guess.u.vec.allFinite() &&
              guess.x.stage(0)[0] == 1.0,
            "The returned guess must hold the current iterate");

    params.stop_on_qp_infeasibility = false;
    params.admm_params.max_iter     = 2000;

    const auto [cont_state, cont_cd, cont_guess] = solve();
    require(cont_state != solvers::PRIMAL_INFEASIBLE && cont_cd.iterations > 0,
            "SSQP must keep stepping when told not to stop (" +
              solvers::to_string(cont_state) + ")");
    require(cont_cd.iteration_data[0].qp_iters == 2000,
            "ADMM must skip detection and run to its iteration limit, got " +
              std::to_string(cont_cd.iteration_data[0].qp_iters));
}

// Moving a bound pair upwards one bound at a time passes through lb > ub,
// which only a solve in between may not see
void solverCrossedBounds(solvers::ssqp::QPSolverType backend)
{
    model::Model::Config config;
    for (uint k = 0; k <= 2; ++k)
        config.dynamics.push_back(std::make_shared<Integrator>());
    config.stage_cost    = std::make_shared<Quadratic>();
    config.terminal_cost = std::make_shared<Quadratic>();
    config.init_states   = { VecX::Constant(1, 1.0) };
    model::Model model(2, 1.0);
    auto         bound = std::make_shared<StateBound>(-1.0, 1.0);
    model.addConstraints(2, bound);
    model.finalize(config);

    solvers::ssqp        solver(model, accurateParams(backend));
    solvers::ssqp::Guess guess(model.dims(), model.linear_dims());

    require(solver.solve(guess) == solvers::SUCCESS, "Valid bounds must solve");

    bound->set_lower_bound(2.0);
    bool threw = false;
    try
    {
        solver.solve(guess);
    }
    catch (const std::runtime_error &e)
    {
        threw = std::string(e.what()).find("Stage 2") != std::string::npos;
    }
    require(threw, "Crossed bounds must throw, naming their stage");

    bound->set_upper_bound(3.0);
    require(solver.solve(guess) == solvers::SUCCESS,
            "Bounds fixed after the throw must solve again");
}

// A StateBound that declares its row as depending only on the state
class StateOnlyBound : public StateBound
{
  public:
    using StateBound::StateBound;
    void state_only_rows(std::vector<uint> &out) const override
    {
        out = { 0 };
    }
};

// x_0 = 1 starts above the state bound 0.3 on every stage, which only the
// controls of later stages can satisfy
// The bound is active at stage 1, so x = (1, 0.3, 0.15) and u = (-0.7, -0.15)
void solverStageZeroStateRows(solvers::ssqp::QPSolverType backend)
{
    model::Model::Config config;
    for (uint k = 0; k <= 2; ++k)
        config.dynamics.push_back(std::make_shared<Integrator>());
    config.stage_cost    = std::make_shared<Quadratic>();
    config.terminal_cost = std::make_shared<Quadratic>();
    config.init_states   = { VecX::Constant(1, 1.0) };
    model::Model model(2, 1.0);
    for (uint k = 0; k <= 2; ++k)
        model.addConstraints<StateOnlyBound>(k, -0.3, 0.3);
    model.finalize(config);

    solvers::ssqp        solver(model, accurateParams(backend));
    solvers::ssqp::Guess guess(model.dims(), model.linear_dims());

    const auto state = solver.solve(guess);
    require(state == solvers::SUCCESS,
            "A state bound violated by x_0 must not stop the solve (" +
              solvers::to_string(state) + ")");
    checkTrajectory(guess.x,
                    guess.u,
                    (VecX(3) << 1.0, 0.3, 0.15).finished(),
                    (VecX(2) << -0.7, -0.15).finished());
}

// A StateOnlyBound on s x, with its bounds scaled by s, so only a scale of 1
// makes its row a box row
class ScaledStateBound : public StateOnlyBound
{
  public:
    ScaledStateBound(double lb, double ub)
      : StateOnlyBound(lb, ub)
      , _lb(lb)
      , _ub(ub)
    {
    }
    void set_scale(double scale)
    {
        _scale = scale;
        set_lower_bound(scale * _lb);
        set_upper_bound(scale * _ub);
    }
    void box_rows(std::vector<model::BoxRow> &out) const override
    {
        if (_scale != 1.0)
        {
            out.clear();
            return;
        }
        out = {
            { 0, 0, false }
        };
    }
    void evaluate(ConstVecXRef x, ConstVecXRef, VecX &out) const override
    {
        out = _scale * x;
    }
    void gradient(ConstVecXRef, ConstVecXRef u, MatX &dx,
                  MatX &du) const override
    {
        dx = MatX::Constant(1, 1, _scale);
        du = MatX::Zero(1, u.size());
    }

  private:
    double _lb, _ub;
    double _scale = 1.0;
};

// The box layout is read on every solve, so a row that stops or starts being
// a box row between solves of the same solver must still give the solution of
// solverStageZeroStateRows
void solverBoxLayoutChange(solvers::ssqp::QPSolverType backend)
{
    model::Model::Config config;
    for (uint k = 0; k <= 2; ++k)
        config.dynamics.push_back(std::make_shared<Integrator>());
    config.stage_cost    = std::make_shared<Quadratic>();
    config.terminal_cost = std::make_shared<Quadratic>();
    config.init_states   = { VecX::Constant(1, 1.0) };
    model::Model                                   model(2, 1.0);
    std::vector<std::shared_ptr<ScaledStateBound>> bounds;
    for (uint k = 0; k <= 2; ++k)
        bounds.push_back(std::static_pointer_cast<ScaledStateBound>(
          model.addConstraints<ScaledStateBound>(k, -0.3, 0.3)));
    model.finalize(config);

    solvers::ssqp solver(model, accurateParams(backend));
    for (const double scale : { 1.0, 2.0, 1.0 })
    {
        for (const auto &bound : bounds) bound->set_scale(scale);

        solver.reinitialize();
        solvers::ssqp::Guess guess(model.dims(), model.linear_dims());
        const auto           state = solver.solve(guess);
        require(state == solvers::SUCCESS,
                "Scale " + std::to_string(scale) + " must solve (" +
                  solvers::to_string(state) + ")");
        checkTrajectory(guess.x,
                        guess.u,
                        (VecX(3) << 1.0, 0.3, 0.15).finished(),
                        (VecX(2) << -0.7, -0.15).finished());
    }
}

// Rows declared state only must have a zero gradient with respect to u, and
// every other row a nonzero one, for the innate and predefined constraints
// Disabling the first added constraints moves the merged rows after them
void stateOnlyRowsMatchGradients(const model::SolverMode mode)
{
    using namespace model::stagewise::predefined::constraints;

    model::Model::Structure structure;
    structure.from_preset = model::presets::Preset::Go2;
    structure.solver_mode = mode;
    model::Model model(1, 0.01, structure);

    const uint nj  = model.nv() - 6;
    const VecX jb  = VecX::Ones(nj);
    const VecX cb  = VecX::Ones(model.nu());
    const Vec3 one = Vec3::Ones();
    const Vec6 six = Vec6::Ones();
    const Mat4 T   = Mat4::Identity();

    std::shared_ptr<model::stagewise::StageConstraints> first =
      model.addConstraints<JointAngleConstraint>(0, model, -jb, jb);
    model.addConstraints<JointControlConstraint>(0, model, -cb, cb);

    if (mode != model::SolverMode::Kinematics)
    {
        model.addConstraints<JointVelocityConstraint>(0, model, -jb, jb);
        model.addConstraints<FloatingBaseTranslationBound>(0, model, -one, one);
        model.addConstraints<FloatingBaseRotationBound>(0,
                                                        model,
                                                        Mat3::Identity(),
                                                        -one,
                                                        one);
        model.addConstraints<FloatingBasePoseBound>(0, model, T, -six, six);
        model.addConstraints<FloatingBaseLinearVelocityBound>(0,
                                                              model,
                                                              -one,
                                                              one);
        model.addConstraints<FloatingBaseAngularVelocityBound>(0,
                                                               model,
                                                               -one,
                                                               one);
        model.addConstraints<FrameTranslationBound>(0,
                                                    model,
                                                    "FL_foot",
                                                    -one,
                                                    one);
        model.addConstraints<FrameTerrainHeightBound>(0,
                                                      model,
                                                      "FL_foot",
                                                      -1.0,
                                                      1.0);
        model.addConstraints<FrameRotationBound>(0,
                                                 model,
                                                 "FL_foot",
                                                 Mat3::Identity(),
                                                 -one,
                                                 one);
        model.addConstraints<FramePoseBound>(0, model, "FL_foot", T, -six, six);
        model.addConstraints<FrameLinearVelocityBound>(0,
                                                       model,
                                                       "FL_foot",
                                                       -one,
                                                       one);
        model.addConstraints<FrameAngularVelocityBound>(0,
                                                        model,
                                                        "FL_foot",
                                                        -one,
                                                        one);
        model.addConstraints<CenterOfMassBound>(0, model, -one, one);
        model.addConstraints<ContactConstraint>(0, model, "FL_foot");
        model.addConstraints<ContactConstraint>(
          0,
          model,
          "RR_foot",
          0.6,
          std::numeric_limits<double>::infinity(),
          0.0,
          false);
    }

    for (uint k = 0; k <= 1; ++k)
    {
        model.addCost<Quadratic>(k);
    }

    model.finalize();

    auto check = [&](const std::string &label)
    {
        const auto &constraints = model.constraints()[0];

        VecX x = VecX::Random(model.dims().stage_state[0]);
        x.segment<4>(3).normalize();
        const VecX u = 10.0 * VecX::Random(model.dims().stage_control[0]);

        MatX dX, dU;
        constraints->gradient(x, u, dX, dU);

        std::vector<bool> declared(dU.rows(), false);
        std::vector<uint> rows;
        constraints->state_only_rows(rows);
        for (const uint row : rows)
        {
            require(row < dU.rows(),
                    label + ": row " + std::to_string(row) + " out of range");
            declared[row] = true;
        }

        for (uint i = 0; i < dU.rows(); ++i)
        {
            const bool zero = (dU.row(i).array() == 0.0).all();
            require(declared[i] == zero,
                    label + ": row " + std::to_string(i) +
                      (zero ? " depends only on x but is not declared"
                            : " is declared but depends on u"));
        }
    };

    check("All enabled");
    first->set_enabled(false);
    model.updateDimensions();
    check("First added constraints disabled");
}

// Rows declared as box rows must have a gradient of +1 on their entry and
// zero elsewhere, and no other row may have such a gradient, for the innate
// and predefined constraints
// Disabling the first added constraints moves the merged rows after them, and
// a World frame base velocity bound is not a box
void boxRowsMatchGradients(const model::SolverMode mode)
{
    using namespace model::stagewise::predefined::constraints;
    using model::stagewise::predefined::ReferenceFrame;

    model::Model::Structure structure;
    structure.from_preset = model::presets::Preset::Go2;
    structure.solver_mode = mode;
    model::Model model(1, 0.01, structure);

    const uint nj  = model.nv() - 6;
    const VecX jb  = VecX::Ones(nj);
    const VecX cb  = VecX::Ones(model.nu());
    const Vec3 one = Vec3::Ones();

    std::shared_ptr<model::stagewise::StageConstraints> first =
      model.addConstraints<JointAngleConstraint>(0, model, -jb, jb);
    model.addConstraints<JointControlConstraint>(0, model, -cb, cb);

    std::shared_ptr<FloatingBaseLinearVelocityBound> linear;
    if (mode != model::SolverMode::Kinematics)
    {
        model.addConstraints<JointVelocityConstraint>(0, model, -jb, jb);
        model.addConstraints<FrameTranslationBound>(0,
                                                    model,
                                                    "FL_foot",
                                                    -one,
                                                    one);
        linear = std::static_pointer_cast<FloatingBaseLinearVelocityBound>(
          model.addConstraints<FloatingBaseLinearVelocityBound>(0,
                                                                model,
                                                                -one,
                                                                one));
        model.addConstraints<FloatingBaseAngularVelocityBound>(
          0,
          model,
          -one,
          one,
          ReferenceFrame::Base);
        model.addConstraints<FloatingBaseAngularVelocityBound>(
          0,
          model,
          -one,
          one,
          ReferenceFrame::World);
        model.addConstraints<ContactConstraint>(0, model, "FL_foot");
        model.addConstraints<ForceBound>(0,
                                         model,
                                         "FL_foot",
                                         model::ForceDim::Linear,
                                         -VecX::Ones(3),
                                         VecX::Ones(3));
    }

    for (uint k = 0; k <= 1; ++k)
    {
        model.addCost<Quadratic>(k);
    }

    model.finalize();

    auto check = [&](const std::string &label)
    {
        const auto &constraints = model.constraints()[0];

        VecX x = VecX::Random(model.dims().stage_state[0]);
        x.segment<4>(3).normalize();
        const VecX u = 10.0 * VecX::Random(model.dims().stage_control[0]);

        MatX dX, dU;
        constraints->gradient(x, u, dX, dU);

        std::vector<bool>          declared(dX.rows(), false);
        std::vector<model::BoxRow> boxes;
        constraints->box_rows(boxes);
        for (const model::BoxRow &box : boxes)
        {
            const std::string name = label + ": row " + std::to_string(box.row);
            require(box.row < dX.rows(), name + " out of range");
            require(!declared[box.row], name + " declared twice");
            require(box.index < (box.is_control ? dU.cols() : dX.cols()),
                    name + " has its index out of range");
            declared[box.row] = true;

            VecX expected_x = VecX::Zero(dX.cols());
            VecX expected_u = VecX::Zero(dU.cols());
            (box.is_control ? expected_u : expected_x)[box.index] = 1.0;
            require(dX.row(box.row).transpose() == expected_x &&
                      dU.row(box.row).transpose() == expected_u,
                    name + " is declared but is not a unit row on its index");
        }

        for (uint i = 0; i < dX.rows(); ++i)
        {
            if (declared[i])
            {
                continue;
            }

            const uint ones = (dX.row(i).array() == 1.0).count() +
                              (dU.row(i).array() == 1.0).count();
            const uint zeros = (dX.row(i).array() == 0.0).count() +
                               (dU.row(i).array() == 0.0).count();
            require(ones != 1 || zeros != dX.cols() + dU.cols() - 1,
                    label + ": row " + std::to_string(i) +
                      " is a unit row but is not declared");
        }
    };

    check("All enabled");
    first->set_enabled(false);
    model.updateDimensions();
    check("First added constraints disabled");

    if (linear)
    {
        linear->set_reference_frame(ReferenceFrame::World);
        check("Linear velocity bound in the World frame");
    }
}

// Parameter files may leave out any parameter, which keeps its default
void paramsJsonOptionalKeys()
{
    const auto path =
      (std::filesystem::temp_directory_path() / "ssqp_params_test.json")
        .string();

    const auto written = [](const solvers::ssqp::Params &params)
    {
        nlohmann::ordered_json j;
        params.write(j);
        return j;
    };

    solvers::ssqp::Params expected;
    expected.max_iter = 3;
    {
        std::ofstream out(path);
#ifdef WITH_HPIPM
        out << R"({"max_iter": 3, "qp_solver_type": "HPIPM",)"
            << R"( "hpipm": {"max_iter": 7}})";
        expected.qp_solver_type        = solvers::ssqp::HPIPM;
        expected.hpipm_params.max_iter = 7;
#else
        out << R"({"max_iter": 3})";
#endif
    }
    require(written(solvers::ssqp::Params(path)) == written(expected),
            "Missing parameters must keep their defaults");

    // Full files written by the parameters read back unchanged
    expected.max_time                    = 0.012;
    expected.tolerance                   = 1e-4;
    expected.constraint_tolerance        = 1e-5;
    expected.stop_on_qp_infeasibility    = false;
    expected.skip_last_termination_check = true;
    require(expected.write(path), "Parameter file must be writable");
    require(written(solvers::ssqp::Params(path)) == written(expected),
            "Written parameters must read back unchanged");

#ifdef WITH_PIQP
    {
        std::ofstream out(path);
        out << R"({"qp_solver_type": "PIQP", "piqp": {"max_iter": 7}})";
    }
    solvers::ssqp::Params piqp_expected;
    piqp_expected.qp_solver_type       = solvers::ssqp::PIQP;
    piqp_expected.piqp_params.max_iter = 7;
    require(written(solvers::ssqp::Params(path)) == written(piqp_expected),
            "Missing PIQP parameters must keep their defaults");

    piqp_expected.piqp_params.eps_abs  = 1e-6;
    piqp_expected.piqp_params.reg_prim = 1e-9;
    require(piqp_expected.write(path), "Parameter file must be writable");
    require(written(solvers::ssqp::Params(path)) == written(piqp_expected),
            "Written PIQP parameters must read back unchanged");
#endif

    std::filesystem::remove(path);
}

// Kinematics queries must give the results of a fresh model up to roundoff,
// whichever stage's kinematics cache is in use and however queries at
// different points and of different kinds are interleaved
void kinematicsCachesMatchFreshModel()
{
    model::Model::Structure structure;
    structure.from_preset = model::presets::Preset::Go2;
    const uint   horizon  = 2;
    model::Model model(horizon, 0.01, structure);

    const uint nq = model.nq();
    const uint nv = model.nv();

    std::mt19937                           rng(7);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);

    auto random_vector = [&](uint size)
    {
        VecX out(size);
        for (uint i = 0; i < size; ++i) out[i] = uniform(rng);
        return out;
    };

    auto random_configuration = [&]()
    {
        VecX q           = random_vector(nq);
        q.segment<4>(3)  = q.segment<4>(3).normalized();
        q.tail(nq - 7)  *= 0.5;
        return q;
    };

    // Two configurations and two velocities, so that points share either q
    // or v with each other
    const std::vector<VecX> qs = { random_configuration(),
                                   random_configuration() };
    const std::vector<VecX> vs = { random_vector(nv), random_vector(nv) };

    const std::vector<uint> frames = { model.frameId("FL_foot"),
                                       model.frameId("RR_foot") };

    // Each kind of query, with its result flattened into a matrix
    auto query = [&](const model::Model &m,
                     uint kind,
                     ConstVecXRef q,
                     ConstVecXRef v,
                     uint frame) -> MatX
    {
        switch (kind)
        {
        case 0:
        {
            const auto [p, R] = m.forwardKinematics(q, frame);
            MatX out(3, 4);
            out << R, p;
            return out;
        }
        case 1:
            return m.forwardKinematicsSE3(q, frame);
        case 2:
            return m.frameJacobian(q, frame, false);
        case 3:
            return m.frameJacobian(q, frame, true);
        case 4:
            return m.frameVelocity(q, v, frame, true);
        default:
        {
            const auto [dVdq, dVdv] =
              m.frameVelocityDerivatives(q, v, frame, false);
            MatX out(6, 2 * nv);
            out << dVdq, dVdv;
            return out;
        }
        }
    };
    const uint kinds = 6;

    // Results of a model built for each query, so that nothing is reused
    std::map<std::tuple<uint, uint, uint, uint>, MatX> fresh_results;
    auto fresh = [&](uint kind, uint qi, uint vi, uint fi) -> const MatX &
    {
        const auto key = std::make_tuple(kind, qi, vi, fi);
        auto       it  = fresh_results.find(key);
        if (it == fresh_results.end())
        {
            model::Model fresh_model(horizon, 0.01, structure);
            it =
              fresh_results
                .emplace(key,
                         query(fresh_model, kind, qs[qi], vs[vi], frames[fi]))
                .first;
        }
        return it->second;
    };

    std::uniform_int_distribution<uint> pick_kind(0, kinds - 1);
    std::uniform_int_distribution<uint> pick_two(0, 1);
    // Stage caches 0 to horizon, or the default cache when equal to horizon + 1
    std::uniform_int_distribution<uint> pick_cache(0, horizon + 1);

    for (uint i = 0; i < 400; ++i)
    {
        const uint kind  = pick_kind(rng);
        const uint qi    = pick_two(rng);
        const uint vi    = pick_two(rng);
        const uint fi    = pick_two(rng);
        const uint cache = pick_cache(rng);

        MatX result;
        {
            std::optional<model::Model::StageScope> scope;
            if (cache <= horizon)
            {
                scope.emplace(model, cache);
            }
            result = query(model, kind, qs[qi], vs[vi], frames[fi]);
        }

        const MatX &expected = fresh(kind, qi, vi, fi);
        require(
          close(result, expected, 1e-12 * expected.cwiseAbs().maxCoeff(), 0.0),
          "Query " + std::to_string(i) + " (kind " + std::to_string(kind) +
            ", cache " + std::to_string(cache) +
            ") must match a fresh model up to roundoff");
    }
}

// Dynamics queries must give the results of a fresh model up to roundoff,
// whichever stage's dynamics cache is in use, however queries are
// interleaved with each other and with kinematics queries, and after contacts
// are toggled or the dynamic parameters change
void dynamicsCachesMatchFreshModel(const model::SolverMode mode)
{
    using model::stagewise::predefined::constraints::ContactConstraint;
    using model::stagewise::predefined::costs::SquaredJointVelocityCost;

    model::Model::Structure structure;
    structure.from_preset = model::presets::Preset::Go2;
    structure.solver_mode = mode;
    const uint horizon    = 2;

    // Bit 0 of the state disables the first contact, and bit 1 scales the
    // dynamic parameters
    auto make_model = [&](uint state)
    {
        auto model = std::make_unique<model::Model>(horizon, 0.01, structure);

        std::shared_ptr<model::stagewise::StageConstraints> contact =
          model->addConstraints<ContactConstraint>(0, *model, "FL_foot");
        model->addConstraints<ContactConstraint>(0, *model, "RR_foot");

        for (uint k = 0; k <= horizon; ++k)
        {
            model->addCost<SquaredJointVelocityCost>(k, *model, 1.0);
        }

        model->finalize();

        if (state & 1)
        {
            contact->set_enabled(false);
        }

        if (state & 2)
        {
            model->setAllDynamicParameters(1.1 *
                                           model->getAllDynamicParameters());
        }

        return std::make_pair(std::move(model), contact);
    };

    auto [model_ptr, contact] = make_model(0);
    model::Model &model       = *model_ptr;

    std::mt19937                           rng(7);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);

    auto random_vector = [&](uint size)
    {
        VecX out(size);
        for (uint i = 0; i < size; ++i) out[i] = uniform(rng);
        return out;
    };

    // Two points at each of the first two stages, the first with forces and
    // the second without
    std::vector<std::tuple<uint, VecX, VecX>> points;
    for (uint k = 0; k < 2; ++k)
    {
        for (uint p = 0; p < 2; ++p)
        {
            VecX x          = random_vector(model.nq() + model.nv());
            x.segment<4>(3) = x.segment<4>(3).normalized();

            VecX u = 10.0 * random_vector(model.nu() + 3 * model.nforces(k));

            points.emplace_back(k, x, u);
        }
    }

    // Each kind of query, with its result flattened into a matrix
    auto query = [&](const model::Model &m, uint kind, uint pi) -> MatX
    {
        const auto &[k, x, u]         = points[pi];
        const VecX              q     = x.head(m.nq());
        const VecX              v     = x.tail(m.nv());
        const uint              frame = m.frameId("FL_foot");
        const VecX              a     = 2.0 * v;
        const std::vector<Vec6> joint_forces(m.total_joints(),
                                             10.0 * x.tail<6>());

        MatX dX, dU;
        VecX f;

        switch (kind)
        {
        case 0:
            m.dynamics()[k]->evaluate(x, u, f);
            return f;
        case 1:
            m.dynamics()[k]->gradient(x, u, dX, dU);
            break;
        case 2:
            m.constraints()[k]->evaluate(x, u, f);
            return f;
        case 3:
            m.constraints()[k]->gradient(x, u, dX, dU);
            break;
        case 4:
            return m.getFullAccelerationVector(x, u, m.stageForces(k));
        case 5:
            return m.forwardKinematicsSE3(q, frame);
        case 6:
            return m.frameJacobian(q, frame, false);
        case 7:
            return m.frameVelocity(q, v, frame, true);
        case 8:
            std::tie(dX, dU) = m.frameVelocityDerivatives(q, v, frame, false);
            break;
        // Dynamics passes alone, with no kinematics pass after them as in the
        // stage functions
        case 9:
            return m.inverseDynamics(q, v, a, joint_forces);
        case 10:
        {
            MatX dA;
            m.inverseDynamicsDerivatives(q, v, a, joint_forces, dX, dU, dA);
            MatX out(dX.rows(), 3 * dX.cols());
            out << dX, dU, dA;
            return out;
        }
        case 11:
            return m.forwardDynamics(q, v, a, joint_forces);
        case 12:
            return m.getActuatedTorqueVector(x, u, m.stageForces(k));
        case 13:
            m.getActuatedTorqueVectorDerivatives(x,
                                                 u,
                                                 dX,
                                                 dU,
                                                 m.stageForces(k));
            break;
        default:
            m.getFullAccelerationVectorDerivatives(x,
                                                   u,
                                                   dX,
                                                   dU,
                                                   m.stageForces(k));
            break;
        }

        MatX out(dX.rows(), dX.cols() + dU.cols());
        out << dX, dU;
        return out;
    };
    const uint kinds = 15;

    // Results of a model built for each query, so that nothing is reused
    std::map<std::tuple<uint, uint, uint>, MatX> fresh_results;
    auto fresh = [&](uint kind, uint pi, uint state) -> const MatX &
    {
        const auto key = std::make_tuple(kind, pi, state);
        auto       it  = fresh_results.find(key);
        if (it == fresh_results.end())
        {
            auto fresh_model = make_model(state).first;
            it =
              fresh_results.emplace(key, query(*fresh_model, kind, pi)).first;
        }
        return it->second;
    };

    std::uniform_int_distribution<uint> pick_kind(0, kinds - 1);
    std::uniform_int_distribution<uint> pick_point(0, points.size() - 1);
    // Stage caches 0 to horizon, or the default cache when equal to horizon + 1
    std::uniform_int_distribution<uint> pick_cache(0, horizon + 1);

    uint state = 0;

    auto check = [&](const std::string &label, uint kind, uint pi, uint cache)
    {
        MatX result;
        {
            std::optional<model::Model::StageScope> scope;
            if (cache <= horizon)
            {
                scope.emplace(model, cache);
            }
            result = query(model, kind, pi);
        }

        const MatX &expected = fresh(kind, pi, state);
        require(
          close(result, expected, 1e-12 * expected.cwiseAbs().maxCoeff(), 0.0),
          label + " (kind " + std::to_string(kind) + ", cache " +
            std::to_string(cache) + ", state " + std::to_string(state) +
            ") must match a fresh model up to roundoff");
    };

    // Queries every cache at a known point around a change of state, so that
    // the queries after it would find results kept from before it
    auto change_state = [&](uint bit)
    {
        for (uint cache = 0; cache <= horizon + 1; ++cache)
        {
            for (uint kind = 0; kind < kinds; ++kind)
            {
                check("Query before change " + std::to_string(bit),
                      kind,
                      cache % points.size(),
                      cache);
            }
        }

        if (bit == 1)
        {
            contact->set_enabled(false);
        }
        else
        {
            model.setAllDynamicParameters(1.1 *
                                          model.getAllDynamicParameters());
        }
        state |= bit;

        for (uint cache = 0; cache <= horizon + 1; ++cache)
        {
            for (uint kind = 0; kind < kinds; ++kind)
            {
                check("Query after change " + std::to_string(bit),
                      kind,
                      cache % points.size(),
                      cache);
            }
        }
    };

    for (uint i = 0; i < 400; ++i)
    {
        if (i == 130)
        {
            change_state(1);
        }
        if (i == 260)
        {
            change_state(2);
        }

        const uint kind  = pick_kind(rng);
        const uint pi    = pick_point(rng);
        const uint cache = pick_cache(rng);

        check("Query " + std::to_string(i), kind, pi, cache);
    }
}
}
void addQPRegressionTests(TestContainer &tests);
void addSensitivityTests(TestContainer &tests);
void addRegressionTests(TestContainer &tests)
{
    tests.addTest(std::make_shared<FunctionTest>("Regression_FlatVecOwnership",
                                                 flatVecOwnership));
    tests.addTest(std::make_shared<FunctionTest>("Regression_QuadraticHessians",
                                                 quadraticHessians));
    tests.addTest(
      std::make_shared<FunctionTest>("Regression_ConstraintCurvatureSign",
                                     constraintCurvatureSign));
    tests.addTest(
      std::make_shared<FunctionTest>("Regression_Finalize_InitControlsContract",
                                     finalizeInitControlsContract));
    tests.addTest(std::make_shared<FunctionTest>(
      "Regression_DDifference_MatchesFiniteDifference",
      dDifferenceMatchesFiniteDifferenceOfDifference));
    tests.addTest(std::make_shared<FunctionTest>(
      "Regression_IntegrateCoeffWiseJacobian_MatchesFiniteDifference",
      integrateCoeffWiseJacobianMatchesFiniteDifferenceOfIntegrate));
    tests.addTest(std::make_shared<FunctionTest>(
      "Regression_InnateTorqueBounds_AreEnforced",
      innateTorqueBoundsAreEnforced));
    tests.addTest(std::make_shared<FunctionTest>(
      "Regression_JointControlConstraint_BoundsFirstControls",
      jointControlConstraintBoundsFirstControls));
    tests.addTest(std::make_shared<FunctionTest>(
      "Regression_ForwardDynamics_ControlsAreActuatedTorques",
      forwardDynamicsControlsAreActuatedTorques));
    tests.addTest(
      std::make_shared<FunctionTest>("Regression_Cost_SeesForcesAddedLater",
                                     costSeesForcesAddedLater));
    tests.addTest(std::make_shared<FunctionTest>(
      "Regression_Cost_TorqueCostRejectsDifferentStageForces",
      torqueCostRejectsDifferentStageForces));
    tests.addTest(std::make_shared<FunctionTest>(
      "Regression_ForceConstraints_FindTheirForces",
      forceConstraintsFindTheirForces));
    tests.addTest(std::make_shared<FunctionTest>(
      "Regression_HeightmapTerrain_SetHeightsMatchesNewTerrain",
      heightmapSetHeightsMatchesNewTerrain));
    tests.addTest(std::make_shared<FunctionTest>(
      "Regression_ContactConstraint_TerrainOverridesModelTerrain",
      contactTerrainOverridesModelTerrain));
    tests.addTest(std::make_shared<FunctionTest>(
      "Regression_ModelFromPreset_MatchesUrdfPath",
      modelFromPresetMatchesUrdfPath));
    tests.addTest(std::make_shared<FunctionTest>(
      "Regression_ModelFromPreset_RejectsConflictingFields",
      modelFromPresetRejectsConflictingFields));
    tests.addTest(
      std::make_shared<FunctionTest>("Regression_DynamicParameters_RoundTrip",
                                     dynamicParametersRoundTrip));
    tests.addTest(
      std::make_shared<FunctionTest>("Regression_WrenchRotatesFloatingBody",
                                     wrenchRotatesFloatingBody));
    for (const auto &[mode, suffix] :
         { std::make_pair(model::SolverMode::Kinematics, "Kinematics"),
           std::make_pair(model::SolverMode::ForwardDynamics, "Forward"),
           std::make_pair(model::SolverMode::InverseDynamics, "Inverse"),
           std::make_pair(model::SolverMode::ReducedInverseDynamics,
                          "ReducedInverse") })
    {
        tests.addTest(std::make_shared<FunctionTest>(
          std::string("Regression_TrajectoryFile_RoundTrip_") + suffix,
          [mode = mode, suffix = std::string(suffix)]
          { trajectoryFileRoundTrip(mode, suffix); }));
    }
    tests.addTest(std::make_shared<FunctionTest>(
      "Regression_TrajectoryFile_RoundTrip_Custom",
      customTrajectoryFileRoundTrip));
    // ADMM is left out, its inexact QPs stall the inverse dynamics flights
    std::vector<solvers::ssqp::QPSolverType> drone_backends;
#ifdef WITH_HPIPM
    drone_backends.push_back(solvers::ssqp::HPIPM);
#endif
#ifdef WITH_PIQP
    drone_backends.push_back(solvers::ssqp::PIQP);
#endif
    for (const auto backend : drone_backends)
    {
        for (const auto &[preset, preset_name] :
             { std::make_pair(model::presets::Preset::Quadrotor, "Quadrotor"),
               std::make_pair(model::presets::Preset::AerialManipulator,
                              "AerialManipulator") })
        {
            for (const auto &[mode, mode_name] :
                 { std::make_pair(model::SolverMode::ForwardDynamics,
                                  "Forward"),
                   std::make_pair(model::SolverMode::InverseDynamics,
                                  "Inverse"),
                   std::make_pair(model::SolverMode::ReducedInverseDynamics,
                                  "ReducedInverse") })
            {
                tests.addTest(std::make_shared<FunctionTest>(
                  std::string("Regression_DroneFliesToPoint_") + preset_name +
                    "_" + mode_name + "_" +
                    solvers::ssqp::QPSolverTypeName(backend),
                  [preset = preset, mode = mode, backend]
                  { droneFliesToPoint(preset, mode, backend); }));
            }
        }
    }
    std::vector<solvers::ssqp::QPSolverType> backends { solvers::ssqp::ADMM };
#ifdef WITH_HPIPM
    backends.push_back(solvers::ssqp::HPIPM);
#endif
#ifdef WITH_PIQP
    backends.push_back(solvers::ssqp::PIQP);
#endif
    for (auto backend : backends)
    {
        std::string suffix = solvers::ssqp::QPSolverTypeName(backend);
        for (uint horizon : { 1u, 2u, 8u })
        {
            tests.addTest(std::make_shared<FunctionTest>(
              "Regression_SSQP_Known_H" + std::to_string(horizon) + "_" +
                suffix,
              [=] { solverKnownSolution(backend, horizon, false); }));
            tests.addTest(std::make_shared<FunctionTest>(
              "Regression_MPC_Known_H" + std::to_string(horizon) + "_" + suffix,
              [=] { mpcKnownSolution(backend, horizon); }));
            // PIQP has no feedback gain, see piqpFeedbackGainUnavailable
            if (backend != solvers::ssqp::PIQP)
            {
                tests.addTest(std::make_shared<FunctionTest>(
                  "Regression_MPC_FeedbackGains_H" + std::to_string(horizon) +
                    "_" + suffix,
                  [=] { mpcFeedbackGains(backend, horizon); }));
            }
        }
        tests.addTest(std::make_shared<FunctionTest>(
          "Regression_SSQP_ActiveBounds_" + suffix,
          [=] { solverKnownSolution(backend, 2, true); }));
        tests.addTest(std::make_shared<FunctionTest>(
          "Regression_MPC_DimensionChanges_" + suffix,
          [=] { mpcDimensionChanges(backend); }));
        tests.addTest(
          std::make_shared<FunctionTest>("Regression_SSQP_TimeLimit_" + suffix,
                                         [=] { solverTimeLimit(backend); }));
        tests.addTest(std::make_shared<FunctionTest>(
          "Regression_SSQP_SkipLastTerminationCheck_" + suffix,
          [=] { solverSkipLastTerminationCheck(backend); }));
        tests.addTest(std::make_shared<FunctionTest>(
          "Regression_SSQP_CrossedBounds_" + suffix,
          [=] { solverCrossedBounds(backend); }));
        tests.addTest(std::make_shared<FunctionTest>(
          "Regression_SSQP_StageZeroStateRows_" + suffix,
          [=] { solverStageZeroStateRows(backend); }));
        tests.addTest(std::make_shared<FunctionTest>(
          "Regression_SSQP_BoxLayoutChange_" + suffix,
          [=] { solverBoxLayoutChange(backend); }));
    }
    tests.addTest(
      std::make_shared<FunctionTest>("Regression_Model_CostToggling",
                                     costToggling));
    tests.addTest(
      std::make_shared<FunctionTest>("Regression_Model_ConstraintToggling",
                                     constraintToggling));
    tests.addTest(std::make_shared<FunctionTest>(
      "Regression_Model_KinematicsCachesMatchFreshModel",
      kinematicsCachesMatchFreshModel));
    for (const auto &[mode, suffix] :
         { std::make_pair(model::SolverMode::ForwardDynamics, "Forward"),
           std::make_pair(model::SolverMode::InverseDynamics, "Inverse"),
           std::make_pair(model::SolverMode::ReducedInverseDynamics,
                          "ReducedInverse") })
    {
        tests.addTest(std::make_shared<FunctionTest>(
          std::string("Regression_Model_DynamicsCachesMatchFreshModel_") +
            suffix,
          [mode = mode] { dynamicsCachesMatchFreshModel(mode); }));
    }
    for (const auto &[mode, suffix] :
         { std::make_pair(model::SolverMode::Kinematics, "Kinematics"),
           std::make_pair(model::SolverMode::ForwardDynamics, "Forward"),
           std::make_pair(model::SolverMode::InverseDynamics, "Inverse"),
           std::make_pair(model::SolverMode::ReducedInverseDynamics,
                          "ReducedInverse") })
    {
        tests.addTest(std::make_shared<FunctionTest>(
          std::string("Regression_Model_StateOnlyRowsMatchGradients_") + suffix,
          [mode = mode] { stateOnlyRowsMatchGradients(mode); }));
        tests.addTest(std::make_shared<FunctionTest>(
          std::string("Regression_Model_BoxRowsMatchGradients_") + suffix,
          [mode = mode] { boxRowsMatchGradients(mode); }));
    }
    tests.addTest(std::make_shared<FunctionTest>(
      "Regression_Model_MergedConstraintStacking",
      mergedConstraintStacking));
    tests.addTest(
      std::make_shared<FunctionTest>("Regression_SSQP_ParamsJsonOptionalKeys",
                                     paramsJsonOptionalKeys));
    tests.addTest(
      std::make_shared<FunctionTest>("Regression_SSQP_PrimalInfeasible_ADMM",
                                     solverPrimalInfeasible));
#ifdef WITH_HPIPM
    tests.addTest(std::make_shared<FunctionTest>(
      "Regression_MPC_FeedbackGains_ActiveBounds_HPIPM",
      hpipmActiveBoundGains));
#endif
#ifdef WITH_PIQP
    tests.addTest(std::make_shared<FunctionTest>(
      "Regression_MPC_FeedbackGains_Unavailable_PIQP",
      piqpFeedbackGainUnavailable));
#endif
#ifdef WITH_PIQP_OPENMP
    for (uint horizon : { 1u, 2u, 8u })
        tests.addTest(std::make_shared<FunctionTest>(
          "Regression_MPC_Known_H" + std::to_string(horizon) + "_PIQPParallel",
          [=] { mpcKnownSolution(solvers::ssqp::PIQP, horizon, true); }));
#endif
    addQPRegressionTests(tests);
    addSensitivityTests(tests);
}
}
}
