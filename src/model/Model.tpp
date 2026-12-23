#include "model/Model.hpp"

#include <numeric>

namespace ssqp
{
namespace model
{
template<typename L, typename... Args>
std::shared_ptr<stagewise::StageCost> Model::addCost(const uint k,
                                                     Args &&...args)
{
    static_assert(std::is_base_of_v<stagewise::StageCost, L>, "Invalid cost");

    std::shared_ptr<stagewise::StageCost> cost =
      std::make_shared<L>(std::forward<Args>(args)...);

    addCost(k, cost);

    return cost;
}

template<typename L, typename... Args>
std::shared_ptr<stagewise::StageCost> Model::addRunningCost(Args &&...args)
{
    static_assert(std::is_base_of_v<stagewise::StageCost, L>, "Invalid cost");

    std::shared_ptr<stagewise::StageCost> cost =
      std::make_shared<L>(std::forward<Args>(args)...);

    addRunningCost(cost);

    return cost;
}

template<typename C, typename... Args>
std::shared_ptr<stagewise::StageConstraints> Model::addConstraints(
  const uint k, Args &&...args)
{
    static_assert(std::is_base_of_v<stagewise::StageConstraints, C>,
                  "Invalid constraint");

    std::shared_ptr<stagewise::StageConstraints> constraints =
      std::make_shared<C>(std::forward<Args>(args)...);

    addConstraints(k, constraints);

    return constraints;
}

template<bool FloatingBase, bool WithForces, SolverMode SM,
         IntegrationScheme IS>
std::shared_ptr<stagewise::StageDynamics> Model::_makeStageDynamics(
  const std::shared_ptr<const _StageDynamicsContext> &ctx) const
{
    auto right_plus = [this, ctx](ConstVecXRef x, ConstVecXRef dx, VecXRef out)
    {
        pinocchio_wrapper::integrate(_impl,
                                     x.head(ctx->nq),
                                     dx.head(ctx->nv),
                                     out.head(ctx->nq));

        if constexpr (SM == SolverMode::ForwardDynamics ||
                      SM == SolverMode::InverseDynamics ||
                      SM == SolverMode::ReducedInverseDynamics)
        {
            out.tail(ctx->nv) = x.tail(ctx->nv) + dx.tail(ctx->nv);
        }
    };

    auto right_minus = [this, ctx](ConstVecXRef x, ConstVecXRef y, VecXRef out)
    {
        pinocchio_wrapper::difference(_impl,
                                      y.head(ctx->nq),
                                      x.head(ctx->nq),
                                      out.head(ctx->nv));

        if constexpr (SM == SolverMode::ForwardDynamics ||
                      SM == SolverMode::InverseDynamics ||
                      SM == SolverMode::ReducedInverseDynamics)
        {
            out.tail(ctx->nv) = x.tail(ctx->nv) - y.tail(ctx->nv);
        }
    };

    ManifoldOperators<decltype(right_plus), decltype(right_minus)> ops = {
        right_plus,
        right_minus
    };

    auto dyn_eval = [this, ctx](ConstVecXRef x, ConstVecXRef u, VecXRef out)
    {
        ConstVecXRef q = x.head(ctx->nq);

        // TODO: forces in kinematic mode? (maybe free variables?)
        if constexpr (SM == SolverMode::Kinematics)
        {
            pinocchio_wrapper::integrate(_impl, q, u.head(ctx->nu) * _dt, out);
        }
        else if constexpr (SM == SolverMode::ForwardDynamics ||
                           SM == SolverMode::InverseDynamics ||
                           SM == SolverMode::ReducedInverseDynamics)
        {
            ConstVecXRef v = x.tail(ctx->nv);

            DynamicsCache &cache =
              _dynamicsCache(x, u, ctx->stage_forces);
            _ensureAcceleration<FloatingBase, WithForces, SM>(cache);
            const VecX &ddq  = cache.ddq;
            VecX       &step = cache.step;

            if constexpr (IS == IntegrationScheme::ExplicitEuler)
            {
                step = v * _dt;
                pinocchio_wrapper::integrate(_impl, q, step, out.head(ctx->nq));
                out.tail(ctx->nv) = v + ddq * _dt;
            }
            else if constexpr (IS == IntegrationScheme::SemiImplicitEuler)
            {
                out.tail(ctx->nv) = v + ddq * _dt;
                step              = out.tail(ctx->nv) * _dt;
                pinocchio_wrapper::integrate(_impl, q, step, out.head(ctx->nq));
            }
        }
    };

    auto dyn_grad =
      [this, ctx](ConstVecXRef x, ConstVecXRef u, MatX &dX, MatX &dU)
    {
        ConstVecXRef q    = x.head(ctx->nq);
        ConstVecXRef ctrl = u.head(ctx->nu);

        if constexpr (SM == SolverMode::Kinematics)
        {
            dX.setZero(ctx->nv, ctx->nv);
            dU.setZero(ctx->nv, ctx->nu + ctx->force_width);

            MatX Jint_v = MatX::Zero(ctx->nv, ctx->nv);

            pinocchio_wrapper::dIntegrate(_impl, q, ctrl * _dt, dX, 0);
            pinocchio_wrapper::dIntegrate(_impl, q, ctrl * _dt, Jint_v, 1);

            dU.leftCols(ctx->nv) = Jint_v * _dt;
        }
        else if constexpr (SM == SolverMode::ForwardDynamics ||
                           SM == SolverMode::InverseDynamics ||
                           SM == SolverMode::ReducedInverseDynamics)
        {
            DynamicsCache &cache =
              _dynamicsCache(x, u, ctx->stage_forces);

            ConstVecXRef v = x.tail(ctx->nv);

            VecX &step = cache.step;

            if constexpr (SM == SolverMode::ForwardDynamics ||
                          SM == SolverMode::ReducedInverseDynamics)
            {
                _ensureAccelerationDerivatives<FloatingBase, WithForces, SM>(
                  cache);

                if constexpr (IS == IntegrationScheme::ExplicitEuler)
                {
                    step = v * _dt;
                }
                else if constexpr (IS == IntegrationScheme::SemiImplicitEuler)
                {
                    _ensureAcceleration<FloatingBase, WithForces, SM>(cache);
                    step = (v + cache.ddq * _dt) * _dt;
                }
            }
            else if constexpr (SM == SolverMode::InverseDynamics)
            {
                if constexpr (IS == IntegrationScheme::ExplicitEuler)
                {
                    step = v * _dt;
                }
                else if constexpr (IS == IntegrationScheme::SemiImplicitEuler)
                {
                    step = (v + ctrl * _dt) * _dt;
                }
            }

            const MatX &ddq_dq = cache.ddq_dq;
            const MatX &ddq_dv = cache.ddq_dv;
            const MatX &Minv   = cache.Minv;

            // dIntegrate only writes each joint's block
            MatX &Jint_q = cache.Jint_q;
            MatX &Jint_v = cache.Jint_v;
            Jint_q.setZero(ctx->nv, ctx->nv);
            Jint_v.setZero(ctx->nv, ctx->nv);

            pinocchio_wrapper::dIntegrate(_impl, q, step, Jint_q, 0);
            pinocchio_wrapper::dIntegrate(_impl, q, step, Jint_v, 1);

            dX.setZero(2 * ctx->nv, 2 * ctx->nv);
            dU.setZero(2 * ctx->nv, ctx->nu + ctx->force_width);

            if constexpr (IS == IntegrationScheme::ExplicitEuler)
            {
                dX.topLeftCorner(ctx->nv, ctx->nv)  = Jint_q;
                dX.topRightCorner(ctx->nv, ctx->nv) = Jint_v * _dt;

                if constexpr (SM == SolverMode::ForwardDynamics)
                {
                    dX.bottomLeftCorner(ctx->nv, ctx->nv) = ddq_dq * _dt;
                    dX.bottomRightCorner(ctx->nv, ctx->nv) =
                      MatX::Identity(ctx->nv, ctx->nv) + ddq_dv * _dt;

                    auto dU_ctrl = dU.bottomLeftCorner(ctx->nv, ctx->nu);

                    const uint offset = FloatingBase ? 6 : 0;
                    for (uint i = 0; i < ctx->nu; ++i)
                    {
                        dU_ctrl.col(i) =
                          Minv.col(offset + ctx->actuated_joints[i]) * _dt;
                    }

                    if constexpr (WithForces)
                    {
                        dU.bottomRightCorner(ctx->nv, ctx->force_width)
                          .noalias() = _dt * Minv * cache.Jf.transpose();
                    }
                }
                else if constexpr (SM == SolverMode::InverseDynamics)
                {
                    dX.bottomRightCorner(ctx->nv, ctx->nv).setIdentity();
                    dU.bottomLeftCorner(ctx->nv, ctx->nu)
                      .diagonal()
                      .setConstant(_dt);
                }
                else if constexpr (SM == SolverMode::ReducedInverseDynamics)
                {
                    dX.bottomLeftCorner(ctx->nv, ctx->nv) = cache.da_dq * _dt;
                    dX.bottomRightCorner(ctx->nv, ctx->nv) =
                      MatX::Identity(ctx->nv, ctx->nv) + cache.da_dv * _dt;

                    dU.bottomLeftCorner(ctx->nv, ctx->nu) = cache.da_daj * _dt;

                    if constexpr (WithForces)
                    {
                        dU.bottomRightCorner(ctx->nv, ctx->force_width) =
                          cache.da_df * _dt;
                    }
                }
            }
            else if constexpr (IS == IntegrationScheme::SemiImplicitEuler)
            {
                if constexpr (SM == SolverMode::ForwardDynamics)
                {
                    dX.bottomLeftCorner(ctx->nv, ctx->nv) = ddq_dq * _dt;
                    dX.bottomRightCorner(ctx->nv, ctx->nv) =
                      MatX::Identity(ctx->nv, ctx->nv) + ddq_dv * _dt;

                    dX.topLeftCorner(ctx->nv, ctx->nv) = Jint_q;
                    dX.topLeftCorner(ctx->nv, ctx->nv).noalias() +=
                      _dt * Jint_v * dX.bottomLeftCorner(ctx->nv, ctx->nv);
                    dX.topRightCorner(ctx->nv, ctx->nv).noalias() =
                      _dt * Jint_v * dX.bottomRightCorner(ctx->nv, ctx->nv);

                    auto Gtau = dU.bottomLeftCorner(ctx->nv, ctx->nu);

                    const uint offset = FloatingBase ? 6 : 0;
                    for (uint i = 0; i < ctx->nu; ++i)
                    {
                        Gtau.col(i) =
                          Minv.col(offset + ctx->actuated_joints[i]) * _dt;
                    }

                    dU.topLeftCorner(ctx->nv, ctx->nu).noalias() =
                      _dt * Jint_v * Gtau;

                    if constexpr (WithForces)
                    {
                        auto Gforce =
                          dU.bottomRightCorner(ctx->nv, ctx->force_width);
                        Gforce.noalias() = _dt * Minv * cache.Jf.transpose();

                        dU.topRightCorner(ctx->nv, ctx->force_width)
                          .noalias() = _dt * Jint_v * Gforce;
                    }
                }
                else if constexpr (SM == SolverMode::InverseDynamics)
                {
                    dX.topLeftCorner(ctx->nv, ctx->nv)  = Jint_q;
                    dX.topRightCorner(ctx->nv, ctx->nv) = Jint_v * _dt;
                    dX.bottomRightCorner(ctx->nv, ctx->nv) =
                      MatX::Identity(ctx->nv, ctx->nv);

                    dU.topLeftCorner(ctx->nv, ctx->nv) = Jint_v * _dt * _dt;
                    dU.bottomLeftCorner(ctx->nv, ctx->nv)
                      .diagonal()
                      .setConstant(_dt);
                }
                else if constexpr (SM == SolverMode::ReducedInverseDynamics)
                {
                    dX.bottomLeftCorner(ctx->nv, ctx->nv) = cache.da_dq * _dt;
                    dX.bottomRightCorner(ctx->nv, ctx->nv) =
                      MatX::Identity(ctx->nv, ctx->nv) + cache.da_dv * _dt;

                    dX.topLeftCorner(ctx->nv, ctx->nv) = Jint_q;
                    dX.topLeftCorner(ctx->nv, ctx->nv).noalias() +=
                      _dt * Jint_v * dX.bottomLeftCorner(ctx->nv, ctx->nv);
                    dX.topRightCorner(ctx->nv, ctx->nv).noalias() =
                      _dt * Jint_v * dX.bottomRightCorner(ctx->nv, ctx->nv);

                    dU.bottomLeftCorner(ctx->nv, ctx->nu) = cache.da_daj * _dt;
                    dU.topLeftCorner(ctx->nv, ctx->nu).noalias() =
                      _dt * Jint_v * dU.bottomLeftCorner(ctx->nv, ctx->nu);

                    if constexpr (WithForces)
                    {
                        dU.bottomRightCorner(ctx->nv, ctx->force_width) =
                          cache.da_df * _dt;
                        dU.topRightCorner(ctx->nv, ctx->force_width)
                          .noalias() =
                          _dt * Jint_v *
                          dU.bottomRightCorner(ctx->nv, ctx->force_width);
                    }
                }
            }
        }
    };

    // The dynamics Hessian products are left out, so they default to zero
    if constexpr (SM == SolverMode::Kinematics)
    {
        return stagewise::factory::make_add_dynamics(
          { ctx->stage_dynamics_name },
          ctx->nq,
          ctx->nu + ctx->force_width,
          ctx->nq,
          ctx->nv,
          ctx->init_state,
          ctx->init_control,
          ops,
          dyn_eval,
          dyn_grad);
    }
    else if constexpr (SM == SolverMode::ForwardDynamics ||
                       SM == SolverMode::InverseDynamics ||
                       SM == SolverMode::ReducedInverseDynamics)
    {
        return stagewise::factory::make_add_dynamics(
          { ctx->stage_dynamics_name },
          ctx->nq + ctx->nv,
          ctx->nu + ctx->force_width,
          ctx->nq + ctx->nv,
          2 * ctx->nv,
          ctx->init_state,
          ctx->init_control,
          ops,
          dyn_eval,
          dyn_grad);
    }
}

template<bool FloatingBase, bool IsTerminal, SolverMode SM>
std::shared_ptr<stagewise::StageConstraints> Model::_makeStageInnateConstraints(
  const std::shared_ptr<const _StageInnateConstraintsContext> &ctx) const
{
    VecX lb, ub;

    if constexpr (SM == SolverMode::ForwardDynamics)
    {
        std::tie(lb, ub) =
          pinocchio_wrapper::modelBounds(_impl,
                                         _bounded_joint_indices,
                                         _bounded_joint_indices_to_config,
                                         _free_flyer,
                                         false,
                                         true);

        if (ctx->vel_bound.size())
        {
            lb.segment(_bounded_joint_indices.size(), _dims.njoints) =
              -ctx->vel_bound;
            ub.segment(_bounded_joint_indices.size(), _dims.njoints) =
              ctx->vel_bound;
        }

        // The torque bounds follow, one per actuated joint
        const uint n = lb.size();
        lb.conservativeResize(n + _dims.nu);
        ub.conservativeResize(n + _dims.nu);

        if (ctx->tau_bound.size())
        {
            lb.tail(_dims.nu) = -ctx->tau_bound;
            ub.tail(_dims.nu) = ctx->tau_bound;
        }
        else
        {
            const auto [lb_effort, ub_effort] =
              pinocchio_wrapper::modelEffortLimits(_impl);

            const uint offset = FloatingBase ? 6 : 0;
            for (uint i = 0; i < _dims.nu; ++i)
            {
                lb[n + i] = lb_effort[offset + _actuated_joints[i]];
                ub[n + i] = ub_effort[offset + _actuated_joints[i]];
            }
        }
    }
    else if constexpr (SM == SolverMode::InverseDynamics ||
                       SM == SolverMode::ReducedInverseDynamics)
    {
        std::tie(lb, ub) =
          pinocchio_wrapper::modelBounds(_impl,
                                         _bounded_joint_indices,
                                         _bounded_joint_indices_to_config,
                                         _free_flyer,
                                         false,
                                         true);

        if (ctx->vel_bound.size())
        {
            lb.segment(_bounded_joint_indices.size(), _dims.njoints) =
              -ctx->vel_bound;
            ub.segment(_bounded_joint_indices.size(), _dims.njoints) =
              ctx->vel_bound;
        }
    }
    else if constexpr (SM == SolverMode::Kinematics)
    {
        std::tie(lb, ub) =
          pinocchio_wrapper::modelBounds(_impl,
                                         _bounded_joint_indices,
                                         _bounded_joint_indices_to_config,
                                         _free_flyer,
                                         true,
                                         true);
    }

    if (ctx->lower_pos_bound.size())
    {
        lb.head(_bounded_joint_indices.size()) = ctx->lower_pos_bound;
    }

    if (ctx->upper_pos_bound.size())
    {
        ub.head(_bounded_joint_indices.size()) = ctx->upper_pos_bound;
    }

    uint nv_reduced = _dims.nv;
    if constexpr (FloatingBase)
    {
        nv_reduced -= 6;
    }

    auto innate_constraint_eval =
      [this, ctx, nv_reduced](ConstVecXRef x, ConstVecXRef u, VecXRef c)
    {
        for (uint i = 0; i < _bounded_joint_indices.size(); ++i)
        {
            c[i] =
              x[_bounded_joint_indices_to_config.at(_bounded_joint_indices[i])];
        }

        if constexpr (SM == SolverMode::ForwardDynamics ||
                      SM == SolverMode::InverseDynamics ||
                      SM == SolverMode::ReducedInverseDynamics)
        {
            c.segment(_bounded_joint_indices.size(), nv_reduced) =
              x.tail(nv_reduced);
        }

        if constexpr (!IsTerminal && SM == SolverMode::ForwardDynamics)
        {
            c.tail(_dims.nu) = u.head(_dims.nu);
        }
    };

    // Adds the unit entries of the bounded joints, on top of what dX and dU
    // already hold
    auto innate_constraint_grad = [this, ctx, nv_reduced](ConstVecXRef x,
                                                          ConstVecXRef u,
                                                          MatXRef dX,
                                                          MatXRef dU)
    {
        for (uint i = 0; i < _bounded_joint_indices.size(); ++i)
        {
            dX(i,
               _bounded_joint_indices_to_tangent.at(
                 _bounded_joint_indices[i])) += 1.0;
        }

        if constexpr (SM == SolverMode::ForwardDynamics ||
                      SM == SolverMode::InverseDynamics ||
                      SM == SolverMode::ReducedInverseDynamics)
        {
            if constexpr (FloatingBase)
            {
                dX.block(_bounded_joint_indices.size(),
                         ctx->nv + 6,
                         nv_reduced,
                         nv_reduced)
                  .diagonal()
                  .array() += 1.0;
            }
            else
            {
                dX.block(_bounded_joint_indices.size(),
                         ctx->nv,
                         nv_reduced,
                         nv_reduced)
                  .diagonal()
                  .array() += 1.0;
            }
        }

        if constexpr (!IsTerminal && SM == SolverMode::ForwardDynamics)
        {
            dU.block(_bounded_joint_indices.size() + nv_reduced,
                     0,
                     _dims.nu,
                     _dims.nu)
              .diagonal()
              .array() += 1.0;
        }
    };

    // The angle and velocity rows depend only on the state, unlike the forward
    // dynamics control rows that follow them
    auto innate_state_only_rows = [this, nv_reduced](std::vector<uint> &out)
    {
        uint n = _bounded_joint_indices.size();
        if constexpr (SM != SolverMode::Kinematics)
        {
            n += nv_reduced;
        }

        out.resize(n);
        std::iota(out.begin(), out.end(), 0);
    };

    // Every row bounds a single entry, at the same places the gradient adds
    // its unit entries
    auto innate_box_rows = [this, ctx, nv_reduced](std::vector<BoxRow> &out)
    {
        const uint offset = FloatingBase ? 6 : 0;
        const uint n      = _bounded_joint_indices.size();

        out.clear();
        out.reserve(n + 2 * nv_reduced);
        for (uint i = 0; i < n; ++i)
        {
            out.push_back(
              { i,
                _bounded_joint_indices_to_tangent.at(_bounded_joint_indices[i]),
                false });
        }

        if constexpr (SM == SolverMode::ForwardDynamics ||
                      SM == SolverMode::InverseDynamics ||
                      SM == SolverMode::ReducedInverseDynamics)
        {
            for (uint i = 0; i < nv_reduced; ++i)
            {
                out.push_back({ n + i, ctx->nv + offset + i, false });
            }
        }

        if constexpr (!IsTerminal && SM == SolverMode::ForwardDynamics)
        {
            for (uint i = 0; i < _dims.nu; ++i)
            {
                out.push_back({ n + nv_reduced + i, i, true });
            }
        }
    };

    // The bounds are linear, so their Hessian products default to zero
    const uint ndx = SM == SolverMode::Kinematics ? ctx->nv : 2 * ctx->nv;

    if constexpr (SM == SolverMode::Kinematics)
    {
        return stagewise::factory::make_add_constraints(
          { ctx->stage_constraints_name },
          ndx,
          [this]() { return _bounded_joint_indices.size(); },
          [this]() { return _bounded_joint_indices.size(); },
          [lb]() -> const VecX & { return lb; },
          [ub]() -> const VecX & { return ub; },
          innate_constraint_eval,
          innate_constraint_grad,
          innate_state_only_rows,
          innate_box_rows);
    }

    else if constexpr (IsTerminal)
    {
        return stagewise::factory::make_add_constraints(
          { ctx->stage_constraints_name },
          ndx,
          [this, nv_reduced]()
          { return _bounded_joint_indices.size() + nv_reduced; },
          [this, nv_reduced]()
          { return _bounded_joint_indices.size() + nv_reduced; },
          [this, lb, nv_reduced]()
          { return lb.head(_bounded_joint_indices.size() + nv_reduced); },
          [this, ub, nv_reduced]()
          { return ub.head(_bounded_joint_indices.size() + nv_reduced); },
          innate_constraint_eval,
          innate_constraint_grad,
          innate_state_only_rows,
          innate_box_rows);
    }
    else if constexpr (SM == SolverMode::ForwardDynamics)
    {
        return stagewise::factory::make_add_constraints(
          { ctx->stage_constraints_name },
          ndx,
          [this, nv_reduced]()
          { return _bounded_joint_indices.size() + nv_reduced + _dims.nu; },
          [this, nv_reduced]()
          { return _bounded_joint_indices.size() + nv_reduced + _dims.nu; },
          [lb]() -> const VecX & { return lb; },
          [ub]() -> const VecX & { return ub; },
          innate_constraint_eval,
          innate_constraint_grad,
          innate_state_only_rows,
          innate_box_rows);
    }
    else if constexpr (SM == SolverMode::InverseDynamics ||
                       SM == SolverMode::ReducedInverseDynamics)
    {
        return stagewise::factory::make_add_constraints(
          { ctx->stage_constraints_name },
          ndx,
          [this, nv_reduced]()
          { return _bounded_joint_indices.size() + nv_reduced; },
          [this, nv_reduced]()
          { return _bounded_joint_indices.size() + nv_reduced; },
          [lb]() -> const VecX & { return lb; },
          [ub]() -> const VecX & { return ub; },
          innate_constraint_eval,
          innate_constraint_grad,
          innate_state_only_rows,
          innate_box_rows);
    }
}

template<bool FloatingBase, SolverMode SM, bool WithForces>
std::shared_ptr<stagewise::StageConstraints>
Model::_makeStageIDTorqueConstraints(
  const std::shared_ptr<const _StageInnateConstraintsContext> &ctx) const
{
    assert((SM == SolverMode::InverseDynamics ||
            SM == SolverMode::ReducedInverseDynamics) &&
           "ID torque constraints need an inverse dynamics solver mode!");

    VecX lb, ub;
    std::tie(lb, ub) = pinocchio_wrapper::modelEffortLimits(_impl);

    if (ctx->tau_bound.size())
    {
        lb.tail(_dims.nu) = -ctx->tau_bound;
        ub.tail(_dims.nu) = ctx->tau_bound;
    }

    if constexpr (SM == SolverMode::ReducedInverseDynamics)
    {
        VecX lb_n(ctx->nu);
        VecX ub_n(ctx->nu);

        for (uint i = 0; i < ctx->actuated_joints.size(); ++i)
        {
            if constexpr (FloatingBase)
            {
                lb_n[i] = lb[6 + ctx->actuated_joints[i]];
                ub_n[i] = ub[6 + ctx->actuated_joints[i]];
            }
            else
            {
                lb_n[i] = lb[ctx->actuated_joints[i]];
                ub_n[i] = ub[ctx->actuated_joints[i]];
            }
        }

        lb = lb_n;
        ub = ub_n;
    }
    else
    {
        uint offset = 0;
        if constexpr (FloatingBase)
        {
            lb.head<6>() = Eigen::Vector<double, 6>::Zero();
            ub.head<6>() = Eigen::Vector<double, 6>::Zero();
            offset       = 6;
        }

        for (uint i = 0; i < ctx->unactuated_joints.size(); ++i)
        {
            lb[offset + ctx->unactuated_joints[i]] = 0.0;
            ub[offset + ctx->unactuated_joints[i]] = 0.0;
        }
    }

    auto innate_constraint_eval =
      [this, ctx](ConstVecXRef x, ConstVecXRef u, VecXRef c)
    {
        DynamicsCache &cache =
          _dynamicsCache(x, u, ctx->stage_forces);
        _ensureTorque<FloatingBase, WithForces, SM>(cache);

        const VecX &tau = cache.tau;

        if constexpr (SM == SolverMode::ReducedInverseDynamics)
        {
            uint offset = 0;
            if constexpr (FloatingBase)
            {
                offset = 6;
            }

            for (uint i = 0; i < ctx->nu; ++i)
            {
                c[i] = tau[offset + ctx->actuated_joints[i]];
            }
        }
        else
        {
            c = tau;
        }
    };

    auto innate_constraint_grad =
      [this, ctx](ConstVecXRef x, ConstVecXRef u, MatXRef dX, MatXRef dU)
    {
        DynamicsCache &cache =
          _dynamicsCache(x, u, ctx->stage_forces);

        if constexpr (SM == SolverMode::ReducedInverseDynamics)
        {
            _ensureAccelerationDerivatives<FloatingBase, WithForces, SM>(cache);

            const MatX &dtau_dq = cache.dtau_dq;
            const MatX &dtau_dv = cache.dtau_dv;
            const MatX &dtau_da = cache.dtau_da;
            const MatX &da_dq   = cache.da_dq;
            const MatX &da_dv   = cache.da_dv;
            const MatX &da_daj  = cache.da_daj;
            const MatX &da_df   = cache.da_df;

            MatX &dX_full = cache.dtau_dx_full;
            MatX &dU_full = cache.dtau_du_full;
            dX_full.resize(ctx->nv, 2 * ctx->nv);
            dU_full.resize(ctx->nv, ctx->nu + ctx->force_width);

            dX_full.leftCols(ctx->nv).noalias()  = dtau_da * da_dq;
            dX_full.rightCols(ctx->nv).noalias() = dtau_da * da_dv;
            dU_full.leftCols(ctx->nu).noalias()  = dtau_da * da_daj;
            dX_full.leftCols(ctx->nv) += dtau_dq;
            dX_full.rightCols(ctx->nv) += dtau_dv;

            if constexpr (WithForces)
            {
                dU_full.rightCols(ctx->force_width).noalias() =
                  dtau_da * da_df;
                dU_full.rightCols(ctx->force_width) -= cache.Jf.transpose();
            }

            uint offset = 0;
            if constexpr (FloatingBase)
            {
                offset = 6;
            }

            for (uint i = 0; i < ctx->nu; ++i)
            {
                uint true_i  = offset + ctx->actuated_joints[i];
                dX.row(i)   += dX_full.row(true_i);
                dU.row(i)   += dU_full.row(true_i);
            }
        }
        else
        {
            _ensureTorqueDerivatives<FloatingBase, WithForces, SM>(cache);

            dX.leftCols(ctx->nv)  += cache.dtau_dq;
            dX.rightCols(ctx->nv) += cache.dtau_dv;
            dU.leftCols(ctx->nu)  += cache.dtau_da;

            if constexpr (WithForces)
            {
                _ensureForceJacobian(cache);

                dU.rightCols(ctx->force_width) -= cache.Jf.transpose();
            }
        }
    };

    // The torque Hessian products are left out, so they default to zero
    return stagewise::factory::make_add_constraints(
      { ctx->stage_constraints_name },
      2 * ctx->nv,
      [ctx]() { return ctx->nu; },
      [ctx]() { return ctx->nu; },
      [lb]() -> const VecX & { return lb; },
      [ub]() -> const VecX & { return ub; },
      innate_constraint_eval,
      innate_constraint_grad);
}

template<bool FloatingBase>
void Model::_forwardDynamicsControls(ConstVecXRef u, VecXRef ctrl) const
{
    const uint offset = FloatingBase ? 6 : 0;

    ctrl.setZero();
    for (uint i = 0; i < _dims.nu; ++i)
    {
        ctrl[offset + _actuated_joints[i]] = u[i];
    }
}

template<bool FloatingBase, bool WithForces, SolverMode SM>
void Model::_ensureAcceleration(DynamicsCache &cache) const
{
    if (cache.acceleration)
    {
        return;
    }

    if constexpr (SM == SolverMode::ForwardDynamics)
    {
        ConstVecXRef q = cache.x.head(_dims.nq);
        ConstVecXRef v = cache.x.tail(_dims.nv);

        cache.ctrl.resize(_dims.nv);
        _forwardDynamicsControls<FloatingBase>(cache.u, cache.ctrl);

        cache.ddq.resize(_dims.nv);

        if constexpr (WithForces)
        {
            _ensureJointForces(cache);
            pinocchio_wrapper::aba(_impl, q, v, cache.ctrl, cache.fext, cache.ddq);
        }
        else
        {
            pinocchio_wrapper::aba(_impl, q, v, cache.ctrl, cache.ddq);
        }
    }
    else if constexpr (SM == SolverMode::InverseDynamics)
    {
        cache.ddq = cache.u.head(_dims.nu);
    }
    else if constexpr (SM == SolverMode::ReducedInverseDynamics)
    {
        _calculateReducedInverseFullAcceleration<FloatingBase, WithForces>(
          cache);
    }

    cache.acceleration = true;
}

template<bool FloatingBase, bool WithForces, SolverMode SM>
void Model::_ensureTorque(DynamicsCache &cache) const
{
    if (cache.torque)
    {
        return;
    }

    _ensureAcceleration<FloatingBase, WithForces, SM>(cache);

    if constexpr (SM == SolverMode::ReducedInverseDynamics)
    {
        // The acceleration already computed the mass matrix and the bias
        // torque, joint forces included
        cache.tau.noalias() = cache.M * cache.ddq;
        cache.tau += cache.bias;
    }
    else
    {
        ConstVecXRef q = cache.x.head(_dims.nq);
        ConstVecXRef v = cache.x.tail(_dims.nv);

        cache.tau.resize(_dims.nv);

        if constexpr (WithForces)
        {
            _ensureJointForces(cache);
            inverseDynamics(q, v, cache.ddq, cache.fext, cache.tau);
        }
        else
        {
            inverseDynamics(q, v, cache.ddq, cache.tau);
        }
    }

    cache.torque = true;
}

template<bool FloatingBase, bool WithForces, SolverMode SM>
void Model::_ensureTorqueDerivatives(DynamicsCache &cache) const
{
    if (cache.torque_derivatives)
    {
        return;
    }

    _ensureAcceleration<FloatingBase, WithForces, SM>(cache);

    ConstVecXRef q = cache.x.head(_dims.nq);
    ConstVecXRef v = cache.x.tail(_dims.nv);

    if constexpr (WithForces)
    {
        _ensureJointForces(cache);
        pinocchio_wrapper::computeRNEADerivatives(_impl,
                                                  q,
                                                  v,
                                                  cache.ddq,
                                                  cache.fext,
                                                  cache.dtau_dq,
                                                  cache.dtau_dv,
                                                  cache.dtau_da);
    }
    else
    {
        pinocchio_wrapper::computeRNEADerivatives(_impl,
                                                  q,
                                                  v,
                                                  cache.ddq,
                                                  cache.dtau_dq,
                                                  cache.dtau_dv,
                                                  cache.dtau_da);
    }

    cache.torque_derivatives = true;
}

template<bool FloatingBase, bool WithForces, SolverMode SM>
void Model::_ensureAccelerationDerivatives(DynamicsCache &cache) const
{
    if (cache.acceleration_derivatives)
    {
        return;
    }

    if constexpr (SM == SolverMode::ForwardDynamics)
    {
        ConstVecXRef q = cache.x.head(_dims.nq);
        ConstVecXRef v = cache.x.tail(_dims.nv);

        cache.ctrl.resize(_dims.nv);
        _forwardDynamicsControls<FloatingBase>(cache.u, cache.ctrl);
        const VecX &ctrl = cache.ctrl;

        if constexpr (WithForces)
        {
            _ensureForceJacobian(cache);
            pinocchio_wrapper::computeABADerivatives(_impl,
                                                     q,
                                                     v,
                                                     ctrl,
                                                     cache.fext,
                                                     cache.ddq_dq,
                                                     cache.ddq_dv,
                                                     cache.Minv);
        }
        else
        {
            pinocchio_wrapper::computeABADerivatives(_impl,
                                                     q,
                                                     v,
                                                     ctrl,
                                                     cache.ddq_dq,
                                                     cache.ddq_dv,
                                                     cache.Minv);
        }
    }
    else if constexpr (SM == SolverMode::ReducedInverseDynamics)
    {
        _calculateReducedInverseFullAccelerationDerivatives<FloatingBase,
                                                            WithForces>(cache);
    }

    cache.acceleration_derivatives = true;
}

template<bool FloatingBase, bool WithForces>
void Model::_calculateReducedInverseFullAcceleration(DynamicsCache &cache) const
{
    const uint nv = _dims.nv;
    const uint nu = _dims.nu;

    ConstVecXRef q    = cache.x.head(_dims.nq);
    ConstVecXRef v    = cache.x.tail(nv);
    ConstVecXRef ctrl = cache.u.head(nu);

    const std::vector<uint> &actuated_joints   = _actuated_joints;
    const std::vector<uint> &unactuated_joints = _unactuated_joints;

    VecX &ddq = cache.ddq;
    ddq       = VecX::Zero(nv);

    MatX              &M        = cache.M;
    MatX              &Muu      = cache.Muu;
    MatX              &Muj      = cache.Muj;
    Eigen::LDLT<MatX> &Muu_ldlt = cache.Muu_ldlt;

    pinocchio_wrapper::crba(_impl, q, M, true);

    VecX &bias = cache.bias;
    bias.resize(nv);

    // The bias torque is RNEA at zero acceleration, which ddq still is
    if constexpr (WithForces)
    {
        _ensureJointForces(cache);

        pinocchio_wrapper::rnea(_impl, q, v, ddq, cache.fext, bias);
    }
    else
    {
        pinocchio_wrapper::rnea(_impl, q, v, ddq, bias);
    }

    const uint n_unact = nv - nu;

    Muu.resize(n_unact, n_unact);
    Muj.resize(n_unact, nu);
    VecX &bias_unact = cache.bias_unact;
    bias_unact.resize(n_unact);

    uint offset = 0;
    if constexpr (FloatingBase)
    {
        Muu.topLeftCorner<6, 6>() = M.topLeftCorner(6, 6);

        for (uint i = 0; i < unactuated_joints.size(); ++i)
        {
            Muu.block<6, 1>(0, 6 + i) =
              M.block<6, 1>(0, 6 + unactuated_joints[i]);
        }

        for (uint i = 0; i < actuated_joints.size(); ++i)
        {
            Muj.block<6, 1>(0, i) = M.block<6, 1>(0, 6 + actuated_joints[i]);
        }

        bias_unact.head<6>() = bias.head<6>();
        offset               = 6;
    }

    for (uint i = offset; i < n_unact; ++i)
    {
        uint true_i = offset + unactuated_joints[i - offset];

        if constexpr (FloatingBase)
        {
            Muu.block<1, 6>(i, 0) = M.block<1, 6>(true_i, 0);
            Muu.block<6, 1>(0, i) = M.block<6, 1>(0, true_i);
        }

        Muu(i, i) = M(true_i, true_i);

        for (uint j = offset; j < i; ++j)
        {
            Muu(i, j) = M(true_i, offset + unactuated_joints[j - offset]);
            Muu(j, i) = Muu(i, j);
        }

        for (uint j = 0; j < nu; ++j)
        {
            Muj(i, j) = M(true_i, offset + actuated_joints[j]);
        }

        bias_unact[i] = bias[true_i];
    }

    VecX &rhs = cache.rhs_unact;
    rhs.noalias() = Muj * ctrl;
    rhs += bias_unact;

    Muu_ldlt.compute(Muu);

    // Negating the solution afterwards is exact, and keeps the solve from
    // needing a temporary
    VecX &unact_ddq = cache.ddq_unact;
    unact_ddq       = Muu_ldlt.solve(rhs);
    unact_ddq       = -unact_ddq;

    if constexpr (FloatingBase)
    {
        ddq.head<6>() = unact_ddq.head<6>();
    }

    for (uint i = 0; i < actuated_joints.size(); ++i)
    {
        ddq[offset + actuated_joints[i]] = ctrl[i];
    }

    for (uint i = 0; i < unactuated_joints.size(); ++i)
    {
        ddq[offset + unactuated_joints[i]] = unact_ddq[offset + i];
    }
}

template<bool FloatingBase, bool WithForces>
void Model::_calculateReducedInverseFullAccelerationDerivatives(
  DynamicsCache &cache) const
{
    _ensureTorqueDerivatives<FloatingBase,
                             WithForces,
                             SolverMode::ReducedInverseDynamics>(cache);

    if constexpr (WithForces)
    {
        _ensureForceJacobian(cache);
    }

    const uint nv          = _dims.nv;
    const uint nu          = _dims.nu;
    const uint force_width = cache.force_width;

    const std::vector<uint> &actuated_joints   = _actuated_joints;
    const std::vector<uint> &unactuated_joints = _unactuated_joints;

    const MatX              &Muu      = cache.Muu;
    const MatX              &Muj      = cache.Muj;
    const Eigen::LDLT<MatX> &Muu_ldlt = cache.Muu_ldlt;
    const MatX              &Jf_full  = cache.Jf;

    const MatX &dtau_dq  = cache.dtau_dq;
    const MatX &dtau_dv  = cache.dtau_dv;
    const MatX &dtau_da  = cache.dtau_da;
    MatX       &dtau_daj = cache.dtau_daj;
    MatX       &da_dq    = cache.da_dq;
    MatX       &da_dv    = cache.da_dv;
    MatX       &da_daj   = cache.da_daj;
    MatX       &da_df    = cache.da_df;

    MatX &Ju               = cache.Ju;
    MatX &dtau_dq_unact    = cache.dtau_dq_unact;
    MatX &dtau_dv_unact    = cache.dtau_dv_unact;
    MatX &da_dq_reordered  = cache.da_dq_reordered;
    MatX &da_dv_reordered  = cache.da_dv_reordered;
    MatX &da_daj_reordered = cache.da_daj_reordered;
    MatX &da_df_reordered  = cache.da_df_reordered;

    uint n_unact = nv - nu;
    Ju.resize(force_width, n_unact);

    if constexpr (WithForces)
    {
        uint offset = 0;
        if constexpr (FloatingBase)
        {
            Ju.leftCols<6>() = Jf_full.leftCols<6>();
            offset           = 6;
        }

        for (uint i = 0; i < unactuated_joints.size(); ++i)
        {
            Ju.col(offset + i) = Jf_full.col(offset + unactuated_joints[i]);
        }
    }

    dtau_dq_unact.resize(n_unact, nv);
    dtau_dv_unact.resize(n_unact, nv);

    uint offset = 0;
    if constexpr (FloatingBase)
    {
        dtau_dq_unact.topRows<6>() = dtau_dq.topRows<6>();
        dtau_dv_unact.topRows<6>() = dtau_dv.topRows<6>();
        offset                     = 6;
    }

    for (uint i = 0; i < unactuated_joints.size(); ++i)
    {
        dtau_dq_unact.row(offset + i) =
          dtau_dq.row(offset + unactuated_joints[i]);
        dtau_dv_unact.row(offset + i) =
          dtau_dv.row(offset + unactuated_joints[i]);
    }

    da_dq_reordered  = MatX::Zero(nv, nv);
    da_dv_reordered  = MatX::Zero(nv, nv);
    da_daj_reordered = MatX::Zero(nv, nu);

    // Solving into the blocks and negating them afterwards is exact, and keeps
    // the solves from needing temporaries
    auto da_dq_unact  = da_dq_reordered.topLeftCorner(n_unact, nv);
    auto da_dv_unact  = da_dv_reordered.topLeftCorner(n_unact, nv);
    auto da_daj_unact = da_daj_reordered.topRows(n_unact);
    da_dq_unact       = Muu_ldlt.solve(dtau_dq_unact);
    da_dv_unact       = Muu_ldlt.solve(dtau_dv_unact);
    da_dq_unact       = -da_dq_unact;
    da_dv_unact       = -da_dv_unact;
    // Eigen's solve dereferences the data of an empty right-hand side, which
    // models without actuated joints would pass
    if (nu > 0)
    {
        da_daj_unact = Muu_ldlt.solve(Muj);
        da_daj_unact = -da_daj_unact;
        da_daj_reordered.bottomRows(nu).setIdentity();
    }

    if constexpr (WithForces)
    {
        da_df_reordered.setZero(nv, force_width);

        da_df_reordered.topRows(n_unact) = Muu_ldlt.solve(Ju.transpose());
    }

    da_dq.setZero(nv, nv);
    da_dv.setZero(nv, nv);
    da_daj.setZero(nv, nu);

    if constexpr (WithForces)
    {
        da_df.setZero(nv, force_width);
    }

    if constexpr (FloatingBase)
    {
        da_dq.topRows<6>()  = da_dq_reordered.topRows<6>();
        da_dv.topRows<6>()  = da_dv_reordered.topRows<6>();
        da_daj.topRows<6>() = da_daj_reordered.topRows<6>();

        if constexpr (WithForces)
        {
            da_df.topRows<6>() = da_df_reordered.topRows<6>();
        }
    }

    for (uint i = 0; i < unactuated_joints.size(); ++i)
    {
        da_dq.row(offset + unactuated_joints[i]) =
          da_dq_reordered.row(offset + i);
        da_dv.row(offset + unactuated_joints[i]) =
          da_dv_reordered.row(offset + i);
        da_daj.row(offset + unactuated_joints[i]) =
          da_daj_reordered.row(offset + i);

        if constexpr (WithForces)
        {
            da_df.row(offset + unactuated_joints[i]) =
              da_df_reordered.row(offset + i);
        }
    }

    dtau_daj.resize(nv, nu);

    for (uint i = 0; i < actuated_joints.size(); ++i)
    {
        da_dq.row(offset + actuated_joints[i]) =
          da_dq_reordered.row(n_unact + i);
        da_dv.row(offset + actuated_joints[i]) =
          da_dv_reordered.row(n_unact + i);
        da_daj.row(offset + actuated_joints[i]) =
          da_daj_reordered.row(n_unact + i);

        if constexpr (WithForces)
        {
            da_df.row(offset + actuated_joints[i]) =
              da_df_reordered.row(n_unact + i);
        }

        dtau_daj.col(i) = dtau_da.col(offset + actuated_joints[i]);
    }
}

template<bool FloatingBase, bool WithForces>
void Model::_getActuatedTorqueVectorReducedDerivatives(
  ConstVecXRef x, ConstVecXRef u, const StageForces &stage_forces,
  MatX &dtau_dx, MatX &dtau_du) const
{
    const uint force_width = stage_forces.width();

    DynamicsCache &cache = _dynamicsCache(x, u, stage_forces);
    _ensureAccelerationDerivatives<FloatingBase,
                                   WithForces,
                                   SolverMode::ReducedInverseDynamics>(cache);

    const MatX &Jf_full = cache.Jf;
    const MatX &dtau_dq = cache.dtau_dq;
    const MatX &dtau_dv = cache.dtau_dv;
    const MatX &dtau_da = cache.dtau_da;
    const MatX &da_dq   = cache.da_dq;
    const MatX &da_dv   = cache.da_dv;
    const MatX &da_daj  = cache.da_daj;

    MatX dX_full(_dims.nv, 2 * _dims.nv);
    MatX dU_full(_dims.nv, _dims.nu + force_width);

    dX_full.leftCols(_dims.nv)  = dtau_dq + dtau_da * da_dq;
    dX_full.rightCols(_dims.nv) = dtau_dv + dtau_da * da_dv;
    dU_full.leftCols(_dims.nu)  = dtau_da * da_daj;

    if constexpr (WithForces)
    {
        const MatX &da_df = cache.da_df;

        dU_full.rightCols(force_width) = -Jf_full.transpose() + dtau_da * da_df;
    }

    uint offset = FloatingBase ? 6 : 0;

    dtau_dx.resize(_dims.nu, 2 * _dims.nv);
    dtau_du.resize(_dims.nu, u.size());

    for (uint i = 0; i < _dims.nu; ++i)
    {
        uint true_i    = offset + _actuated_joints[i];
        dtau_dx.row(i) = dX_full.row(true_i);
        dtau_du.row(i) = dU_full.row(true_i);
    }
}

template<bool FloatingBase, bool WithForces, SolverMode SM>
void Model::_getFullAccelerationVectorDerivatives(
  ConstVecXRef x, ConstVecXRef u, const StageForces &stage_forces, MatX &da_dx,
  MatX &da_du) const
{
    if constexpr (SM == SolverMode::ForwardDynamics)
    {
        DynamicsCache &cache = _dynamicsCache(x, u, stage_forces);
        _ensureAccelerationDerivatives<FloatingBase, WithForces, SM>(cache);

        da_dx.leftCols(_dims.nv)  = cache.ddq_dq;
        da_dx.rightCols(_dims.nv) = cache.ddq_dv;

        const uint offset = FloatingBase ? 6 : 0;
        for (uint i = 0; i < _dims.nu; ++i)
        {
            da_du.col(i) = cache.Minv.col(offset + _actuated_joints[i]);
        }

        if constexpr (WithForces)
        {
            da_du.rightCols(cache.Jf.rows()).noalias() =
              cache.Minv * cache.Jf.transpose();
        }
    }
    else if constexpr (SM == SolverMode::InverseDynamics)
    {
        // The acceleration is the non-force part of the controls
        da_dx.setZero();
        da_du.setZero();
        da_du.leftCols(_dims.nv).diagonal().setOnes();
    }
    else if constexpr (SM == SolverMode::ReducedInverseDynamics)
    {
        DynamicsCache &cache = _dynamicsCache(x, u, stage_forces);
        _ensureAccelerationDerivatives<FloatingBase, WithForces, SM>(cache);

        da_dx.leftCols(_dims.nv)  = cache.da_dq;
        da_dx.rightCols(_dims.nv) = cache.da_dv;
        da_du.leftCols(_dims.nu)  = cache.da_daj;

        if constexpr (WithForces)
        {
            da_du.rightCols(cache.da_df.cols()) = cache.da_df;
        }
    }
}
}
}
