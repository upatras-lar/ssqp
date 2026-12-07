#include "model/stagewise/StageCost.hpp"

namespace ssqp
{
namespace model
{
namespace stagewise
{
uint StageCost::TOTAL = 0;

StageCost::StageCost() : Function("Cost" + std::to_string(StageCost::TOTAL++))
{
}

StageCost::StageCost(const std::string &name)
  : Function(name.empty() ? "Cost" + std::to_string(StageCost::TOTAL++) : name)
{
}

void StageCost::set_enabled(const bool enabled)
{
    _enabled = enabled;
}

bool StageCost::enabled() const
{
    return _enabled;
}

void StageCost::set_stage_forces(
  const std::vector<std::shared_ptr<Force>> &forces,
  const std::vector<std::shared_ptr<Force>> &wrenches)
{
}

std::shared_ptr<StageCost> StageCost::clone() const
{
    throw std::runtime_error("Cost " + _names[0] + " cannot be cloned");
}

void StageCost::add_gradient(ConstVecXRef x, ConstVecXRef u, VecXRef dx,
                             VecXRef du) const
{
    gradient(x, u, _add_scratch_dx, _add_scratch_du);
    dx += _add_scratch_dx;
    du += _add_scratch_du;
}

void StageCost::add_hessian_xx(ConstVecXRef x, ConstVecXRef u,
                               MatXRef Hxx) const
{
    hessian_xx(x, u, _add_scratch_xx);
    Hxx += _add_scratch_xx;
}

void StageCost::add_hessian_xu(ConstVecXRef x, ConstVecXRef u,
                               MatXRef Hxu) const
{
    hessian_xu(x, u, _add_scratch_xu);
    Hxu += _add_scratch_xu;
}

void StageCost::add_hessian_uu(ConstVecXRef x, ConstVecXRef u,
                               MatXRef Huu) const
{
    hessian_uu(x, u, _add_scratch_uu);
    Huu += _add_scratch_uu;
}

uint StageCost::parameter_size() const
{
    return 0;
}

uint StageCost::parameter_diff_size() const
{
    return parameter_size();
}

void StageCost::parameters(VecX &out) const
{
    out.resize(0);
}

void StageCost::update_parameters(ConstVecXRef theta) {}

void StageCost::parameter_right_plus(ConstVecXRef theta, ConstVecXRef dtheta,
                                     VecX &out) const
{
    out = theta + dtheta;
}

void StageCost::add_parameter_gradient(ConstVecXRef x, ConstVecXRef u,
                                       const double step, VecXRef out)
{
    parameters(_param_scratch_theta);
    _param_scratch_step.setZero(parameter_diff_size());

    for (uint i = 0; i < _param_scratch_step.size(); ++i)
    {
        // Cost at theta plus the step, minus that at theta minus the step
        double difference = 0.0;
        for (const double sign : { 1.0, -1.0 })
        {
            _param_scratch_step[i] = sign * step;
            parameter_right_plus(_param_scratch_theta,
                                 _param_scratch_step,
                                 _param_scratch_perturbed);
            update_parameters(_param_scratch_perturbed);

            evaluate_into(x, u, _param_scratch_value);

            difference += sign * _param_scratch_value[0];
        }
        _param_scratch_step[i] = 0.0;

        out[i] += difference / (2.0 * step);
    }

    update_parameters(_param_scratch_theta);
}

void StageCost::add_parameter_gradient_product(ConstVecXRef x, ConstVecXRef u,
                                               ConstVecXRef s_x,
                                               ConstVecXRef s_u,
                                               const double step, VecXRef out)
{
    parameters(_param_scratch_theta);
    _param_scratch_step.setZero(parameter_diff_size());

    // The gradient buffers only grow, so that stages of different sizes, like
    // the terminal one, share them
    if (_param_scratch_dx.size() < s_x.size())
    {
        _param_scratch_dx.resize(s_x.size());
    }
    if (_param_scratch_du.size() < s_u.size())
    {
        _param_scratch_du.resize(s_u.size());
    }
    auto dx = _param_scratch_dx.head(s_x.size());
    auto du = _param_scratch_du.head(s_u.size());

    for (uint i = 0; i < _param_scratch_step.size(); ++i)
    {
        // Gradient along s at theta plus the step, minus that at theta minus
        // the step
        double difference = 0.0;
        for (const double sign : { 1.0, -1.0 })
        {
            _param_scratch_step[i] = sign * step;
            parameter_right_plus(_param_scratch_theta,
                                 _param_scratch_step,
                                 _param_scratch_perturbed);
            update_parameters(_param_scratch_perturbed);

            dx.setZero();
            du.setZero();
            add_gradient(x, u, dx, du);

            difference += sign * (s_x.dot(dx) + s_u.dot(du));
        }
        _param_scratch_step[i] = 0.0;

        out[i] += difference / (2.0 * step);
    }

    update_parameters(_param_scratch_theta);
}
}
}
}