#include <nanobind/nanobind.h>

namespace ssqp
{
namespace python
{
namespace nb = nanobind;

void bind_ssqp_sensitivity(nb::module_ &);
void bind_loss(nb::module_ &);

void bind_sensitivity(nb::module_ &m)
{
    bind_ssqp_sensitivity(m);
    bind_loss(m);
}
}
}
