#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/eigen/dense.h>

#include <iostream>

#include "types.hpp"

namespace ssqp
{
namespace python
{
namespace nb = nanobind;

using namespace solvers;
using namespace model;

void bind_FlatVec(nb::module_ &m)
{
    nb::class_<FlatVec>(m, "FlatVec", "Flattened vector of all stage data.")
      .def(
        "stage",
        [](FlatVec &self, const uint k) -> Eigen::Ref<VecX>
        { return self.stage(k); },
        nb::rv_policy::reference_internal,
        nb::arg("k"),
        "Return the vector for a given stage, as a view that writes to it.")
      .def("stages", &FlatVec::stages, "Return the total number of stages.")
      .def(
        "print",
        [](const FlatVec &self) { std::cout << self; },
        "Output the flattened vector to the terminal.")
      .def(
        "toarray",
        [](const FlatVec &self)
        {
            std::vector<VecX> vec(self.stages());

            for (uint k = 0; k < self.stages(); ++k)
            {
                vec[k] = self.stage(k);
            }

            return vec;
        },
        "Return the flattened vector as a list of arrays.");
}
}
}
