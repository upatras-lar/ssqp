// Distances to the nearest terrain edge on a grid, looked up the way
// go2_joystick.py's _edgeDistance does, so that the C++ controller does not
// call back into Python for them

#pragma once

#include <cmath>
#include <limits>

#include <Eigen/Dense>

namespace ssqp
{
namespace python
{
namespace go2
{

using Grid =
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

class EdgeGrid
{
  public:
    explicit EdgeGrid(const double resolution) : resolution(resolution) {}

    // Takes the edge distances of a map whose first cell is centred at
    // (x0, y0)
    void set(const Grid &edges_in, const double x0_in, const double y0_in)
    {
        edges  = edges_in;
        x0     = x0_in;
        y0     = y0_in;
        active = true;
    }

    // Leaves out the edges, as while the terrain is taken to be flat
    void clear()
    {
        active = false;
    }

    // Distance from (x, y) to the nearest edge, infinite with no edges or
    // outside of the grid
    double at(const double x, const double y) const
    {
        const double inf = std::numeric_limits<double>::infinity();
        if (!active)
        {
            return inf;
        }
        // Python's round, to the nearest cell with ties to even
        const double i = std::nearbyint((x - x0) / resolution);
        const double j = std::nearbyint((y - y0) / resolution);
        if (!(i >= 0 && i < edges.rows() && j >= 0 && j < edges.cols()))
        {
            return inf;
        }
        return edges(static_cast<Eigen::Index>(i),
                     static_cast<Eigen::Index>(j));
    }

  private:
    double resolution;
    Grid   edges;
    double x0 = 0.0, y0 = 0.0;
    bool   active = false;
};

}
}
}
