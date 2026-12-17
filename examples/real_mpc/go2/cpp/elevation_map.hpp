// The elevation map of examples/real_mpc/go2/elevation_map.py (PoseHistory,
// ElevationMap, Mapper and the grid processing lidar_map.py does), in C++. It
// follows the Python code step by step, with the same names where it can, and
// takes its constants from that module

#pragma once

#include <array>
#include <optional>
#include <vector>

#include <nanobind/nanobind.h>

#include "types.hpp"

#include "edge_grid.hpp"

namespace ssqp
{
namespace python
{
namespace nb = nanobind;

namespace go2
{

using BoolGrid =
  Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Points = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
// Pose history records, one per row
using Records = Grid;

// Constants of elevation_map, read from the module
struct MapParams
{
    double                MAP_RESOLUTION;
    int                   MAP_CELLS;
    Vec3                  LIDAR_POS;
    Mat3                  LIDAR_ROT;
    double                RANGE_STD, ANGLE_STD, DRIFT_STD, TOP_LAYER;
    double                OUTLIER_SIGMAS;
    int                   JUMP_POINTS, LOWER_SWEEPS;
    double                ANCHOR_STD;
    int                   ANCHOR_CELLS;
    double                FEET_ANCHOR_MIN, FEET_ANCHOR_MAX;
    int                   FEET_ANCHOR_CELLS;
    double                FEET_ANCHOR_SPREAD;
    double                FOOT_RADIUS, FOOT_TOLERANCE, FOOT_PIN_REACH;
    double                JUMP_SETTLE, DESPECKLE_HEIGHT;
    int                   SMOOTH_CELLS;
    double                SMOOTH_STD, SMOOTH_HEIGHT_STD;
    double                EDGE_HEIGHT, EDGE_RANGE;
    std::array<Vec3, 4>   HIP_POS;
    std::array<double, 4> THIGH_OFFSET;
    double                THIGH_LENGTH, CALF_LENGTH;
    Vec3                  BODY_BOX;
    double                THIGH_RADIUS, CALF_RADIUS;
    double                FEET_CLEAR_RADIUS, FEET_CLEAR_HEIGHT;
    double                SWING_CLEAR_RADIUS;

    explicit MapParams(nb::handle em);
};

// Thigh, knee and foot centre of each leg in the base frame, from 12 joint
// angles in ssqp order
using LegPoints = std::array<std::array<Vec3, 3>, 4>;

class PoseHistory
{
  public:
    static constexpr int FIELDS = 1 + 3 + 4 + 12 + 4 + 1;

    explicit PoseHistory(const int capacity);

    void add_rows(const Records &rows);

    // Records from number since on, oldest first
    Records rows(const long since = 0) const;

    // Poses, rotations and joints at the given times, interpolated. Returns
    // false when the history does not cover them
    bool sample(
      const VecX &times, Points &pos, std::vector<Mat3> &R,
      Eigen::Matrix<double, Eigen::Dynamic, 12, Eigen::RowMajor> &joints) const;

    long count = 0;

  private:
    Records data;
};

class ElevationMap
{
  public:
    explicit ElevationMap(const MapParams &P);

    void recenter(const double x, const double y);

    void age(const double t);

    // Fuses world points with the given height variances, anchored to the
    // bottoms of the given planted feet when it can be. Returns the height
    // the points were moved by to match the map
    double add_points(const Points &points, const VecX &var,
                      const Points &feet);

    // Clears the cells under the given world points that are above them
    void clear_above(const Points &points);

    // Heights and variances in window order, and the first cell's centre
    void grid(Grid &height_out, Grid &var_out, double &x0, double &y0) const;

  private:
    // The slot of the cell a world point is in, and whether it is in the
    // window
    bool slot(const double x, const double y, long &si, long &sj) const;

    // Forgets a cell, by its flat slot index
    void clear(const long cell);

    // Fuses one height per cell, measured by the given number of points
    void update(const long cell, const double z, const double var_z,
                const int points);

    // Fuses one height per cell into the plain average
    void average(const long cell, const double z, const double var_z);

    const MapParams &P;
    const long       n;
    Grid             height, var, mean, mean_var;
    Eigen::Matrix<int, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> lower;
    std::vector<long>     slot_x, slot_y;
    std::array<long, 2>   origin { 0, 0 };
    std::optional<double> last_t;

    // Per sweep scratch, by flat slot index
    std::vector<double> top, sum_w, sum_wz;
    std::vector<int>    point_count;
    std::vector<long>   flat, cells;
    std::vector<double> offsets, anchored;
};

class Mapper
{
  public:
    Mapper(const MapParams &P, PoseHistory &history);

    // Fuses one sweep of sensor frame points with their absolute times.
    // Returns the world points it used, or nothing while the pose history
    // does not cover the sweep or the sweep is left out
    std::optional<Points> add_sweep(const Points &points, const VecX &times);

    const MapParams &P;
    PoseHistory     &history;
    ElevationMap     map;
    long             feet_since = 0;
    // Bottoms of the feet on the ground since the last sweep, as world points
    Points stance_bottoms;
};

// The grid processing of lidar_map.py, on grids in window order

// Fills unknown (nan) cells from their known neighbours, taking the highest
Grid fill_holes(const Grid &height, const double fill);

// Replaces the outlying cells of a height grid without holes
Grid despeckle(const MapParams &P, const Grid &height);

// Edge preserving (bilateral) smoothing of a height grid without holes
Grid smooth(const MapParams &P, const Grid &height);

// Sets the cells within FOOT_PIN_REACH of each foot to its bottom
Grid pin_to_feet(const MapParams &P, const Grid &height, const Points &bottoms,
                 const double x0, const double y0);

// Mask of the unknown cells of larger unknown areas
BoolGrid unseen(const Grid &height);

// Distance from each cell's centre to the nearest edge cell's centre
Grid edge_distance(const MapParams &P, const Grid &height,
                   const BoolGrid &unseen_cells);

}
}
}
