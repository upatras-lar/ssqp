#include "elevation_map.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <nanobind/eigen/dense.h>

#include "python_semantics.hpp"

namespace ssqp
{
namespace python
{
namespace go2
{

namespace
{

constexpr double NAN_ = std::numeric_limits<double>::quiet_NaN();
constexpr double INF_ = std::numeric_limits<double>::infinity();

// Python's modulo of integers, which takes the sign of the divisor
long floormod(const long a, const long b)
{
    const long m = a % b;
    return (m != 0 && ((m < 0) != (b < 0))) ? m + b : m;
}

// Rotation matrix of a quaternion (w, x, y, z)
Mat3 quat_to_rotation(const double *q)
{
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    Mat3         R;
    R << 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
      2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
      2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y);
    return R;
}

LegPoints leg_points(const MapParams &P, const double *q)
{
    LegPoints legs;
    for (int l = 0; l < 4; ++l)
    {
        const double a = q[3 * l], t = q[3 * l + 1], c = q[3 * l + 2];
        const double ca = std::cos(a), sa = std::sin(a);

        // Rotates (x, y, z) vectors from the thigh frame about the hip x axis
        auto leg_frame = [&](const double x, const double y, const double z)
        { return Vec3(x, ca * y - sa * z, sa * y + ca * z); };

        const Vec3 thigh =
          P.HIP_POS[l] + leg_frame(0.0, 0.0 + P.THIGH_OFFSET[l], 0.0);
        const Vec3 knee = thigh + leg_frame(-P.THIGH_LENGTH * std::sin(t),
                                            0.0,
                                            -P.THIGH_LENGTH * std::cos(t));
        const Vec3 foot = knee + leg_frame(-P.CALF_LENGTH * std::sin(t + c),
                                           0.0,
                                           -P.CALF_LENGTH * std::cos(t + c));
        legs[l]         = { thigh, knee, foot };
    }
    return legs;
}

double dot3(const Vec3 &a, const Vec3 &b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

double norm3(const Vec3 &v)
{
    return std::sqrt(dot3(v, v));
}

// R v, summed in index order
Vec3 rotate(const Mat3 &R, const Vec3 &v)
{
    return Vec3(R(0, 0) * v[0] + R(0, 1) * v[1] + R(0, 2) * v[2],
                R(1, 0) * v[0] + R(1, 1) * v[1] + R(1, 2) * v[2],
                R(2, 0) * v[0] + R(2, 1) * v[1] + R(2, 2) * v[2]);
}

// Distance from point p to the segment from a to b
double segment_distance(const Vec3 &p, const Vec3 &a, const Vec3 &b)
{
    const Vec3   ab = b - a;
    const Vec3   pa = p - a;
    const double s  = std::clamp(dot3(pa, ab) / dot3(ab, ab), 0.0, 1.0);
    return norm3(pa - s * ab);
}

// A grid with a border of one cell around it, which repeats its edge cells
Grid pad_edge(const Grid &grid)
{
    const long n0 = grid.rows(), n1 = grid.cols();
    Grid       padded(n0 + 2, n1 + 2);
    padded.block(1, 1, n0, n1)        = grid;
    padded.row(0).segment(1, n1)      = grid.row(0);
    padded.row(n0 + 1).segment(1, n1) = grid.row(n0 - 1);
    padded.col(0)                     = padded.col(1);
    padded.col(n1 + 1)                = padded.col(n1);
    return padded;
}

// A mask with a border of one cell of the given value around it
BoolGrid pad_constant(const BoolGrid &mask, const bool value)
{
    BoolGrid padded =
      BoolGrid::Constant(mask.rows() + 2, mask.cols() + 2, value);
    padded.block(1, 1, mask.rows(), mask.cols()) = mask;
    return padded;
}

}

MapParams::MapParams(nb::handle em)
{
    auto f = [&](const char *name) { return nb::cast<double>(em.attr(name)); };
    auto i = [&](const char *name) { return nb::cast<int>(em.attr(name)); };
    auto v = [&](const char *name)
    {
        return nb::cast<VecX>(
          nb::module_::import_("numpy").attr("ravel")(em.attr(name)));
    };

    MAP_RESOLUTION = f("MAP_RESOLUTION");
    MAP_CELLS      = i("MAP_CELLS");
    LIDAR_POS      = v("LIDAR_POS");
    const VecX rot = v("LIDAR_ROT");
    LIDAR_ROT = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
      rot.data());
    RANGE_STD          = f("RANGE_STD");
    ANGLE_STD          = f("ANGLE_STD");
    DRIFT_STD          = f("DRIFT_STD");
    TOP_LAYER          = f("TOP_LAYER");
    OUTLIER_SIGMAS     = f("OUTLIER_SIGMAS");
    JUMP_POINTS        = i("JUMP_POINTS");
    LOWER_SWEEPS       = i("LOWER_SWEEPS");
    ANCHOR_STD         = f("ANCHOR_STD");
    ANCHOR_CELLS       = i("ANCHOR_CELLS");
    FEET_ANCHOR_MIN    = f("FEET_ANCHOR_MIN");
    FEET_ANCHOR_MAX    = f("FEET_ANCHOR_MAX");
    FEET_ANCHOR_CELLS  = i("FEET_ANCHOR_CELLS");
    FEET_ANCHOR_SPREAD = f("FEET_ANCHOR_SPREAD");
    FOOT_RADIUS        = f("FOOT_RADIUS");
    FOOT_TOLERANCE     = f("FOOT_TOLERANCE");
    FOOT_PIN_REACH     = f("FOOT_PIN_REACH");
    JUMP_SETTLE        = f("JUMP_SETTLE");
    DESPECKLE_HEIGHT   = f("DESPECKLE_HEIGHT");
    SMOOTH_CELLS       = i("SMOOTH_CELLS");
    SMOOTH_STD         = f("SMOOTH_STD");
    SMOOTH_HEIGHT_STD  = f("SMOOTH_HEIGHT_STD");
    EDGE_HEIGHT        = f("EDGE_HEIGHT");
    EDGE_RANGE         = f("EDGE_RANGE");
    const VecX hips    = v("HIP_POS");
    const VecX offsets = v("THIGH_OFFSET");
    for (int l = 0; l < 4; ++l)
    {
        HIP_POS[l]      = hips.segment<3>(3 * l);
        THIGH_OFFSET[l] = offsets[l];
    }
    THIGH_LENGTH       = f("THIGH_LENGTH");
    CALF_LENGTH        = f("CALF_LENGTH");
    BODY_BOX           = v("BODY_BOX");
    THIGH_RADIUS       = f("THIGH_RADIUS");
    CALF_RADIUS        = f("CALF_RADIUS");
    FEET_CLEAR_RADIUS  = f("FEET_CLEAR_RADIUS");
    FEET_CLEAR_HEIGHT  = f("FEET_CLEAR_HEIGHT");
    SWING_CLEAR_RADIUS = f("SWING_CLEAR_RADIUS");

    const int fields = nb::cast<int>(em.attr("PoseHistory").attr("FIELDS"));
    if (fields != PoseHistory::FIELDS)
    {
        throw std::runtime_error("elevation_map.PoseHistory.FIELDS changed");
    }
}

PoseHistory::PoseHistory(const int capacity) : data(capacity, FIELDS)
{
    data.setZero();
}

void PoseHistory::add_rows(const Records &rows)
{
    for (Eigen::Index r = 0; r < rows.rows(); ++r)
    {
        data.row(count % data.rows()) = rows.row(r);
        ++count;
    }
}

Records PoseHistory::rows(const long since) const
{
    const long n     = data.rows();
    const long first = std::max(since, count - n);
    Records    out(std::max(count - first, 0L), FIELDS);
    for (long k = first; k < count; ++k)
    {
        out.row(k - first) = data.row(k % n);
    }
    return out;
}

bool PoseHistory::sample(
  const VecX &times, Points &pos, std::vector<Mat3> &R,
  Eigen::Matrix<double, Eigen::Dynamic, 12, Eigen::RowMajor> &joints) const
{
    const Records rows_ = rows();
    const long    n     = rows_.rows();
    if (n < 2 || times.minCoeff() < rows_(0, 0) ||
        times.maxCoeff() > rows_(n - 1, 0))
    {
        return false;
    }
    const VecX t = rows_.col(0);

    const long m = times.size();
    pos.resize(m, 3);
    R.resize(m);
    joints.resize(m, 12);
    for (long p = 0; p < m; ++p)
    {
        const long found =
          std::lower_bound(t.data(), t.data() + n, times[p]) - t.data();
        const long   i = std::clamp(found - 1, 0L, n - 2);
        const double s =
          std::clamp((times[p] - t[i]) / std::max(t[i + 1] - t[i], 1e-9),
                     0.0,
                     1.0);
        const auto a = rows_.row(i);
        const auto b = rows_.row(i + 1);

        // Quaternions on the same side, then normalized linear interpolation
        Vec4         qb = b.segment<4>(4);
        const double dot =
          a[4] * qb[0] + a[5] * qb[1] + a[6] * qb[2] + a[7] * qb[3];
        if (dot < 0)
        {
            qb = -qb;
        }
        Vec4 q;
        for (int k = 0; k < 4; ++k)
        {
            q[k] = (1 - s) * a[4 + k] + s * qb[k];
        }
        q /= std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        for (int k = 0; k < 3; ++k)
        {
            pos(p, k) = (1 - s) * a[1 + k] + s * b[1 + k];
        }
        for (int k = 0; k < 12; ++k)
        {
            joints(p, k) = (1 - s) * a[8 + k] + s * b[8 + k];
        }
        R[p] = quat_to_rotation(q.data());
    }
    return true;
}

ElevationMap::ElevationMap(const MapParams &P)
  : P(P)
  , n(P.MAP_CELLS)
  , height(Grid::Constant(n, n, NAN_))
  , var(Grid::Constant(n, n, INF_))
  , mean(Grid::Constant(n, n, NAN_))
  , mean_var(Grid::Constant(n, n, INF_))
  , lower(decltype(lower)::Zero(n, n))
  , slot_x(n)
  , slot_y(n)
  , top(n * n, -INF_)
  , sum_w(n * n, 0.0)
  , sum_wz(n * n, 0.0)
  , point_count(n * n, 0)
{
    for (long k = 0; k < n; ++k)
    {
        slot_x[k] = slot_y[k] = k;
    }
}

void ElevationMap::recenter(const double x, const double y)
{
    origin[0] = static_cast<long>(std::floor(x / P.MAP_RESOLUTION)) - n / 2;
    origin[1] = static_cast<long>(std::floor(y / P.MAP_RESOLUTION)) - n / 2;
    for (int axis = 0; axis < 2; ++axis)
    {
        std::vector<long> &slots = axis == 0 ? slot_x : slot_y;
        const long         o     = origin[axis];
        for (long k = 0; k < n; ++k)
        {
            const long wanted = o + floormod(k - o, n);
            if (slots[k] != wanted)
            {
                for (long other = 0; other < n; ++other)
                {
                    clear(axis == 0 ? k * n + other : other * n + k);
                }
                slots[k] = wanted;
            }
        }
    }
}

void ElevationMap::age(const double t)
{
    if (last_t)
    {
        const double growth =
          std::pow(P.DRIFT_STD, 2) * std::max(t - *last_t, 0.0);
        var.array()      += growth;
        mean_var.array() += growth;
    }
    last_t = t;
}

void ElevationMap::clear(const long cell)
{
    height.data()[cell]   = NAN_;
    var.data()[cell]      = INF_;
    mean.data()[cell]     = NAN_;
    mean_var.data()[cell] = INF_;
    lower.data()[cell]    = 0;
}

bool ElevationMap::slot(const double x, const double y, long &si,
                        long &sj) const
{
    const long cx = static_cast<long>(std::floor(x / P.MAP_RESOLUTION));
    const long cy = static_cast<long>(std::floor(y / P.MAP_RESOLUTION));
    si            = floormod(cx, n);
    sj            = floormod(cy, n);
    return cx >= origin[0] && cx < origin[0] + n && cy >= origin[1] &&
           cy < origin[1] + n;
}

double ElevationMap::add_points(const Points &points, const VecX &var_in,
                                const Points &feet)
{
    // Slots of the points inside the window, by point
    flat.clear();
    std::vector<long> inside;
    for (long p = 0; p < points.rows(); ++p)
    {
        long si, sj;
        if (slot(points(p, 0), points(p, 1), si, sj))
        {
            flat.push_back(si * n + sj);
            inside.push_back(p);
        }
    }
    if (inside.empty())
    {
        return 0.0;
    }

    // Each cell's points within TOP_LAYER of its highest one, weighted by
    // their inverse variances
    for (size_t k = 0; k < inside.size(); ++k)
    {
        top[flat[k]] = std::max(top[flat[k]], points(inside[k], 2));
    }
    for (size_t k = 0; k < inside.size(); ++k)
    {
        const double z = points(inside[k], 2);
        if (z >= top[flat[k]] - P.TOP_LAYER)
        {
            const double w        = 1.0 / var_in[inside[k]];
            sum_w[flat[k]]       += w;
            sum_wz[flat[k]]      += w * z;
            point_count[flat[k]] += 1;
        }
    }
    cells.clear();
    for (const long f : flat)
    {
        if (sum_w[f] != 0)
        {
            cells.push_back(f);
        }
    }
    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
    std::vector<double> z(cells.size());
    for (size_t c = 0; c < cells.size(); ++c)
    {
        z[c] = sum_wz[cells[c]] / sum_w[cells[c]];
    }

    // Offsets to the bottoms of the planted feet, of the cells in a ring
    // around each. Slot differences wrap around the ring
    offsets.clear();
    for (Eigen::Index f = 0; f < feet.rows(); ++f)
    {
        long fi, fj;
        slot(feet(f, 0), feet(f, 1), fi, fj);
        for (size_t c = 0; c < cells.size(); ++c)
        {
            const long   di = floormod(cells[c] / n - fi + n / 2, n) - n / 2;
            const long   dj = floormod(cells[c] % n - fj + n / 2, n) - n / 2;
            const double d =
              std::sqrt(double(di * di) + double(dj * dj)) * P.MAP_RESOLUTION;
            if (d > P.FEET_ANCHOR_MIN && d < P.FEET_ANCHOR_MAX)
            {
                offsets.push_back(feet(f, 2) - z[c]);
            }
        }
    }
    anchored.clear();
    for (size_t c = 0; c < cells.size(); ++c)
    {
        if (mean_var.data()[cells[c]] < std::pow(P.ANCHOR_STD, 2))
        {
            anchored.push_back(mean.data()[cells[c]] - z[c]);
        }
    }
    double shift = 0.0;
    std::sort(offsets.begin(), offsets.end());
    if (static_cast<int>(offsets.size()) >= P.FEET_ANCHOR_CELLS &&
        percentile(offsets, 75) - percentile(offsets, 25) <
          P.FEET_ANCHOR_SPREAD)
    {
        shift = median(offsets);
    }
    else if (static_cast<int>(anchored.size()) >= P.ANCHOR_CELLS)
    {
        std::sort(anchored.begin(), anchored.end());
        shift = median(anchored);
    }

    for (size_t c = 0; c < cells.size(); ++c)
    {
        const long cell = cells[c];
        update(cell, z[c] + shift, 1.0 / sum_w[cell], point_count[cell]);
        average(cell, z[c] + shift, 1.0 / sum_w[cell]);
    }

    for (const long f : flat)
    {
        top[f]         = -INF_;
        sum_w[f]       = 0.0;
        sum_wz[f]      = 0.0;
        point_count[f] = 0;
    }
    return shift;
}

void ElevationMap::clear_above(const Points &points)
{
    for (Eigen::Index p = 0; p < points.rows(); ++p)
    {
        long si, sj;
        if (slot(points(p, 0), points(p, 1), si, sj) &&
            height.data()[si * n + sj] > points(p, 2))
        {
            clear(si * n + sj);
        }
    }
}

void ElevationMap::update(const long cell, const double z, const double var_z,
                          const int points)
{
    double      &h       = height.data()[cell];
    double      &v       = var.data()[cell];
    int         &lo      = lower.data()[cell];
    const double old     = h;
    const double old_var = v;
    const bool   is_new  = std::isnan(old);
    const double diff    = z - old;
    const double sigma   = std::sqrt(old_var + var_z);
    const bool   above   = !is_new && diff > P.OUTLIER_SIGMAS * sigma;
    const bool   below   = !is_new && diff < -P.OUTLIER_SIGMAS * sigma;
    if (below)
    {
        lo += 1;
    }
    const bool replace = is_new || (above && points >= P.JUMP_POINTS) ||
                         (below && lo >= P.LOWER_SWEEPS);
    const bool fuse = !is_new && !above && !below;
    if (replace || fuse)
    {
        lo = 0;
    }
    if (fuse)
    {
        const double k = old_var / (old_var + var_z);
        h              = old + k * diff;
        v              = (1 - k) * old_var;
    }
    if (replace)
    {
        h = z;
        v = var_z;
    }
}

void ElevationMap::average(const long cell, const double z, const double var_z)
{
    double      &h       = mean.data()[cell];
    double      &v       = mean_var.data()[cell];
    const double old     = h;
    const double old_var = v;
    if (std::isnan(old))
    {
        h = z;
        v = var_z;
        return;
    }
    const double k = old_var / (old_var + var_z);
    h              = old + k * (z - old);
    v              = (1 - k) * old_var;
}

void ElevationMap::grid(Grid &height_out, Grid &var_out, double &x0,
                        double &y0) const
{
    height_out.resize(n, n);
    var_out.resize(n, n);
    for (long i = 0; i < n; ++i)
    {
        const long r = floormod(origin[0] + i, n);
        for (long j = 0; j < n; ++j)
        {
            const long c     = floormod(origin[1] + j, n);
            height_out(i, j) = height(r, c);
            var_out(i, j)    = var(r, c);
        }
    }
    x0 = (origin[0] + 0.5) * P.MAP_RESOLUTION;
    y0 = (origin[1] + 0.5) * P.MAP_RESOLUTION;
}

Mapper::Mapper(const MapParams &P, PoseHistory &history)
  : P(P)
  , history(history)
  , map(P)
  , stance_bottoms(0, 3)
{
}

std::optional<Points> Mapper::add_sweep(const Points &points, const VecX &times)
{
    Points                                                     pos;
    std::vector<Mat3>                                          R;
    Eigen::Matrix<double, Eigen::Dynamic, 12, Eigen::RowMajor> joints;
    if (!history.sample(times, pos, R, joints))
    {
        return std::nullopt;
    }
    const Records rows = history.rows();
    const double  tmin = times.minCoeff(), tmax = times.maxCoeff();
    for (Eigen::Index r = 0; r < rows.rows(); ++r)
    {
        if (rows(r, 0) >= tmin - P.JUMP_SETTLE && rows(r, 0) <= tmax &&
            rows(r, PoseHistory::FIELDS - 1) != 0)
        {
            return std::nullopt;
        }
    }

    // Leave out the points on the robot itself, beside the feet and near a
    // front foot in the air
    const auto        last       = rows.row(rows.rows() - 1);
    const bool        planted[2] = { last[20] > 0.5, last[21] > 0.5 };
    const long        count      = points.rows();
    std::vector<long> kept;
    Points            base(count, 3);
    for (long p = 0; p < count; ++p)
    {
        const Vec3 b =
          rotate(P.LIDAR_ROT, Vec3(points(p, 0), points(p, 1), points(p, 2))) +
          P.LIDAR_POS;
        base.row(p) = b;

        const LegPoints legs = leg_points(P, joints.row(p).data());
        bool            own  = std::abs(b[0]) < P.BODY_BOX[0] &&
                   std::abs(b[1]) < P.BODY_BOX[1] &&
                   std::abs(b[2]) < P.BODY_BOX[2];
        for (int l = 0; l < 4; ++l)
        {
            own =
              own ||
              segment_distance(b, legs[l][0], legs[l][1]) < P.THIGH_RADIUS ||
              segment_distance(b, legs[l][1], legs[l][2]) < P.CALF_RADIUS;
        }
        bool beside = false, near_swing = false;
        for (int l = 0; l < 4; ++l)
        {
            const Vec3   off = rotate(R[p], b - legs[l][2]);
            const double horizontal =
              std::sqrt(off[0] * off[0] + off[1] * off[1]);
            beside = beside || (horizontal < P.FEET_CLEAR_RADIUS &&
                                off[2] > P.FEET_CLEAR_HEIGHT - P.FOOT_RADIUS);
            if (l < 2 && horizontal < P.SWING_CLEAR_RADIUS && !planted[l])
            {
                near_swing = true;
            }
        }
        if (!own && !beside && !near_swing)
        {
            kept.push_back(p);
        }
    }
    if (kept.empty())
    {
        throw std::runtime_error("no points of the sweep are left");
    }

    // World points, and their height variance from the range noise along the
    // ray and the angle noise across it
    const long m = kept.size();
    Points     world(m, 3);
    VecX       var(m);
    for (long k = 0; k < m; ++k)
    {
        const long p           = kept[k];
        const Vec3 b           = base.row(p);
        world.row(k)           = rotate(R[p], b) + Vec3(pos.row(p));
        const Vec3   ray       = rotate(R[p], b - P.LIDAR_POS);
        const double range     = norm3(ray);
        double       vertical  = ray[2] / std::max(range, 1e-6);
        vertical              *= vertical;
        const double across    = P.ANGLE_STD * range;
        var[k]                 = std::pow(P.RANGE_STD, 2) * vertical +
                 across * across * (1 - vertical);
    }

    const long lastp = kept.back();
    map.recenter(pos(lastp, 0), pos(lastp, 1));
    map.age(times[times.size() - 1]);

    // Bottoms of the planted front feet
    const Mat3      R_last    = quat_to_rotation(last.data() + 4);
    const LegPoints legs_last = leg_points(P, last.data() + 8);
    Points          feet(0, 3);
    for (int l = 0; l < 2; ++l)
    {
        if (planted[l])
        {
            const Vec3 foot = rotate(R_last, legs_last[l][2]);
            feet.conservativeResize(feet.rows() + 1, 3);
            feet.row(feet.rows() - 1) = Vec3(foot[0] + last[1] - 0.0,
                                             foot[1] + last[2] - 0.0,
                                             foot[2] + last[3] - P.FOOT_RADIUS);
        }
    }
    const double shift    = map.add_points(world, var, feet);
    world.col(2).array() += shift;

    // The feet since the last sweep bound the ground below them. They move up
    // or down with the sweep, so that they stay in the map's frame
    const Records since = history.rows(feet_since);
    feet_since          = history.count;
    Points above(since.rows() * 4, 3);
    long   stance = 0;
    for (Eigen::Index r = 0; r < since.rows(); ++r)
    {
        stance += (since.row(r).segment<4>(20).array() > 0.5).count();
    }
    stance_bottoms.resize(stance, 3);
    stance = 0;
    for (Eigen::Index r = 0; r < since.rows(); ++r)
    {
        const Mat3      Rr   = quat_to_rotation(since.row(r).data() + 4);
        const LegPoints legs = leg_points(P, since.row(r).data() + 8);
        for (int l = 0; l < 4; ++l)
        {
            Vec3 foot = rotate(Rr, legs[l][2]);
            for (int k = 0; k < 3; ++k)
            {
                foot[k] += since(r, 1 + k);
            }
            foot[2] += shift - P.FOOT_RADIUS;
            above.row(4 * r + l) =
              Vec3(foot[0] + 0.0, foot[1] + 0.0, foot[2] + P.FOOT_TOLERANCE);
            if (since(r, 20 + l) > 0.5)
            {
                stance_bottoms.row(stance++) = foot;
            }
        }
    }
    map.clear_above(above);
    return world;
}

Grid fill_holes(const Grid &height, const double fill)
{
    const long        n0 = height.rows(), n1 = height.cols();
    Grid              h = height;
    std::vector<char> unknown(n0 * n1, 0);
    long              remaining = 0;
    for (long c = 0; c < n0 * n1; ++c)
    {
        if (std::isnan(h.data()[c]))
        {
            unknown[c]  = 1;
            h.data()[c] = -INF_;
            ++remaining;
        }
    }

    auto for_neighbours = [&](const long c, auto &&visit)
    {
        const long i = c / n1, j = c % n1;
        for (long di = -1; di <= 1; ++di)
        {
            for (long dj = -1; dj <= 1; ++dj)
            {
                const long a = i + di, b = j + dj;
                if (a >= 0 && a < n0 && b >= 0 && b < n1)
                {
                    visit(a * n1 + b);
                }
            }
        }
    };

    // Holes grow inwards one cell per pass, each cell taking the highest of
    // its neighbours known before the pass
    std::vector<long> frontier, next;
    std::vector<char> queued(n0 * n1, 0);
    for (long c = 0; c < n0 * n1; ++c)
    {
        if (!unknown[c])
        {
            continue;
        }
        bool reached = false;
        for_neighbours(c,
                       [&](const long o) { reached = reached || !unknown[o]; });
        if (reached)
        {
            frontier.push_back(c);
            queued[c] = 1;
        }
    }
    std::vector<double> values;
    while (!frontier.empty())
    {
        values.assign(frontier.size(), -INF_);
        for (size_t k = 0; k < frontier.size(); ++k)
        {
            for_neighbours(frontier[k],
                           [&](const long o)
                           { values[k] = std::max(values[k], h.data()[o]); });
        }
        for (size_t k = 0; k < frontier.size(); ++k)
        {
            h.data()[frontier[k]] = values[k];
            unknown[frontier[k]]  = 0;
        }
        remaining -= frontier.size();
        next.clear();
        for (const long c : frontier)
        {
            for_neighbours(c,
                           [&](const long o)
                           {
                               if (unknown[o] && !queued[o])
                               {
                                   queued[o] = 1;
                                   next.push_back(o);
                               }
                           });
        }
        std::swap(frontier, next);
    }

    // Cells with no known cell around them at all take the fill height
    if (remaining > 0)
    {
        for (long c = 0; c < n0 * n1; ++c)
        {
            if (unknown[c])
            {
                h.data()[c] = fill;
            }
        }
    }
    return h;
}

Grid despeckle(const MapParams &P, const Grid &height)
{
    // Pairs to sort, in order, for the median of 9 values to end up fifth
    static constexpr int NETWORK[19][2] = {
        { 1, 2 },
        { 4, 5 },
        { 7, 8 },
        { 0, 1 },
        { 3, 4 },
        { 6, 7 },
        { 1, 2 },
        { 4, 5 },
        { 7, 8 },
        { 0, 3 },
        { 5, 8 },
        { 4, 7 },
        { 3, 6 },
        { 1, 4 },
        { 2, 5 },
        { 4, 7 },
        { 4, 2 },
        { 6, 4 },
        { 4, 2 }
    };
    // Each cell's 9 neighbours as 9 shifted grids, sorted pairwise across
    // the grids like NumPy does
    const long n0 = height.rows(), n1 = height.cols();
    const Grid padded = pad_edge(height);
    using Array =
      Eigen::Array<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    std::array<Array, 9> near;
    for (int di = 0; di < 3; ++di)
    {
        for (int dj = 0; dj < 3; ++dj)
        {
            near[di * 3 + dj] = padded.block(di, dj, n0, n1).array();
        }
    }
    Array low;
    for (const auto &pair : NETWORK)
    {
        Array &a = near[pair[0]], &b = near[pair[1]];
        low = a.min(b);
        b   = a.max(b);
        a   = low;
    }
    const Array &median = near[4];
    return ((height.array() - median).abs() > P.DESPECKLE_HEIGHT)
      .select(median, height.array())
      .matrix();
}

Grid smooth(const MapParams &P, const Grid &height)
{
    // Smooths along x and then along y. The weight between two cells is the
    // same both ways, so each pair's weight is computed once
    const int           k       = P.SMOOTH_CELLS;
    const double        spatial = 2 * std::pow(P.SMOOTH_STD, 2);
    const double        range   = 2 * std::pow(P.SMOOTH_HEIGHT_STD, 2);
    std::vector<double> distance_term(2 * k + 1);
    for (int d = -k; d <= k; ++d)
    {
        distance_term[d + k] = (-d * d) / spatial;
    }
    auto weight = [&](const int d, const double near, const double here)
    {
        const double diff = near - here;
        return std::exp(distance_term[d + k] - diff * diff / range);
    };

    Grid                             h = height;
    std::vector<double>              line, smoothed;
    std::vector<std::vector<double>> pairs(k + 1);
    for (int axis = 0; axis < 2; ++axis)
    {
        const long m     = axis == 0 ? h.rows() : h.cols();
        const long lines = axis == 0 ? h.cols() : h.rows();
        Grid       out(h.rows(), h.cols());
        line.resize(m);
        smoothed.resize(m);
        for (long L = 0; L < lines; ++L)
        {
            for (long i = 0; i < m; ++i)
            {
                line[i] = axis == 0 ? h(i, L) : h(L, i);
            }
            for (int d = 1; d <= k; ++d)
            {
                pairs[d].resize(std::max(m - d, 0L));
                for (long i = 0; i + d < m; ++i)
                {
                    pairs[d][i] = weight(d, line[i + d], line[i]);
                }
            }
            for (long i = 0; i < m; ++i)
            {
                double total = 0.0, weights = 0.0;
                for (int d = -k; d <= k; ++d)
                {
                    const long j = i + d;
                    double     w, near;
                    if (j < 0 || j >= m)
                    {
                        near = line[std::clamp(j, 0L, m - 1)];
                        w    = weight(d, near, line[i]);
                    }
                    else
                    {
                        near = line[j];
                        w    = d == 0  ? weight(0, near, line[i])
                               : d > 0 ? pairs[d][i]
                                       : pairs[-d][j];
                    }
                    total   += w * near;
                    weights += w;
                }
                smoothed[i] = total / weights;
            }
            for (long i = 0; i < m; ++i)
            {
                (axis == 0 ? out(i, L) : out(L, i)) = smoothed[i];
            }
        }
        h = out;
    }
    return h;
}

Grid pin_to_feet(const MapParams &P, const Grid &height, const Points &bottoms,
                 const double x0, const double y0)
{
    const long n0 = height.rows(), n1 = height.cols();
    Grid       pinned = Grid::Constant(n0, n1, INF_);
    const long reach =
      static_cast<long>(std::nearbyint(P.FOOT_PIN_REACH / P.MAP_RESOLUTION));
    for (Eigen::Index b = 0; b < bottoms.rows(); ++b)
    {
        const long i = static_cast<long>(
          std::nearbyint((bottoms(b, 0) - x0) / P.MAP_RESOLUTION));
        const long j = static_cast<long>(
          std::nearbyint((bottoms(b, 1) - y0) / P.MAP_RESOLUTION));
        for (long di = -reach; di <= reach; ++di)
        {
            for (long dj = -reach; dj <= reach; ++dj)
            {
                const long ii = i + di, jj = j + dj;
                if (ii >= 0 && ii < n0 && jj >= 0 && jj < n1)
                {
                    pinned(ii, jj) = std::min(pinned(ii, jj), bottoms(b, 2));
                }
            }
        }
    }
    return (pinned.array().isFinite()).select(pinned, height);
}

BoolGrid unseen(const Grid &height)
{
    const long     n0 = height.rows(), n1 = height.cols();
    const BoolGrid unknown =
      pad_constant(height.array().isNaN().matrix(), true);

    // Unknown cells with no known cell next to them
    BoolGrid inner(n0, n1);
    for (long i = 0; i < n0; ++i)
    {
        for (long j = 0; j < n1; ++j)
        {
            inner(i, j) = unknown.block<3, 3>(i, j).all();
        }
    }

    const BoolGrid padded = pad_constant(inner, false);
    BoolGrid       out(n0, n1);
    for (long i = 0; i < n0; ++i)
    {
        for (long j = 0; j < n1; ++j)
        {
            out(i, j) = unknown(i + 1, j + 1) && padded.block<3, 3>(i, j).any();
        }
    }
    return out;
}

Grid edge_distance(const MapParams &P, const Grid &height,
                   const BoolGrid &unseen_cells)
{
    const long n0 = height.rows(), n1 = height.cols();

    // Cells next to a step, and the guessed ones
    const Grid padded = pad_edge(height);
    BoolGrid   edges(n0, n1);
    for (long i = 0; i < n0; ++i)
    {
        for (long j = 0; j < n1; ++j)
        {
            edges(i, j) =
              unseen_cells(i, j) ||
              ((padded.block<3, 3>(i, j).array() - height(i, j)).abs() >
               P.EDGE_HEIGHT)
                .any();
        }
    }

    // Each edge cell sets the distance of the cells within EDGE_RANGE of it
    const long k = static_cast<long>(P.EDGE_RANGE / P.MAP_RESOLUTION);
    struct Offset
    {
        long   di, dj;
        double d;
    };
    std::vector<Offset> reach;
    for (long di = -k; di <= k; ++di)
    {
        for (long dj = -k; dj <= k; ++dj)
        {
            const double d =
              P.MAP_RESOLUTION * std::hypot(double(di), double(dj));
            if (d < P.EDGE_RANGE)
            {
                reach.push_back({ di, dj, d });
            }
        }
    }
    // An edge cell whose neighbours are all edge cells is never the nearest
    // one to a cell that is not an edge, since one of its neighbours is
    // nearer, so it only sets its own distance
    const BoolGrid around   = pad_constant(edges, false);
    Grid           distance = Grid::Constant(n0, n1, P.EDGE_RANGE);
    for (long a = 0; a < n0; ++a)
    {
        for (long b = 0; b < n1; ++b)
        {
            if (!edges(a, b))
            {
                continue;
            }
            if (around.block<3, 3>(a, b).all())
            {
                distance(a, b) = 0.0;
                continue;
            }
            for (const Offset &o : reach)
            {
                const long i = a - o.di, j = b - o.dj;
                if (i >= 0 && i < n0 && j >= 0 && j < n1)
                {
                    distance(i, j) = std::min(distance(i, j), o.d);
                }
            }
        }
    }
    return distance;
}

}
}
}
