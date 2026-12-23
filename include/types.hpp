#ifndef SSQP_TYPES_HPP
#define SSQP_TYPES_HPP

#include <stdlib.h>
#include <memory>
#include <vector>
#include <string>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <string>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <random>
#include <cassert>
#include <initializer_list>
#include <stdexcept>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>

namespace ssqp
{
/** The available log levels
 * Each is used for a different class of output, and is independent of the 
 * others
 */
enum LogLevel : int
{
    Info    = 1 << 0,
    Debug   = 1 << 1,
    Warning = 1 << 2,
    Error   = 1 << 3,
};

inline uint GlobalLogMask =
  LogLevel::Info | LogLevel::Warning | LogLevel::Error;

inline void set_silent_mode()
{
    GlobalLogMask = 0;
}

inline void set_log_level(const LogLevel &log_level)
{
    GlobalLogMask |= log_level;
}

inline void set_log_level(const uint log_level_mask)
{
    GlobalLogMask |= log_level_mask;
}

inline void unset_log_level(const LogLevel &log_level)
{
    GlobalLogMask &= ~log_level;
}

inline void unset_log_level(const uint log_level_mask)
{
    GlobalLogMask &= ~log_level_mask;
}

#ifndef DISABLE_LOGGING
#define log_at(level, ...)                                                 \
    (level & GlobalLogMask ? (void)(std::cout << __VA_ARGS__) : ((void)0))
#define logln_at(level, ...)                                               \
    (level & GlobalLogMask ? (void)(std::cout << __VA_ARGS__ << std::endl) \
                           : ((void)0))
#define logln(...) (std::cout << __VA_ARGS__ << std::endl)
#define log_wait_at(level)                                       \
    (level & GlobalLogMask ? (void)(std::cin.get()) : ((void)0))
#else
#define log_at(level, ...)   ((void)0)
#define logln_at(level, ...) ((void)0)
#define log_wait_at(level)   ((void)0)
#endif

using Scalar = Eigen::Vector<double, 1>;
using Vec2   = Eigen::Vector2d;
using Vec3   = Eigen::Vector3d;
using Vec4   = Eigen::Vector4d;
using Vec6   = Eigen::Vector<double, 6>;
using VecX   = Eigen::VectorXd;

using Mat2  = Eigen::Matrix2d;
using Mat3  = Eigen::Matrix3d;
using Mat4  = Eigen::Matrix<double, 4, 4>;
using Mat6  = Eigen::Matrix<double, 6, 6>;
using MatX  = Eigen::MatrixXd;
using DMatX = Eigen::DiagonalMatrix<double, -1>;

// Writable views of a vector or matrix, or of a block of one
using VecXRef = Eigen::Ref<VecX>;
using MatXRef = Eigen::Ref<MatX>;

// Read-only views of a vector or of a block of one, so passing a block
// doesn't copy it
using ConstVecXRef = Eigen::Ref<const VecX>;

// A read-only segment of a vector
using ConstVecXBlock = Eigen::VectorBlock<const VecX>;

void   print_matrix_dimensions(const MatX &mat);
int    sgn(double val);
double softmax_max(ConstVecXRef v, double alpha);
// The cross product matrix of v, such that skew(v) * a = v x a
Mat3 skew(const Vec3 &v);

// Zeroes m in a single fill when its storage is contiguous, since setZero on
// a MatXRef fills it one column at a time
inline void set_zero(MatXRef m)
{
    if (m.outerStride() == m.rows())
    {
        Eigen::Map<VecX>(m.data(), m.size()).setZero();
    }
    else
    {
        m.setZero();
    }
}

namespace model
{
// Hessians and Hessian products that are zero, which add nothing
inline auto ZeroHessian = [](ConstVecXRef x, ConstVecXRef u, MatXRef H) {};

inline auto ZeroHessprod = [](ConstVecXRef x, ConstVecXRef u, ConstVecXRef v,
                              MatXRef P) {};

inline auto DefaultRightMinus = [](ConstVecXRef x, ConstVecXRef y, VecXRef out)
{ out = x - y; };

// No state-only constraint rows, so every row depends on the controls
inline auto NoStateOnlyRows = [](std::vector<uint> &out) { out.clear(); };

// A constraint row whose gradient is always +1 on one state or control entry
// and zero elsewhere, so it bounds that entry directly
struct BoxRow
{
    uint row;        // Row of the constraint's difference vector
    uint index;      // Entry of dx, or of du if is_control is set
    bool is_control; // Whether the row bounds a control instead of a state

    bool operator==(const BoxRow &other) const
    {
        return row == other.row && index == other.index &&
               is_control == other.is_control;
    }
};

// No box constraint rows, so every row is passed as a general constraint
inline auto NoBoxRows = [](std::vector<BoxRow> &out) { out.clear(); };

struct Dimensions
{
    uint horizon;

    // Total values for states, controls and constraints
    uint state;
    uint control;
    uint constraint;

    // Total values per stage
    std::vector<uint> stage_state;
    std::vector<uint> stage_control;
    std::vector<uint> stage_constraint;

    // URDF-specific values
    uint nq;           // Configuration size
    uint nv;           // Velocity size
    uint nu;           // Non-force control size
    uint njoints;      // Number of actuated joints
    uint total_joints; // Number of total joints
};

// The number of control-vector components a Force occupies
// Linear: a pure point force (e.g. ground contact), no moment
// Wrench: a full spatial force (linear + angular)
// Thrust: a force along the frame's z axis with a reaction torque about it
// proportional to the force, e.g. a rotor
enum ForceDim
{
    Linear = 3,
    Wrench = 6,
    Thrust = 1,
};

// An external force on some frame
struct Force
{
    std::string frame;
    // index of this force within its own dim's list for its stage (forces,
    // wrenches or thrusts, depending on this force's type)
    uint     force_index;
    ForceDim dim    = Linear;
    bool     ignore = false;
    // Index of `frame` within the model, resolved once by Model::addForce
    // (avoids repeatedly resolving the frame name by linear search on every
    // dynamics evaluation)
    uint frame_id = 0;
    // Thrust only: reaction torque about the frame's z axis per unit of
    // thrust, signed by the rotor's spin direction
    double torque_coeff = 0.0;

    Force() = default;
    Force(const std::string &frame, const uint force_index, const ForceDim dim);
};

// The external forces of a stage, one list per dimension, in the order they
// appear in the controls: linear forces, then wrenches, then thrusts
struct StageForces
{
    std::vector<std::shared_ptr<Force>> forces, wrenches, thrusts;

    // Size of the force part of the controls
    uint width() const;

    // Whether the stage has no forces of any dimension
    bool empty() const;

    // Offset of the given force within the force part of the controls
    uint offset(const Force &force) const;

    // The list holding the forces of the given dimension
    const std::vector<std::shared_ptr<Force>> &list(const ForceDim dim) const;
    std::vector<std::shared_ptr<Force>>       &list(const ForceDim dim);

    // Whether the given force is one of this stage's forces
    bool contains(const std::shared_ptr<Force> &force) const;

    bool operator==(const StageForces &other) const;
    bool operator!=(const StageForces &other) const;
};

/** Integration Scheme
 * The type of integration used for the system dynamics
 * Options:
 *  - ExplicitEuler:
 *      $\boldsymbol{x}_{n+1}=\boldsymbol{x}_n+\boldsymbol{v}_ndt$
 *      $\boldsymbol{v}_{n+1}=\boldsymbol{v}_n+\boldsymbol{a}_ndt$
 *  - SemiImplicitEuler:
 *      $\boldsymbol{x}_{n+1}=\boldsymbol{x}_n+\boldsymbol{v}_{n+1}dt$
 *      $\boldsymbol{v}_{n+1}=\boldsymbol{v}_n+\boldsymbol{a}_ndt$
 */
enum IntegrationScheme
{
    ExplicitEuler     = 0,
    SemiImplicitEuler = 1
};

/** Solver Mode
 * The mode the solver uses for the system formulation, corresponding to the
 * equality constraint of the NLP
 * This can either be full dynamics, or a kinematics formulation
 * Options:
 *  - Kinematics: The solver optimizes in a kinematic mode. This means there are
 *    no system dynamics. Instead, the generated controls correspond to velocities,
 *    while the state corresponds to the system configuration.
 *  - ForwardDynamics: The solver optimizes with a forward dynamics approach. The 
 *    state corresponds to a stacked vector of the system configuration and velocity.
 *    The generated controls correspond to torques which, when applied over time
 *    to the system, generate the output trajectory.
 *  - InverseDynamics: The solver optimizes with an inverse dynamics approach. The 
 *    state corresponds to a stacked vector of the system configuration and velocity.
 *    The generated controls correspond to accelerations. This simplifies the
 *    LQR formulation and can sometimes lead to more robust solutions. Inverse
 *    dynamics is used as a constraint, ensuring the torques producing the
 *    generated acceleration controls are within the required effort limits.
 *  - ReducedInverseDynamics: This mode is similar to the Inverse dynamics mode. In 
 *    this mode, the floating base (if present) and/or some subset of the model's
 *    joints are unactuated. While regular Inverse mode enforces this via
 *    equality constraints, this mode instead enforces this implicitly through
 *    state propagation.
 */
enum SolverMode
{
    Kinematics             = 0,
    ForwardDynamics        = 1,
    InverseDynamics        = 2,
    ReducedInverseDynamics = 3,
};

inline const std::unordered_map<SolverMode, std::string> DM_to_str = {
    {             SolverMode::Kinematics,             "Kinematics" },
    {        SolverMode::ForwardDynamics,        "ForwardDynamics" },
    {        SolverMode::InverseDynamics,        "InverseDynamics" },
    { SolverMode::ReducedInverseDynamics, "ReducedInverseDynamics" }
};

inline const std::unordered_map<std::string, SolverMode> str_to_DM = {
    {             "Kinematics",             SolverMode::Kinematics },
    {        "ForwardDynamics",        SolverMode::ForwardDynamics },
    {        "InverseDynamics",        SolverMode::InverseDynamics },
    { "ReducedInverseDynamics", SolverMode::ReducedInverseDynamics }
};

/** Dynamics Backend Type
 * The rigid body dynamics library a model's kinematics and dynamics are
 * computed with
 * Both give the same state layout, joint order and frame names
 * Options:
 *  - Pinocchio: Pinocchio (default)
 *  - Articulus: Articulus, available when ssqp is built with
 *    SSQP_WITH_ARTICULUS
 */
enum DynamicsBackendType
{
    Pinocchio = 0,
    Articulus = 1
};

namespace presets
{
/** Model Preset
 * Selects a URDF baked into the ssqp binary at build time, so a model can be
 * built without the caller supplying a urdf_path (see model/presets/Presets.hpp)
 * Mutually exclusive with `urdf_path`, `mjcf_path` and `free_flyer` on
 * `Model::Structure`
 * Options:
 *  - None: No preset selected (default)
 *  - Go2: Unitree Go2 quadruped
 *  - A1: Unitree A1 quadruped
 *  - Panda: Franka Emika Panda arm
 *  - G1: Unitree G1 humanoid
 *  - Talos: Talos humanoid
 *  - DoublePendulum: Double pendulum
 *  - Quadrotor: X layout quadrotor with frames rotor_0 to rotor_3
 *  - AerialManipulator: Quadrotor carrying a 6-DOF arm
 */
enum Preset
{
    None              = 0,
    Go2               = 1,
    A1                = 2,
    Panda             = 3,
    G1                = 4,
    Talos             = 5,
    DoublePendulum    = 6,
    Quadrotor         = 7,
    AerialManipulator = 8,
};

inline const std::unordered_map<Preset, std::string> Preset_to_str = {
    {              Preset::None,              "None" },
    {               Preset::Go2,               "Go2" },
    {                Preset::A1,                "A1" },
    {             Preset::Panda,             "Panda" },
    {                Preset::G1,                "G1" },
    {             Preset::Talos,             "Talos" },
    {    Preset::DoublePendulum,    "DoublePendulum" },
    {         Preset::Quadrotor,         "Quadrotor" },
    { Preset::AerialManipulator, "AerialManipulator" }
};

inline const std::unordered_map<std::string, Preset> str_to_Preset = {
    {              "None",              Preset::None },
    {               "Go2",               Preset::Go2 },
    {                "A1",                Preset::A1 },
    {             "Panda",             Preset::Panda },
    {                "G1",                Preset::G1 },
    {             "Talos",             Preset::Talos },
    {    "DoublePendulum",    Preset::DoublePendulum },
    {         "Quadrotor",         Preset::Quadrotor },
    { "AerialManipulator", Preset::AerialManipulator }
};
}

namespace stagewise
{
namespace predefined
{
/** Reference frame of a predefined cost or constraint
 * Selects the axes that a cost's error, weights and desired value, or a
 * constraint's bounds, are expressed along. Only the axes change: positions
 * keep the world origin, unless a bound's center moves it
 * Options:
 *  - World: The world axes
 *  - Local: The axes of the frame the cost or constraint acts on, moving with
 *    it
 *  - Fixed: Constant axes given by a rotation matrix $R$, whose columns are
 *    the axes in world coordinates. A vector $\boldsymbol{v}$ in world
 *    coordinates is then expressed as $R^\top \boldsymbol{v}$
 *  - Base: The axes of the model's floating base, moving with it. On floating
 *    base costs and constraints, this is the same as Local
 * Each cost or constraint documents the options it supports, and throws
 * `std::invalid_argument` when given another
 */
class ReferenceFrame
{
  public:
    enum Type
    {
        World = 0,
        Local = 1,
        Fixed = 2,
        Base  = 3,
    };

    // World, Local or Base axes. Fixed axes need a rotation, given by the
    // other constructor
    ReferenceFrame(const Type type = World);

    // Fixed axes, from a rotation matrix whose columns are the axes in world
    // coordinates
    ReferenceFrame(const Mat3 &rotation);

    // Fixed axes rotated about the world z axis by the given angle
    static ReferenceFrame yaw(const double angle);

    // Fixed axes with z along the given normal and x along the direction of
    // the given yaw angle, projected onto the plane normal to it
    static ReferenceFrame normal(const Vec3 &normal, const double yaw = 0.0);

    Type type() const;

    // The rotation of Fixed axes, identity for the other types
    const Mat3 &rotation() const;

    // The rotation of World, Fixed or Base axes, reading the base's rotation
    // from the state x of a floating base model for Base. Local axes depend
    // on the cost or constraint, and give identity here
    Mat3 axes(ConstVecXRef x) const;

    // Throws std::invalid_argument if the type is not one of the given ones,
    // or is Base on a model without a floating base
    void require(std::initializer_list<Type> supported, const std::string &user,
                 const bool floating_base = true) const;

  private:
    Type _type;
    Mat3 _rotation;
};
}
}

}

std::string format_double(double val, uint precision);

Mat4 inverseSE3(const Mat4 &T);

template<typename ManifoldOperator1, typename ManifoldOperator2>
struct ManifoldOperators
{
    ManifoldOperator1 right_plus;
    ManifoldOperator2 right_minus;
};

namespace solvers
{
// Flattened vector of all stage data
struct FlatVec
{
  public:
    // Initialize a 0 vector, with stage sizes given in dims
    FlatVec(const uint total_size, const std::vector<uint> &dims);
    // Initialize a flat vector using the vectors given in vectors
    FlatVec(const uint total_size, const std::vector<VecX> &vectors);
    // FlatVec copying
    // If copy is true, operators are also copied (argument ignored)
    FlatVec(const FlatVec &other, bool copy = true);

    // Resize based on stage sizes given in dims, initializing to 0
    void resize(const std::vector<uint> &dims);

    // Return a stage vector reference for setting
    Eigen::VectorBlock<VecX> stage(const uint k);
    // Return a read-only stage vector reference
    ConstVecXBlock stage(const uint k) const;
    // Return the total number of stages
    const uint stages() const;

    FlatVec operator-() const;
    FlatVec operator/(double val);

    FlatVec operator-(const FlatVec &p) const;

    VecX vec;

    friend FlatVec       operator*(double val, const FlatVec &p);
    friend std::ostream &operator<<(std::ostream &os, const FlatVec &v);

    void setPrintColumns(const uint cols);
    uint printColumns() const;

  protected:
    uint _max_dim;
    // Stage size vector
    std::vector<uint> _stage_sizes;
    // Accumulated indexing vector
    std::vector<uint> _acc_idx;

    uint _print_cols = 10;
};

FlatVec       operator*(double val, const FlatVec &p);
std::ostream &operator<<(std::ostream &os, const FlatVec &v);

enum SolverState
{
    SUCCESS            = 1,
    LOOSE_SUCCESS      = 2,
    CONSTRAINT_SUCCESS = 3,
    PRIMAL_INFEASIBLE  = 10,
    MAX_ITER_REACHED   = 13,
    TIME_LIMIT_REACHED = 14,
    ONGOING            = 100,
};

const std::string to_string(const SolverState &state);

/** Holds data for non-terminal stages of the below QP
 * Note that all matrix or vector sizes refer to tangent space
 */
struct QPStage
{
    MatX A, B;  // A: $n_x \times n_x$, B: $n_x \times n_u$
    VecX gamma; // $n_x \times 1$
    MatX Qxx, Qxu,
      Quu; // Qxx: $n_x \times n_x$, Qxu: $n_x \times n_u$, Quu: $n_u \times n_u$
    VecX qx, qu; // qx: $n_x \times 1$, qu: $n_u \times 1$
    MatX D, E;   // D: $n_c \times n_x$, E: $n_c \times n_u$
    VecX cl, cu; // cl: $n_c \times 1$, cu: $n_c \times 1$
};

/** Defines a QP of the following form, to be solved using ADMM
$$\Large
\begin{equation}
\begin{split}
&\min_{\boldsymbol{x}, \boldsymbol{u}} \sum_{k=0}^{H-1} (
\frac{1}{2} \Bigl[\begin{smallmatrix}\boldsymbol{x}_k \\ \boldsymbol{u}_k\end{smallmatrix}\Bigr]^\top
\Bigl[\begin{smallmatrix}Q_{xx} \ Q_{xu} \\ Q_{ux} \ Q_{uu}\end{smallmatrix}\Bigr]
\Bigl[\begin{smallmatrix}\boldsymbol{x}_k \\ \boldsymbol{u}_k\end{smallmatrix}\Bigr] 
+
\Bigl[\begin{smallmatrix}\boldsymbol{q}_k \\ \boldsymbol{r}_k\end{smallmatrix}\Bigr]^\top
\Bigl[\begin{smallmatrix}\boldsymbol{x}_k \\ \boldsymbol{u}_k\end{smallmatrix}\Bigr] )
+
\frac{1}{2}\boldsymbol{x}_H^\top Q_H \boldsymbol{x}_H
+
\boldsymbol{x}_H^\top q_H
\\
&+
\sum_{k=0}^{H-1} (
\frac{\rho}{2} \norm{D_k \boldsymbol{x}_k + E_k \boldsymbol{u}_k - \boldsymbol{z}_k^j + \rho^{-1} \boldsymbol{y}_k^j}_2^2 )
+
\frac{\rho}{2} \norm{D_H \boldsymbol{x}_H - \boldsymbol{z}_H^j + \rho^{-1} \boldsymbol{y}_H^j}_2^2
\\
&+
\sum_{k=0}^{H} ( \frac{\sigma}{2} \norm{\boldsymbol{x}_k - \boldsymbol{x}_k^j}_2^2 )
+
\sum_{k=0}^{H-1} ( \frac{\sigma}{2} \norm{\boldsymbol{u}_k - \boldsymbol{u}_k^j}_2^2 )
\\
&\text{s.t.} \boldsymbol{x}_{k+1} = A_k \boldsymbol{x}_k + B_k \boldsymbol{u}_k + \gamma_k 
\end{split}
\end{equation}
$$
 * Terms with (^j) are constant parts of the current ADMM guess
 */
struct QPData
{
    model::Dimensions    dims;
    std::vector<QPStage> stages;

    MatX Qxx_t;
    VecX qx_t;
    MatX Dt;
    VecX cl_t, cu_t;

    // The box rows of each stage's constraints, including the terminal stage
    std::vector<std::vector<model::BoxRow>> box_rows;

    QPData(const model::Dimensions &dims);
};
}
}

#endif
