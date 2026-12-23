#ifndef SSQP_MODEL_MODEL_HPP
#define SSQP_MODEL_MODEL_HPP

#include <unordered_set>
#include <variant>
#include <type_traits>
#include <utility>
#include <stdexcept>

#include "types.hpp"
#include "dynamics_backend/DynamicsBackend.hpp"
#include "model/Container.hpp"
#include "model/terrain/Terrain.hpp"
#include "model/terrain/predefined/FlatTerrain.hpp"
#include "model/stagewise/StageCost.hpp"
#include "model/stagewise/StageDynamics.hpp"
#include "model/stagewise/StageConstraints.hpp"
#include "model/stagewise/Factories.hpp"
#include "model/stagewise/Merged.hpp"

namespace ssqp
{
namespace model
{
using CostsContainer       = Container<stagewise::MergedStageCost>;
using DynamicsContainer    = Container<stagewise::StageDynamics>;
using ConstraintsContainer = Container<stagewise::MergedStageConstraints>;

auto to_compile_time(bool b);
auto to_compile_time(SolverMode sm);
auto to_compile_time(IntegrationScheme is);

// TODO: optimize calls to pinocchio algorithms (avoid recomputations)
/** Defines an SSQP model
 * An SSQP model object is a prerequisite to performing optimization using SSQP
 * The model contains the following:
 *  - An optimization horizon, $H$
 *  - A cost function for each stage of the horizon, $\ell_k(\boldsymbol{x}, \boldsymbol{u}) \in \mathcal{R}$, $0 \leq k \leq H$
 *  - Dynamics functions for each stage of the horizon, $\boldsymbol{f}_k(\boldsymbol{x}, \boldsymbol{u}) \in \mathcal{R}^n$, $0 \leq k \leq H$
 *  - Constraint functions for each stage of the horizon, $\boldsymbol{c}_k(\boldsymbol{x}, \boldsymbol{u}) \in \mathcal{R}^c$, $0 \leq k \leq H$
 * 
 * Of the above, all stage cost and dynamics functions must be defined, but
 * constraints may be left empty.
 * 
 * Note that models optimize for $H$ total steps while considering the initial
 * state to be constant, whereas the initial controls can be altered. This means
 * that there are $H$ total controls ($\boldsymbol{u}_0$ to $\boldsymbol{u}_{H-1}$) and $H + 1$ total states ($\boldsymbol{x}_0$ to 
 * $\boldsymbol{x}_H$), with $\boldsymbol{x}_0$ being constant. At the terminal stage (stage $H$), there are no
 * controls and, as such, stagewise functions must be appropriately defined to
 * ignore them. Predefined functions all have constructors to account for this.
 * 
 * Models may be defined either by passing custom function implementations, or
 * by using XML description files. Some constructors allow for defining a model
 * using an XML file, but without passing the required cost functions. This is 
 * done to allow access to robot-related algorithms such as forward dynamics,
 * which may be used to define model costs. Note that, if such constructors are
 * used, the `finalize` method must be called before attempting to use the model
 * for optimization. The user is responsible for either manually assigning all
 * required costs, or passing them to the `finalize` method.
 */
class Model
{
  public:
    /** Model Structure struct
     * ---
     * Defines the structure of the SSQP model
     * 
     * A Structure object can be passed to the Model constructor to initialize
     * a model with a structure only, without necessarily finalizing the model
     * 
     * Parameters:
     *  - `urdf_path`: Path to URDF describing robot (may be left empty if other
     *     description is used)
     *  - `mjcf_path`: Path to MJCF describing robot (may be left empty if other
     *     description is used)
     *  - `free_flyer`: Whether the model has a floating base (only relevant
     *     if initialized through XML)
     *  - `from_preset`: A URDF preset to build the model from (default 
     *     `Preset::None`); mutually exclusive with `urdf_path`, `mjcf_path` 
     *     and `free_flyer`
     *  - `terrain`: The ground terrain (default flat at z=0)
     *  - `backend`: The dynamics backend to use (default `Pinocchio`; only
     *     relevant if initialized through XML)
     *  - `solver_mode`: The solver mode to use (default `ForwardDynamics`)
     *  - `integration`: The integration scheme to use (default Semi-Implicit
     *     Euler)
     *  - `ignore_innate_constraints`: Whether to ignore innate constraints from
     *     the XML (i.e joint position, velocity and torque limits)
     *  - `actuated_joints`: Indices of the actuated joints (default empty ->
     *     all joints actuated)
     */
    struct Structure
    {
        std::string                       urdf_path;
        std::string                       mjcf_path;
        bool                              free_flyer  = false;
        presets::Preset                   from_preset = presets::Preset::None;
        std::shared_ptr<terrain::Terrain> terrain     = nullptr;
        DynamicsBackendType               backend     = Pinocchio;
        SolverMode                        solver_mode = ForwardDynamics;
        IntegrationScheme                 integration = SemiImplicitEuler;
        bool                              ignore_innate_constraints = false;
        std::vector<uint>                 actuated_joints;

        static Structure Default()
        {
            return {};
        }
    };

    /** Model Config struct
     * ---
     * Defines the configuration of the SSQP model
     * 
     * A Config object needs to be passed when finalizing the model
     * This can either be done by directly finalizing via the constructor, or
     * by using the finalize method later on
     * 
     * Parameters:
     *  - `costs`: (size $H$) Vector of stage costs (added to existing costs)
     *  - `stage_cost`: Stage cost for all non-terminal stages (added to
     *     existing costs)
     *  - `terminal_cost`: Stage cost for terminal stage
     *  - `constraints`: (empty / size $H + 1$) Vector of stage constraints
     *  - `dynamics`: (empty -> XML dynamics / size 1 -> same dynamics for
     *     every stage / size $H + 1$) Vector of stage dynamics
     *  - `custom_lower_position_bounds`: Lower position bounds to use in place
     *     of the values read from the XML; default XML values are used if left
     *     empty; has no effect if innate constraints are ignored
     *  - `custom_upper_position_bounds`: Upper position bounds to use in place
     *     of the values read from the XML; default XML values are used if left
     *     empty; has no effect if innate constraints are ignored
     *  - `custom_velocity_bounds`: Velocity bounds to use in place of the 
     *     values read from the XML; default XML values are used if left empty; 
     *     has no effect if innate constraints are ignored
     *  - `custom_torque_bounds`: Torque bounds to use in place of the values
     *     read from the XML; default XML values are used if left empty; has no
     *     effect if innate constraints are ignored
     *  - `init_states`: (empty / size $1$ / size $H + 1$) Vector of initial states
     *     (empty -> $\boldsymbol{0}$ initial states / size $1$ -> same initial state for 
     *     every stage / size $H + 1$ -> given sizes per stage)
     *  - `init_controls`: (empty / size $1$ / size $H$) Vector of initial controls
     *     (empty -> $\boldsymbol{0}$ initial controls / size $1$ -> same initial controls for 
     *     every stage / size $H$ -> given controls per stage)
     */
    struct Config
    {
        std::vector<std::shared_ptr<stagewise::StageCost>>        costs;
        std::shared_ptr<stagewise::StageCost>                     stage_cost;
        std::shared_ptr<stagewise::StageCost>                     terminal_cost;
        std::vector<std::shared_ptr<stagewise::StageConstraints>> constraints;
        std::vector<std::shared_ptr<stagewise::StageDynamics>>    dynamics;

        VecX custom_lower_position_bounds, custom_upper_position_bounds;
        VecX custom_velocity_bounds;
        VecX custom_torque_bounds;

        std::vector<VecX> init_states;
        std::vector<VecX> init_controls;

        static Config Default()
        {
            return {};
        }
    };

    /** CustomProperties struct for Model
    * Defines common XML-based properties (like nq & nv) for Models that are not
    * loaded via XML
    */
    struct CustomProperties
    {
        bool                     floating_base = false;
        uint                     nq            = 0;
        uint                     nv            = 0;
        uint                     nu            = 0;
        uint                     njoints       = 0;
        std::vector<std::string> ordered_joints;
        std::vector<std::string> joint_types;
    };

    /** Model Structure Constructor
     * ---
     * Initializes a model with the given structure
     * 
     * Input:
     *  - `horizon`: The time horizon to optimize over
     *  - `dt`: Time step per solver stage
     *  - `structure`: The structure of the problem
     * 
     * @note
     * This constructor does not finalize the model. The `finalize` method 
     * must be explicitly called before passing the model to a solver. If an
     * unfinalized model is passed to a solver, the solver will attempt to
     * finalize it with the default configuration.
     */
    Model(uint horizon, double dt,
          const Structure &structure = Structure::Default());

    /** Model Config Constructor
     * ---
     * Initializes model with default structure and the given configuration
     * 
     * Input:
     *  - `horizon`: The time horizon to optimize over
     *  - `dt`: Time step per solver stage
     *  - `config`: The system configuration
     * 
     * @note
     * This constructor finalizes the model.
     * When using this constructor to finalize the model, the `finalize` method
     * must not be called afterwards.
     */
    Model(uint horizon, double dt, const Config &config);

    /** Full Model Constructor
     * ---
     * Initializes a model with the given structure and finalizes the model with
     * the given configuration
     * 
     * Input:
     *  - `horizon`: The time horizon to optimize over
     *  - `dt`: Time step per solver stage
     *  - `structure`: The structure of the problem
     *  - `config`: The system configuration
     * 
     * @note
     * This constructor finalizes the model.
     * When using this constructor to finalize the model, the `finalize` method
     * must not be called afterwards.
     */
    Model(uint horizon, double dt, const Structure &structure,
          const Config &config);

    // Costs and constraints refer to the model they were built with, so it
    // cannot be copied
    Model(const Model &)            = delete;
    Model &operator=(const Model &) = delete;

    /** StageScope class
     * ---
     * Kinematics and dynamics queries keep their results in caches, so that
     * queries at the same point share a single computation
     * Each stage has its own caches, so a stage's results are kept even with
     * other stages' queries in between, and default caches serve queries
     * outside of stages
     *
     * While a StageScope exists, queries use stage `k`'s caches, and the
     * previously used caches are restored when it is destroyed
     *
     * Results never depend on which cache is used, since each cache keeps the
     * point its results are for; the scope only decides which results are
     * kept for reuse
     * Has no effect on models not loaded from an XML file
     */
    class StageScope
    {
      public:
        StageScope(const Model &model, const uint k);
        ~StageScope();

        StageScope(const StageScope &)            = delete;
        StageScope &operator=(const StageScope &) = delete;

      private:
        const Model &_model;
        uint         _previous;
    };

    /** finalize method
     * ---
     * Finalizes the model with the given configuration
     * 
     * Input:
     *  - `config`: The system configuration
     * 
     * @note
     * This method must only be called once, in the case that the model is not
     * finalized, before passing the model to a solver. If it is not called,
     * the default configuration will be used.
     */
    void finalize(const Config &config = Config::Default());

    // Whether the model is finalized
    bool finalized() const;

    // Whether the model has been loaded from an XML file
    bool xml() const;

    const uint        horizon() const;
    const Dimensions &dims() const noexcept;
    const Dimensions &linear_dims() const noexcept;

    /** Updates the model's dimensions and linear dimensions
     * This is required to update constraint sizes, when constraints' enabled
     * state changes
     * 
     * TODO: this currently assumes only constraint sizes can change
     */
    void updateDimensions();

    const CostsContainer       &costs() const;
    const DynamicsContainer    &dynamics() const;
    const ConstraintsContainer &constraints() const;

    // Every cost, constraint and dynamics function given to the model, as
    // given, since each stage merges its functions into one
    const std::vector<std::shared_ptr<stagewise::Function>> &functions() const;

    const std::shared_ptr<terrain::Terrain> terrain() const;

    // Set initial state for stage k (must be finalized)
    void setInitState(const uint k, const VecX &init_state);

    // Set initial control for stage k (must be finalized)
    void setInitControl(const uint k, const VecX &init_control);

    // Add a new cost for stage k of StageCost type L
    // Returns: the created cost
    template<typename L, typename... Args>
    std::shared_ptr<stagewise::StageCost> addCost(const uint k, Args &&...args);

    // Add new constraints for stage k of StageConstraint type L
    // Returns: the created constraints
    template<typename C, typename... Args>
    std::shared_ptr<stagewise::StageConstraints> addConstraints(const uint k,
                                                                Args &&...args);

    // Add a new cost for stage k from existing object
    void addCost(const uint                                   k,
                 const std::shared_ptr<stagewise::StageCost> &cost);

    // Add a new running cost of StageCost type L
    // A running cost is a cost added to every non-terminal stage
    template<typename L, typename... Args>
    std::shared_ptr<stagewise::StageCost> addRunningCost(Args &&...args);

    // Add a new running cost from existing object
    // A running cost is a cost added to every non-terminal stage
    void addRunningCost(const std::shared_ptr<stagewise::StageCost> &cost);

    // Add new constraints for stage k from existing object
    void addConstraints(
      const uint                                          k,
      const std::shared_ptr<stagewise::StageConstraints> &constraints);

    // Add a new external linear force (ForceDim::Linear) as an additional
    // decision variable for stage k on the given frame
    // Returns the newly created force
    std::shared_ptr<Force> addForce(const uint k, const std::string &frame);

    // Same as addForce, but the added force is a full spatial wrench
    // (ForceDim::Wrench): a linear force plus a moment/torque
    // Returns the newly created force
    std::shared_ptr<Force> addWrench(const uint k, const std::string &frame);

    // Same as addForce, but the added force is a single thrust
    // (ForceDim::Thrust) along the frame's z axis, e.g. a rotor
    // The thrust also applies `torque_coeff` times itself as a torque about
    // the same axis, with the sign of the rotor's reaction torque
    // Returns the newly created force
    std::shared_ptr<Force> addThrust(const uint k, const std::string &frame,
                                     const double torque_coeff = 0.0);

    // Returns the number of linear forces added for a given stage
    uint nforces(const uint k) const;

    // Returns the number of wrenches added for a given stage
    uint nwrenches(const uint k) const;

    // Returns the number of thrusts added for a given stage
    uint nthrusts(const uint k) const;

    // Linear forces added for a given stage, in the order they appear in the
    // controls
    const std::vector<std::shared_ptr<Force>> &forces(const uint k) const;

    // Wrenches added for a given stage, in the order they appear in the
    // controls after the linear forces
    const std::vector<std::shared_ptr<Force>> &wrenches(const uint k) const;

    // Thrusts added for a given stage, in the order they appear in the
    // controls after the wrenches
    const std::vector<std::shared_ptr<Force>> &thrusts(const uint k) const;

    // Every force added for a given stage, as the dynamics queries below take
    // them
    const StageForces &stageForces(const uint k) const;

    // Vector containing frame names, ordered 1-1 with forces for stage k
    std::vector<std::string> orderedForceFrames(const uint k) const;

    // Vector containing frame names, ordered 1-1 with wrenches for stage k
    std::vector<std::string> orderedWrenchFrames(const uint k) const;

    // Vector containing frame names, ordered 1-1 with thrusts for stage k
    std::vector<std::string> orderedThrustFrames(const uint k) const;

    // Whether the model has a frame with the given name
    bool hasFrame(const std::string &frame) const;

    // Resolves a frame name to its index once; prefer this plus the
    // frame-ID-taking overloads below over repeatedly passing a frame name to
    // hot-path calls, since name resolution is a linear scan
    uint frameId(const std::string &frame) const;

    // Output all frames and joints of the model
    void printFramesAndJoints() const;

    // Ordered frames that are part of type BODY or OP_FRAME
    std::vector<std::string> orderedBodyFrames() const;

    // Types for each joint that is part of the state (including unactuated)
    std::vector<std::string> jointTypes() const;

    // Ordered joints that are part of the state (including unactuated)
    std::vector<std::string> orderedJoints() const;

    // Ordered joints that are part of the state (excluding unactuated)
    std::vector<std::string> orderedActuatedJoints() const;

    // Set the actuated joint indices vector
    void setActuatedJoints(const std::vector<uint> &actuated_joints);

    // Below functions are undefined if no XML was used for initialization and
    // no custom properties exist
    bool floatingBase() const;
    // Robot state size
    uint nq() const;
    // Robot velocity size
    uint nv() const;
    // Robot control size
    uint nu() const;
    // Number of actual joints in robot (ignores universe, root)
    uint njoints() const;
    // Number of total joints in robot
    uint total_joints() const;
    // Optimization time step
    // If the user passed custom dynamics that integrate this value internally,
    // this might be undefined
    double dt() const;
    // The solver mode formulation
    SolverMode solverMode() const;

    // Algorithms defined if XML was used to initialize model

    // Return the neutral pose for the model
    const VecX neutralPose() const;

    // Perform forward kinematics with the XML model dynamics
    const std::pair<Vec3, Mat3> forwardKinematics(
      ConstVecXRef q, const std::string &frame) const;

    const std::pair<Vec3, Mat3> forwardKinematics(ConstVecXRef q,
                                                  const uint   frame_id) const;

    const Mat4 forwardKinematicsSE3(ConstVecXRef       q,
                                    const std::string &frame) const;

    const Mat4 forwardKinematicsSE3(ConstVecXRef q, const uint frame_id) const;

    // Get the velocity for a given frame
    const Vec6 frameVelocity(ConstVecXRef q, ConstVecXRef v,
                             const std::string &frame,
                             bool               local = false) const;

    const Vec6 frameVelocity(ConstVecXRef q, ConstVecXRef v,
                             const uint frame_id, bool local = false) const;

    std::pair<MatX, MatX> frameVelocityDerivatives(ConstVecXRef       q,
                                                   ConstVecXRef       v,
                                                   const std::string &frame,
                                                   bool local = false) const;

    std::pair<MatX, MatX> frameVelocityDerivatives(ConstVecXRef q,
                                                   ConstVecXRef v,
                                                   const uint   frame_id,
                                                   bool local = false) const;

    // Output-buffer version of the above; `dVdq`/`dVdv` must already be sized
    // (6 x nv)
    void frameVelocityDerivatives(ConstVecXRef q, ConstVecXRef v,
                                  const std::string &frame, bool local,
                                  MatXRef dVdq, MatXRef dVdv) const;

    void frameVelocityDerivatives(ConstVecXRef q, ConstVecXRef v,
                                  const uint frame_id, bool local, MatXRef dVdq,
                                  MatXRef dVdv) const;

    const VecX inverseKinematics(const VecX        &desired_translation,
                                 const MatX        &desired_rotation,
                                 const std::string &joint);

    const VecX forwardDynamics(ConstVecXRef q, ConstVecXRef v,
                               ConstVecXRef tau) const;

    const VecX forwardDynamics(
      ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
      const std::unordered_map<std::string, std::vector<Vec3>> &forces) const;

    const VecX forwardDynamics(ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
                               const std::vector<Vec6> &joint_forces) const;

    // Output-buffer versions of the above; `ddq` must already be sized (nv)
    void forwardDynamics(ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
                         VecXRef ddq) const;

    void forwardDynamics(
      ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
      const std::unordered_map<std::string, std::vector<Vec3>> &forces,
      VecXRef                                                   ddq) const;

    void forwardDynamics(ConstVecXRef q, ConstVecXRef v, ConstVecXRef tau,
                         const std::vector<Vec6> &joint_forces,
                         VecXRef                  ddq) const;

    const VecX inverseDynamics(ConstVecXRef q, ConstVecXRef v,
                               ConstVecXRef a) const;

    const VecX inverseDynamics(
      ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
      const std::unordered_map<std::string, std::vector<Vec3>> &forces) const;

    const VecX inverseDynamics(ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
                               const std::vector<Vec6> &joint_forces) const;

    // Output-buffer versions of the above; `tau` must already be sized (nv)
    void inverseDynamics(ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
                         VecXRef tau) const;

    void inverseDynamics(
      ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
      const std::unordered_map<std::string, std::vector<Vec3>> &forces,
      VecXRef                                                   tau) const;

    void inverseDynamics(ConstVecXRef q, ConstVecXRef v, ConstVecXRef a,
                         const std::vector<Vec6> &joint_forces,
                         VecXRef                  tau) const;

    const void inverseDynamicsDerivatives(
      const Eigen::VectorXd &q, const Eigen::VectorXd &v,
      const Eigen::VectorXd &a, Eigen::MatrixXd &rnea_partial_dq,
      Eigen::MatrixXd &rnea_partial_dv, Eigen::MatrixXd &rnea_partial_da) const;

    const void inverseDynamicsDerivatives(
      const Eigen::VectorXd &q, const Eigen::VectorXd &v,
      const Eigen::VectorXd                       &a,
      const std::vector<Eigen::Vector<double, 6>> &fext,
      Eigen::MatrixXd &rnea_partial_dq, Eigen::MatrixXd &rnea_partial_dv,
      Eigen::MatrixXd &rnea_partial_da) const;

    // Get a frame jacobian based on the XML model dynamics
    const MatX frameJacobian(ConstVecXRef q, const std::string &frame,
                             bool local = false) const;

    const MatX frameJacobian(ConstVecXRef q, const uint frame_id,
                             bool local = false) const;

    // Output-buffer version of the above; `J` must already be sized (6 x nv)
    void frameJacobian(ConstVecXRef q, const std::string &frame, bool local,
                       MatXRef J) const;

    void frameJacobian(ConstVecXRef q, const uint frame_id, bool local,
                       MatXRef J) const;

    // Get frame jacobian (assuming computeJointJacobians has been called, with
    // no dynamics pass at another point since)
    const MatX frameJacobian(const std::string &frame,
                             bool               local = false) const;

    const MatX frameJacobian(const uint frame_id, bool local = false) const;

    // Output-buffer version of the above; `J` must already be sized (6 x nv)
    void frameJacobian(const std::string &frame, bool local, MatXRef J) const;

    void frameJacobian(const uint frame_id, bool local, MatXRef J) const;

    // Get model center of mass for the given configuration
    const Vec3 centerOfMass(ConstVecXRef q) const;

    // Get model center of mass jacobian for the given configuration
    const MatX jacobianCenterOfMass(ConstVecXRef q) const;

    // Output-buffer version of the above; `J` must already be sized (3 x nv)
    void jacobianCenterOfMass(ConstVecXRef q, MatXRef J) const;

    /** Returns a stacked vector of the current values of the loaded model's
     * dynamic parameters for every link
     * This consist of n vectors of size 10, containing the following:
     * $\boldsymbol{v} = [m, m_{c,x}, m_{c,y}, m_{c_z}, I_{xx}, I_{xy}, I_{yy}, I_{xz}, I_{yz}, I_{zz}]^\top$ for each link
     */
    const VecX getAllDynamicParameters() const;

    /** Sets the dynamic parameters for every link of the loaded model to the
     * provided stacked vector
     * Input:
     *  - `parameters`: A stacked vector of the dynamic parameters for each 
     *     link of the model
     */
    void setAllDynamicParameters(const VecX &parameters);

    /** Computes and returns the joint torque regressor matrix linking the joint 
     * torque to the dynamic parameters of each link for the given 
     * configuration, velocity and acceleration
     * Input:
     *  - `q`: The model configuration
     *  - `v`: The model velocity
     *  - `a`: The model acceleration
     * 
     * Returns: The joint torque regressor matrix
     */
    const MatX getJointTorqueRegressor(ConstVecXRef q, ConstVecXRef v,
                                       ConstVecXRef a) const;

    VecX difference(ConstVecXRef q0, ConstVecXRef q1) const;

    // Output-buffer version of the above; `out` must already be sized (nv)
    void difference(ConstVecXRef q0, ConstVecXRef q1, VecXRef out) const;

    // The configuration q moved by the tangent step v, the inverse of
    // difference; `out` must already be sized (nq)
    void integrate(ConstVecXRef q, ConstVecXRef v, VecXRef out) const;

    void dDifference(ConstVecXRef q0, ConstVecXRef q1, MatX &J,
                     const uint arg_pos) const;

    /** Jacobian of the coefficients of integrate(q, v) with respect to v at
     * v = 0, so that integrate(q, dv) is about q + J dv
     * It turns the gradient g of a function of the coefficients of q into the
     * gradient J^T g with respect to the tangent perturbation of q
     * `J` must already be sized (nq x nv)
     */
    void integrateCoeffWiseJacobian(ConstVecXRef q, MatX &J) const;

    // Return the actuated part (nu x nu) of a matrix (nv x nv)
    MatX getMatrixActuatedPart(const MatX &M) const;

    // Output-buffer version of getMatrixActuatedPart; `out` must already be
    // sized (nu x nu) and is written in place, avoiding an allocation
    void getMatrixActuatedPart(const MatX &M, MatXRef out) const;

    /** Returns the full acceleration vector
     * Input:
     *  - `x`: The model state
     *  - `u`: The model controls
     *  - `stage_forces`: The forces the force part of `u` refers to (see
     *     stageForces); not used in InverseDynamics mode
     *
     * Note: For InverseDynamics mode, this function is trivial, since it only
     * returns the non-force part of the control vector
     * Note: XML-based function
     */
    VecX getFullAccelerationVector(ConstVecXRef x, ConstVecXRef u,
                                   const StageForces &stage_forces = {}) const;

    // Output-buffer version of the above; `a` must already be sized (nv)
    void getFullAccelerationVector(ConstVecXRef x, ConstVecXRef u, VecXRef a,
                                   const StageForces &stage_forces = {}) const;

    /** Derivatives of getFullAccelerationVector with respect to the state (x)
     * and controls (u)
     *
     * Output:
     *  - `da_dx`: derivative with respect to the state (nv x 2*nv)
     *  - `da_du`: derivative with respect to the controls (nv x u.size())
     */
    void getFullAccelerationVectorDerivatives(
      ConstVecXRef x, ConstVecXRef u, MatX &da_dx, MatX &da_du,
      const StageForces &stage_forces = {}) const;

    /** Returns the actuated-joint torque vector for the given state and
     * controls, accounting for the given forces
     *
     * For ForwardDynamics mode, this is the non-force part of the controls.
     * For InverseDynamics mode, this is the RNEA torque computed directly
     * from the (full) acceleration control. For ReducedInverseDynamics mode,
     * the full acceleration vector is reconstructed first (see
     * getFullAccelerationVector), and only the actuated joints' torque is
     * returned, since by construction the unactuated joints' torque is
     * always zero
     *
     * Input:
     *  - `x`: The model state
     *  - `u`: The model controls
     *  - `stage_forces`: The forces the force part of `u` refers to (see
     *     stageForces); not used in ForwardDynamics mode
     *
     * Note: XML-based function
     */
    VecX getActuatedTorqueVector(ConstVecXRef x, ConstVecXRef u,
                                 const StageForces &stage_forces = {}) const;

    // Output-buffer version of the above; `tau` must already be sized (nu)
    void getActuatedTorqueVector(ConstVecXRef x, ConstVecXRef u, VecXRef tau,
                                 const StageForces &stage_forces = {}) const;

    /** Derivatives of getActuatedTorqueVector with respect to the state (x)
     * and controls (u)
     *
     * Output:
     *  - `dtau_dx`: derivative with respect to the state (nu x 2*nv)
     *  - `dtau_du`: derivative with respect to the controls (nu x u.size())
     */
    void getActuatedTorqueVectorDerivatives(
      ConstVecXRef x, ConstVecXRef u, MatX &dtau_dx, MatX &dtau_du,
      const StageForces &stage_forces = {}) const;

    VecX randomState(const uint stage) const;
    VecX randomControls(const uint stage) const;

    // Set custom properties for non-XML models
    void setCustomProperties(const CustomProperties &custom_properties);

    // Whether custom properties have been set
    bool hasCustomProperties() const;

  protected:
    // Structure properties
    std::shared_ptr<dynamics_backend::ModelImpl>  _impl;
    Dimensions                                    _dims, _lin_dims;
    const double                                  _dt;
    const std::shared_ptr<terrain::Terrain>       _terrain;
    bool                                          _free_flyer;
    const SolverMode                              _solver_mode;
    const IntegrationScheme                       _integration;
    const bool                                    _ignore_innate;

    // Indices of joints that are actuated
    std::vector<uint> _actuated_joints;
    // Complement of `actuated_joints`
    std::vector<uint> _unactuated_joints;
    // Indices of joints that are bounded with constraints
    std::vector<uint> _bounded_joint_indices;
    // Map mapping joint indices to their offset in the configuration vector
    std::unordered_map<uint, uint> _bounded_joint_indices_to_config;
    // Map mapping joint indices to their offset in the tangent vector
    std::unordered_map<uint, uint> _bounded_joint_indices_to_tangent;

    // Configuration properties
    bool                                              _finalized = false;
    bool                                              _xml;
    CostsContainer                                    _costs;
    DynamicsContainer                                 _dynamics;
    ConstraintsContainer                              _constraints;
    std::vector<std::shared_ptr<stagewise::Function>> _functions;
    std::vector<StageForces>                          _stage_forces;

    // Optional custom properties for non-XML models
    bool             _has_custom_properties = false;
    CustomProperties _custom_properties {};

    // Helper functions

    // Shared implementation of addForce/addWrench/addThrust: pushes a new
    // Force of the given dimension onto the matching list of _stage_forces[k]
    std::shared_ptr<Force> _addForce(const uint k, const std::string &frame,
                                     const ForceDim dim);

    /** Calculates joint forces given an external force vector
     * Forces are expressed in their frames, so the joint forces don't depend
     * on the configuration
     * Input:
     *  - `f`: Stacked vector of external forces (the force part of the
     *    control vector): linear forces first, then wrenches, then thrusts
     *  - `force_data`: Vector of data about each linear force in `f`
     *  - `wrench_data`: Vector of data about each wrench in `f`
     *  - `thrust_data`: Vector of data about each thrust in `f`
     *
     * Output:
     *  - `joint_forces`: A vector of 6D forces, one for each of the model's
     *     joints; must already be sized (`_dims.total_joints`)
     */
    void _calculateJointForces(ConstVecXRef                      f,
                               const std::vector<const Force *> &force_data,
                               const std::vector<const Force *> &wrench_data,
                               const std::vector<const Force *> &thrust_data,
                               std::vector<Vec6> &joint_forces) const;

    /** Calculates joint forces and total force jacobian given a configuration
     * and an external force vector
     *
     * Same as _calculateJointForces, but also calculates the full force
     * jacobian
     *
     * Output:
     *  - `joint_forces`: Same as in _calculateJointForces
     *  - `Jf_full`: The full force jacobian; must already be sized (the force
     *     part of the controls x `_dims.nv`)
     *  - `frame_jac`: Scratch for the force frames' Jacobians
     */
    void _calculateJointForcesAndJacobian(
      ConstVecXRef q, ConstVecXRef f,
      const std::vector<const Force *> &force_data,
      const std::vector<const Force *> &wrench_data,
      const std::vector<const Force *> &thrust_data,
      std::vector<Vec6> &joint_forces, MatX &Jf_full, MatX &frame_jac) const;

    using DynamicsCache = dynamics_backend::DynamicsCache;

    /** The active dynamics cache, pointed at the given point
     * Its results are dropped unless they're for the same state, controls and
     * forces, and the same ignore flags on those
     *
     * The functions below compute a result for the cache's point only if it's
     * missing, after the results it depends on
     */
    DynamicsCache &_dynamicsCache(ConstVecXRef x, ConstVecXRef u,
                                  const StageForces &stage_forces) const;

    // Joint forces (`cache.fext`)
    void _ensureJointForces(DynamicsCache &cache) const;

    // Force Jacobian (`cache.Jf`), along with the joint forces
    void _ensureForceJacobian(DynamicsCache &cache) const;

    // Full acceleration (`cache.ddq`)
    template<bool FloatingBase, bool WithForces, SolverMode SM>
    void _ensureAcceleration(DynamicsCache &cache) const;

    // Torque at the full acceleration (`cache.tau`)
    template<bool FloatingBase, bool WithForces, SolverMode SM>
    void _ensureTorque(DynamicsCache &cache) const;

    // RNEA derivatives at the full acceleration (`cache.dtau_dq`,
    // `cache.dtau_dv` and `cache.dtau_da`)
    template<bool FloatingBase, bool WithForces, SolverMode SM>
    void _ensureTorqueDerivatives(DynamicsCache &cache) const;

    // Derivatives of the full acceleration: `cache.ddq_dq`, `cache.ddq_dv` and
    // `cache.Minv` in ForwardDynamics, and `cache.da_dq`, `cache.da_dv`,
    // `cache.da_daj`, `cache.da_df` and `cache.dtau_daj` in
    // ReducedInverseDynamics, along with the force Jacobian
    template<bool FloatingBase, bool WithForces, SolverMode SM>
    void _ensureAccelerationDerivatives(DynamicsCache &cache) const;

    // Writes the joint torques the non-force part of the controls applies in
    // ForwardDynamics, zero on the base and the unactuated joints, to ctrl,
    // which must already be sized (nv)
    template<bool FloatingBase>
    void _forwardDynamicsControls(ConstVecXRef u, VecXRef ctrl) const;

    /** Calculates the full acceleration vector for ReducedInverseDynamics mode
     * at the cache's point, where the non-force part of the controls is the
     * acceleration of each actuated joint
     *
     * Output:
     *  - `cache.ddq`: The full acceleration vector
     *  - `cache.M`, `cache.Muu`, `cache.Muj`, `cache.Muu_ldlt`: The mass
     *     matrix, its unactuated block and its unactuated-actuated block, and
     *     the factorization of the unactuated block
     *  - `cache.bias`: The torque at zero acceleration, joint forces included
     *
     * Ensures the joint forces first when there are forces
     */
    template<bool FloatingBase, bool WithForces>
    void _calculateReducedInverseFullAcceleration(DynamicsCache &cache) const;

    /** Calculates the derivatives of the acceleration vector for
     * ReducedInverseDynamics mode, with respect to q, v, aj (the actuated
     * accelerations) and f
     *
     * Ensures the torque derivatives first, along with the acceleration they
     * need, and the force Jacobian when there are forces
     *
     * Output:
     *  - `cache.dtau_daj`: The RNEA derivative with respect to the actuated
     *     part of the acceleration (aj)
     *  - `cache.da_dq`: The derivative of the full acceleration vector with
     *     respect to the configuration (q)
     *  - `cache.da_dv`: The derivative of the full acceleration vector with
     *     respect to the velocity (v)
     *  - `cache.da_daj`: The derivative of the full acceleration vector with
     *     respect to the actuated part of the acceleration
     *  - `cache.da_df`: The derivative of the full acceleration vector with
     *     respect to the forces
     */
    template<bool FloatingBase, bool WithForces>
    void _calculateReducedInverseFullAccelerationDerivatives(
      DynamicsCache &cache) const;

    /** Derivatives of getActuatedTorqueVectorDerivatives for
     * ReducedInverseDynamics mode: composes
     * _calculateReducedInverseFullAcceleration/Derivatives with the RNEA
     * torque derivatives (see getActuatedTorqueVectorDerivatives), then
     * restricts to the actuated joints' rows
     */
    template<bool FloatingBase, bool WithForces>
    void _getActuatedTorqueVectorReducedDerivatives(
      ConstVecXRef x, ConstVecXRef u, const StageForces &stage_forces,
      MatX &dtau_dx, MatX &dtau_du) const;

    /** Implementation of getFullAccelerationVectorDerivatives for the given
     * options, writing into `da_dx` and `da_du`, which must already be sized
     */
    template<bool FloatingBase, bool WithForces, SolverMode SM>
    void _getFullAccelerationVectorDerivatives(ConstVecXRef x, ConstVecXRef u,
                                               const StageForces &stage_forces,
                                               MatX &da_dx, MatX &da_du) const;

    // Functionality functions

    // Adds all joint angle, velocity and effort limits from XML as constraints
    void _buildXMLInnateConstraints(const Config &config);

    // Adds inverse dynamics torque constraints
    void _buildXMLIDTorqueConstraints(const Config &config);

    // Builds system dynamics from XML
    void _buildXMLDynamics(const Config &config);

    VecX _randomVector(const uint size, const double start = -5,
                       const double end = 5) const;

    /** Context for `_makeStageDynamics` for a given stage
     * Data:
     *  - `stage_forces`: The forces of this stage
     *  - `init_state`: Initial state for stage
     *  - `init_control`: Initial controls for stage
     *  - `nq`: The configuration size for this stage
     *  - `nv`: The velocity size for this stage
     *  - `nu`: The size of the non-force part of the controls for this stage
     *  - `force_width`: The size of the force part of the controls for this
     *     stage, i.e. `stage_forces.width()`
     *  - `actuated_joints`: Vector of indices of joints that are actuated
     *  - `floating_base`: Whether the model has a floating base for this stage
     */
    struct _StageDynamicsContext
    {
        StageForces       stage_forces;
        VecX              init_state;
        VecX              init_control;
        uint              nq, nv, nu, force_width;
        std::vector<uint> actuated_joints;
        std::string       stage_dynamics_name;
    };

    /** Makes the dynamics for a given stage with context `ctx` based on the
     * XML, according to the passed templated options
     * Options:
     *  - `FloatingBase`: Whether the model has a floating base
     *  - `WithForces`: Whether there are additional external forces for this
     *     stage
     *  - `SM`: The solver mode that should be used
     *  - `IS`: The integration scheme to be used for deriving the next state
     */
    template<bool FloatingBase, bool WithForces, SolverMode SM,
             IntegrationScheme IS>
    std::shared_ptr<stagewise::StageDynamics> _makeStageDynamics(
      const std::shared_ptr<const _StageDynamicsContext> &ctx) const;

    /** Context for `_makeStageConstraints` for a given stage
     * Data:
     *  - `stage_forces`: The forces of this stage
     *  - `nq`: The configuration size for this stage
     *  - `nv`: The velocity size for this stage
     *  - `nu`: The size of the non-force part of the controls for this stage
     *  - `force_width`: The size of the force part of the controls for this
     *     stage, i.e. `stage_forces.width()`
     *  - `njoints`: The number of actuated joints for this stage
     *  - `actuated_joints`: Vector of indices of joints that are actuated
     *  - `unactuated_joints`: Complement vector of `actuated_joints`
     *  - `stage_constraints_name`: Name given to the built constraints object
     *  - `lower_pos_bound`, `upper_pos_bound`: Lower/upper joint position
     *     bounds
     *  - `vel_bound`: Symmetric joint velocity bound
     *  - `tau_bound`: Symmetric joint torque bound
     */
    struct _StageInnateConstraintsContext
    {
        StageForces       stage_forces;
        uint              nq, nv, nu, force_width, njoints;
        std::vector<uint> actuated_joints, unactuated_joints;
        std::string       stage_constraints_name;
        VecX lower_pos_bound, upper_pos_bound, vel_bound, tau_bound;
    };

    /** Makes the innate constraints for a given stage with context `ctx` based
     * based on the XML, according to the passed templated options
     * Options:
     *  - `FloatingBase`: Whether the system includes a floating base or not
     *  - `IsTerminal`: Whether the stage is the terminal stage (no controls)
     *  - `DM`: The solver mode that should be used
     * 
     * @note
     * If the selected solver mode is InverseDynamics or ReducedInverseDynamics,
     * this function does not generate the required inverse dynamics constraints. 
     * `_makeStageIDTorqueConstraints` needs to also be called.
     */
    template<bool FloatingBase, bool IsTerminal,
             SolverMode SM = SolverMode::ForwardDynamics>
    std::shared_ptr<stagewise::StageConstraints> _makeStageInnateConstraints(
      const std::shared_ptr<const _StageInnateConstraintsContext> &ctx) const;

    /** Makes the inverse dynamics torque constraints required by the InverseDynamics
     * or ReducedInverseDynamics solver modes, based on the XML effort limits.
     * Options:
     *  - `FloatingBase`: Whether the system includes a floating base or not
     *  - `SM`: The solver mode, either InverseDynamics or
     *     ReducedInverseDynamics (where zero equality constraints are not
     *     added)
     *  - `WithForces`: Whether there are additional external forces for this
     *     stage
     *
     * @note
     * This function will only generate inverse dynamics torque constraints,
     * intended for use with the InverseDynamics mode. This function must be
     * called regardless of the value of the `ignore_innate_constraints` option,
     * since InverseDynamics mode always requires these constraints.
     */
    template<bool FloatingBase, SolverMode SM, bool WithForces = false>
    std::shared_ptr<stagewise::StageConstraints> _makeStageIDTorqueConstraints(
      const std::shared_ptr<const _StageInnateConstraintsContext> &ctx) const;
};
}
}

#include "src/model/Model.tpp"

#endif
