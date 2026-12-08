#ifndef SSQP_SOLVERS_SENSITIVITY_SSQP_SENSITIVITY_HPP
#define SSQP_SOLVERS_SENSITIVITY_SSQP_SENSITIVITY_HPP

#include <vector>

#include <Eigen/SparseCore>
#include <Eigen/SparseLU>

#include "types.hpp"
#include "solvers/ssqp.hpp"

namespace ssqp
{
namespace solvers
{
namespace sensitivity
{
/** SSQP sensitivity class
 * Differentiates the solution of an SSQP solve by implicit differentiation of
 * its KKT conditions, reading the solver's state after the solve.
 *
 * A constraint row is active when it is within a distance tolerance of one of
 * its bounds and its multiplier is larger than a multiplier tolerance. The
 * multipliers enter the Lagrangian as -mu^T c, so a positive multiplier holds
 * a row at its lower bound and a negative one at its upper bound. Equality
 * rows are always active, and the state-only rows of stage 0 never are, since
 * x_0 fixes them.
 */
class ssqp_sensitivity
{
  public:
    struct Params
    {
        // Rows whose multiplier is at most this large in magnitude are
        // inactive
        double active_multiplier_tolerance = 1e-6;
        // Rows farther than this from their bounds are inactive
        // Use -1.0 for the solver's constraint_tolerance
        double active_distance_tolerance = -1.0;
        // Step along each parameter tangent direction of the central
        // differences costs use when they have no analytic parameter gradient
        // product, about the cube root of the machine epsilon
        double parameter_step = 6e-6;

        static Params Default()
        {
            return {};
        }
    };

    // The bound an active row is at
    enum BoundSide
    {
        Lower,
        Upper,
        Equality,
    };

    struct ActiveRow
    {
        // Row of the stage's constraint difference vector
        uint      row;
        BoundSide side;
        // Its multiplier, plus those of the duplicate box rows merged into it
        double mu;
    };

    // Why a row breaks the KKT conditions
    enum RowIssue
    {
        // Past one of its bounds by more than the distance tolerance
        Violated,
        // Has a multiplier but is at neither bound
        FarFromBound,
        // Is at a bound, but its multiplier's sign points at the other one
        WrongSign,
    };

    struct FlaggedRow
    {
        uint     stage;
        uint     row;
        RowIssue issue;
    };

    /** Vector in the space of the KKT system
     * Holds the unknowns y, the rows of the residual F, the seed g or the
     * adjoint a, which share one layout. Each block pairs with a group of rows
     * of F
     *   x:      stationarity in x_k, as tangent perturbations of x_k
     *   u:      stationarity in u_k
     *   lambda: the dynamics from stage k to k + 1
     *   mu:     constraint row i of stage k, for the active rows
     *
     * The stages are those of ssqp::Guess, so that stage k is stage k in every
     * block. The entries that are not unknowns are zero in an adjoint and
     * ignored in a seed. These are x at stage 0, lambda at the last stage and
     * mu at the inactive rows, the merged duplicates and the state-only rows of
     * stage 0
     *
     * A seed holds the gradient of the loss with respect to each unknown. The
     * x blocks are with respect to the tangent perturbation of x_k, so a loss
     * on the coefficients of the configuration q, with gradient g, gives J^T g
     * for the configuration part, with J from Model::integrateCoeffWiseJacobian.
     * The lambda and mu blocks are with respect to the multipliers in the
     * solver's signs, where a positive mu holds a row at its lower bound, and
     * a merged row's entry is with respect to its merged multiplier. The loss's
     * gradient with respect to x_0 is not part of the seed and adds to the
     * result of initialStateGradient instead
     */
    struct KKTVector
    {
        FlatVec x, u, lambda, mu;

        // Initialize a zero vector from the model non-linear and linear
        // dimensions
        KKTVector(const model::Dimensions &dims,
                  const model::Dimensions &lin_dims);
    };

    // Blocks of the KKT matrix for a non-terminal stage
    struct KKTStage
    {
        // Hessian of the Lagrangian, at the returned guess and multipliers
        MatX Qxx, Qxu, Quu;
        // Dynamics Jacobians, without the configuration difference map of
        // XML models
        MatX A, B;
        // Jacobians of the active rows in their first rows, in the order of
        // activeRows(k)
        // They keep every row of the stage, so the rows past the active ones
        // are unused
        MatX D, E;
    };

    /** KKT matrix of the solution
     * Holds the blocks of K = dF/dy, stage by stage in the layout of
     * KKTVector. The constraint blocks follow the solver's sign convention,
     * so K holds -D^T in the stationarity rows and D in the active rows, and
     * is not symmetric. The x_{k+1} columns of the dynamics rows are -I and
     * are not stored
     *
     * x_0 is not an unknown, so the x blocks of stage 0 are not part of K.
     * They are kept for the derivative with respect to x_0
     */
    struct KKTMatrix
    {
        std::vector<KKTStage> stages;

        // Terminal stage
        MatX Qxx_t, Dt;
    };

    ssqp_sensitivity(const ssqp   &solver,
                     const Params &params = Params::Default());

    /** Read the solver's last solve
     * Finds its active set, builds K and factors it, and returns the state the
     * solve returned, which tells how close its guess is to a KKT point.
     *
     * Throws if there was no solve, if its returned guess was never checked,
     * which happens when it reaches max_iter with skip_last_termination_check
     * set, or if K is singular
     */
    SolverState update();

    // State the solve read by the last update returned
    SolverState state() const;

    // The solver whose solves update reads
    const ssqp &solver() const;

    // Active rows of stage k, where stage horizon is the terminal one
    // Duplicate box rows bounding the same entry on the same side are merged
    // into the first of them
    const std::vector<ActiveRow> &activeRows(const uint k) const;

    // Rows that break the KKT conditions in the last update
    const std::vector<FlaggedRow> &flaggedRows() const;

    // KKT matrix built by the last update
    const KKTMatrix &kkt() const;

    /** Adjoint a of the loss with seed g, the solution of K^T a = g, written
     * to out
     * out must have the model's dimensions, and is zero on the entries that
     * are not unknowns
     */
    void adjoint(const KKTVector &seed, KKTVector &out) const;

    /** Gradient of the loss with respect to the initial state x_0, given the
     * adjoint a of the loss, written to out
     * The result accounts only for the solution moving with x_0. If the loss
     * also reads x_0 directly, the caller must add the loss's own gradient
     * with respect to x_0 to it
     *
     * It is with respect to a tangent perturbation of x_0, so it has the size
     * of the tangent state. A loss gradient on the coefficients of the
     * configuration is converted in the same way as the seed (see KKTVector)
     * before it is added
     */
    void initialStateGradient(const KKTVector &adjoint, VecX &out) const;

    /** Gradient of the loss with respect to the parameters of cost, given the
     * adjoint a of the loss, written to out
     * The result accounts only for the solution moving with the parameters. If
     * the loss also reads the parameters directly, the caller must add the
     * loss's own gradient with respect to them to it
     *
     * One cost object can sit on several stages, or more than once on one
     * stage, and all of them share its parameters, so the result sums the
     * contributions of every place it sits. It is with respect to a tangent
     * perturbation of the parameters, so it has parameter_diff_size entries
     *
     * Costs without an analytic parameter gradient product use central
     * differences, which set their parameters while they run
     */
    void costGradient(const KKTVector             &adjoint,
                      model::stagewise::StageCost &cost, VecX &out);

  protected:
    const ssqp &_solver;
    Params      _params;

    SolverState _state = ONGOING;

    std::vector<std::vector<ActiveRow>> _active_rows;
    std::vector<FlaggedRow>             _flagged_rows;

    // Room from a stage's constraints to their lower and upper bounds
    VecX _lower_room, _upper_room;

    KKTMatrix _kkt;

    // Negated multipliers of a stage's active rows, zero on the other rows
    VecX _neg_mu;

    // A cost's parameter gradient product with the adjoint on one stage
    VecX _stage_parameter_gradient;

    // Where each stage's blocks start in the compact vectors of the KKT
    // system, which hold the unknowns only, stage by stage in the order x, u,
    // mu, lambda
    std::vector<uint> _x_offset, _u_offset, _mu_offset, _lambda_offset;

    // K^T, built from its entries, and its factorization
    std::vector<Eigen::Triplet<double>>          _kkt_entries;
    Eigen::SparseMatrix<double>                  _kkt_transpose;
    Eigen::SparseLU<Eigen::SparseMatrix<double>> _kkt_lu;

    // Compact seed and adjoint
    mutable VecX _compact_seed, _compact_adjoint;

    void _find_active_set();
    void _merge_box_duplicates(const uint k);

    // Evaluate the Hessian blocks of K at the returned guess
    void _evaluate_hessians();
    // Copy the Jacobian blocks of K from the solver's QP
    void _gather_jacobians();
    // Fill _neg_mu for stage k
    void _set_neg_mu(const uint k);
    // Copy the rows of a stage k constraint Jacobian that belong to its active
    // rows into the first rows of out
    void _copy_active_rows(const MatX &all, const uint k, MatX &out) const;
    // Assemble K^T in the compact layout and factor it
    void _factor_kkt();
    // Add a block of K whose rows start at row and columns at col
    template<typename Derived>
    void _add_kkt_block(const uint row, const uint col,
                        const Eigen::MatrixBase<Derived> &block);
};
}
}
}

#endif
