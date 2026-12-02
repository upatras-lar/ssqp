#ifndef SSQP_SOLVERS_SSQP_SENSITIVITY_HPP
#define SSQP_SOLVERS_SSQP_SENSITIVITY_HPP

#include <vector>

#include "types.hpp"
#include "solvers/ssqp.hpp"

namespace ssqp
{
namespace solvers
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

    ssqp_sensitivity(const ssqp   &solver,
                     const Params &params = Params::Default());

    /** Read the solver's last solve
     * Finds its active set and returns the state the solve returned, which
     * tells how close its guess is to a KKT point.
     *
     * Throws if there was no solve, or if its returned guess was never
     * checked, which happens when it reaches max_iter with
     * skip_last_termination_check set
     */
    SolverState update();

    // State the solve read by the last update returned
    SolverState state() const;

    // Active rows of stage k, where stage horizon is the terminal one
    // Duplicate box rows bounding the same entry on the same side are merged
    // into the first of them
    const std::vector<ActiveRow> &activeRows(const uint k) const;

    // Rows that break the KKT conditions in the last update
    const std::vector<FlaggedRow> &flaggedRows() const;

  protected:
    const ssqp &_solver;
    Params      _params;

    SolverState _state = ONGOING;

    std::vector<std::vector<ActiveRow>> _active_rows;
    std::vector<FlaggedRow>             _flagged_rows;

    // Room from a stage's constraints to their lower and upper bounds
    VecX _lower_room, _upper_room;

    void _find_active_set();
    void _merge_box_duplicates(const uint k);
};
}
}

#endif
