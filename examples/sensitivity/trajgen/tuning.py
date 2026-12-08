"""
Helpers shared by the tuning examples: gradient descent with a backtracking
line search, and a check of the gradient against finite differences over
re-solves

Both take a function evaluate(theta, with_gradient), which solves the problem
for the parameters theta and returns the loss and, when asked, its gradient.
A solve that fails returns an infinite loss
"""

import numpy as np


def descend(evaluate, theta, iterations, step, report):
    """
    Minimize the loss over theta by gradient descent

    Each iteration moves a distance step along the negative gradient,
    halving the step until the loss decreases enough, then doubles it for the
    next iteration. report(i, theta, loss, gradient) is called before each
    iteration and once at the end
    """
    loss, gradient = evaluate(theta, True)

    i = 0
    while i < iterations:
        report(i, theta, loss, gradient)

        norm = np.linalg.norm(gradient)
        if norm == 0.0:
            break

        direction = -gradient / norm
        while step > 1e-6:
            candidate = theta + step * direction
            candidate_loss, _ = evaluate(candidate, False)
            # Armijo condition on the normalized direction
            if candidate_loss <= loss - 1e-4 * step * norm:
                break
            step /= 2.0
        else:
            print("Line search failed, stopping")
            break

        theta = candidate
        loss, gradient = evaluate(theta, True)
        step *= 2.0
        i += 1

    report(i, theta, loss, gradient)
    return theta


def check_gradient(evaluate, theta, names, h=1e-4):
    """
    Compare the gradient at theta with central differences of the loss,
    two re-solves per parameter
    """
    _, gradient = evaluate(theta, True)

    print(f"{'parameter':>24} {'sensitivity':>14} {'finite diff':>14}")
    for i, name in enumerate(names):
        offset = np.zeros_like(theta)
        offset[i] = h
        plus, _ = evaluate(theta + offset, False)
        minus, _ = evaluate(theta - offset, False)
        print(f"{name:>24} {gradient[i]:>14.6e} {(plus - minus) / (2.0 * h):>14.6e}")
