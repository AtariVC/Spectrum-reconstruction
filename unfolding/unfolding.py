import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt


def bayesian_unfolding(A, c_in, b_prior=None, n_iterations=1000, epsilon=1e-10):
    """
    Iterative Bayesian unfolding (D'Agostini method).

    Parameters:
    - A: (m, n) response matrix (detector bins × true bins)
    - c: (m,) observed counts (must be non-negative)
    - b_prior: (n,) prior on true spectrum (default: uniform)
    - n_iterations: number of iterations (acts as regularization)
    - epsilon: small number to avoid division by zero

    Returns:
    - b_unfolded: (n,) estimated true spectrum (non-negative)
    """
    #m, n = A.shape
    #assert c.shape == (m,), "c must be length m"
    c = c_in.copy().flatten()
    n = c.shape[0]

    # Normalize response matrix per true bin (conditional probability P(det=i | true=j))
    # Important: even if A has column sums > 1, we treat A[:,j] as proportional to probability
    # We normalize so that each column sums to 1 (or keep as weights — both variants exist)
    # Here we follow the generalized approach that works even with non-conservation:
    # We do NOT normalize A; instead, we use raw A and let the iteration handle scale.

    # But for numerical stability, we often work with normalized response:
    col_sums = np.sum(A, axis=0)  # total detected per true particle
    # Avoid zero columns
    col_sums = np.where(col_sums == 0, 1.0, col_sums)
    P = A / col_sums  # P[i,j] = P(det=i | true=j)

    # Initial prior (must be > 0 everywhere to avoid zero traps)
    if b_prior is None:
        b = np.ones(n)
    else:
        b = np.array(b_prior, dtype=float)
    b = np.clip(b, epsilon, None)  # ensure positivity

    # Iterative update
    for it in range(n_iterations):
        # Expected observed counts from current estimate
        c_exp = A @ b  # note: use original A (not P) to preserve total yield!
        c_exp = np.clip(c_exp, epsilon, None)

        # Bayes' theorem: P(true=j | det=i) ∝ P(det=i | true=j) * b_j
        # Compute migration weights
        # Shape: (m, n)
        weights = (P * b) / c_exp[:, np.newaxis]  # broadcasting: (m,n)/(m,1) → (m,n)

        # Update b: sum over detected bins
        b = np.sum(weights * c[:, np.newaxis], axis=0)
        b = np.clip(b, epsilon, None)  # enforce positivity

    return b


# Modified Richardson-Lucy for Poisson multiplicative process
def rl_unfold(A, c, n_iter=100, b_init=None):
    n_bins = A.shape[1]
    if b_init is None:
        b_init = np.ones(n_bins)
    b = b_init.copy()

    # Precompute column sums (expected total detections per input particle)
    col_sums = A.sum(axis=0)

    for it in range(n_iter):
        # Current prediction
        c_pred = A @ b
        # Avoid division by zero
        ratio = c / (c_pred + 1e-12)
        # Update
        b = b * (A.T @ ratio) / col_sums

        # Optional: add smoothing every few iterations
        if it % 10 == 0:
            b = np.convolve(b, [0.25, 0.5, 0.25], mode='same')

    return b

# For better regularization — Tikhonov with Poisson loss
def tikhonov_poisson(A, c, lambda_smooth = 1e-2):
    '''
    '''
    # inner service function
    def poisson_loss(b, A, c, lambda_smooth = 0.01):
        c_pred = A @ b
        # Poisson negative log-likelihood
        loss = np.sum(c_pred - c * np.log(c_pred + 1e-12))
        # Smoothness regularization
        smooth = lambda_smooth * np.sum((b[1:] - b[:-1]) ** 2)
        return loss + smooth

    # Constrained optimization
    n_bins = A.shape[1]
    b0 = np.full(n_bins, 1)  # Initial guess (positive)
    # for i in range(n_bins):
    #     if i >= 6:
    #         b0[i] /= (2 ** i)
    bounds = [(0, None)] * n_bins  # Non-negativity
    res = minimize(poisson_loss, b0, args=(A, c, lambda_smooth), bounds=bounds, method='L-BFGS-B')
    b_est = res.x
    return b_est


# Richardson-Lucy algorithm (with non-negativity built in):
def richardson_lucy(A, c_in, iterations=100000):

    c = c_in.copy().flatten()
    x = np.ones_like(c)  # Initial guess (positive)

    for it in range(iterations):
        # R·x (forward projection)
        forward = A @ x
        # Avoid division by zero
        forward[forward < 1e-12] = 1e-12
        # Ratio of measured to predicted
        ratio = c / forward
        # Backproject and update
        x = x * (A.T @ ratio)

        # Optional: add smoothing every few iterations
        if it % 10 == 0:
            x = np.convolve(x, [0.25, 0.5, 0.25], mode='same')
    return x


def richardson_lucy_unfolding(A, c_in, n_iter=100000, b_init=None, epsilon=1e-12):
    """
    Richardson-Lucy unfolding algorithm with built-in non-negativity.

    Solves: c = A @ b  (in Poisson sense) for b >= 0.

    Parameters
    ----------
    A : (m, n) array
        Response matrix: A[i, j] = expected detector counts in bin i per unit true flux in bin j.
        Must be non-negative.
    c : (m,) array
        Observed detector counts (non-negative).
    n_iter : int
        Number of iterations (acts as regularization; stop early to avoid noise amplification).
    b_init : (n,) array, optional
        Initial guess for b. Default: uniform positive vector.
    epsilon : float
        Small number to avoid division by zero.

    Returns
    -------
    b : (n,) array
        Estimated true flux (non-negative).
    """
    A = np.asarray(A, dtype=float)
    c = np.asarray(c_in, dtype=float)

    if np.any(A < 0) or np.any(c < 0):
        raise ValueError("A and c must be non-negative")

    m, n = A.shape
    if c.shape != (m,):
        raise ValueError("c must have length equal to number of rows in A")

    # Initial guess (must be > 0 everywhere)
    if b_init is None:
        b = np.full_like(c, 1000)  # Initial guess (positive)
        for i in range(b.size):
            if i >= 6:
                b[i]/=(2 ** i)
    else:
        b = np.asarray(b_init, dtype=float)
        if np.any(b <= 0):
            b = np.clip(b, epsilon, None)

    # Iterative update
    for it in range(n_iter):
        # Forward projection: expected detector counts
        c_est = A @ b
        c_est = np.clip(c_est, epsilon, None)  # avoid division by zero

        # Compute correction factor: A^T (c / c_est)
        correction = A.T @ (c / c_est)

        # Update b (element-wise multiplication)
        #b = b * correction / (A.T @ np.ones_like(c))
        b = b * correction
        b = np.clip(b, epsilon, None)  # enforce positivity

    return b

#--------------------------------------------------------------------------------------
#
#  Unfold observed detector counts using Tikhonov regularization.
#
#--------------------------------------------------------------------------------------
def tikhonov_unfolding(A, c_in, order=0, lam=1e-2):
    """
    Unfold observed detector counts using Tikhonov regularization.

    Solves: min_b ||A b - c||^2 + lam * ||L b||^2  subject to b >= 0 (optional)
    Note: This version does NOT enforce non-negativity by default (add if needed).

    Parameters
    ----------
    A : array_like, shape (m, n)
        Detector response matrix (m detector bins, n true energy bins).
    c : array_like, shape (m,)
        Observed detector counts (non-negative).
    order : {0, 1, 2}, optional
        Regularization order:
        - 0: zeroth-order (penalize magnitude, L = I)
        - 1: first-order (penalize first differences, smoothness)
        - 2: second-order (penalize second differences, curvature)
    lam : float, optional
        Regularization parameter λ > 0. Default: 1e-2.

    Returns
    -------
    b : ndarray, shape (n,)
        Estimated true particle flux (may contain small negative values;
        clip to zero if physical non-negativity is required).

    Notes
    -----
    - No non-negativity constraint is applied. For physical results,
      use: b = np.clip(tikhonov_unfolding(...), 0, None)
    - The system solved is: (A^T A + λ L^T L) b = A^T c
    """
    A = np.asarray(A, dtype=float)
    c = np.asarray(c_in, dtype=float)

    if A.ndim != 2:
        raise ValueError("A must be a 2D array")
    if c.ndim != 1:
        raise ValueError("c must be a 1D array")
    if A.shape[0] != c.shape[0]:
        raise ValueError("Number of rows in A must match length of c")

    m, n = A.shape

    if order == 0:
        # L = I (n x n)
        L = np.eye(n)
    elif order == 1:
        # First-order differences: L is (n-1) x n
        if n < 2:
            L = np.eye(n)
        else:
            L = np.zeros((n - 1, n))
            for i in range(n - 1):
                L[i, i] = -1
                L[i, i + 1] = 1
    elif order == 2:
        # Second-order differences: L is (n-2) x n
        if n < 3:
            L = np.eye(n)
        else:
            L = np.zeros((n - 2, n))
            for i in range(n - 2):
                L[i, i] = 1
                L[i, i + 1] = -2
                L[i, i + 2] = 1
    else:
        raise ValueError("order must be 0, 1, or 2")

    # Build normal equations: (A^T A + lam * L^T L) b = A^T c
    ATA = A.T @ A
    LTL = L.T @ L
    rhs = A.T @ c

    # Solve the linear system
    try:
        b = np.linalg.solve(ATA + lam * LTL, rhs)
    except np.linalg.LinAlgError:
        # Fallback to least-squares if singular
        b = np.linalg.lstsq(ATA + lam * LTL, rhs, rcond=None)[0]

    return b

def plot_lcurve(A, c_obs, order = 0):
    '''
    Plot L-curve for Automatic Corner Detection. The "corner" is where the L-curve has maximum curvature.
    Computes Tikhonov-regularized solutions for a range of regularization parameters

    :param A:
    :param c_obs:
    :return:
    '''

    m, n = A.shape

    if order == 0:
        # L = I (n x n)
        L = np.eye(n)
    elif order == 1:
        # First-order differences: L is (n-1) x n
        if n < 2:
            L = np.eye(n)
        else:
            L = np.zeros((n - 1, n))
            for i in range(n - 1):
                L[i, i] = -1
                L[i, i + 1] = 1
    elif order == 2:
        # Second-order differences: L is (n-2) x n
        if n < 3:
            L = np.eye(n)
        else:
            L = np.zeros((n - 2, n))
            for i in range(n - 2):
                L[i, i] = 1
                L[i, i + 1] = -2
                L[i, i + 2] = 1
    else:
        raise ValueError("order must be 0, 1, or 2")

    # Range of lambda values (log-spaced)
    lambdas = np.logspace(-6, 2, 50)  # from 1e-6 to 1e2


    # Sweep Over λ and Compute Norms
    residual_norms = []
    regularization_norms = []
    solutions = []

    for lam in lambdas:
        # # Solve (A^T A + λ L^T L) b = A^T c
        # ATA = A.T @ A
        # LT_L = L.T @ L
        # rhs = A.T @ c_obs
        # try:
        #     b_lam = np.linalg.solve(ATA + lam * LT_L, rhs)
        # except np.linalg.LinAlgError as e:
        #     print("Error:", e)
        #     # Fallback to least-squares if singular
        #     b_lam = np.linalg.lstsq(ATA + lam * LT_L, rhs, rcond=None)[0]
        b_lam = tikhonov_unfolding(A, c_obs, order=0, lam=lam)

        # Store solution and norms
        residual = A @ b_lam - c_obs
        reg_term = L @ b_lam

        residual_norms.append(np.linalg.norm(residual))
        regularization_norms.append(np.linalg.norm(reg_term))
        solutions.append(b_lam)

    # Plot the L-Curve
    # Convert to log scale
    log_residual = np.log10(residual_norms)
    log_regularization = np.log10(regularization_norms)

    plt.figure(figsize=(8, 6))
    plt.plot(log_regularization, log_residual, 'bo-')
    plt.xlabel(r'$\log_{10} \|L b_\lambda\|$')
    plt.ylabel(r'$\log_{10} \|A b_\lambda - c\|$')
    plt.title('L-curve for Tikhonov Regularization')
    plt.grid(True)

    # Optional: highlight a few points
    for i in [0, len(lambdas) // 2, -1]:
        plt.plot(log_regularization[i], log_residual[i], 'ro')
        plt.text(log_regularization[i], log_residual[i], f' λ={lambdas[i]:.1e}')

    plt.show()

    # Compute curvature (approximate)
    x = np.array(log_regularization)
    y = np.array(log_residual)

    # First derivatives
    dx = np.diff(x)
    dy = np.diff(y)
    d2x = np.diff(dx)
    d2y = np.diff(dy)

    # Extend to same length
    dx = np.concatenate([[dx[0]], dx])
    dy = np.concatenate([[dy[0]], dy])
    d2x = np.concatenate([[d2x[0]], d2x, [d2x[-1]]])
    d2y = np.concatenate([[d2y[0]], d2y, [d2y[-1]]])

    # Curvature κ = |x' y'' - y' x''| / (x'^2 + y'^2)^(3/2)
    num = np.abs(dx * d2y - dy * d2x)
    den = (dx ** 2 + dy ** 2) ** 1.5
    curvature = np.zeros_like(x)
    valid = den > 1e-12
    curvature[valid] = num[valid] / den[valid]

    # Find λ at maximum curvature
    corner_idx = np.argmax(curvature)
    lambda_opt = lambdas[corner_idx]
    b_opt = solutions[corner_idx]

    print(f"Optimal λ (L-curve corner): {lambda_opt:.2e}")

    # Plot corner
    plt.figure(figsize=(8, 6))
    plt.plot(log_regularization, log_residual, 'b.-')
    plt.plot(log_regularization[corner_idx], log_residual[corner_idx], 'ro', markersize=10,
             label=f'Optimal λ = {lambda_opt:.1e}')
    plt.xlabel(r'$\log_{10} \|L b_\lambda\|$')
    plt.ylabel(r'$\log_{10} \|A b_\lambda - c\|$')
    plt.title('L-curve with Corner Detection')
    plt.legend()
    plt.grid(True)
    plt.show()

