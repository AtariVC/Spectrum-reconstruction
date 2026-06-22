import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import poisson


class DAgostiniUnfolding:
    """
    Implementation of D'Agostini's Iterative Bayesian Unfolding

    Based on: G. D'Agostini, Nucl. Instr. Meth. A362 (1995) 487-498

    Key features:
    - Handles detector response with migration and efficiency
    - Accounts for secondary particle production (non-conservation)
    - Regularization through early stopping
    - Proper error propagation
    """

    def __init__(self, response_matrix, prior_type='flat'):
        """
        Parameters:
        -----------
        response_matrix : np.ndarray (m x n)
            Detector response matrix A, where A[i,j] = P(measured bin i | true bin j)
            Columns should sum to efficiency (can be >1 for multiplicative processes)
        prior_type : str
            Type of prior: 'flat', 'mc', or 'uniform'
        """
        self.A = response_matrix.copy()
        self.m, self.n = self.A.shape

        # Normalize columns to get conditional probabilities P(measured|true)
        # But careful: if sum > 1 (multiplicative), we shouldn't normalize fully
        # Instead, keep as expected counts per true particle
        self.col_sums = self.A.sum(axis=0)

        # For Bayesian unfolding, we need P(true|measured)
        # We'll compute this iteratively starting from prior
        self.prior_type = prior_type

    def _initialize_prior(self, prior_input=None):
        """Initialize prior distribution for true spectrum"""
        if prior_input is not None:
            # User-provided prior
            prior = prior_input.copy()
        elif self.prior_type == 'flat':
            # Flat prior
            prior = np.ones(self.n) / self.n
        elif self.prior_type == 'uniform':
            # Uniform in expectation (common in particle physics)
            prior = np.ones(self.n)
        elif self.prior_type == 'mc':
            # Monte Carlo prior (requires MC input)
            raise ValueError("MC prior needs to be provided via prior_input")
        else:
            prior = np.ones(self.n)

        # Normalize to sum to 1 for probability distribution
        prior = prior / prior.sum()
        return prior

    def unfold(self, measured_data, n_iterations=4, prior_input=None,
               efficiency_correction=True, early_stopping=True):
        """
        Perform iterative Bayesian unfolding

        Parameters:
        -----------
        measured_data : np.ndarray (m,)
            Measured spectrum (c)
        n_iterations : int
            Number of iterations (acts as regularization)
        prior_input : np.ndarray (n,) or None
            Initial guess for true spectrum
        efficiency_correction : bool
            Apply efficiency correction in final step
        early_stopping : bool
            Stop if results stabilize

        Returns:
        --------
        dict with keys:
            'unfolded' : estimated true spectrum
            'errors' : statistical uncertainties
            'response_corrected' : unfolded after efficiency correction
            'iterations' : results at each iteration
        """
        # Store measured data
        c = measured_data.copy().astype(float)

        # Initialize prior
        b_prior = self._initialize_prior(prior_input)

        # Store iteration results
        b_iter = [b_prior.copy()]

        # Start with prior as first estimate
        b_current = b_prior.copy()

        # Main iteration loop
        for iteration in range(1, n_iterations + 1):
            # 1. Compute expected measured distribution given current truth estimate
            # Normalize current truth estimate to total measured counts
            # This is D'Agostini's renormalization trick
            b_scaled = b_current * c.sum() / b_current.sum()

            # 2. Compute expected measured counts
            c_expected = self.A @ b_scaled

            # 3. Compute migration matrix M where M[i,j] = P(true j | measured i)
            # Using Bayes theorem: P(true|meas) = P(meas|true) * P(true) / P(meas)

            # First compute P(meas|true) matrix
            # This is just our response matrix normalized per true particle
            # But careful: our A is in counts, not probabilities
            P_meas_true = self.A / (self.col_sums + 1e-12)  # Normalized per true particle

            # Compute P(meas) = sum_j P(meas|true_j) * P(true_j)
            # Using current estimate of P(true) = b_current / sum(b_current)
            P_true_current = b_current / (b_current.sum() + 1e-12)

            # Denominator for Bayes: P(meas_i) = sum_j P(meas_i|true_j) * P(true_j)
            P_meas = P_meas_true @ P_true_current

            # 4. Compute posterior P(true|meas) using Bayes
            P_true_meas = np.zeros((self.n, self.m))
            for i in range(self.m):  # measured bins
                for j in range(self.n):  # true bins
                    if P_meas[i] > 0:
                        P_true_meas[j, i] = (P_meas_true[i, j] * P_true_current[j] / (P_meas[i] + 1e-12))

            # Normalize columns (each measured bin should give probability over true bins)
            col_sums_P = P_true_meas.sum(axis=0)
            P_true_meas = P_true_meas / (col_sums_P + 1e-12)

            # 5. Update estimate of true spectrum
            b_new = np.zeros(self.n)
            for j in range(self.n):  # true bins
                for i in range(self.m):  # measured bins
                    b_new[j] += c[i] * P_true_meas[j, i]

            # 5.1 Optional: add smoothing every few iterations
            # if iteration % 10 == 0:
            b_new = np.convolve(b_new, [0.01, 0.98, 0.01], mode='same')

            # 6. Store result
            b_current = b_new.copy()
            if efficiency_correction:
                b_iter.append(b_current.copy()/(self.col_sums + 1e-12))
            else:
                b_iter.append(b_current.copy())

            # Early stopping check
            if early_stopping and iteration > 1:
                # Check for convergence
                change = np.linalg.norm(b_iter[-1] - b_iter[-2]) / np.linalg.norm(b_iter[-2])
                if change < 1e-4:
                    print(f"Early stopping at iteration {iteration}, change={change:.2e}")
                    break

        # Apply efficiency correction if requested
        if efficiency_correction:
            # Correct for detection efficiency
            # For multiplicative case (col_sums > 1), this divides out the multiplication
            b_corrected = b_current / (self.col_sums + 1e-12)
        else:
            b_corrected = b_current.copy()

        # Estimate statistical errors using error propagation
        errors = self._estimate_errors(b_corrected, c, P_true_meas)

        return {
            'unfolded': b_current,
            'response_corrected': b_corrected,
            'errors': errors,
            'iterations': b_iter,
            'migration_matrix': P_true_meas,
            'n_iterations_used': len(b_iter) - 1
        }

    def _estimate_errors(self, b_est, c, P_true_meas):
        """
        Estimate statistical uncertainties using error propagation

        Simplified error propagation based on D'Agostini's recommendations
        """
        # For Poisson statistics in measured data
        # Variance in measured counts is c_i (for c_i > 0)
        var_measured = np.where(c > 0, c, 1.0)

        # Propagate to unfolded spectrum
        var_unfolded = np.zeros(self.n)
        for j in range(self.n):
            for i in range(self.m):
                var_unfolded[j] += P_true_meas[j, i] ** 2 * var_measured[i]

        # Add contribution from finite statistics in response matrix
        # (Simplified - in practice need MC statistics)
        errors = np.sqrt(var_unfolded)

        return errors

    def plot_iterations(self, result, true_spectrum=None):
        """Plot evolution of unfolded spectrum through iterations"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes = axes.flatten()

        iterations = result['iterations']
        n_plot = min(4, len(iterations))
        n_increment = len(iterations) // 4

        for i in range(n_plot):
            ax = axes[i]
            iteration_num = i*n_increment
            b_iter = iterations[iteration_num]

            ax.bar(range(self.n), b_iter, alpha=0.7, label=f'Iter {iteration_num}')

            if true_spectrum is not None and i == n_plot - 1:
                # Plot true spectrum on last subplot for comparison
                ax.plot(range(self.n), true_spectrum, 'r-', linewidth=2,
                        label='True spectrum')

            if i > 0:
                ax.set_yscale('log')
            ax.set_xlabel('Energy bin')
            ax.set_ylabel('Intensity')
            ax.set_title(f'Iteration {iteration_num}')
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig


# ============================================================================
# Example usage with your multiplicative response matrix
# ============================================================================

def create_example_response_matrix(n_bins=12):
    """
    Create a response matrix with secondary production:
    - High-energy particles can produce multiple detections
    - Upper triangular structure
    """
    A = np.zeros((n_bins, n_bins))

    # Diagonal: direct detection efficiency
    for i in range(n_bins):
        A[i, i] = 0.8 * np.exp(-i / 10)  # Efficiency decreases slightly with energy

    # Off-diagonal: secondary production
    # High energy particles produce lower energy secondaries
    for j in range(n_bins):  # True energy bin
        for i in range(j):  # Measured energy bin (lower than true)
            # Probability decreases with energy difference
            energy_diff = j - i
            A[i, j] = 0.3 * np.exp(-energy_diff / 2) / (energy_diff + 1)

    # For highest energy bin: more secondaries (like in your example)
    A[:, -1] *= 2.0

    return A


def test_dagostini_unfolding():
    """Test the unfolding with a simulated example"""
    np.random.seed(42)
    n_bins = 12

    # 1. Create response matrix with secondary production
    A = create_example_response_matrix(n_bins)
    print("Response matrix shape:", A.shape)
    print("Column sums (multiplication factors):", A.sum(axis=0))
    print(f"Highest energy bin multiplication: {A.sum(axis=0)[-1]:.2f}")

    # 2. Create true spectrum (input flux)
    b_true = np.zeros(n_bins)
    b_true[-1] = 100.0  # All particles in highest energy bin
    # Add some lower energy particles too
    b_true[5] = 20.0
    b_true[8] = 30.0

    # 3. Generate measured data (with Poisson noise)
    c_expected = A @ b_true
    c_measured = np.random.poisson(c_expected)

    print("\nTrue spectrum sum:", b_true.sum())
    print("Expected measured sum:", c_expected.sum())
    print("Actual measured sum:", c_measured.sum())
    print("Multiplication apparent:", c_measured.sum() / b_true.sum())

    # 4. Initialize and run unfolding
    unfolder = DAgostiniUnfolding(A, prior_type='flat')

    result = unfolder.unfold(
        measured_data=c_measured,
        n_iterations=10,
        prior_input=None,
        efficiency_correction=True,
        early_stopping=True
    )

    # 5. Results
    b_unfolded = result['response_corrected']
    errors = result['errors']

    print("\n=== Unfolding Results ===")
    print(f"Iterations used: {result['n_iterations_used']}")
    print(f"Unfolded sum: {b_unfolded.sum():.1f}")
    print(f"True sum: {b_true.sum():.1f}")

    # Calculate chi2-like metric
    valid_mask = (b_true > 0) | (b_unfolded > 0)
    if valid_mask.any():
        relative_error = np.sqrt(np.mean(
            ((b_unfolded[valid_mask] - b_true[valid_mask]) /
             (errors[valid_mask] + 1e-12)) ** 2
        ))
        print(f"Relative error: {relative_error:.3f}")

    # 6. Plot results
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Plot 1: True vs unfolded
    ax1 = axes[0, 0]
    bins = np.arange(n_bins)
    width = 0.35
    ax1.bar(bins - width / 2, b_true, width, label='True', alpha=0.7)
    ax1.bar(bins + width / 2, b_unfolded, width, label='Unfolded', alpha=0.7)
    ax1.errorbar(bins + width / 2, b_unfolded, yerr=errors,
                 fmt='none', color='black', capsize=3)
    ax1.set_xlabel('Energy bin')
    ax1.set_ylabel('Intensity')
    ax1.set_title('True vs Unfolded Spectrum')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Measured vs predicted measured
    ax2 = axes[0, 1]
    c_predicted = A @ b_unfolded
    ax2.bar(bins - width / 2, c_measured, width, label='Measured', alpha=0.7)
    ax2.bar(bins + width / 2, c_predicted, width, label='Predicted', alpha=0.7)
    ax2.set_xlabel('Energy bin')
    ax2.set_ylabel('Counts')
    ax2.set_title('Measured vs Predicted Detector Response')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Ratio true/unfolded
    ax3 = axes[1, 0]
    ratio = np.zeros_like(b_unfolded)
    mask = b_true > 0
    ratio[mask] = b_unfolded[mask] / b_true[mask]
    ax3.bar(bins[mask], ratio[mask], alpha=0.7)
    ax3.axhline(y=1, color='r', linestyle='--')
    ax3.set_xlabel('Energy bin')
    ax3.set_ylabel('Unfolded / True')
    ax3.set_title('Unfolding Accuracy')
    ax3.set_ylim(0, 2)
    ax3.grid(True, alpha=0.3)

    # Plot 4: Column sums of response matrix
    ax4 = axes[1, 1]
    col_sums = A.sum(axis=0)
    ax4.bar(bins, col_sums, alpha=0.7)
    ax4.axhline(y=1, color='r', linestyle='--', label='Single detection')
    ax4.set_xlabel('True energy bin')
    ax4.set_ylabel('Expected detections per particle')
    ax4.set_title('Multiplication Factor by Energy')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # Also plot iteration evolution
    unfolder.plot_iterations(result, true_spectrum=b_true)
    plt.show()

    return result


# Run the test
if __name__ == "__main__":
    result = test_dagostini_unfolding()