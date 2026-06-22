import math
import cvxpy as cp
import numpy as np
import pandas as pd
from cvxpy import vstack

from scipy.optimize import nnls
from scipy.linalg import svd

from pyunfold import iterative_unfold
from pyunfold.callbacks import Logger

from typing import Union, Tuple, Literal

import unfolding.unfolding as myu
import unfolding.ds_bayes as myb
import unfolding.tikhonov as myt

import matplotlib.pyplot as plt

# Don't forget to install extra modules
# pip install openpyxl

def calculate_signal_differences(
        A: Union[list, np.ndarray],
        B: Union[list, np.ndarray],
        rel_method: Literal['epsilon', 'masked', 'symmetric'] = 'epsilon',
        epsilon: float = 1e-10
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate absolute and relative element-wise differences between two signals.

    Parameters
    ----------
    A : array-like
        Original signal
    B : array-like
        Restored signal
    rel_method : str, default 'epsilon'
        Strategy for handling zeros in relative difference:
        - 'epsilon'   : `|A-B| / (|A| + ε)` → finite values everywhere
        - 'masked'    : `|A-B| / |A|` → returns NaN where A == 0
        - 'symmetric' : `2*|A-B| / (|A|+|B|)` → naturally bounded [0, 2]
    epsilon : float, default 1e-10
        Small constant used only when `rel_method='epsilon'`

    Returns
    -------
    abs_diff : np.ndarray
        Absolute element-wise differences
    rel_diff : np.ndarray
        Relative element-wise differences
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)

    if A.shape != B.shape:
        raise ValueError(f"Shape mismatch: A {A.shape} vs B {B.shape}")

    abs_diff = np.abs(A - B)

    if rel_method == 'epsilon':
        rel_diff = abs_diff / (np.abs(A) + epsilon)

    elif rel_method == 'masked':
        # Safe division: returns NaN where A == 0
        rel_diff = np.where(A != 0, abs_diff / np.abs(A), np.nan)

    elif rel_method == 'symmetric':
        denom = np.abs(A) + np.abs(B)
        rel_diff = np.where(denom != 0, 2 * abs_diff / denom, 0.0)

    else:
        raise ValueError("rel_method must be 'epsilon', 'masked', or 'symmetric'")

    return abs_diff, rel_diff


# Read the specific sheet for 6 electrons channels followed by 6 proton channels
df = pd.read_excel(r'Энерговыделение в детекторе ДДИИ v2.xlsx', sheet_name=r'GMSHMin 50um foil', header=None)

# Extract rows 7,12,18 and columns B to M
# Rows: 6,11,17 (0-indexed)
# Columns: B=1, C=2, D=3, E=4, F=5, G=6, H=7, I=8, J=9, K=10, L=11, M=12 (0-indexed)

flux_in_simulations = df.iloc[5, 1:13].to_numpy(dtype=np.float64)  # 1:13 means columns 1 to 12
input_flux = flux_in_simulations/(4*math.pi*math.pi*15*15)

detected_flux = df.iloc[11:78:6, 1:13].to_numpy(dtype=np.float64)  # 1:13 means columns 1 to 12
# Replace nan with 0
counts = np.nan_to_num(detected_flux)

GeomFactor = np.zeros_like(counts)
for i in range(np.shape(input_flux)[0]):
    GeomFactor[i,:] = counts[i,:] / input_flux[i]

#transpose matrix because out counts are column vector
A = GeomFactor.T

#flux used in simulations (input data as column vector)
Flux_e100_500    = np.array([input_flux[0],	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,  0], dtype=np.float64)
Flux_e500_800    = np.array([0, input_flux[1],	0,	0,	0,	0,	0,	0,	0,	0,	0,  0], dtype=np.float64)
Flux_e800_1600   = np.array([0, 0, input_flux[2],	0,	0,	0,	0,	0,	0,	0,	0,  0], dtype=np.float64)
Flux_e1600_3000  = np.array([0, 0, 0, input_flux[3],	0,	0,	0,	0,	0,	0,	0,  0], dtype=np.float64)
Flux_e3000_5000  = np.array([0, 0, 0, 0, input_flux[4],	0,	0,	0,	0,	0,	0,  0], dtype=np.float64)
Flux_e5000_10000 = np.array([0, 0, 0, 0, 0, input_flux[5],	0,	0,	0,	0,	0,  0], dtype=np.float64)

Flux_p10_30      = np.array([0, 0, 0, 0, 0, 0, input_flux[6],	0,	0,	0,	0,  0], dtype=np.float64)
Flux_p30_60      = np.array([0, 0, 0, 0, 0, 0, 0, input_flux[7],	0,	0,	0,  0], dtype=np.float64)
Flux_p60_100     = np.array([0, 0, 0, 0, 0, 0, 0, 0, input_flux[8],	0,	0,  0], dtype=np.float64)
Flux_p100_200    = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, input_flux[9],	0,  0], dtype=np.float64)
Flux_p200_500    = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, input_flux[10], 0], dtype=np.float64)
Flux_p500_1000   = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, input_flux[11]], dtype=np.float64)

#select input flux

#b = Flux_e100_500
#b = Flux_e500_800
#b = Flux_e800_1600
#b = Flux_e1600_3000
#b = Flux_e3000_5000
#b = Flux_e5000_10000

#b = Flux_p10_30
#b = Flux_p30_60
#b = Flux_p60_100
#b = Flux_p100_200
#b = Flux_p200_500
b = Flux_p500_1000

#
# The numpy.matmul function (or its operator alias @) performs matrix multiplication according
# to standard linear algebra rules. When one or both operands are vectors, matmul
# treats them in a special way to make multiplication meaningful.
#
# matmul automatically promotes 1-D arrays to 2-D for the purpose of multiplication:
# If the first argument is 1-D, it's treated as a row vector (1 × n).
# If the second argument is 1-D, it's treated as a column vector (n × 1).
#

# check values in channels received in simulation with excel table
c = np.matmul(A, b)
c = c.flatten()
#print(f'Cross check with EXCEL table: a * b =\n{np.reshape(c,[-1,1])}')

# try to get original flux using reverse matrix for given "b"
ai = np.linalg.inv(A)
bi = np.matmul(ai, c)
print(f'TEST. original flux using inverse matrix for given "b"\n{np.reshape(bi,[-1,1])}')

# Pseudoinverse (Moore–Penrose) – Least Squares Solution
b_pinv = np.linalg.pinv(A) @ c
print(f'TEST. original flux using Pseudoinverse (Moore–Penrose) – Least Squares Solution\n{np.reshape(b_pinv,[-1,1])}')

# For exact solution (no noise)
b_estimated = np.linalg.solve(A, c)  # More numerically stable than inverse
print(f'TEST. original flux using linalg.solve \n{np.reshape(b_estimated,[-1,1])}')

# Tikhonov (with lambda chosen via L-curve or trial)
lam = 8.2E-3
b_tikh = myu.tikhonov_unfolding(A, c, 0, lam)
b_tikh = np.clip(b_tikh, 0, None)  # enforce non-negativity if needed
print(f'TEST. original flux using Ridge Regression (Tikhonov regularization) \n{np.reshape(b_tikh,[-1,1])}')

# Non-Negative Least Squares (NNLS)
# Note: nnls x≥0, but assumes additive Gaussian noise. May give biased results if counts are low.
x, residual = nnls(A, c)
print(f'TEST. original flux using NNLS \n{np.reshape(x,[-1,1])}')

# Iterative Bayesian unfolding (D'Agostini method).
b_unfolded = myu.bayesian_unfolding(A, c, b_prior = None, n_iterations=10000)
print(f'TEST. original flux using Iterative Bayesian unfolding \n{np.reshape(b_unfolded,[-1,1])}')

x_est = myu.richardson_lucy(A, c)
print(f'TEST. original flux using Richardson-Lucy algorithm \n{np.reshape(x_est,[-1,1])}')

x_est2 = myu.richardson_lucy_unfolding(A, c, 10000)
print(f'TEST. original flux using Richardson-Lucy algorithm \n{np.reshape(x_est2,[-1,1])}')

b_mt = myt.solve_tikhonov_non_negative(A, c, 0.01, 2)
print(f'TEST. original flux using Tikhpnpv algorithm \n{np.reshape(b_mt,[-1,1])}')


########################################################################
print(f'\n================ TRUE SPECTRUM RECONSTRUCTION using Richardson-Lucy algorithm (DS) ==========================')

# examples of reconstruction (input data as column vector)
trueFlux_E20000  = np.array([798990, 190432, 12179, 2233, 119, 0.4, 0, 0, 0, 0, 0, 0], dtype=np.float64)
regCounts_E20000 = np.array([15010, 1902, 141, 25, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
c = regCounts_E20000
b_ds = myu.rl_unfold(A, c, n_iter=100000, b_init=None)

abs_diff, rel_diff = calculate_signal_differences(trueFlux_E20000,b_ds, rel_method='symmetric')

mat1 = np.vstack([trueFlux_E20000,b_ds]).T
print(f'ELECTRONS. original flux using Richardson-Lucy algorithm (DS)\n{mat1}')


trueFlux_P20000  = np.array([0, 178818, 544988, 192475, 97011, 69385, 35190, 4466, 2039, 877, 390, 137])
regCounts_P20000 = np.array([138, 103, 202, 58, 180, 317, 768, 216, 95, 27, 2, 1], dtype=np.float64)
regCounts_P30 = np.array([6, 7, 15, 3, 3, 9, 2000, 4411, 0, 0, 0, 0], dtype=np.float64)
regCounts_P60 = np.array([12, 7, 13, 7, 13, 6, 2229, 3919, 3, 0, 0, 0], dtype=np.float64)
regCounts_P100 = np.array([23, 11, 18, 4, 11, 15, 4851, 3374, 2443, 3, 0, 0], dtype=np.float64)
regCounts_P500 = np.array([152, 44, 71, 54, 467, 494, 267, 114, 83, 28, 3862, 1032], dtype=np.float64)
c = regCounts_P20000
b_ds = myu.rl_unfold(A, c, n_iter=100000, b_init=None)

abs_diff, rel_diff = calculate_signal_differences(trueFlux_P20000,b_ds, rel_method='symmetric')

mat2 = np.vstack([trueFlux_P20000, b_ds]).T
print(f'PROTONS. original flux using Richardson-Lucy algorithm (DS)\n{mat2}')



print(f'\n===================== TRUE SPECTRUM RECONSTRUCTION using Bayes algorithm  ==============================')

# Bayes
unfolder = myb.DAgostiniUnfolding(A, prior_type='uniform')

result = unfolder.unfold( measured_data=regCounts_E20000, n_iterations=10000,  prior_input=None,  efficiency_correction=True,  early_stopping=True)
b_unfolded = result['response_corrected']
errors = result['errors']
mat3 = np.vstack([trueFlux_E20000, b_unfolded]).T
print(f'ELECTRONS. original flux using Bayes algorithm (DS)\n{mat3}')
unfolder.plot_iterations(result, trueFlux_E20000)


result = unfolder.unfold( measured_data=regCounts_P20000, n_iterations=10000,  prior_input=None,  efficiency_correction=True,  early_stopping=True)
b_unfolded = result['response_corrected']
errors = result['errors']
mat4 = np.vstack([trueFlux_P20000, b_unfolded]).T
print(f'PROTONS. original flux using Bayes algorithm (DS)\n{mat4}')
unfolder.plot_iterations(result, trueFlux_P20000)


print(f'====================================== TO DO ... =====================================================\n')


myu.plot_lcurve(A, regCounts_P20000, order = 0)

# Tikhonov (with lambda chosen via L-curve or trial)
lam = 8.2E-3
b_tikh = myu.tikhonov_unfolding(A, c, 0, lam)
b_tikh = np.clip(b_tikh, 0, None)  # enforce non-negativity if needed
print(f'TEST. original flux using Ridge Regression (Tikhonov regularization) \n{np.reshape(b_tikh,[-1,1])}')

# Iterative Bayesian unfolding (D'Agostini method).
b_bayes = myu.bayesian_unfolding(A, c, b_prior = None, n_iterations=100000)
print(f'TEST. original flux using Iterative Bayesian unfolding \n{np.reshape(b_bayes,[-1,1])}')

b_tp = myu.tikhonov_poisson(A, c, 1E-6)
print(f'TEST. original flux using Tikhonov with Poisson loss (DS)\n{np.reshape(b_tp,[-1,1])}')

b_est = myu.richardson_lucy(A, c, iterations = 1000000)
print(f'TEST. original flux using Richardson-Lucy algorithm \n{np.reshape(b_est,[-1,1])}')

b_est2 = myu.richardson_lucy_unfolding(A, c, 1000000)
print(f'TEST. original flux using Richardson-Lucy algorithm \n{np.reshape(b_est2,[-1,1])}')

# mat2 = np.vstack([trueFlux_P20000, b_tikh, b_bayes, b_est, b_est2]).T
# print(f'{mat2}')

