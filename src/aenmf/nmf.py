import numpy as np
from scipy.interpolate import interp1d
from .utils import align_fft


def initialize_random_acol(x_data: np.ndarray, k: int, p: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """
    Initializes NMF matrices W and H using the Random Acol method.

    Args:
        x_data (np.ndarray): The input data matrix.
        k (int): Target rank for factorization.
        p (int): Number of random samples to average.

    Returns:
        tuple[np.ndarray, np.ndarray]: Initialized W and H matrices.
    """
    n, m = x_data.shape
    rng = np.random.RandomState(42)

    w_init = np.zeros((n, k), dtype=np.float32)
    h_init = np.zeros((k, m), dtype=np.float32)

    for i in range(k):
        sample_size = min(p, m)
        random_cols = rng.choice(m, size=sample_size, replace=False)
        w_init[:, i] = np.mean(x_data[:, random_cols], axis=1)

    for i in range(k):
        sample_size = min(p, n)
        random_rows = rng.choice(n, size=sample_size, replace=False)
        h_init[i, :] = np.mean(x_data[random_rows, :], axis=0)

    return np.maximum(w_init, 1e-6), np.maximum(h_init, 1e-6)


def estimate_optimal_k_bicv(x_data: np.ndarray, reference_spectrum: np.ndarray, k_range: range, mask_fraction: float = 0.1) -> int:
    """
    Estimates the optimal NMF rank `k` using Bi-Cross-Validation.
    Added L1 sparsity penalty to match the constraints of the main training loop,
    preventing the overestimation of the optimal rank K.

    Args:
        x_data (np.ndarray): The input data matrix.
        reference_spectrum (np.ndarray): Target spectrum for FFT alignment.
        k_range (range): Range of k values to test.
        mask_fraction (float): Fraction of data to mask for validation.

    Returns:
        int: The optimal rank k that minimizes the validation RMSE.
    """
    n, m = x_data.shape
    rng = np.random.RandomState(42)

    mask = (rng.rand(n, m) > mask_fraction).astype(np.float32)
    test_mask = (mask == 0.0)
    true_test_values = x_data[test_mask]

    x_train_cv = x_data * mask
    x_train_cv_aligned, best_shifts = align_fft(x_train_cv, reference_spectrum)

    cv_errors = []
    # L1 Penalty strictly matching the processor configuration
    l1_penalty_h = 0.5

    for test_k in k_range:
        avg = np.sqrt(np.mean(x_train_cv_aligned) / test_k)
        w_mat = np.maximum(avg * rng.rand(n, test_k).astype(np.float32), 1e-6)
        h_mat = np.maximum(avg * rng.rand(test_k, m).astype(np.float32), 1e-6)

        for _ in range(30):
            wh_mat = np.dot(w_mat, h_mat) + 1e-10
            ratio = x_train_cv_aligned / wh_mat
            # Apply L1 penalty to the validation update loop to evaluate the true sparse model
            h_mat = h_mat * (np.dot(w_mat.T, ratio)) / (np.dot(w_mat.T, mask) + l1_penalty_h + 1e-10)

            wh_mat = np.dot(w_mat, h_mat) + 1e-10
            ratio = x_train_cv_aligned / wh_mat
            w_mat = w_mat * (np.dot(ratio, h_mat.T)) / (np.dot(mask, h_mat.T) + 1e-10)

        l_aligned = np.dot(w_mat, h_mat)
        l_final = np.zeros_like(l_aligned)
        lambda_grid = np.arange(m)

        for y in range(n):
            interp_l = interp1d(lambda_grid, l_aligned[y], kind='linear', bounds_error=False, fill_value=1e-6)
            l_final[y] = interp_l(lambda_grid - best_shifts[y])

        rmse = np.sqrt(np.mean((true_test_values - l_final[test_mask]) ** 2))
        cv_errors.append(rmse)

    min_idx = np.argmin(cv_errors)
    return k_range[min_idx]