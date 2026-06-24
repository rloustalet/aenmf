import numpy as np
import logging
from scipy.ndimage import median_filter, percentile_filter
from scipy.interpolate import interp1d, PchipInterpolator
from scipy.signal import correlate
from scipy.optimize import curve_fit

def align_fft(spectra: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Aligns a set of spectra to a reference spectrum using FFT cross-correlation.
    Employs parabolic sub-pixel interpolation to perfectly align OH lines.

    Args:
        spectra (np.ndarray): 2D array of spectra to align.
        reference (np.ndarray): 1D reference spectrum.

    Returns:
        tuple[np.ndarray, np.ndarray]: The aligned spectra and the applied sub-pixel shifts.
    """
    aligned_spectra = np.zeros_like(spectra)
    shifts = np.zeros(spectra.shape[0])
    x_idx = np.arange(len(reference))

    ref_norm = reference - np.median(reference)

    for y in range(spectra.shape[0]):
        spec_norm = spectra[y] - np.median(spectra[y])
        cc = correlate(spec_norm, ref_norm, mode='same', method='fft')
        peak = np.argmax(cc)

        if 0 < peak < len(cc) - 1:
            a, b, c = cc[peak - 1], cc[peak], cc[peak + 1]
            denom = (a - 2 * b + c)
            shift_px = 0.5 * (a - c) / denom if denom != 0 else 0.0
            peak_exact = peak + shift_px
        else:
            peak_exact = peak

        center = len(cc) // 2
        total_shift = peak_exact - center
        shifts[y] = total_shift

        
        interp_func = interp1d(x_idx, spectra[y], kind='linear', bounds_error=False, fill_value=1e-6)
        aligned_spectra[y] = interp_func(x_idx + total_shift)

    return aligned_spectra, shifts


def robust_resample(data: np.ndarray, old_wave: np.ndarray, new_wave: np.ndarray) -> np.ndarray:
    """
    Robustly resamples spectra onto a finer/coarser grid.
    Uses Piecewise Cubic Hermite Interpolating Polynomial (PCHIP) to prevent 
    artificial peak shifting, ringing artifacts, and negative wings common in 
    standard cubic splines. PCHIP strictly preserves the local monotonicity of the signal.

    Args:
        data (np.ndarray): 1D or 2D array of flux values.
        old_wave (np.ndarray): Current wavelength grid.
        new_wave (np.ndarray): Target wavelength grid.

    Returns:
        np.ndarray: The resampled data array.
    """
    if data.ndim == 1:
        valid_mask = ~np.isnan(data) & ~np.isinf(data)
        if np.sum(valid_mask) > 3:
            interp_func = PchipInterpolator(old_wave[valid_mask], data[valid_mask], extrapolate=False)
            resampled = interp_func(new_wave)
            resampled[np.isnan(resampled)] = 1e-6 
            return resampled
        return np.full_like(new_wave, 1e-6, dtype=np.float32)

    resampled_data = np.zeros((data.shape[0], len(new_wave)), dtype=np.float32)
    for y in range(data.shape[0]):
        valid_mask = ~np.isnan(data[y]) & ~np.isinf(data[y])
        if np.sum(valid_mask) > 3:
            interp_func = PchipInterpolator(old_wave[valid_mask], data[y, valid_mask], extrapolate=False)
            row_resampled = interp_func(new_wave)
            row_resampled[np.isnan(row_resampled)] = 1e-6
            resampled_data[y] = row_resampled
        else:
            resampled_data[y] = np.full_like(new_wave, 1e-6, dtype=np.float32)

    return resampled_data