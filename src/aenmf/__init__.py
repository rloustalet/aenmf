"""
AE-NMF (AutoEncoder Non-Negative Matrix Factorization)
------------------------------------------------------
An advanced Machine Learning library dedicated to Integral Field Unit (IFU) sky subtraction.

This package provides a robust, end-to-end pipeline that combines classical unsupervised 
machine learning (NMF) with deep learning (1D Convolutional Autoencoders). It is specifically 
designed to handle complex instrumental effects such as Line Spread Function (LSF) variations 
and sub-pixel wavelength shifts (optical smile) in next-generation instruments like MUSE and HARMONI.

Key Features:
- Fast spectral continuum extraction using optimized sliding median filters.
- Sub-pixel spectrum alignment via FFT cross-correlation and Hanning tapering.
- Pure sky spectral dictionary learning using NNDSVD initialization and Kullback-Leibler divergence.
- Instant spatial weight inference using a deep 1D-CNN Autoencoder.
- Strict protection of astronomical sources via spatial masking and weight interpolation.
"""

from .processor import AENMFProcessor

__all__ = ["AENMFProcessor"]