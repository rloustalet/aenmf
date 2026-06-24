AE-NMF (AutoEncoder Non-Negative Matrix Factorization)

An advanced Machine Learning library dedicated to Integral Field Unit (IFU) sky subtraction for next-generation instruments like MUSE and HARMONI.

This package provides a robust, end-to-end pipeline that combines classical unsupervised machine learning (NMF) with deep learning (1D Convolutional Autoencoders) to handle complex instrumental effects such as LSF variations and optical smile.

Installation

To install the core algorithm:

pip install aenmf


To install with Deep Learning (CNN) support for instant inference:

pip install aenmf[cnn]


To install with all astronomical and plotting dependencies:

pip install aenmf[all]


Quick Start

from aenmf import AENMFProcessor

# Initialize the processor
processor = AENMFProcessor(k=None) # Automatically finds the optimal rank K

# Train on pure sky data
processor.train_nmf(X_pure_sky)
processor.train_cnn(X_pure_sky)

# Save the model
processor.save("sky_model.h5")

# Infer on a new exposure containing an astronomical source
L_sky_total = processor.infer(X_infer, is_sky_mask=my_sky_mask)
