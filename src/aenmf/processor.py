import os
import h5py
import numpy as np
import logging

from .nmf import initialize_random_acol, estimate_optimal_k_bicv
from .cnn import build_ae_models

class AENMFProcessor:
    """
    Main orchestrator for the AE-NMF pipeline.
    Operates directly on ALIGNED data using pure Blind Source Separation.
    Implements Masked Alternating Regularized Kullback-Leibler NMF:
      - Purely organic dictionary learning: No manual continuum extraction.
      - Exact Taylor Expansion derivatives directly computed from learned bases.
      - Gradient-Blind CNN natively ignores object continuums without manual W smoothing.
    """

    def __init__(self, k: int = None, k_range: range = range(5, 45, 5), max_iters: int = 300, 
                 tol: float = 1e-4, ae_epochs: int = 30, ae_batch_size: int = 32, 
                 use_derivatives: bool = True, verbose: bool = True):
        self.k = k
        self.k_range = k_range
        self.max_iters = max_iters
        self.tol = tol
        self.ae_epochs = ae_epochs
        self.ae_batch_size = ae_batch_size
        self.use_derivatives = use_derivatives
        self.verbose = verbose

        # Core alternating physics-based regularization parameters (Eq. 11 & 13)
        self.l1_w = 0.05  # Maps directly to alpha parameter constraining activity inflation
        self.l1_h = 0.5 
        self.d_reg = 0.1  # Maps to D matrix weight acting as a stabilizer on structural bases

        self.h_fixed = None
        self._encoder_model = None
        self.reference_spectrum = None

    def _anisotropic_tv_regularization_1d(self, W, eps=1e-3):
        """
        Computes 1D Edge-Preserving Total Variation (Anisotropic Diffusion / Charbonnier).
        Adapts the smoothing strength based on local spatial gradients.
        """
        AW = np.zeros_like(W)
        DW = np.zeros_like(W)
        
        diff_top = W[1:, :] - W[:-1, :]
        c_top = 1.0 / np.sqrt(diff_top**2 + eps**2)
        AW[:-1, :] += c_top * W[1:, :]
        DW[:-1, :] += c_top * W[:-1, :]
        
        diff_bot = W[:-1, :] - W[1:, :]
        c_bot = 1.0 / np.sqrt(diff_bot**2 + eps**2)
        AW[1:, :] += c_bot * W[:-1, :]
        DW[1:, :] += c_bot * W[1:, :]
        
        return AW, DW

    def train_nmf(self, x_train_raw: np.ndarray) -> None:
        """
        Phase 1: Learns the pure spectral dictionary H from RAW training data automatically.
        """
        x_safe = np.nan_to_num(x_train_raw, nan=1e-6).astype(np.float32)
        x_safe = np.maximum(x_safe, 1e-6)
        
        n_spatial, n_lambda = x_safe.shape

        if self.k is None:
            self.k = estimate_optimal_k_bicv(x_safe, self.k_range)

        if self.verbose:
            logging.info(f"    -> Starting Pure Masked L1-Regularized KL-NMF Training (k={self.k})...")

        validity_mask = (x_safe > 1e-5).astype(np.float32)

        # Pure Random Acol Initialization (No manual continuum injection)
        W, H = initialize_random_acol(x_safe, self.k, p=5)
        W = np.maximum(W, 1e-6)
        H = np.maximum(H, 1e-6)

        # Uniform penalty. The NMF must organically decide what is sparse.
        penalty_H = np.full((self.k, n_lambda), self.l1_h, dtype=np.float32)
        penalty_W = np.full((n_spatial, self.k), self.l1_w, dtype=np.float32)

        old_loss = 0.0
        for iter_idx in range(self.max_iters):
            
            WH = np.dot(W, H) + 1e-10
            ratio = (x_safe / WH) * validity_mask
            num_W = np.dot(ratio, H.T)
            den_W = np.dot(validity_mask, H.T) + penalty_W + 1e-10
            W = W * (num_W / den_W)
            W = np.maximum(W, 1e-6)

            WH = np.dot(W, H) + 1e-10
            ratio = (x_safe / WH) * validity_mask
            num_H = np.dot(W.T, ratio)
            den_H = np.dot(W.T, validity_mask) + penalty_H + 1e-10
            H = H * (num_H / den_H)
            H = np.maximum(H, 1e-6)

            scales = np.sum(H, axis=1, keepdims=True) + 1e-10
            H /= scales
            W *= scales.T

            if iter_idx % 10 == 0:
                WH_final = np.dot(W, H) + 1e-10
                kl_loss = np.sum(validity_mask * (x_safe * np.log(x_safe / WH_final) - x_safe + WH_final)) / (np.sum(validity_mask) + 1e-10)
                if iter_idx > 0 and abs(kl_loss - old_loss) / max(1e-10, old_loss) < self.tol:
                    break
                old_loss = kl_loss

        # Exact Taylor Derivatives directly from raw learned bases
        if self.use_derivatives:
            if self.verbose:
                logging.info("    -> Augmenting dictionary with exact Taylor Expansion components...")
            
            h_aug_list = [H]
            for i in range(self.k):
                h_line = np.maximum(H[i, :], 1e-6)
                
                deriv1 = np.zeros_like(h_line)
                deriv1[1:-1] = (h_line[2:] - h_line[:-2]) / 2.0
                deriv1[0] = h_line[1] - h_line[0]
                deriv1[-1] = h_line[-1] - h_line[-2]
                d1_pos = np.maximum(deriv1, 1e-8)
                d1_neg = np.maximum(-deriv1, 1e-8)
                
                deriv2 = np.zeros_like(h_line)
                deriv2[1:-1] = h_line[2:] - 2*h_line[1:-1] + h_line[:-2]
                deriv2[0] = h_line[2] - 2*h_line[1] + h_line[0]
                deriv2[-1] = h_line[-1] - 2*h_line[-2] + h_line[-3]
                d2_pos = np.maximum(deriv2, 1e-8)
                d2_neg = np.maximum(-deriv2, 1e-8)
                
                h_aug_list.extend([d1_pos[np.newaxis, :], d1_neg[np.newaxis, :], 
                                   d2_pos[np.newaxis, :], d2_neg[np.newaxis, :]])
                
            self.h_fixed = np.vstack(h_aug_list)
        else:
            self.h_fixed = H

    def train_cnn(self, x_aligned: np.ndarray) -> None:
        """
        Phase 2: Trains the 1D-CNN Encoder on PRE-ALIGNED data.
        """
        if self.h_fixed is None:
            raise ValueError("Dictionary H is not trained. Call train_nmf() first.")

        x_safe = np.nan_to_num(x_aligned, nan=1e-6).astype(np.float32)
        x_safe = np.maximum(x_safe, 1e-6)
        
        x_aligned_cnn = np.expand_dims(x_safe, axis=-1)

        ae_model, self._encoder_model = build_ae_models(
            n_features=self.h_fixed.shape[1], 
            k_rank=self.h_fixed.shape[0], 
            h_fixed=self.h_fixed
        )
        
        if self.verbose:
            logging.info("    -> Training Keras 1D CNN AE-NMF Model...")
            
        ae_model.fit(x_aligned_cnn, x_safe, epochs=self.ae_epochs, batch_size=self.ae_batch_size, 
                     validation_split=0.1, verbose=0)
                     
    def infer_ae(self, x_aligned: np.ndarray) -> tuple:
        """
        PURE CNN INFERENCE (WITHOUT OPTIMIZATION LOOPS).
        Expects pre-aligned data. Returns aligned sky model.
        """
        if self._encoder_model is None or self.h_fixed is None:
            raise ValueError("Models are not fully trained. Call train_cnn() first.")

        x_safe = np.nan_to_num(x_aligned, nan=1e-6).astype(np.float32)
        x_safe = np.maximum(x_safe, 1e-6)
        
        h_fixed_safe = np.maximum(self.h_fixed, 1e-6)

        x_aligned_cnn = np.expand_dims(x_safe, axis=-1)

        w_pred = self._encoder_model.predict(x_aligned_cnn, verbose=0)
        w_protected = np.maximum(w_pred, 1e-6)

        l_aligned = np.dot(w_protected, h_fixed_safe)
            
        return l_aligned, w_protected

    def infer_with_mu_refinement(self, x_aligned: np.ndarray, w_cnn_prior: np.ndarray, 
                                 h_custom: np.ndarray = None, target_y_pos: int = None, 
                                 mask_radius: int = 15, mu_iters: int = 250, 
                                 lambda_tv_base: float = 1e-3, use_mask: bool = True) -> tuple:
        """
        ADVANCED INFERENCE PIPELINE WITH EXT_INPUTS, ANISOTROPIC TV AND HARD LOCK.
        Expects strictly pre-aligned data. Computes in the aligned domain and returns the aligned model.
        """
        h_active = h_custom if h_custom is not None else self.h_fixed
        if h_active is None:
            raise ValueError("No valid dictionary matrix available. Provide h_custom or train the pipeline.")

        x_safe = np.nan_to_num(x_aligned, nan=1e-6).astype(np.float32)
        x_safe = np.maximum(x_safe, 1e-6)
        n_spatial, n_lambda = x_safe.shape
        h_fixed_safe = np.maximum(h_active, 1e-6)

        # Set up initial weights from the explicit external CNN prior
        W_fine = w_cnn_prior.copy()
        n_comp = h_fixed_safe.shape[0]

        # Structural Protection & Hard Mask Mapping
        pure_sky_mask = np.ones(n_spatial, dtype=np.float32)
        y_indices = np.arange(n_spatial)
        
        if use_mask and target_y_pos is not None:
            pure_sky_mask = ((y_indices < target_y_pos - mask_radius) | (y_indices > target_y_pos + mask_radius)).astype(np.float32)
            
        pure_sky_idx = y_indices[pure_sky_mask == 1]
        object_idx = y_indices[pure_sky_mask == 0]

        # Compute continuous Soft Lorentzian Mask for noise-weighting outside the object zone
        spatial_profile = np.nanmedian(x_safe, axis=1)
        profile_median = np.nanmedian(spatial_profile)
        profile_mad = np.nanmedian(np.abs(spatial_profile - profile_median))
        sigma_est = profile_mad * 1.4826 + 1e-10
        
        excess = np.maximum(0, spatial_profile - profile_median)
        trust_mask = 1.0 / (1.0 + (excess / (3.0 * sigma_est))**2)
        trust_2d = trust_mask[:, np.newaxis]

        # Pre-compute static denominator components to maximize CPU performance
        den_base = np.dot(np.ones_like(x_safe), h_fixed_safe.T) + self.l1_w + 1e-10

        # Spatially Regularized Multiplicative Updates Refinement Loop
        if self.verbose: 
            logging.info(f"    -> [MU Inference] Running {mu_iters} Anisotropic TV steps with Hard Lock...")
            
        for _ in range(mu_iters):
            L_oversampled = np.dot(W_fine, h_fixed_safe) + 1e-10
            true_ratio = x_safe / L_oversampled
            
            blended_ratio = trust_2d * true_ratio + (1.0 - trust_2d) * 1.0
            
            # ENFORCE THE HARD LOCK
            if use_mask and len(object_idx) > 0:
                blended_ratio[pure_sky_mask == 0, :] = 1.0
            
            # Compute 1D Edge-Preserving Constraints
            AW, DW = self._anisotropic_tv_regularization_1d(W_fine, eps=1e-3)
            w_median = np.median(W_fine) + 1e-6
            lambda_tv = lambda_tv_base / w_median
            
            num = np.dot(blended_ratio, h_fixed_safe.T) + lambda_tv * AW
            den = den_base + lambda_tv * DW
            
            W_fine *= (num / den)
            W_fine = np.maximum(W_fine, 1e-6)

        # Post-Convergence Linear Bridge
        if use_mask and len(object_idx) > 0 and len(pure_sky_idx) > 1:
            for k_idx in range(n_comp):
                interp_w = interp1d(pure_sky_idx, W_fine[pure_sky_idx, k_idx], kind='linear', bounds_error=False, fill_value="extrapolate")
                W_fine[object_idx, k_idx] = np.maximum(interp_w(object_idx), 1e-6)

        # Reconstruct aligned modeled field matrix
        l_aligned = np.dot(W_fine, h_fixed_safe)

        return l_aligned, W_fine

    def save(self, filepath: str) -> None:
        with h5py.File(filepath, 'w') as h5f:
            h5f.attrs['k'] = self.k if self.k is not None else -1
            h5f.attrs['ae_epochs'] = self.ae_epochs
            h5f.attrs['ae_batch_size'] = self.ae_batch_size
            h5f.attrs['use_derivatives'] = self.use_derivatives
            h5f.attrs['l1_w'] = self.l1_w
            h5f.attrs['d_reg'] = self.d_reg

            if self.h_fixed is not None:
                h5f.create_dataset('h_fixed', data=self.h_fixed)
                

        if self._encoder_model is not None:
            weights_path = filepath.replace('.h5', '.weights.h5')
            self._encoder_model.save_weights(weights_path)

    @classmethod
    def load(cls, filepath: str) -> 'AENMFProcessor':
        processor = cls()
        with h5py.File(filepath, 'r') as h5f:
            loaded_k = h5f.attrs['k']
            processor.k = int(loaded_k) if loaded_k != -1 else None
            processor.ae_epochs = int(h5f.attrs['ae_epochs'])
            processor.ae_batch_size = int(h5f.attrs['ae_batch_size'])
            processor.use_derivatives = bool(h5f.attrs.get('use_derivatives', True))
            processor.l1_w = float(h5f.attrs.get('l1_w', 0.05))
            processor.d_reg = float(h5f.attrs.get('d_reg', 0.1))

            if 'h_fixed' in h5f:
                processor.h_fixed = h5f['h_fixed'][:]
                

        weights_path = filepath.replace('.h5', '.weights.h5')
        if os.path.exists(weights_path) and processor.h_fixed is not None and processor.k is not None:
            from .cnn import build_ae_models
            _, encoder_model = build_ae_models(
                n_features=processor.h_fixed.shape[1], 
                k_rank=processor.h_fixed.shape[0], 
                h_fixed=processor.h_fixed
            )
            encoder_model.load_weights(weights_path)
            processor._encoder_model = encoder_model

        return processor