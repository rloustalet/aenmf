import numpy as np

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, optimizers
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


def _physics_informed_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    y_true_safe = tf.maximum(y_true, 1e-6)
    y_pred_safe = tf.maximum(y_pred, 1e-6)
    
    # 1. Spectral Derivative Loss
    dy_true = y_true_safe[:, 1:] - y_true_safe[:, :-1]
    dy_pred = y_pred_safe[:, 1:] - y_pred_safe[:, :-1]
    deriv_loss = tf.reduce_mean(tf.square(dy_true - dy_pred))
    
    # 2. Asymmetric Baseline Loss
    diff = y_pred_safe - y_true_safe
    asym_loss = tf.reduce_mean(tf.where(diff > 0, 10.0 * tf.square(diff), tf.math.log1p(tf.square(diff))))
    
    # 3. Baseline Anchor
    mean_true = tf.reduce_mean(y_true_safe, axis=1)
    mean_pred = tf.reduce_mean(y_pred_safe, axis=1)
    baseline_anchor = tf.reduce_mean(tf.abs(mean_pred - mean_true))
    
    return (100.0 * deriv_loss) + asym_loss + (50.0 * baseline_anchor)


class GroupSparsityLayer(layers.Layer):
    """
    Applique la contrainte de Sparsité de Groupe (Norme L2,1) sur la matrice W.
    Correspond au terme beta * c_h(W) de ta fonction de coût.
    Apply
    """
    def __init__(self, beta=0.05, **kwargs):
        super().__init__(**kwargs)
        self.beta = beta

    def call(self, w_latent):
        row_norms = tf.sqrt(tf.reduce_sum(tf.square(w_latent), axis=1) + 1e-8)
        
        sparsity_loss = self.beta * tf.reduce_mean(row_norms)
        
        self.add_loss(sparsity_loss)
        
        return w_latent


def build_ae_models(n_features: int, k_rank: int, h_fixed: np.ndarray, beta_sparsity: float = 0.05):
    """
    Builds the Pure 1D Spectral CNN Auto-encoder.
    Intègre désormais la sparsité structurelle L2,1 sur l'espace latent W.
    """
    if not TF_AVAILABLE:
        raise ImportError("TensorFlow is required to build the AE-NMF models.")

    inputs = layers.Input(shape=(n_features, 1), name="spectral_input")
    x = layers.BatchNormalization()(inputs)

    x = layers.Conv1D(filters=32, kernel_size=15, strides=2, activation='relu', padding='same')(x)
    x = layers.Conv1D(filters=64, kernel_size=7, strides=2, activation='relu', padding='same')(x)
    x = layers.Conv1D(filters=128, kernel_size=5, strides=2, activation='relu', padding='same')(x)
    x = layers.Conv1D(filters=256, kernel_size=5, strides=2, activation='relu', padding='same')(x)

    x = layers.Flatten()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(256, activation='relu')(x)

    # Output brut de W
    w_raw = layers.Dense(k_rank, activation='softplus', name="w_latent_raw")(x)

    w_output = GroupSparsityLayer(beta=beta_sparsity, name="w_group_sparsity")(w_raw)

    decoder_layer = layers.Dense(n_features, use_bias=False, trainable=False, name="h_decoder")
    outputs = decoder_layer(w_output)

    ae_model = models.Model(inputs=inputs, outputs=outputs)
    ae_model.get_layer("h_decoder").set_weights([h_fixed])

    ae_model.compile(optimizer=optimizers.Adam(learning_rate=0.0005), loss=_physics_informed_loss)
    
    encoder_model = models.Model(inputs=inputs, outputs=w_output)

    return ae_model, encoder_model