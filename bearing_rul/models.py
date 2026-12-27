"""Recurrent Denoising Auto-Encoder (R-DAE) and RUL forecaster in Keras.

Architecture (paper Table 2):
    encoder : LSTM(400) -> Dropout(0.52) -> LSTM(200) -> Dense(latent=100, relu)
    decoder : RepeatVector -> LSTM(200) -> Dropout(0.23) -> LSTM(400) -> Dense(1, sigmoid)
Loss: binary cross-entropy (Eq. 11) - requires a [0,1] output, hence sigmoid.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model

WIN = 20  # sliding window for RUL prediction (paper section 2.6, step c.2)


def sliding_windows(y: np.ndarray, n: int = WIN) -> np.ndarray:
    """Shape (N, n, 1) overlapping windows of a 1-D series."""
    return np.lib.stride_tricks.sliding_window_view(y, n)[..., None].astype(np.float32)


class RDAE:
    """Wrapper around a Keras R-DAE with encoder/decoder split and gate probe."""

    def __init__(self, h1=400, h2=200, z=100, p_enc=0.52, p_dec=0.23, lr=1e-3):
        self.h1, self.h2, self.z = h1, h2, z
        self.p_enc, self.p_dec = p_enc, p_dec
        self.lr = lr
        self.model = self._build()
        self.encoder = self._build_encoder()

    # ------------------------------------------------------------------ build
    def _build(self):
        inp = layers.Input(shape=(None, 1), name="corrupted_window")
        x = layers.LSTM(self.h1, return_sequences=True, name="enc_lstm1")(inp)
        x = layers.Dropout(self.p_enc, name="enc_dropout")(x)
        x = layers.LSTM(self.h2, return_sequences=True, name="enc_lstm2")(x)
        z = layers.TimeDistributed(layers.Dense(self.z, activation="relu"),
                                   name="latent")(x)
        z = layers.Dropout(self.p_dec, name="latent_dropout")(z)
        # decoder: repeat the latent sequence and rebuild
        dec = layers.LSTM(self.h2, return_sequences=True, name="dec_lstm1")(z)
        dec = layers.Dropout(self.p_dec, name="dec_dropout")(dec)
        dec = layers.LSTM(self.h1, return_sequences=True, name="dec_lstm2")(dec)
        out = layers.TimeDistributed(layers.Dense(1, activation="sigmoid"),
                                     name="reconstruction")(dec)
        model = Model(inp, out, name="rdae")
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=self.lr),
                      loss="binary_crossentropy")
        return model

    def _build_encoder(self):
        """Model that returns (latent z, lstm1 hidden states) for an input."""
        inp = self.model.input
        h1 = self.model.get_layer("enc_lstm1").output
        z = self.model.get_layer("latent").output
        return Model(inp, [z, h1], name="rdae_encoder")

    # ---------------------------------------------------------------- train
    def fit(self, x_train, y_train, x_val, y_val, epochs=50, batch_size=56,
            callbacks=None, verbose=1):
        return self.model.fit(
            x_train, y_train, validation_data=(x_val, y_val),
            batch_size=batch_size, epochs=epochs, callbacks=callbacks or [],
            verbose=verbose,
        )

    def predict(self, x):
        return self.model.predict(x, verbose=0)

    def encode(self, x):
        """Return (latent z, lstm1 hidden states) for input x (N, T, 1)."""
        return self.encoder(x, training=False)

    # ---------------------------------------------------------- gate probe
    @staticmethod
    def _weights(lstm_layer):
        cell = getattr(lstm_layer, "cell", lstm_layer)
        return cell.kernel, cell.recurrent_kernel, cell.bias

    @staticmethod
    def lstm_gates(lstm_layer, x_t, h_prev, c_prev):
        """Manually recompute Eqs. 4-8 for one timestep to expose gates."""
        n = lstm_layer.units
        kernel, rec_kernel, bias = RDAE._weights(lstm_layer)
        z = tf.matmul(x_t, kernel) + bias + tf.matmul(h_prev, rec_kernel)
        i, f, c, o = tf.split(z, 4, axis=-1)
        i_t = tf.sigmoid(i)
        f_t = tf.sigmoid(f)
        c_hat = tf.tanh(c)
        o_t = tf.sigmoid(o)
        c_t = f_t * c_prev + i_t * c_hat
        h_t = o_t * tf.tanh(c_t)
        return {"forget": f_t, "input": i_t, "output": o_t, "cell": c_t}, h_t, c_t

    def probe_gates(self, x_one: np.ndarray, n_units=40):
        """Run the encoder LSTM-1 step-by-step and collect gate traces.

        x_one: (T, 1) single sequence. Returns dict of arrays shape (T, n_units).
        """
        lstm1 = self.model.get_layer("enc_lstm1")
        # initial states
        h = tf.zeros((1, lstm1.units), dtype=tf.float32)
        c = tf.zeros((1, lstm1.units), dtype=tf.float32)
        traces = {"forget": [], "input": [], "output": [], "cell": []}
        x_tf = tf.convert_to_tensor(x_one[None, :, :], dtype=tf.float32)  # (1, T, 1)
        for t in range(x_one.shape[0]):
            xt = x_tf[:, t:t + 1, :]  # (1, 1, 1)
            gates_out, h, c = self.lstm_gates(lstm1, xt, h, c)
            for k in traces:
                traces[k].append(gates_out[k][0, 0, :n_units].numpy())
        return {k: np.stack(v, axis=0) for k, v in traces.items()}


class Forecaster:
    """Frozen R-DAE encoder + two FC layers (+dropout) -> next degradation point."""

    def __init__(self, rdae: RDAE, head_units=(400, 400), dropout=0.2, lr=1e-3):
        self.rdae = rdae
        inp = layers.Input(shape=(None, 1), name="forecast_window")
        z, _ = rdae.encoder(inp, training=False)
        z_last = layers.Lambda(lambda t: t[:, -1, :], name="last_latent")(z)
        x = layers.Dense(head_units[0], activation="relu", name="fc1")(z_last)
        x = layers.Dropout(dropout, name="fc_dropout")(x)
        x = layers.Dense(head_units[1], activation="relu", name="fc2")(x)
        out = layers.Dense(1, name="next_point")(x)
        self.model = Model(inp, out, name="forecaster")
        self.model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                           loss="mse")
        self._predict_fn = tf.function(self._predict_step, input_signature=[
            tf.TensorSpec(shape=[1, WIN, 1], dtype=tf.float32)])

    def _predict_step(self, w):
        return self.model(w, training=False)

    def fit(self, x_train, t_train, epochs=30, batch_size=56, verbose=1):
        return self.model.fit(x_train, t_train, batch_size=batch_size,
                              epochs=epochs, verbose=verbose)

    def predict_one(self, window: np.ndarray) -> float:
        """window: (WIN,) -> scalar next-point prediction."""
        w = window[None, :, None].astype(np.float32)
        return float(self._predict_fn(w).numpy()[0, 0])
