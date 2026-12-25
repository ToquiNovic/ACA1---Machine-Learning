"""TensorFlow/Keras supervised classification model builders."""

from __future__ import annotations

import tensorflow as tf


def _compile_binary_model(model: tf.keras.Model, learning_rate: float) -> tf.keras.Model:
    """Compile a binary classification Keras model with consistent loss and metrics."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="roc_auc", curve="ROC"),
            tf.keras.metrics.AUC(name="pr_auc", curve="PR"),
        ],
    )
    return model


def build_logistic_regression(
    input_dim: int,
    *,
    l2_reg: float = 1e-4,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Build a logistic regression model in TensorFlow (single sigmoid layer)."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,), name="features"),
            tf.keras.layers.Dense(
                units=1,
                activation="sigmoid",
                kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
                name="logistic_output",
            ),
        ],
        name="bank_logistic_regression_tf",
    )
    return _compile_binary_model(model, learning_rate=learning_rate)


def build_mlp_classifier(
    input_dim: int,
    *,
    l2_reg: float = 1e-4,
    dropout_rate: float = 0.2,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Build a shallow MLP neural network in TensorFlow for comparative analysis."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,), name="features"),
            tf.keras.layers.Dense(
                units=32,
                activation="relu",
                kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
                name="hidden_1",
            ),
            tf.keras.layers.Dropout(rate=dropout_rate, name="dropout_1"),
            tf.keras.layers.Dense(
                units=16,
                activation="relu",
                kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
                name="hidden_2",
            ),
            tf.keras.layers.Dense(
                units=1,
                activation="sigmoid",
                name="mlp_output",
            ),
        ],
        name="bank_mlp_classifier_tf",
    )
    return _compile_binary_model(model, learning_rate=learning_rate)
