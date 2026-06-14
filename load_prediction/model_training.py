"""
负载预测模块 - 模型训练
搭建注意力机制+双层LSTM+Dropout的改进预测模型，完成训练、评估与持久化
"""
import numpy as np
import logging
import os
from typing import Dict, Tuple, Optional

import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Dropout, Attention,
    Multiply, GlobalAveragePooling1D, Permute, Reshape
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras import backend as K

logger = logging.getLogger(__name__)


class AttentionLayer(tf.keras.layers.Layer):
    """自定义注意力机制层"""

    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(
            name="attention_weight",
            shape=(input_shape[-1], 1),
            initializer="random_normal",
            trainable=True,
        )
        self.b = self.add_weight(
            name="attention_bias",
            shape=(input_shape[1], 1),
            initializer="zeros",
            trainable=True,
        )
        super(AttentionLayer, self).build(input_shape)

    def call(self, inputs):
        # inputs shape: (batch_size, time_steps, features)
        e = K.tanh(K.dot(inputs, self.W) + self.b)
        e = K.squeeze(e, axis=-1)
        alpha = K.softmax(e)
        alpha = K.expand_dims(alpha, axis=-1)
        context = inputs * alpha
        return context, alpha

    def compute_output_shape(self, input_shape):
        return input_shape, (input_shape[0], input_shape[1])


def build_attention_lstm_model(
    lookback: int = 60,
    n_features: int = 1,
    lstm_units: Tuple[int, int] = (128, 64),
    dropout_rate: float = 0.2,
    horizon: int = 10,
    learning_rate: float = 0.001,
) -> Model:
    """构建注意力机制+双层LSTM+Dropout预测模型"""
    inputs = Input(shape=(lookback, n_features), name="input_layer")

    # 第一层LSTM
    lstm1 = LSTM(lstm_units[0], return_sequences=True, name="lstm_1")(inputs)
    lstm1 = Dropout(dropout_rate, name="dropout_1")(lstm1)

    # 第二层LSTM
    lstm2 = LSTM(lstm_units[1], return_sequences=True, name="lstm_2")(lstm1)
    lstm2 = Dropout(dropout_rate, name="dropout_2")(lstm2)

    # 注意力机制
    attention_output, attention_weights = AttentionLayer(name="attention")(lstm2)

    # 加权求和
    context = GlobalAveragePooling1D(name="context_pooling")(attention_output)

    # 全连接输出层
    dense1 = Dense(64, activation="relu", name="dense_1")(context)
    dense1 = Dropout(dropout_rate, name="dropout_3")(dense1)
    outputs = Dense(horizon, activation="linear", name="output")(dense1)

    model = Model(inputs=inputs, outputs=outputs, name="Attention_LSTM")
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    lookback: int = 60,
    n_features: int = 1,
    lstm_units: Tuple[int, int] = (128, 64),
    dropout_rate: float = 0.2,
    horizon: int = 10,
    learning_rate: float = 0.001,
    batch_size: int = 32,
    epochs: int = 100,
    patience: int = 10,
    model_dir: str = "./models",
) -> Tuple[Model, Dict]:
    """训练模型"""
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "best_model.h5")

    model = build_attention_lstm_model(
        lookback=lookback,
        n_features=n_features,
        lstm_units=lstm_units,
        dropout_rate=dropout_rate,
        horizon=horizon,
        learning_rate=learning_rate,
    )

    model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=model_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    logger.info("模型训练完成，最佳模型已保存至: %s", model_path)
    return model, history.history


def evaluate_model(
    model: Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, float]:
    """评估模型精度，计算MAE、RMSE、MAPE"""
    y_pred = model.predict(X_test)

    mae = np.mean(np.abs(y_test - y_pred))
    rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))

    # MAPE计算，避免除零
    mask = y_test != 0
    if mask.any():
        mape = np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100
    else:
        mape = float("inf")

    metrics = {"MAE": mae, "RMSE": rmse, "MAPE": mape}
    logger.info("模型评估结果: MAE=%.4f, RMSE=%.4f, MAPE=%.2f%%", mae, rmse, mape)
    return metrics


def save_model(model: Model, model_dir: str = "./models"):
    """持久化保存模型"""
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "attention_lstm_model.h5")
    model.save(model_path)
    logger.info("模型已保存: %s", model_path)


def load_trained_model(model_path: str) -> Model:
    """加载已训练的模型"""
    model = load_model(model_path, custom_objects={"AttentionLayer": AttentionLayer})
    logger.info("模型已加载: %s", model_path)
    return model
