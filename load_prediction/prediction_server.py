"""
负载预测模块 - Flask接口部署
加载本地模型，对外提供预测接口，接收历史负载数据，输出未来负载预测结果
"""
import numpy as np
import logging
import os
from typing import Dict, Any

from flask import Flask, request, jsonify
import joblib
import tensorflow as tf

from model_training import load_trained_model, AttentionLayer

logger = logging.getLogger(__name__)

app = Flask(__name__)

# 全局模型与归一化器
model = None
scaler = None

DEFAULT_MODEL_PATH = os.environ.get("MODEL_PATH", "./models/attention_lstm_model.h5")
DEFAULT_SCALER_PATH = os.environ.get("SCALER_PATH", "./models/scaler.pkl")
DEFAULT_LOOKBACK = int(os.environ.get("LOOKBACK", "60"))
DEFAULT_HORIZON = int(os.environ.get("HORIZON", "10"))


def init_model():
    """初始化加载模型和归一化器"""
    global model, scaler
    try:
        model = load_trained_model(DEFAULT_MODEL_PATH)
        logger.info("预测模型加载成功")
    except Exception as e:
        logger.error("模型加载失败: %s", e)
        model = None

    try:
        scaler = joblib.load(DEFAULT_SCALER_PATH)
        logger.info("归一化器加载成功")
    except Exception as e:
        logger.error("归一化器加载失败: %s", e)
        scaler = None


@app.route("/health", methods=["GET"])
def health_check():
    """健康检查接口"""
    return jsonify({"status": "healthy", "model_loaded": model is not None})


@app.route("/predict", methods=["POST"])
def predict():
    """
    负载预测接口
    请求体:
    {
        "data": [0.1, 0.2, ...],  // 归一化后的历史负载数据，长度需>=lookback
        "lookback": 60,            // 可选，默认60
        "horizon": 10              // 可选，默认10
    }
    响应:
    {
        "code": 200,
        "data": {
            "predictions": [0.15, 0.18, ...],  // 归一化的预测结果
            "predictions_original": [45.2, 52.1, ...],  // 反归一化后的预测结果
            "horizon": 10
        },
        "message": "success"
    }
    """
    try:
        body = request.get_json(force=True)
        data = body.get("data", [])
        lookback = body.get("lookback", DEFAULT_LOOKBACK)
        horizon = body.get("horizon", DEFAULT_HORIZON)

        if not data:
            return jsonify({"code": 400, "message": "请求数据为空", "data": None}), 400

        if len(data) < lookback:
            return jsonify({
                "code": 400,
                "message": f"数据长度不足，需要至少{lookback}个数据点",
                "data": None,
            }), 400

        if model is None:
            return jsonify({"code": 500, "message": "模型未加载", "data": None}), 500

        # 取最近lookback个数据点
        input_data = np.array(data[-lookback:])
        # 构建模型输入: (1, lookback, 1)
        X = input_data.reshape(1, lookback, 1)

        # 执行预测
        predictions = model.predict(X, verbose=0)
        pred_values = predictions[0].tolist()

        # 反归一化
        pred_original = None
        if scaler is not None:
            pred_array = np.array(pred_values).reshape(-1, 1)
            pred_original = scaler.inverse_transform(pred_array).flatten().tolist()

        result = {
            "predictions": pred_values,
            "predictions_original": pred_original,
            "horizon": horizon,
        }

        logger.info("预测完成: 输入长度=%d, 预测步长=%d", len(data), horizon)
        return jsonify({"code": 200, "data": result, "message": "success"})

    except Exception as e:
        logger.error("预测异常: %s", e)
        return jsonify({"code": 500, "message": f"预测异常: {str(e)}", "data": None}), 500


@app.route("/predict/batch", methods=["POST"])
def batch_predict():
    """
    批量预测接口
    请求体:
    {
        "metrics": {
            "cpu": {"data": [...]},
            "memory": {"data": [...]},
            "network": {"data": [...]}
        },
        "lookback": 60,
        "horizon": 10
    }
    """
    try:
        body = request.get_json(force=True)
        metrics = body.get("metrics", {})
        lookback = body.get("lookback", DEFAULT_LOOKBACK)
        horizon = body.get("horizon", DEFAULT_HORIZON)

        if model is None:
            return jsonify({"code": 500, "message": "模型未加载", "data": None}), 500

        results = {}
        for metric_name, metric_data in metrics.items():
            data = metric_data.get("data", [])
            if len(data) < lookback:
                results[metric_name] = {"error": f"数据长度不足，需要至少{lookback}个数据点"}
                continue

            input_data = np.array(data[-lookback:])
            X = input_data.reshape(1, lookback, 1)
            predictions = model.predict(X, verbose=0)
            pred_values = predictions[0].tolist()

            pred_original = None
            if scaler is not None:
                pred_array = np.array(pred_values).reshape(-1, 1)
                pred_original = scaler.inverse_transform(pred_array).flatten().tolist()

            results[metric_name] = {
                "predictions": pred_values,
                "predictions_original": pred_original,
            }

        return jsonify({"code": 200, "data": results, "message": "success"})

    except Exception as e:
        logger.error("批量预测异常: %s", e)
        return jsonify({"code": 500, "message": f"批量预测异常: {str(e)}", "data": None}), 500


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    init_model()
    app.run(host="0.0.0.0", port=5001, debug=False)
