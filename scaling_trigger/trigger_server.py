"""
伸缩触发模块 - Flask接口服务
提供HTTP API供外部调用，同时启动定时伸缩检测任务
"""
import os
import logging
from flask import Flask, request, jsonify

from scaling_decision import ScalingConfig, ScalingScheduler, MetricsCollector, LoadCalculator

logger = logging.getLogger(__name__)

app = Flask(__name__)

scheduler = None
config = None


def init_scaling_trigger():
    """初始化伸缩触发模块"""
    global scheduler, config
    config = ScalingConfig(
        prometheus_url=os.environ.get("PROMETHEUS_URL", "http://prometheus:9090"),
        prediction_url=os.environ.get("PREDICTION_URL", "http://load-prediction:5001"),
        check_interval=int(os.environ.get("CHECK_INTERVAL", "60")),
        scale_up_base_threshold=float(os.environ.get("SCALE_UP_THRESHOLD", "0.75")),
        scale_down_base_threshold=float(os.environ.get("SCALE_DOWN_THRESHOLD", "0.30")),
        min_instances=int(os.environ.get("MIN_INSTANCES", "2")),
        max_instances=int(os.environ.get("MAX_INSTANCES", "20")),
    )
    scheduler = ScalingScheduler(config)
    logger.info("伸缩触发模块初始化完成")


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({"status": "healthy", "scheduler_ready": scheduler is not None})


@app.route("/trigger", methods=["POST"])
def trigger_check():
    """手动触发一次伸缩检测"""
    if scheduler is None:
        return jsonify({"code": 500, "message": "调度器未初始化", "data": None}), 500
    try:
        scheduler._execute_cycle()
        return jsonify({"code": 200, "message": "伸缩检测已执行", "data": None})
    except Exception as e:
        return jsonify({"code": 500, "message": str(e), "data": None}), 500


@app.route("/metrics", methods=["GET"])
def get_current_metrics():
    """获取当前负载指标"""
    if scheduler is None:
        return jsonify({"code": 500, "message": "调度器未初始化", "data": None}), 500
    metrics = scheduler.collector.collect_all_metrics()
    return jsonify({"code": 200, "data": metrics, "message": "success"})


@app.route("/load", methods=["GET"])
def get_composite_load():
    """获取综合负载值"""
    if scheduler is None:
        return jsonify({"code": 500, "message": "调度器未初始化", "data": None}), 500
    metrics = scheduler.collector.collect_all_metrics()
    load = scheduler.decision_maker.calculator.calculate_composite_load(metrics)
    return jsonify({"code": 200, "data": {"composite_load": load, "metrics": metrics}, "message": "success"})


@app.route("/thresholds", methods=["GET"])
def get_thresholds():
    """获取当前自适应阈值"""
    if scheduler is None:
        return jsonify({"code": 500, "message": "调度器未初始化", "data": None}), 500
    at = scheduler.decision_maker.adaptive_threshold
    return jsonify({
        "code": 200,
        "data": {
            "scale_up_threshold": at.current_scale_up_threshold,
            "scale_down_threshold": at.current_scale_down_threshold,
            "history_size": len(at.load_history),
        },
        "message": "success",
    })


@app.route("/scheduler/start", methods=["POST"])
def start_scheduler():
    """启动定时任务"""
    if scheduler is None:
        return jsonify({"code": 500, "message": "调度器未初始化", "data": None}), 500
    scheduler.start()
    return jsonify({"code": 200, "message": "定时任务已启动", "data": None})


@app.route("/scheduler/stop", methods=["POST"])
def stop_scheduler():
    """停止定时任务"""
    if scheduler is None:
        return jsonify({"code": 500, "message": "调度器未初始化", "data": None}), 500
    scheduler.stop()
    return jsonify({"code": 200, "message": "定时任务已停止", "data": None})


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    init_scaling_trigger()
    # 自动启动定时任务
    scheduler.start()
    app.run(host="0.0.0.0", port=5004, debug=False)
