"""
系统集成 - 主控服务
整合所有模块，提供统一入口，启动伸缩闭环链路
"""
import os
import time
import logging
import threading
from flask import Flask, request, jsonify

from system_integration import (
    ModuleConnector, ErrorHandler, ApiResponse,
    setup_logging, ScalingSystemError,
)

logger = logging.getLogger(__name__)

app = Flask(__name__)

connector = None


def init_connector():
    """初始化模块连接器"""
    global connector
    connector = ModuleConnector(
        prometheus_url=os.environ.get("PROMETHEUS_URL", "http://prometheus:9090"),
        prediction_url=os.environ.get("PREDICTION_URL", "http://load-prediction:5001"),
        scaling_trigger_url=os.environ.get("SCALING_TRIGGER_URL", "http://scaling-trigger:5004"),
        k8s_scheduler_url=os.environ.get("K8S_SCHEDULER_URL", "http://k8s-scheduler:5002"),
        vm_scaling_url=os.environ.get("VM_SCALING_URL", "http://vm-scaling:5003"),
    )


@app.route("/health", methods=["GET"])
def health_check():
    """系统健康检查"""
    return jsonify(ApiResponse.success(data={
        "status": "healthy",
        "modules": {
            "connector_ready": connector is not None,
        },
    }))


@app.route("/cycle/execute", methods=["POST"])
def execute_cycle():
    """手动触发一次伸缩闭环"""
    try:
        if connector is None:
            return jsonify(ApiResponse.error(code=500, message="连接器未初始化")), 500
        result = connector.execute_scaling_cycle()
        return jsonify(result)
    except Exception as e:
        return jsonify(ErrorHandler.handle(e))


@app.route("/system/status", methods=["GET"])
def system_status():
    """系统整体状态"""
    import requests
    modules_status = {}
    module_urls = {
        "load_prediction": os.environ.get("PREDICTION_URL", "http://load-prediction:5001"),
        "k8s_scheduler": os.environ.get("K8S_SCHEDULER_URL", "http://k8s-scheduler:5002"),
        "vm_scaling": os.environ.get("VM_SCALING_URL", "http://vm-scaling:5003"),
    }
    for name, url in module_urls.items():
        try:
            resp = requests.get(f"{url}/health", timeout=5)
            modules_status[name] = "healthy" if resp.status_code == 200 else "unhealthy"
        except Exception:
            modules_status[name] = "unreachable"

    return jsonify(ApiResponse.success(data=modules_status))


if __name__ == "__main__":
    setup_logging(level=os.environ.get("LOG_LEVEL", "INFO"))
    init_connector()
    app.run(host="0.0.0.0", port=5005, debug=False)
