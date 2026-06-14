"""
Kubernetes容器资源调度模块 - Flask接口服务
提供HTTP API供伸缩触发模块调用
"""
import logging
import os
from typing import Optional

from flask import Flask, request, jsonify

from k8s_scheduler import K8sScheduler

logger = logging.getLogger(__name__)

app = Flask(__name__)

scheduler: Optional[K8sScheduler] = None

DEFAULT_NAMESPACE = os.environ.get("K8S_NAMESPACE", "default")
IN_CLUSTER = os.environ.get("K8S_IN_CLUSTER", "true").lower() == "true"
KUBECONFIG_PATH = os.environ.get("KUBECONFIG_PATH", "")


def init_scheduler():
    """初始化K8s调度器"""
    global scheduler
    try:
        scheduler = K8sScheduler(
            kubeconfig_path=KUBECONFIG_PATH if not IN_CLUSTER else None,
            in_cluster=IN_CLUSTER,
            namespace=DEFAULT_NAMESPACE,
        )
        logger.info("K8s调度器初始化成功")
    except Exception as e:
        logger.error("K8s调度器初始化失败: %s", e)
        scheduler = None


@app.route("/health", methods=["GET"])
def health_check():
    """健康检查"""
    return jsonify({
        "status": "healthy",
        "scheduler_ready": scheduler is not None,
    })


@app.route("/scale", methods=["POST"])
def scale():
    """
    伸缩接口
    请求体:
    {
        "action": "scale_up" | "scale_down",
        "target_count": 5,
        "label_selector": "app=web-service",
        "image": "web-service:latest",
        "min_instances": 2
    }
    """
    try:
        body = request.get_json(force=True)
        action = body.get("action")
        target_count = body.get("target_count")
        label_selector = body.get("label_selector", "")
        image = body.get("image", "web-service:latest")
        min_instances = body.get("min_instances", 2)

        if scheduler is None:
            return jsonify({"code": 500, "message": "调度器未初始化", "data": None}), 500

        if action == "scale_up":
            # 获取当前实例数
            current_pods = scheduler.list_running_pods(label_selector=label_selector)
            current_count = len(current_pods)
            scale_count = target_count - current_count

            if scale_count <= 0:
                return jsonify({
                    "code": 200,
                    "message": "当前实例数已满足目标",
                    "data": {"current_count": current_count, "target_count": target_count},
                })

            created = scheduler.scale_up(
                base_name=label_selector.split("=")[-1] if "=" in label_selector else "app",
                image=image,
                count=scale_count,
            )
            return jsonify({
                "code": 200,
                "message": "扩容完成",
                "data": {
                    "action": "scale_up",
                    "created_pods": created,
                    "created_count": len(created),
                },
            })

        elif action == "scale_down":
            deleted = scheduler.scale_down(
                label_selector=label_selector,
                count=target_count,
                min_instances=min_instances,
            )
            return jsonify({
                "code": 200,
                "message": "缩容完成",
                "data": {
                    "action": "scale_down",
                    "deleted_pods": deleted,
                    "deleted_count": len(deleted),
                },
            })

        else:
            return jsonify({"code": 400, "message": f"未知操作: {action}", "data": None}), 400

    except Exception as e:
        logger.error("伸缩操作异常: %s", e)
        return jsonify({"code": 500, "message": str(e), "data": None}), 500


@app.route("/migrate", methods=["POST"])
def migrate():
    """
    Pod迁移接口
    请求体:
    {
        "max_migrations": 3,
        "overload_threshold": 15,
        "idle_threshold": 5
    }
    """
    try:
        body = request.get_json(force=True) if request.is_json else {}
        max_migrations = body.get("max_migrations", 3)
        overload_threshold = body.get("overload_threshold", 15)
        idle_threshold = body.get("idle_threshold", 5)

        if scheduler is None:
            return jsonify({"code": 500, "message": "调度器未初始化", "data": None}), 500

        migrations = scheduler.migrate_pods(
            max_migrations=max_migrations,
            overload_threshold=overload_threshold,
            idle_threshold=idle_threshold,
        )
        return jsonify({
            "code": 200,
            "message": "迁移完成",
            "data": {"migrations": migrations, "count": len(migrations)},
        })

    except Exception as e:
        logger.error("Pod迁移异常: %s", e)
        return jsonify({"code": 500, "message": str(e), "data": None}), 500


@app.route("/cluster/summary", methods=["GET"])
def cluster_summary():
    """集群资源概览"""
    if scheduler is None:
        return jsonify({"code": 500, "message": "调度器未初始化", "data": None}), 500
    summary = scheduler.get_cluster_summary()
    return jsonify({"code": 200, "data": summary, "message": "success"})


@app.route("/pods", methods=["GET"])
def list_pods():
    """查询运行中的Pod"""
    if scheduler is None:
        return jsonify({"code": 500, "message": "调度器未初始化", "data": None}), 500
    label_selector = request.args.get("label_selector", "")
    pods = scheduler.list_running_pods(label_selector=label_selector)
    pod_list = [
        {
            "name": p.metadata.name,
            "namespace": p.metadata.namespace,
            "node": p.spec.node_name,
            "status": p.status.phase,
            "ip": p.status.pod_ip,
        }
        for p in pods
    ]
    return jsonify({"code": 200, "data": pod_list, "message": "success"})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    init_scheduler()
    app.run(host="0.0.0.0", port=5002, debug=False)
