"""
虚拟机与容器协同伸缩模块 - Flask接口服务
"""
import logging
import os
from typing import Optional

from flask import Flask, request, jsonify

from vm_container_scaling import VMContainerScaling, OpenStackClient, SSHExecutor
from k8s_scheduler.k8s_scheduler import K8sScheduler

logger = logging.getLogger(__name__)

app = Flask(__name__)

scaling_manager: Optional[VMContainerScaling] = None


def init_scaling_manager():
    """初始化协同伸缩管理器"""
    global scaling_manager
    try:
        os_client = OpenStackClient(
            auth_url=os.environ.get("OS_AUTH_URL", "http://keystone:5000/v3"),
            project_name=os.environ.get("OS_PROJECT_NAME", "admin"),
            username=os.environ.get("OS_USERNAME", "admin"),
            password=os.environ.get("OS_PASSWORD", "admin"),
            user_domain_name=os.environ.get("OS_USER_DOMAIN_NAME", "Default"),
            project_domain_name=os.environ.get("OS_PROJECT_DOMAIN_NAME", "Default"),
        )
        k8s = K8sScheduler(
            in_cluster=os.environ.get("K8S_IN_CLUSTER", "true").lower() == "true",
            namespace=os.environ.get("K8S_NAMESPACE", "default"),
        )
        ssh = SSHExecutor(
            username=os.environ.get("SSH_USERNAME", "ubuntu"),
            key_filename=os.environ.get("SSH_KEY_PATH", None),
        )
        scaling_manager = VMContainerScaling(
            openstack_client=os_client,
            k8s_scheduler=k8s,
            ssh_executor=ssh,
            vm_scale_up_threshold=float(os.environ.get("VM_SCALE_UP_THRESHOLD", "0.80")),
            vm_scale_down_threshold=float(os.environ.get("VM_SCALE_DOWN_THRESHOLD", "0.30")),
            min_vm_count=int(os.environ.get("MIN_VM_COUNT", "2")),
            max_vm_count=int(os.environ.get("MAX_VM_COUNT", "10")),
        )
        logger.info("协同伸缩管理器初始化成功")
    except Exception as e:
        logger.error("协同伸缩管理器初始化失败: %s", e)
        scaling_manager = None


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({"status": "healthy", "manager_ready": scaling_manager is not None})


@app.route("/vm/scale-up", methods=["POST"])
def vm_scale_up():
    """
    虚拟机扩容接口
    请求体:
    {
        "flavor_name": "m1.medium",
        "image_name": "ubuntu-22.04",
        "network_name": "private-net",
        "key_name": "cloud-key",
        "k8s_join_command": "kubeadm join ..."
    }
    """
    try:
        if scaling_manager is None:
            return jsonify({"code": 500, "message": "管理器未初始化", "data": None}), 500

        body = request.get_json(force=True) if request.is_json else {}
        result = scaling_manager.vm_scale_up(
            flavor_name=body.get("flavor_name", "m1.medium"),
            image_name=body.get("image_name", "ubuntu-22.04"),
            network_name=body.get("network_name", "private-net"),
            key_name=body.get("key_name", "cloud-key"),
            k8s_join_command=body.get("k8s_join_command"),
        )
        if result:
            return jsonify({"code": 200, "data": result, "message": "虚拟机扩容成功"})
        else:
            return jsonify({"code": 500, "message": "虚拟机扩容失败", "data": None}), 500
    except Exception as e:
        return jsonify({"code": 500, "message": str(e), "data": None}), 500


@app.route("/vm/scale-down", methods=["POST"])
def vm_scale_down():
    """
    虚拟机缩容接口
    请求体:
    {
        "node_name": "k8s-worker-xxx"
    }
    """
    try:
        if scaling_manager is None:
            return jsonify({"code": 500, "message": "管理器未初始化", "data": None}), 500

        body = request.get_json(force=True)
        node_name = body.get("node_name")
        if not node_name:
            return jsonify({"code": 400, "message": "缺少node_name参数", "data": None}), 400

        success = scaling_manager.vm_scale_down(node_name)
        if success:
            return jsonify({"code": 200, "message": "虚拟机缩容成功", "data": {"node_name": node_name}})
        else:
            return jsonify({"code": 500, "message": "虚拟机缩容失败", "data": None}), 500
    except Exception as e:
        return jsonify({"code": 500, "message": str(e), "data": None}), 500


@app.route("/cooperative/decision", methods=["GET"])
def cooperative_decision():
    """协同伸缩决策接口"""
    if scaling_manager is None:
        return jsonify({"code": 500, "message": "管理器未初始化", "data": None}), 500
    decision = scaling_manager.cooperative_scaling_decision()
    return jsonify({"code": 200, "data": decision, "message": "success"})


@app.route("/cluster/usage", methods=["GET"])
def cluster_usage():
    """集群资源使用率接口"""
    if scaling_manager is None:
        return jsonify({"code": 500, "message": "管理器未初始化", "data": None}), 500
    usage = scaling_manager.get_cluster_resource_usage()
    return jsonify({"code": 200, "data": usage, "message": "success"})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    init_scaling_manager()
    app.run(host="0.0.0.0", port=5003, debug=False)
