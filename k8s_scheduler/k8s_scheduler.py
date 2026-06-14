"""
Kubernetes容器资源调度模块
基于Kubernetes官方Python SDK，实现容器实例的扩容、缩容、Pod迁移与负载均衡
"""
import logging
import random
from typing import Dict, List, Optional, Tuple

from kubernetes import client, config as k8s_config
from kubernetes.client.rest import ApiException

logger = logging.getLogger(__name__)


class K8sScheduler:
    """Kubernetes容器资源调度器"""

    def __init__(
        self,
        kubeconfig_path: Optional[str] = None,
        in_cluster: bool = True,
        namespace: str = "default",
    ):
        """
        初始化Kubernetes客户端
        :param kubeconfig_path: kubeconfig文件路径，集群外使用
        :param in_cluster: 是否在集群内运行
        :param namespace: 默认命名空间
        """
        self.namespace = namespace
        try:
            if in_cluster:
                k8s_config.load_incluster_config()
            else:
                k8s_config.load_kube_config(config_file=kubeconfig_path)
            self.core_api = client.CoreV1Api()
            self.apps_api = client.AppsV1Api()
            logger.info("Kubernetes API连接成功")
        except Exception as e:
            logger.error("Kubernetes API连接失败: %s", e)
            raise

    # ==================== 扩容相关 ====================

    def create_pod(
        self,
        name: str,
        image: str,
        cpu_request: str = "100m",
        cpu_limit: str = "500m",
        memory_request: str = "128Mi",
        memory_limit: str = "512Mi",
        port: int = 8080,
        labels: Optional[Dict[str, str]] = None,
        env_vars: Optional[Dict[str, str]] = None,
        restart_policy: str = "Always",
        node_name: Optional[str] = None,
    ) -> Optional[client.V1Pod]:
        """
        创建单个Pod实例
        :param name: Pod名称
        :param image: 容器镜像
        :param cpu_request/memory_request: 资源请求
        :param cpu_limit/memory_limit: 资源限制
        :param port: 容器端口
        :param labels: 标签
        :param env_vars: 环境变量
        :param restart_policy: 重启策略
        :param node_name: 指定调度节点
        """
        pod_labels = labels or {"app": name}
        container_env = None
        if env_vars:
            container_env = [
                client.V1EnvVar(name=k, value=v) for k, v in env_vars.items()
            ]

        container = client.V1Container(
            name=name,
            image=image,
            ports=[client.V1ContainerPort(container_port=port)],
            resources=client.V1ResourceRequirements(
                requests={"cpu": cpu_request, "memory": memory_request},
                limits={"cpu": cpu_limit, "memory": memory_limit},
            ),
            env=container_env,
        )

        pod_spec = client.V1PodSpec(
            containers=[container],
            restart_policy=restart_policy,
        )
        if node_name:
            pod_spec.node_name = node_name

        pod = client.V1Pod(
            api_version="v1",
            kind="Pod",
            metadata=client.V1ObjectMeta(
                name=name,
                labels=pod_labels,
            ),
            spec=pod_spec,
        )

        try:
            result = self.core_api.create_namespaced_pod(
                namespace=self.namespace, body=pod
            )
            logger.info("Pod创建成功: %s", name)
            return result
        except ApiException as e:
            logger.error("Pod创建失败: %s, 原因: %s", name, e.body if e.body else str(e))
            return None

    def scale_up(
        self,
        base_name: str,
        image: str,
        count: int,
        cpu_request: str = "100m",
        cpu_limit: str = "500m",
        memory_request: str = "128Mi",
        memory_limit: str = "512Mi",
        port: int = 8080,
        labels: Optional[Dict[str, str]] = None,
    ) -> List[str]:
        """
        批量扩容：根据指令批量创建容器实例
        :param base_name: Pod名称前缀
        :param image: 容器镜像
        :param count: 扩容数量
        :return: 成功创建的Pod名称列表
        """
        created_pods = []
        for i in range(count):
            pod_name = f"{base_name}-{random.randint(10000, 99999)}"
            result = self.create_pod(
                name=pod_name,
                image=image,
                cpu_request=cpu_request,
                cpu_limit=cpu_limit,
                memory_request=memory_request,
                memory_limit=memory_limit,
                port=port,
                labels=labels or {"app": base_name},
            )
            if result:
                created_pods.append(pod_name)
            else:
                logger.warning("扩容Pod失败，跳过: %s", pod_name)

        logger.info("批量扩容完成: 成功 %d/%d", len(created_pods), count)
        return created_pods

    def scale_deployment(self, deployment_name: str, target_replicas: int) -> bool:
        """
        通过调整Deployment副本数实现扩缩容
        :param deployment_name: Deployment名称
        :param target_replicas: 目标副本数
        """
        try:
            body = {"spec": {"replicas": target_replicas}}
            self.apps_api.patch_namespaced_deployment(
                name=deployment_name,
                namespace=self.namespace,
                body=body,
            )
            logger.info("Deployment %s 副本数调整为 %d", deployment_name, target_replicas)
            return True
        except ApiException as e:
            logger.error("Deployment扩缩容失败: %s", e.body if e.body else str(e))
            return False

    # ==================== 缩容相关 ====================

    def list_running_pods(
        self,
        label_selector: Optional[str] = None,
    ) -> List[client.V1Pod]:
        """查询集群内运行的Pod"""
        try:
            result = self.core_api.list_namespaced_pod(
                namespace=self.namespace,
                label_selector=label_selector,
                field_selector="status.phase=Running",
            )
            return result.items
        except ApiException as e:
            logger.error("查询Pod失败: %s", e)
            return []

    def get_pod_metrics(self, pod_name: str) -> Dict[str, float]:
        """获取Pod负载数据（通过Metrics API）"""
        try:
            metrics_api = client.CustomObjectsApi()
            metrics = metrics_api.get_namespaced_custom_object(
                group="metrics.k8s.io",
                version="v1beta1",
                namespace=self.namespace,
                plural="pods",
                name=pod_name,
            )
            containers = metrics.get("containers", [])
            total_cpu = 0.0
            total_memory = 0.0
            for c in containers:
                usage = c.get("usage", {})
                cpu_str = usage.get("cpu", "0")
                mem_str = usage.get("memory", "0Ki")
                # 解析CPU（核数）
                if cpu_str.endswith("n"):
                    total_cpu += float(cpu_str[:-1]) / 1e9
                elif cpu_str.endswith("m"):
                    total_cpu += float(cpu_str[:-1]) / 1000.0
                else:
                    total_cpu += float(cpu_str)
                # 解析内存（Ki）
                if mem_str.endswith("Ki"):
                    total_memory += float(mem_str[:-2])
                elif mem_str.endswith("Mi"):
                    total_memory += float(mem_str[:-2]) * 1024
            return {"cpu": total_cpu, "memory": total_memory}
        except Exception as e:
            logger.debug("获取Pod指标失败 %s: %s", pod_name, e)
            return {"cpu": 0.0, "memory": 0.0}

    def scale_down(
        self,
        label_selector: str,
        count: int,
        min_instances: int = 2,
    ) -> List[str]:
        """
        缩容：筛选低负载实例并删除
        :param label_selector: 标签选择器
        :param count: 缩容数量
        :param min_instances: 最小实例数保证业务可用
        :return: 被删除的Pod名称列表
        """
        pods = self.list_running_pods(label_selector=label_selector)
        if len(pods) <= min_instances:
            logger.info(
                "当前实例数 %d <= 最小实例数 %d，不允许缩容",
                len(pods), min_instances,
            )
            return []

        # 获取每个Pod的负载
        pod_loads = []
        for pod in pods:
            metrics = self.get_pod_metrics(pod.metadata.name)
            pod_loads.append({
                "name": pod.metadata.name,
                "cpu": metrics.get("cpu", 0),
                "memory": metrics.get("memory", 0),
                "node": pod.spec.node_name,
            })

        # 按CPU负载升序排序，优先删除低负载实例
        pod_loads.sort(key=lambda x: x["cpu"])

        # 限制缩容数量，确保不低于最小实例数
        max_deletable = len(pods) - min_instances
        actual_count = min(count, max_deletable)

        deleted_pods = []
        for i in range(actual_count):
            pod_name = pod_loads[i]["name"]
            if self.delete_pod(pod_name):
                deleted_pods.append(pod_name)

        logger.info("缩容完成: 删除 %d 个低负载Pod", len(deleted_pods))
        return deleted_pods

    def delete_pod(self, pod_name: str) -> bool:
        """删除指定Pod"""
        try:
            self.core_api.delete_namespaced_pod(
                name=pod_name,
                namespace=self.namespace,
                body=client.V1DeleteOptions(grace_period_seconds=30),
            )
            logger.info("Pod删除成功: %s", pod_name)
            return True
        except ApiException as e:
            logger.error("Pod删除失败: %s, 原因: %s", pod_name, e.body if e.body else str(e))
            return False

    # ==================== Pod迁移与负载均衡 ====================

    def get_node_loads(self) -> Dict[str, Dict]:
        """统计所有节点负载"""
        try:
            nodes = self.core_api.list_node()
            node_loads = {}
            for node in nodes.items:
                node_name = node.metadata.name
                # 获取节点上的Pod数量
                pods = self.core_api.list_pod_for_all_namespaces(
                    field_selector=f"spec.nodeName={node_name}"
                )
                pod_count = len(pods.items)
                # 获取节点资源使用情况
                allocatable = node.status.allocatable or {}
                cpu_alloc = allocatable.get("cpu", "0")
                mem_alloc = allocatable.get("memory", "0Ki")

                node_loads[node_name] = {
                    "pod_count": pod_count,
                    "cpu_allocatable": cpu_alloc,
                    "memory_allocatable": mem_alloc,
                }
            return node_loads
        except ApiException as e:
            logger.error("获取节点负载失败: %s", e)
            return {}

    def identify_overloaded_and_idle_nodes(
        self,
        overload_threshold: int = 15,
        idle_threshold: int = 5,
    ) -> Tuple[List[str], List[str]]:
        """
        识别过载节点与空闲节点
        :param overload_threshold: 过载判定Pod数量阈值
        :param idle_threshold: 空闲判定Pod数量阈值
        """
        node_loads = self.get_node_loads()
        overloaded = []
        idle = []
        for node_name, load_info in node_loads.items():
            pod_count = load_info["pod_count"]
            if pod_count >= overload_threshold:
                overloaded.append(node_name)
            elif pod_count <= idle_threshold:
                idle.append(node_name)
        return overloaded, idle

    def migrate_pods(
        self,
        max_migrations: int = 3,
        overload_threshold: int = 15,
        idle_threshold: int = 5,
    ) -> List[Dict]:
        """
        Pod迁移：将过载节点的Pod迁移至空闲节点（删除重建方式）
        :param max_migrations: 单次最大迁移数量
        :param overload_threshold: 过载判定阈值
        :param idle_threshold: 空闲判定阈值
        :return: 迁移记录列表
        """
        overloaded_nodes, idle_nodes = self.identify_overloaded_and_idle_nodes(
            overload_threshold, idle_threshold
        )

        if not overloaded_nodes or not idle_nodes:
            logger.info("无需迁移: 过载节点=%d, 空闲节点=%d", len(overloaded_nodes), len(idle_nodes))
            return []

        migrations = []
        migration_count = 0

        for over_node in overloaded_nodes:
            if migration_count >= max_migrations:
                break

            # 获取过载节点上的Pod
            pods = self.core_api.list_namespaced_pod(
                namespace=self.namespace,
                field_selector=f"spec.nodeName={over_node}",
            )

            for pod in pods.items:
                if migration_count >= max_migrations:
                    break

                # 跳过系统Pod
                if pod.metadata.namespace == "kube-system":
                    continue

                target_node = idle_nodes[migration_count % len(idle_nodes)]

                # 记录Pod信息用于重建
                migration_record = {
                    "pod_name": pod.metadata.name,
                    "source_node": over_node,
                    "target_node": target_node,
                    "image": pod.spec.containers[0].image if pod.spec.containers else "",
                    "labels": pod.metadata.labels,
                    "status": "pending",
                }

                # 删除原Pod
                if self.delete_pod(pod.metadata.name):
                    # 在目标节点重建Pod
                    new_pod_name = f"{pod.metadata.name}-migrated"
                    result = self.create_pod(
                        name=new_pod_name,
                        image=migration_record["image"],
                        labels=migration_record["labels"],
                        node_name=target_node,
                    )
                    if result:
                        migration_record["status"] = "success"
                        migration_record["new_pod_name"] = new_pod_name
                    else:
                        migration_record["status"] = "failed"
                    migrations.append(migration_record)
                    migration_count += 1

        logger.info("Pod迁移完成: 成功 %d 次", sum(1 for m in migrations if m["status"] == "success"))
        return migrations

    # ==================== 辅助方法 ====================

    def get_cluster_summary(self) -> Dict:
        """获取集群资源概览"""
        try:
            nodes = self.core_api.list_node()
            pods = self.core_api.list_pod_for_all_namespaces()
            running_pods = [p for p in pods.items if p.status.phase == "Running"]
            return {
                "node_count": len(nodes.items),
                "total_pods": len(pods.items),
                "running_pods": len(running_pods),
                "namespace": self.namespace,
            }
        except ApiException as e:
            logger.error("获取集群概览失败: %s", e)
            return {}
