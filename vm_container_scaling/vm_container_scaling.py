"""
虚拟机与容器协同伸缩模块
融合OpenStack SDK与Kubernetes SDK，实现虚拟机与容器联动调度
"""
import logging
import time
import paramiko
from typing import Dict, List, Optional, Tuple

from openstack import connection
from k8s_scheduler.k8s_scheduler import K8sScheduler

logger = logging.getLogger(__name__)


class OpenStackClient:
    """OpenStack客户端，封装虚拟机管理操作"""

    def __init__(
        self,
        auth_url: str,
        project_name: str,
        username: str,
        password: str,
        user_domain_name: str = "Default",
        project_domain_name: str = "Default",
        region_name: str = "RegionOne",
    ):
        """初始化OpenStack连接"""
        try:
            self.conn = connection.Connection(
                auth_url=auth_url,
                project_name=project_name,
                username=username,
                password=password,
                user_domain_name=user_domain_name,
                project_domain_name=project_domain_name,
                region_name=region_name,
            )
            # 验证连接
            self.conn.compute.get_limits()
            logger.info("OpenStack API连接成功")
        except Exception as e:
            logger.error("OpenStack API连接失败: %s", e)
            raise

    def create_vm(
        self,
        name: str,
        flavor_name: str = "m1.medium",
        image_name: str = "ubuntu-22.04",
        network_name: str = "private-net",
        key_name: str = "cloud-key",
        security_groups: Optional[List[str]] = None,
        user_data: Optional[str] = None,
    ) -> Optional[Dict]:
        """
        创建虚拟机
        :param name: 虚拟机名称
        :param flavor_name: 硬件规格
        :param image_name: 镜像名称
        :param network_name: 网络名称
        :param key_name: SSH密钥对名称
        :param security_groups: 安全组
        :param user_data: 初始化脚本
        :return: 虚拟机信息字典
        """
        try:
            flavor = self.conn.compute.find_flavor(flavor_name)
            image = self.conn.compute.find_image(image_name)
            network = self.conn.network.find_network(network_name)

            if not flavor:
                logger.error("规格未找到: %s", flavor_name)
                return None
            if not image:
                logger.error("镜像未找到: %s", image_name)
                return None
            if not network:
                logger.error("网络未找到: %s", network_name)
                return None

            server_args = {
                "name": name,
                "flavor_id": flavor.id,
                "image_id": image.id,
                "networks": [{"uuid": network.id}],
                "key_name": key_name,
            }
            if security_groups:
                server_args["security_groups"] = [
                    {"name": sg} for sg in security_groups
                ]
            if user_data:
                server_args["user_data"] = user_data

            server = self.conn.compute.create_server(**server_args)
            logger.info("虚拟机创建请求已提交: %s (ID: %s)", name, server.id)

            # 等待虚拟机变为ACTIVE状态
            server = self.conn.compute.wait_for_server(server, timeout=300)
            if server.status == "ACTIVE":
                # 获取浮动IP
                floating_ip = self._assign_floating_ip(server, network_name)
                vm_info = {
                    "id": server.id,
                    "name": server.name,
                    "status": server.status,
                    "flavor": flavor_name,
                    "image": image_name,
                    "floating_ip": floating_ip,
                    "private_ip": self._get_server_private_ip(server),
                }
                logger.info("虚拟机创建成功: %s, IP: %s", name, floating_ip or vm_info["private_ip"])
                return vm_info
            else:
                logger.error("虚拟机创建失败: %s, 状态: %s", name, server.status)
                return None

        except Exception as e:
            logger.error("创建虚拟机异常: %s", e)
            return None

    def _assign_floating_ip(self, server, network_name: str) -> Optional[str]:
        """为虚拟机分配浮动IP"""
        try:
            ext_network = self.conn.network.find_network("public-net")
            if not ext_network:
                return None
            floating_ip = self.conn.network.create_floatingip(
                floating_network_id=ext_network.id
            )
            self.conn.compute.add_floating_ip_to_server(
                server, floating_ip.floating_ip_address
            )
            return floating_ip.floating_ip_address
        except Exception as e:
            logger.warning("分配浮动IP失败: %s", e)
            return None

    def _get_server_private_ip(self, server) -> Optional[str]:
        """获取虚拟机私有IP"""
        try:
            addresses = server.addresses
            for net_name, addr_list in addresses.items():
                for addr in addr_list:
                    if addr.get("OS-EXT-IPS:type") == "fixed":
                        return addr.get("addr")
        except Exception:
            pass
        return None

    def delete_vm(self, server_id: str) -> bool:
        """销毁虚拟机"""
        try:
            self.conn.compute.delete_server(server_id, force=True)
            logger.info("虚拟机销毁请求已提交: %s", server_id)
            return True
        except Exception as e:
            logger.error("虚拟机销毁失败: %s", e)
            return False

    def list_vms(self, status: Optional[str] = None) -> List[Dict]:
        """列出虚拟机"""
        try:
            kwargs = {}
            if status:
                kwargs["status"] = status
            servers = self.conn.compute.servers(**kwargs)
            vm_list = []
            for server in servers:
                vm_list.append({
                    "id": server.id,
                    "name": server.name,
                    "status": server.status,
                    "flavor": server.flavor.get("id") if isinstance(server.flavor, dict) else str(server.flavor),
                })
            return vm_list
        except Exception as e:
            logger.error("列出虚拟机失败: %s", e)
            return []

    def get_vm(self, server_id: str) -> Optional[Dict]:
        """获取虚拟机详情"""
        try:
            server = self.conn.compute.get_server(server_id)
            return {
                "id": server.id,
                "name": server.name,
                "status": server.status,
            }
        except Exception as e:
            logger.error("获取虚拟机详情失败: %s", e)
            return None


class SSHExecutor:
    """SSH远程命令执行器"""

    def __init__(
        self,
        username: str = "ubuntu",
        key_filename: Optional[str] = None,
        password: Optional[str] = None,
        timeout: int = 30,
    ):
        self.username = username
        self.key_filename = key_filename
        self.password = password
        self.timeout = timeout

    def execute(self, host: str, commands: List[str]) -> Tuple[bool, str]:
        """
        远程执行命令
        :param host: 目标主机IP
        :param commands: 命令列表
        :return: (是否成功, 输出内容)
        """
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            connect_kwargs = {
                "hostname": host,
                "username": self.username,
                "timeout": self.timeout,
            }
            if self.key_filename:
                connect_kwargs["key_filename"] = self.key_filename
            elif self.password:
                connect_kwargs["password"] = self.password

            client.connect(**connect_kwargs)

            full_output = ""
            for cmd in commands:
                stdin, stdout, stderr = client.exec_command(cmd, timeout=self.timeout)
                out = stdout.read().decode("utf-8", errors="replace")
                err = stderr.read().decode("utf-8", errors="replace")
                exit_code = stdout.channel.recv_exit_status()
                full_output += f"$ {cmd}\n{out}"
                if exit_code != 0:
                    full_output += f"[ERROR] {err}"
                    logger.error("远程命令执行失败: %s, 错误: %s", cmd, err)
                    return False, full_output

            return True, full_output

        except Exception as e:
            logger.error("SSH连接/执行异常: %s", e)
            return False, str(e)
        finally:
            client.close()


class VMContainerScaling:
    """虚拟机与容器协同伸缩管理器"""

    def __init__(
        self,
        openstack_client: OpenStackClient,
        k8s_scheduler: K8sScheduler,
        ssh_executor: SSHExecutor,
        vm_scale_up_threshold: float = 0.80,
        vm_scale_down_threshold: float = 0.30,
        min_vm_count: int = 2,
        max_vm_count: int = 10,
    ):
        self.os_client = openstack_client
        self.k8s = k8s_scheduler
        self.ssh = ssh_executor
        self.vm_scale_up_threshold = vm_scale_up_threshold
        self.vm_scale_down_threshold = vm_scale_down_threshold
        self.min_vm_count = min_vm_count
        self.max_vm_count = max_vm_count

    def get_cluster_resource_usage(self) -> Dict[str, float]:
        """统计Kubernetes集群整体资源使用率"""
        try:
            node_loads = self.k8s.get_node_loads()
            if not node_loads:
                return {"cpu_usage": 0.0, "memory_usage": 0.0, "node_count": 0}

            total_cpu_usage = 0.0
            total_mem_usage = 0.0
            node_count = len(node_loads)

            for node_name, load_info in node_loads.items():
                pods = self.k8s.list_running_pods()
                node_pods = [p for p in pods if p.spec.node_name == node_name]
                # 简化计算：基于Pod数量与节点容量估算
                pod_count = load_info.get("pod_count", 0)
                cpu_alloc = load_info.get("cpu_allocatable", "0")
                # 解析CPU可分配量
                if isinstance(cpu_alloc, str):
                    if cpu_alloc.endswith("m"):
                        cpu_total = float(cpu_alloc[:-1]) / 1000.0
                    else:
                        cpu_total = float(cpu_alloc)
                else:
                    cpu_total = float(cpu_alloc)

                # 估算CPU使用率
                cpu_per_pod = 0.1  # 假设每个Pod平均使用0.1核
                cpu_usage = min((pod_count * cpu_per_pod) / max(cpu_total, 0.1), 1.0)
                total_cpu_usage += cpu_usage
                total_mem_usage += cpu_usage  # 简化：内存使用率与CPU正相关

            avg_cpu = total_cpu_usage / node_count if node_count > 0 else 0
            avg_mem = total_mem_usage / node_count if node_count > 0 else 0

            return {
                "cpu_usage": round(avg_cpu, 4),
                "memory_usage": round(avg_mem, 4),
                "node_count": node_count,
            }
        except Exception as e:
            logger.error("获取集群资源使用率失败: %s", e)
            return {"cpu_usage": 0.0, "memory_usage": 0.0, "node_count": 0}

    def vm_scale_up(
        self,
        flavor_name: str = "m1.medium",
        image_name: str = "ubuntu-22.04",
        network_name: str = "private-net",
        key_name: str = "cloud-key",
        k8s_join_command: Optional[str] = None,
    ) -> Optional[Dict]:
        """
        虚拟机扩容：创建虚拟机并加入Kubernetes集群
        :param flavor_name: 虚拟机规格
        :param image_name: 镜像名称
        :param network_name: 网络名称
        :param key_name: SSH密钥对
        :param k8s_join_command: kubeadm join命令
        """
        vm_name = f"k8s-worker-{int(time.time())}"

        # 1. 创建虚拟机
        vm_info = self.os_client.create_vm(
            name=vm_name,
            flavor_name=flavor_name,
            image_name=image_name,
            network_name=network_name,
            key_name=key_name,
        )
        if not vm_info:
            logger.error("虚拟机扩容失败: 创建虚拟机未成功")
            return None

        # 2. 等待虚拟机就绪
        time.sleep(30)

        # 3. SSH远程执行命令，将新节点加入Kubernetes集群
        host_ip = vm_info.get("floating_ip") or vm_info.get("private_ip")
        if host_ip and k8s_join_command:
            join_commands = [
                "sudo swapoff -a",
                "sudo modprobe br_netfilter",
                k8s_join_command,
            ]
            success, output = self.ssh.execute(host_ip, join_commands)
            if success:
                logger.info("虚拟机 %s 已加入Kubernetes集群", vm_name)
                vm_info["k8s_joined"] = True
            else:
                logger.warning("虚拟机 %s 加入Kubernetes集群失败: %s", vm_name, output)
                vm_info["k8s_joined"] = False
        else:
            vm_info["k8s_joined"] = False
            logger.warning("未提供join命令或IP，跳过集群加入步骤")

        return vm_info

    def vm_scale_down(self, node_name: str) -> bool:
        """
        虚拟机缩容：驱逐容器、移出集群、销毁虚拟机
        :param node_name: 要缩容的节点名称
        """
        try:
            # 1. 驱逐节点内所有容器
            logger.info("开始驱逐节点 %s 上的Pod", node_name)
            pods = self.k8s.list_running_pods()
            node_pods = [p for p in pods if p.spec.node_name == node_name]

            for pod in node_pods:
                # 跳过DaemonSet管理的Pod
                if pod.metadata.owner_references:
                    is_daemon = any(
                        ref.kind == "DaemonSet" for ref in pod.metadata.owner_references
                    )
                    if is_daemon:
                        continue
                self.k8s.delete_pod(pod.metadata.name)
                logger.info("已驱逐Pod: %s", pod.metadata.name)

            # 2. 将节点标记为不可调度并移出集群
            self._cordon_and_drain_node(node_name)

            # 3. 查找对应的虚拟机并销毁
            vm_list = self.os_client.list_vms(status="ACTIVE")
            target_vm = None
            for vm in vm_list:
                if node_name in vm.get("name", ""):
                    target_vm = vm
                    break

            if target_vm:
                self.os_client.delete_vm(target_vm["id"])
                logger.info("虚拟机 %s (ID: %s) 已销毁", target_vm["name"], target_vm["id"])
            else:
                logger.warning("未找到节点 %s 对应的虚拟机", node_name)

            return True

        except Exception as e:
            logger.error("虚拟机缩容失败: %s", e)
            return False

    def _cordon_and_drain_node(self, node_name: str):
        """将节点标记为不可调度（cordon）"""
        try:
            body = {
                "spec": {
                    "unschedulable": True,
                }
            }
            self.k8s.core_api.patch_node(node_name, body)
            logger.info("节点 %s 已标记为不可调度", node_name)
        except Exception as e:
            logger.error("节点cordon失败: %s", e)

    def find_low_load_vm(self) -> Optional[str]:
        """筛选集群内低负载虚拟机节点"""
        node_loads = self.k8s.get_node_loads()
        if not node_loads:
            return None

        # 按Pod数量排序，找最低负载节点
        sorted_nodes = sorted(
            node_loads.items(), key=lambda x: x[1].get("pod_count", 0)
        )

        # 确保缩容后不低于最小节点数
        if len(sorted_nodes) <= self.min_vm_count:
            logger.info("节点数已达最小值 %d，不执行缩容", self.min_vm_count)
            return None

        return sorted_nodes[0][0]

    def cooperative_scaling_decision(self) -> Dict:
        """
        协同决策：根据Kubernetes集群整体资源使用率，自动触发虚拟机扩/缩容
        """
        usage = self.get_cluster_resource_usage()
        cpu_usage = usage.get("cpu_usage", 0)
        node_count = usage.get("node_count", 0)

        decision = {
            "action": "hold",
            "reason": "",
            "cluster_usage": usage,
        }

        if cpu_usage > self.vm_scale_up_threshold and node_count < self.max_vm_count:
            decision["action"] = "vm_scale_up"
            decision["reason"] = (
                f"集群CPU使用率 {cpu_usage:.2%} 超过阈值 {self.vm_scale_up_threshold:.2%}，"
                f"需要扩容虚拟机"
            )
        elif cpu_usage < self.vm_scale_down_threshold and node_count > self.min_vm_count:
            low_load_node = self.find_low_load_vm()
            if low_load_node:
                decision["action"] = "vm_scale_down"
                decision["target_node"] = low_load_node
                decision["reason"] = (
                    f"集群CPU使用率 {cpu_usage:.2%} 低于阈值 {self.vm_scale_down_threshold:.2%}，"
                    f"可缩容节点 {low_load_node}"
                )
        else:
            decision["reason"] = (
                f"集群CPU使用率 {cpu_usage:.2%} 在正常区间，无需虚拟机级伸缩"
            )

        logger.info("协同伸缩决策: %s", decision)
        return decision
