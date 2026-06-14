"""
数据采集模块 - Prometheus数据查询接口
提供从Prometheus查询时序负载数据的封装方法
"""
import requests
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class PrometheusClient:
    """Prometheus API客户端，封装常用查询接口"""

    def __init__(self, base_url: str = "http://prometheus:9090", timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.api_url = f"{self.base_url}/api/v1"

    def query_instant(self, query: str, timestamp: Optional[float] = None) -> Dict[str, Any]:
        """执行即时查询"""
        params = {"query": query}
        if timestamp is not None:
            params["time"] = timestamp
        try:
            resp = requests.get(
                f"{self.api_url}/query", params=params, timeout=self.timeout
            )
            resp.raise_for_status()
            result = resp.json()
            if result.get("status") != "success":
                logger.error("Prometheus查询失败: %s", result.get("error"))
                return {}
            return result.get("data", {})
        except requests.RequestException as e:
            logger.error("Prometheus即时查询异常: %s", e)
            return {}

    def query_range(
        self,
        query: str,
        start: float,
        end: float,
        step: str = "15s",
    ) -> Dict[str, Any]:
        """执行范围查询"""
        params = {"query": query, "start": start, "end": end, "step": step}
        try:
            resp = requests.get(
                f"{self.api_url}/query_range", params=params, timeout=self.timeout
            )
            resp.raise_for_status()
            result = resp.json()
            if result.get("status") != "success":
                logger.error("Prometheus范围查询失败: %s", result.get("error"))
                return {}
            return result.get("data", {})
        except requests.RequestException as e:
            logger.error("Prometheus范围查询异常: %s", e)
            return {}

    def get_cpu_usage(self, duration_minutes: int = 60, step: str = "15s") -> Dict:
        """获取CPU使用率时序数据"""
        end_ts = datetime.now().timestamp()
        start_ts = (datetime.now() - timedelta(minutes=duration_minutes)).timestamp()
        query = '100 - (avg by(instance) (rate(node_cpu_seconds_total{mode="idle"}[5m])) * 100)'
        return self.query_range(query, start_ts, end_ts, step)

    def get_memory_usage(self, duration_minutes: int = 60, step: str = "15s") -> Dict:
        """获取内存使用率时序数据"""
        end_ts = datetime.now().timestamp()
        start_ts = (datetime.now() - timedelta(minutes=duration_minutes)).timestamp()
        query = "(1 - (node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes)) * 100"
        return self.query_range(query, start_ts, end_ts, step)

    def get_network_throughput(self, duration_minutes: int = 60, step: str = "15s") -> Dict:
        """获取网络吞吐量时序数据"""
        end_ts = datetime.now().timestamp()
        start_ts = (datetime.now() - timedelta(minutes=duration_minutes)).timestamp()
        query = "rate(node_network_receive_bytes_total{device!~'lo.*'}[5m])"
        return self.query_range(query, start_ts, end_ts, step)

    def get_disk_io(self, duration_minutes: int = 60, step: str = "15s") -> Dict:
        """获取磁盘IO时序数据"""
        end_ts = datetime.now().timestamp()
        start_ts = (datetime.now() - timedelta(minutes=duration_minutes)).timestamp()
        query = "rate(node_disk_read_bytes_total[5m]) + rate(node_disk_written_bytes_total[5m])"
        return self.query_range(query, start_ts, end_ts, step)

    def get_request_rate(self, duration_minutes: int = 60, step: str = "15s") -> Dict:
        """获取请求量时序数据"""
        end_ts = datetime.now().timestamp()
        start_ts = (datetime.now() - timedelta(minutes=duration_minutes)).timestamp()
        query = "sum(rate(http_requests_total[5m])) by (service)"
        return self.query_range(query, start_ts, end_ts, step)

    def get_response_time(self, duration_minutes: int = 60, step: str = "15s") -> Dict:
        """获取响应时间时序数据"""
        end_ts = datetime.now().timestamp()
        start_ts = (datetime.now() - timedelta(minutes=duration_minutes)).timestamp()
        query = "histogram_quantile(0.95, rate(http_request_duration_seconds_bucket[5m]))"
        return self.query_range(query, start_ts, end_ts, step)

    def get_pod_count(self) -> Dict:
        """获取Pod数量"""
        query = "count(kube_pod_container_status_running) by (namespace)"
        return self.query_instant(query)

    def get_node_count(self) -> Dict:
        """获取节点数量"""
        query = "count(kube_node_info)"
        return self.query_instant(query)

    def push_gateway(self, job: str, metrics: str, gateway_url: Optional[str] = None) -> bool:
        """向Pushgateway推送自定义指标"""
        url = gateway_url or f"{self.base_url.replace('9090', '9091')}"
        push_url = f"{url}/metrics/job/{job}"
        try:
            resp = requests.post(push_url, data=metrics, timeout=self.timeout)
            resp.raise_for_status()
            logger.info("指标推送成功: job=%s", job)
            return True
        except requests.RequestException as e:
            logger.error("指标推送失败: %s", e)
            return False
