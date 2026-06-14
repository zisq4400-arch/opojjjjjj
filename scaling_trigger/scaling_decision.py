"""
伸缩触发模块 - 核心决策逻辑
实现负载指标查询、综合负载计算、自适应阈值、伸缩判断、定时任务
"""
import time
import math
import logging
import threading
import requests
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque

logger = logging.getLogger(__name__)


@dataclass
class ScalingConfig:
    """伸缩配置"""
    # 指标权重配置
    metric_weights: Dict[str, float] = field(default_factory=lambda: {
        "cpu_usage": 0.30,
        "memory_usage": 0.25,
        "network_throughput": 0.15,
        "disk_io": 0.10,
        "request_rate": 0.10,
        "response_time": 0.10,
    })
    # 正向指标（值越大负载越高）
    positive_metrics: List[str] = field(default_factory=lambda: [
        "cpu_usage", "memory_usage", "network_throughput",
        "disk_io", "response_time",
    ])
    # 负向指标（值越大负载越低）
    negative_metrics: List[str] = field(default_factory=lambda: [
        "request_rate",
    ])
    # 阈值配置
    scale_up_base_threshold: float = 0.75
    scale_down_base_threshold: float = 0.30
    threshold_min: float = 0.20
    threshold_max: float = 0.90
    threshold_adapt_rate: float = 0.05
    # 滑动窗口大小
    window_size: int = 20
    # 实例数量限制
    min_instances: int = 2
    max_instances: int = 20
    # 伸缩步长
    scale_step: int = 1
    # 检测间隔（秒）
    check_interval: int = 60
    # Prometheus地址
    prometheus_url: str = "http://prometheus:9090"
    # 预测服务地址
    prediction_url: str = "http://load-prediction:5001"


class MetricsCollector:
    """从Prometheus批量获取负载指标"""

    def __init__(self, prometheus_url: str):
        self.prometheus_url = prometheus_url
        self.api_url = f"{prometheus_url}/api/v1"

    def query_metric(self, promql: str) -> float:
        """执行PromQL查询，返回平均值"""
        try:
            resp = requests.get(
                f"{self.api_url}/query",
                params={"query": promql},
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("status") != "success":
                return 0.0
            results = data.get("data", {}).get("result", [])
            if not results:
                return 0.0
            values = [float(r.get("value", [0, 0])[1]) for r in results]
            return sum(values) / len(values) if values else 0.0
        except Exception as e:
            logger.error("指标查询异常: %s", e)
            return 0.0

    def collect_all_metrics(self) -> Dict[str, float]:
        """批量获取各类负载指标"""
        queries = {
            "cpu_usage": '100 - (avg(rate(node_cpu_seconds_total{mode="idle"}[5m])) * 100)',
            "memory_usage": "(1 - (avg(node_memory_MemAvailable_bytes) / avg(node_memory_MemTotal_bytes))) * 100",
            "network_throughput": "avg(rate(node_network_receive_bytes_total{device!~'lo.*'}[5m]))",
            "disk_io": "avg(rate(node_disk_read_bytes_total[5m]) + rate(node_disk_written_bytes_total[5m]))",
            "request_rate": "sum(rate(http_requests_total[5m]))",
            "response_time": "histogram_quantile(0.95, sum(rate(http_request_duration_seconds_bucket[5m])) by (le))",
        }
        metrics = {}
        for name, query in queries.items():
            value = self.query_metric(query)
            metrics[name] = value
            logger.debug("指标 %s = %.4f", name, value)
        return metrics


class LoadCalculator:
    """综合负载计算器"""

    def __init__(self, config: ScalingConfig):
        self.config = config

    def normalize_metrics(self, metrics: Dict[str, float]) -> Dict[str, float]:
        """归一化指标到[0,1]区间，区分正向和负向指标"""
        normalized = {}
        for name, value in metrics.items():
            if name in self.config.positive_metrics:
                # 正向指标：百分比类直接/100，其他按经验归一化
                if name in ("cpu_usage", "memory_usage"):
                    normalized[name] = min(value / 100.0, 1.0)
                elif name == "response_time":
                    normalized[name] = min(value / 5.0, 1.0)  # 5秒为上限
                elif name in ("network_throughput", "disk_io"):
                    normalized[name] = min(value / 1e8, 1.0)  # 100MB/s为上限
                else:
                    normalized[name] = min(value / 100.0, 1.0)
            elif name in self.config.negative_metrics:
                # 负向指标：请求量越大说明业务越繁忙，负载越高
                normalized[name] = min(value / 10000.0, 1.0)  # 10000 req/s为上限
            else:
                normalized[name] = min(value / 100.0, 1.0)
        return normalized

    def calculate_composite_load(self, metrics: Dict[str, float]) -> float:
        """计算综合负载值（加权求和）"""
        normalized = self.normalize_metrics(metrics)
        total_weight = 0.0
        weighted_sum = 0.0
        for name, weight in self.config.metric_weights.items():
            if name in normalized:
                weighted_sum += normalized[name] * weight
                total_weight += weight
        if total_weight == 0:
            return 0.0
        composite_load = weighted_sum / total_weight
        return round(composite_load, 4)


class AdaptiveThreshold:
    """自适应阈值算法"""

    def __init__(self, config: ScalingConfig):
        self.config = config
        self.load_history = deque(maxlen=config.window_size)
        self.current_scale_up_threshold = config.scale_up_base_threshold
        self.current_scale_down_threshold = config.scale_down_base_threshold

    def update_history(self, load_value: float):
        """更新历史负载数据"""
        self.load_history.append(load_value)

    def adapt_thresholds(self) -> Tuple[float, float]:
        """基于滑动窗口统计动态调整阈值"""
        if len(self.load_history) < 5:
            return self.current_scale_up_threshold, self.current_scale_down_threshold

        history = list(self.load_history)
        mean_load = sum(history) / len(history)
        variance = sum((x - mean_load) ** 2 for x in history) / len(history)
        std_load = math.sqrt(variance)

        # 根据历史负载波动调整阈值
        # 波动大时放宽阈值区间，避免频繁伸缩
        adapt_rate = self.config.threshold_adapt_rate
        if std_load > 0.15:
            # 高波动：提高扩容阈值、降低缩容阈值
            self.current_scale_up_threshold = min(
                self.current_scale_up_threshold + adapt_rate,
                self.config.threshold_max,
            )
            self.current_scale_down_threshold = max(
                self.current_scale_down_threshold - adapt_rate,
                self.config.threshold_min,
            )
        elif std_load < 0.05:
            # 低波动：缩紧阈值区间，更灵敏响应
            self.current_scale_up_threshold = max(
                self.current_scale_up_threshold - adapt_rate,
                self.config.scale_up_base_threshold - 0.1,
            )
            self.current_scale_down_threshold = min(
                self.current_scale_down_threshold + adapt_rate,
                self.config.scale_down_base_threshold + 0.1,
            )

        # 限制阈值区间防止极端波动
        self.current_scale_up_threshold = max(
            self.config.threshold_min,
            min(self.current_scale_up_threshold, self.config.threshold_max),
        )
        self.current_scale_down_threshold = max(
            self.config.threshold_min,
            min(self.current_scale_down_threshold, self.config.threshold_max),
        )

        # 确保扩容阈值 > 缩容阈值
        if self.current_scale_up_threshold <= self.current_scale_down_threshold:
            self.current_scale_up_threshold = self.current_scale_down_threshold + 0.1

        logger.info(
            "自适应阈值调整: 扩容阈值=%.4f, 缩容阈值=%.4f, 均值=%.4f, 标准差=%.4f",
            self.current_scale_up_threshold,
            self.current_scale_down_threshold,
            mean_load,
            std_load,
        )
        return self.current_scale_up_threshold, self.current_scale_down_threshold


class ScalingDecision:
    """伸缩判断逻辑"""

    def __init__(self, config: ScalingConfig):
        self.config = config
        self.calculator = LoadCalculator(config)
        self.adaptive_threshold = AdaptiveThreshold(config)

    def get_prediction(self, current_metrics: Dict[str, float]) -> Optional[float]:
        """调用预测服务获取未来负载"""
        try:
            # 使用CPU指标作为预测输入（可扩展为多指标）
            cpu_value = current_metrics.get("cpu_usage", 0)
            resp = requests.post(
                f"{self.config.prediction_url}/predict",
                json={"data": [cpu_value / 100.0] * 60, "lookback": 60, "horizon": 10},
                timeout=15,
            )
            if resp.status_code == 200:
                result = resp.json().get("data", {})
                predictions = result.get("predictions", [])
                if predictions:
                    avg_pred = sum(predictions) / len(predictions)
                    logger.info("预测负载: %.4f", avg_pred)
                    return avg_pred
        except Exception as e:
            logger.warning("预测服务调用失败: %s", e)
        return None

    def decide(
        self,
        current_metrics: Dict[str, float],
        current_instance_count: int,
    ) -> Dict:
        """
        伸缩决策
        返回: {
            "action": "scale_up" | "scale_down" | "hold",
            "target_count": int,
            "composite_load": float,
            "predicted_load": float,
            "scale_up_threshold": float,
            "scale_down_threshold": float,
            "reason": str
        }
        """
        # 计算综合负载
        composite_load = self.calculator.calculate_composite_load(current_metrics)
        self.adaptive_threshold.update_history(composite_load)

        # 自适应阈值
        scale_up_threshold, scale_down_threshold = self.adaptive_threshold.adapt_thresholds()

        # 获取预测负载
        predicted_load = self.get_prediction(current_metrics)

        # 综合当前负载与预测负载
        effective_load = composite_load
        if predicted_load is not None:
            # 加权融合：当前负载权重0.6，预测负载权重0.4
            effective_load = 0.6 * composite_load + 0.4 * predicted_load

        # 伸缩判断
        action = "hold"
        target_count = current_instance_count
        reason = ""

        if effective_load > scale_up_threshold:
            action = "scale_up"
            # 根据负载差值计算扩容数量
            load_excess = effective_load - scale_up_threshold
            scale_count = max(1, int(math.ceil(load_excess / 0.15)))
            scale_count = min(scale_count, self.config.scale_step * 3)
            target_count = min(current_instance_count + scale_count, self.config.max_instances)
            reason = (
                f"有效负载{effective_load:.4f}超过扩容阈值{scale_up_threshold:.4f}，"
                f"需扩容{scale_count}个实例"
            )
        elif effective_load < scale_down_threshold:
            action = "scale_down"
            load_deficit = scale_down_threshold - effective_load
            scale_count = max(1, int(math.ceil(load_deficit / 0.15)))
            scale_count = min(scale_count, self.config.scale_step * 2)
            target_count = max(current_instance_count - scale_count, self.config.min_instances)
            reason = (
                f"有效负载{effective_load:.4f}低于缩容阈值{scale_down_threshold:.4f}，"
                f"可缩容{scale_count}个实例"
            )
        else:
            reason = (
                f"有效负载{effective_load:.4f}在阈值区间"
                f"[{scale_down_threshold:.4f}, {scale_up_threshold:.4f}]内，维持现状"
            )

        decision = {
            "action": action,
            "target_count": target_count,
            "composite_load": composite_load,
            "predicted_load": predicted_load,
            "effective_load": effective_load,
            "scale_up_threshold": scale_up_threshold,
            "scale_down_threshold": scale_down_threshold,
            "current_instances": current_instance_count,
            "reason": reason,
        }

        logger.info("伸缩决策: %s", decision)
        return decision


class ScalingScheduler:
    """定时循环任务调度器"""

    def __init__(self, config: ScalingConfig):
        self.config = config
        self.collector = MetricsCollector(config.prometheus_url)
        self.decision_maker = ScalingDecision(config)
        self.running = False
        self._thread = None

    def _execute_cycle(self):
        """执行一次完整的检测-决策-下发周期"""
        # 1. 采集负载指标
        metrics = self.collector.collect_all_metrics()
        logger.info("采集指标: %s", metrics)

        # 2. 获取当前实例数（通过K8s API或配置）
        current_instances = self._get_current_instance_count()

        # 3. 伸缩决策
        decision = self.decision_maker.decide(metrics, current_instances)

        # 4. 下发决策
        if decision["action"] != "hold":
            self._dispatch_decision(decision)

        # 5. 回写综合负载值至Prometheus
        self._push_composite_load(decision["composite_load"])

    def _get_current_instance_count(self) -> int:
        """获取当前运行实例数"""
        try:
            resp = requests.get(
                f"{self.config.prometheus_url}/api/v1/query",
                params={"query": "count(kube_pod_container_status_running)"},
                timeout=10,
            )
            if resp.status_code == 200:
                data = resp.json()
                results = data.get("data", {}).get("result", [])
                if results:
                    return int(float(results[0].get("value", [0, 2])[1]))
        except Exception as e:
            logger.error("获取实例数失败: %s", e)
        return 2  # 默认值

    def _dispatch_decision(self, decision: Dict):
        """下发伸缩决策到调度模块"""
        action = decision["action"]
        target_count = decision["target_count"]
        try:
            # 调用K8s调度模块接口
            resp = requests.post(
                "http://k8s-scheduler:5002/scale",
                json={"action": action, "target_count": target_count},
                timeout=30,
            )
            if resp.status_code == 200:
                logger.info("决策下发成功: %s -> %d", action, target_count)
            else:
                logger.error("决策下发失败: %s", resp.text)
        except Exception as e:
            logger.error("决策下发异常: %s", e)

    def _push_composite_load(self, load_value: float):
        """将综合负载值回写至Prometheus Pushgateway"""
        try:
            metrics = f'composite_load {load_value}\n'
            resp = requests.post(
                "http://prometheus-pushgateway:9091/metrics/job/scaling_system",
                data=metrics,
                timeout=10,
            )
            logger.debug("综合负载回写: %.4f", load_value)
        except Exception as e:
            logger.warning("综合负载回写失败: %s", e)

    def _run_loop(self):
        """定时循环执行"""
        while self.running:
            try:
                self._execute_cycle()
            except Exception as e:
                logger.error("执行周期异常: %s", e)
            time.sleep(self.config.check_interval)

    def start(self):
        """启动定时任务"""
        if self.running:
            return
        self.running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logger.info("伸缩调度器已启动，检测间隔: %ds", self.config.check_interval)

    def stop(self):
        """停止定时任务"""
        self.running = False
        if self._thread:
            self._thread.join(timeout=5)
        logger.info("伸缩调度器已停止")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    config = ScalingConfig()
    scheduler = ScalingScheduler(config)
    scheduler.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        scheduler.stop()
