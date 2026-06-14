"""
系统集成辅助模块
统一接口格式、全局异常捕获、模块联调，形成闭环执行链路
"""
import logging
import functools
import traceback
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)


# ==================== 统一响应格式 ====================

class ApiResponse:
    """统一API响应格式"""

    @staticmethod
    def success(data: Any = None, message: str = "success") -> Dict:
        return {
            "code": 200,
            "message": message,
            "data": data,
        }

    @staticmethod
    def error(code: int = 500, message: str = "error", data: Any = None) -> Dict:
        return {
            "code": code,
            "message": message,
            "data": data,
        }

    @staticmethod
    def bad_request(message: str = "请求参数错误") -> Dict:
        return {
            "code": 400,
            "message": message,
            "data": None,
        }

    @staticmethod
    def not_found(message: str = "资源未找到") -> Dict:
        return {
            "code": 404,
            "message": message,
            "data": None,
        }

    @staticmethod
    def timeout(message: str = "请求超时") -> Dict:
        return {
            "code": 504,
            "message": message,
            "data": None,
        }


# ==================== 统一请求格式校验 ====================

class RequestValidator:
    """请求参数校验器"""

    @staticmethod
    def validate_required(data: Dict, required_fields: list) -> Optional[str]:
        """校验必填字段"""
        for field in required_fields:
            if field not in data or data[field] is None:
                return f"缺少必填字段: {field}"
        return None

    @staticmethod
    def validate_positive_int(value: Any, field_name: str) -> Optional[str]:
        """校验正整数"""
        try:
            v = int(value)
            if v <= 0:
                return f"{field_name} 必须为正整数"
        except (TypeError, ValueError):
            return f"{field_name} 必须为正整数"
        return None

    @staticmethod
    def validate_range(value: Any, field_name: str, min_val: float, max_val: float) -> Optional[str]:
        """校验数值范围"""
        try:
            v = float(value)
            if v < min_val or v > max_val:
                return f"{field_name} 必须在 [{min_val}, {max_val}] 范围内"
        except (TypeError, ValueError):
            return f"{field_name} 必须为数值"
        return None


# ==================== 全局异常捕获 ====================

class ScalingSystemError(Exception):
    """系统基础异常"""
    pass


class MetricsCollectionError(ScalingSystemError):
    """指标采集失败"""
    pass


class PredictionServiceError(ScalingSystemError):
    """预测服务异常"""
    pass


class ScalingDecisionError(ScalingSystemError):
    """伸缩决策异常"""
    pass


class SchedulingError(ScalingSystemError):
    """调度执行异常"""
    pass


class VMOperationError(ScalingSystemError):
    """虚拟机操作异常"""
    pass


class APITimeoutError(ScalingSystemError):
    """接口超时异常"""
    pass


class ErrorHandler:
    """全局异常处理器"""

    ERROR_MAP = {
        MetricsCollectionError: (503, "指标采集失败"),
        PredictionServiceError: (503, "预测服务异常"),
        ScalingDecisionError: (500, "伸缩决策异常"),
        SchedulingError: (500, "调度执行异常"),
        VMOperationError: (500, "虚拟机操作异常"),
        APITimeoutError: (504, "接口超时"),
    }

    @classmethod
    def handle(cls, error: Exception) -> Dict:
        """统一异常处理，返回标准错误响应"""
        error_type = type(error)
        if error_type in cls.ERROR_MAP:
            code, message = cls.ERROR_MAP[error_type]
            logger.error("[%s] %s: %s", error_type.__name__, message, str(error))
        else:
            code = 500
            message = "系统内部错误"
            logger.error("未捕获异常: %s\n%s", str(error), traceback.format_exc())

        return ApiResponse.error(code=code, message=message)

    @classmethod
    def with_error_handling(cls, func: Callable) -> Callable:
        """异常捕获装饰器"""
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except ScalingSystemError as e:
                return cls.handle(e)
            except Exception as e:
                return cls.handle(e)
        return wrapper


# ==================== 模块间联调 ====================

class ModuleConnector:
    """模块连接器，串联数据采集-负载预测-伸缩触发-资源调度的闭环链路"""

    def __init__(
        self,
        prometheus_url: str = "http://prometheus:9090",
        prediction_url: str = "http://load-prediction:5001",
        scaling_trigger_url: str = "http://scaling-trigger:5004",
        k8s_scheduler_url: str = "http://k8s-scheduler:5002",
        vm_scaling_url: str = "http://vm-scaling:5003",
        timeout: int = 30,
    ):
        self.prometheus_url = prometheus_url
        self.prediction_url = prediction_url
        self.scaling_trigger_url = scaling_trigger_url
        self.k8s_scheduler_url = k8s_scheduler_url
        self.vm_scaling_url = vm_scaling_url
        self.timeout = timeout

    def _request(self, method: str, url: str, json_data: Optional[Dict] = None) -> Dict:
        """统一请求方法，带超时和异常处理"""
        import requests
        try:
            if method.upper() == "GET":
                resp = requests.get(url, timeout=self.timeout)
            else:
                resp = requests.post(url, json=json_data, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.Timeout:
            raise APITimeoutError(f"请求超时: {url}")
        except requests.ConnectionError:
            raise MetricsCollectionError(f"连接失败: {url}")
        except requests.HTTPError as e:
            raise ScalingSystemError(f"HTTP错误: {e}")
        except Exception as e:
            raise ScalingSystemError(f"请求异常: {e}")

    @ErrorHandler.with_error_handling
    def execute_scaling_cycle(self) -> Dict:
        """
        执行完整的伸缩闭环：
        1. 数据采集 -> 2. 负载预测 -> 3. 伸缩决策 -> 4. 资源调度
        """
        logger.info("========== 开始执行伸缩闭环 ==========")

        # Step 1: 获取当前负载数据（由伸缩触发模块内部调用Prometheus完成）

        # Step 2: 获取协同决策（虚拟机级）
        vm_decision = self._request("GET", f"{self.vm_scaling_url}/cooperative/decision")
        logger.info("协同决策: %s", vm_decision)

        # Step 3: 如果需要虚拟机级伸缩
        if vm_decision.get("data", {}).get("action") == "vm_scale_up":
            vm_result = self._request("POST", f"{self.vm_scaling_url}/vm/scale-up", {})
            logger.info("虚拟机扩容结果: %s", vm_result)
        elif vm_decision.get("data", {}).get("action") == "vm_scale_down":
            target_node = vm_decision.get("data", {}).get("target_node")
            if target_node:
                vm_result = self._request(
                    "POST", f"{self.vm_scaling_url}/vm/scale-down",
                    {"node_name": target_node},
                )
                logger.info("虚拟机缩容结果: %s", vm_result)

        # Step 4: 容器级伸缩（由伸缩触发模块的定时任务自动完成）
        logger.info("========== 伸缩闭环执行完成 ==========")

        return ApiResponse.success(
            data={"vm_decision": vm_decision},
            message="伸缩闭环执行完成",
        )


# ==================== 日志配置 ====================

def setup_logging(level: str = "INFO", log_file: Optional[str] = None):
    """统一日志配置"""
    log_format = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=log_format,
        handlers=handlers,
    )
