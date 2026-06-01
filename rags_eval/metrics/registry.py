from typing import Dict, List, Callable, Optional
from ragas.metrics import DiscreteMetric


class MetricRegistry:
    """指标注册中心，支持插件式管理评估指标"""
    
    def __init__(self):
        self._metrics: Dict[str, DiscreteMetric] = {}
        self._register_defaults()
    
    def _register_defaults(self):
        """注册默认指标"""
        self.register(
            name="correctness",
            prompt="检查回答是否包含评分标准中提到的要点，返回 'pass' 或 'fail'。\n回答: {response}\n评分标准: {grading_notes}",
            allowed_values=["pass", "fail"]
        )
        
        self.register(
            name="relevance",
            prompt="检查回答是否与问题相关，返回 'relevant' 或 'irrelevant'。\n问题: {question}\n回答: {response}",
            allowed_values=["relevant", "irrelevant"]
        )
        
        self.register(
            name="completeness",
            prompt="检查回答是否完整地回答了问题，返回 'complete' 或 'incomplete'。\n问题: {question}\n回答: {response}",
            allowed_values=["complete", "incomplete"]
        )
        
        self.register(
            name="accuracy",
            prompt="检查回答是否准确，返回 'accurate' 或 'inaccurate'。\n回答: {response}\n评分标准: {grading_notes}",
            allowed_values=["accurate", "inaccurate"]
        )
    
    def register(
        self,
        name: str,
        prompt: str,
        allowed_values: List[str]
    ) -> DiscreteMetric:
        """
        注册自定义指标
        
        Args:
            name: 指标名称
            prompt: 评估提示词模板
            allowed_values: 允许的返回值列表
        
        Returns:
            创建的 DiscreteMetric 实例
        """
        metric = DiscreteMetric(
            name=name,
            prompt=prompt,
            allowed_values=allowed_values
        )
        self._metrics[name] = metric
        return metric
    
    def get(self, name: str) -> DiscreteMetric:
        """
        获取已注册的指标
        
        Args:
            name: 指标名称
        
        Returns:
            DiscreteMetric 实例
        
        Raises:
            KeyError: 指标未注册
        """
        if name not in self._metrics:
            raise KeyError(f"指标 '{name}' 未注册，可用指标: {list(self._metrics.keys())}")
        return self._metrics[name]
    
    def list_available(self) -> List[str]:
        """列出所有可用的指标名称"""
        return list(self._metrics.keys())
    
    def create_custom(
        self,
        name: str,
        prompt: str,
        allowed_values: List[str]
    ) -> DiscreteMetric:
        """
        创建自定义指标（不注册到全局）
        
        Args:
            name: 指标名称
            prompt: 评估提示词模板
            allowed_values: 允许的返回值列表
        
        Returns:
            创建的 DiscreteMetric 实例
        """
        return DiscreteMetric(
            name=name,
            prompt=prompt,
            allowed_values=allowed_values
        )


# 全局指标注册中心实例
metric_registry = MetricRegistry()


def register_metric(
    name: str,
    prompt: str,
    allowed_values: List[str]
) -> DiscreteMetric:
    """
    注册自定义指标到全局注册中心
    
    Args:
        name: 指标名称
        prompt: 评估提示词模板
        allowed_values: 允许的返回值列表
    
    Returns:
        创建的 DiscreteMetric 实例
    """
    return metric_registry.register(name, prompt, allowed_values)


def get_metric(name: str) -> DiscreteMetric:
    """
    从全局注册中心获取指标
    
    Args:
        name: 指标名称
    
    Returns:
        DiscreteMetric 实例
    """
    return metric_registry.get(name)


def list_metrics() -> List[str]:
    """列出所有可用的指标"""
    return metric_registry.list_available()
