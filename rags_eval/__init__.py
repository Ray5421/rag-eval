from .config import Config, config
from .eval_logger import eval_logger, set_log_level, set_quiet, set_verbose
from .schema import (
    EvaluationSample,
    EvaluationDataset,
    RealtimeEvaluationSample,
    RealtimeEvaluationDataset,
    RAGQueryResult,
    RAGQueryResultSet
)
from .llm import LLMFactory
from .embeddings import LocalEmbeddings, AliyunEmbeddings
from .metrics import (
    get_default_metrics,
    calculate_mrr,
    calculate_ndcg_at_k,
    MetricRegistry,
    metric_registry,
    register_metric,
    get_metric,
    list_metrics
)
from .evaluator import RagsEvaluator, EvaluationResult
from .reporter import Reporter
from .rag_client import BaseRAGClient, SimpleRAGClient
from .realtime_evaluator import RealtimeEvaluator

__version__ = "0.1.0"

__all__ = [
    "Config",
    "config",
    "eval_logger",
    "set_log_level",
    "set_quiet",
    "set_verbose",
    "EvaluationSample",
    "EvaluationDataset",
    "RealtimeEvaluationSample",
    "RealtimeEvaluationDataset",
    "RAGQueryResult",
    "RAGQueryResultSet",
    "LLMFactory",
    "LocalEmbeddings",
    "AliyunEmbeddings",
    "get_default_metrics",
    "calculate_mrr",
    "calculate_ndcg_at_k",
    "MetricRegistry",
    "metric_registry",
    "register_metric",
    "get_metric",
    "list_metrics",
    "RagsEvaluator",
    "EvaluationResult",
    "Reporter",
    "BaseRAGClient",
    "SimpleRAGClient",
    "RealtimeEvaluator",
]
