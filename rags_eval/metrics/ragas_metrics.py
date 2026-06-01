from typing import List
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    ContextRelevance
)
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.embeddings.base import BaseRagasEmbedding


def get_default_metrics(llm: InstructorBaseRagasLLM, embeddings: BaseRagasEmbedding = None) -> List: # type: ignore
    """
    获取默认的 Ragas 评估指标列表
    
    Args:
        llm: LLM 实例
        embeddings: Embedding 实例（可选，用于 AnswerRelevancy）
    
    Returns:
        指标列表
    """
    metrics = [
        Faithfulness(llm=llm),
        ContextPrecisionWithReference(llm=llm),
        ContextRecall(llm=llm),
        ContextRelevance(llm=llm),
    ]
    
    if embeddings:
        metrics.insert(1, AnswerRelevancy(llm=llm, embeddings=embeddings))
    
    return metrics


def get_faithfulness_metric(llm: InstructorBaseRagasLLM):
    """获取 忠诚度 指标"""
    return Faithfulness(llm=llm)


def get_answer_relevancy_metric(llm: InstructorBaseRagasLLM, embeddings):
    """获取 答案相关度 指标"""
    return AnswerRelevancy(llm=llm, embeddings=embeddings)


def get_context_precision_metric(llm: InstructorBaseRagasLLM):
    """获取 上下文精准度 指标"""
    return ContextPrecisionWithReference(llm=llm)


def get_context_recall_metric(llm: InstructorBaseRagasLLM):
    """获取 上下文召回率 指标"""
    return ContextRecall(llm=llm)


def get_context_relevance_metric(llm: InstructorBaseRagasLLM):
    """获取 上下文相关度 指标"""
    return ContextRelevance(llm=llm)
