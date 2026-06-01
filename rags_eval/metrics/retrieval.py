import math
from typing import List
from ragas.embeddings.base import BaseRagasEmbedding


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """计算余弦相似度"""
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)


def calculate_mrr(retrieved_contexts: List[str], reference: str, embeddings: BaseRagasEmbedding) -> float:
    """
    计算 Mean Reciprocal Rank（MRR）
    使用 Embedding 语义相似度计算相关性分数
    
    Args:
        retrieved_contexts: 检索到的文档列表（按排序顺序）
        reference: 参考答案
        embeddings: Embedding 实例
    
    Returns:
        MRR 分数（0-1）
    """
    ref_embedding = embeddings.embed_text(reference)

    for i, context in enumerate(retrieved_contexts):
        context_embedding = embeddings.embed_text(context)
        similarity = cosine_similarity(ref_embedding, context_embedding)

        if similarity > 0.8:
            return 1.0 / (i + 1)

    return 0.0


def calculate_ndcg_at_k(retrieved_contexts: List[str], reference: str, embeddings: BaseRagasEmbedding, k: int = 3) -> float:
    """
    计算 NDCG@K（Normalized Discounted Cumulative Gain at K）
    使用 Embedding 语义相似度计算相关性分数
    
    Args:
        retrieved_contexts: 检索到的文档列表（按排序顺序）
        reference: 参考答案
        embeddings: Embedding 实例
        k: 评估前 K 个结果
    
    Returns:
        NDCG@K 分数（0-1）
    """
    ref_embedding = embeddings.embed_text(reference)

    def get_relevance_score(context: str) -> float:
        context_embedding = embeddings.embed_text(context)
        similarity = cosine_similarity(ref_embedding, context_embedding)

        if similarity > 0.8:
            return 3.0
        elif similarity > 0.6:
            return 2.0
        elif similarity > 0.4:
            return 1.0
        return 0.0

    dcg = 0.0
    for i in range(min(k, len(retrieved_contexts))):
        rel = get_relevance_score(retrieved_contexts[i])
        dcg += rel / math.log2(i + 2)

    ideal_scores = sorted([get_relevance_score(c) for c in retrieved_contexts], reverse=True)
    idcg = 0.0
    for i in range(min(k, len(ideal_scores))):
        idcg += ideal_scores[i] / math.log2(i + 2)

    return dcg / idcg if idcg > 0 else 0.0
