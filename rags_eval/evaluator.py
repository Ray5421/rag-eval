from typing import List, Optional, Union, Dict, Any
from pathlib import Path
import json
import asyncio
import time

import pandas as pd
from tqdm import tqdm
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM

from .schema import EvaluationDataset
from .metrics import get_default_metrics, calculate_mrr, calculate_ndcg_at_k
from .eval_logger import eval_logger


class EvaluationResult:
    """评估结果类"""

    def __init__(self, scores: List[Dict[str, Any]], mrr_scores: List[float], ndcg_scores: List[float]):
        self.scores = scores
        self.mrr_scores = mrr_scores
        self.ndcg_scores = ndcg_scores
        self._df = None

    def to_pandas(self) -> pd.DataFrame:
        if self._df is None:
            rows = []
            for i, row_scores in enumerate(self.scores):
                row = {
                    **row_scores,
                    "mrr": self.mrr_scores[i],
                    "ndcg@3": self.ndcg_scores[i],
                }
                rows.append(row)
            self._df = pd.DataFrame(rows)
        return self._df

    def to_csv(self, path: str, with_avg: bool = True):
        """保存为 CSV 文件"""

        df = self.to_pandas()

        if with_avg:
            avg_scores: Dict[str, Any] = {}
            for col in df.columns:
                if df[col].dtype in ("float64", "int64"):
                    avg_scores[col] = round(df[col].mean(), 3)
                else:
                    avg_scores[col] = "【平均分】" if col == df.columns[0] else ""

            avg_row = pd.DataFrame([avg_scores])
            df = pd.concat([df, avg_row], ignore_index=True)

        df.to_csv(path, index=False, encoding="utf-8-sig")

    def __str__(self):
        df = self.to_pandas()
        numeric_cols = df.select_dtypes(include="number").columns
        summary = df[numeric_cols].mean().round(3).to_dict()
        return str(summary)


class RagsEvaluator:
    """RAG 系统输出评估器"""
    
    def __init__(self, llm: InstructorBaseRagasLLM, embeddings: BaseRagasEmbedding, metrics: Optional[List] = None):
        """
        初始化 RAG 系统输出评估器
        
        Args:
            llm: RAG 系统模型
            embeddings: 文本嵌入模型
            metrics: 评估指标列表，默认使用默认指标
        """
        
        self.llm = llm
        self.embeddings = embeddings
        self.metrics = metrics or get_default_metrics(llm, embeddings)

    def _score_sample(self, sample: Dict[str, Any], sample_idx: int, total: int) -> Dict[str, Any]:
        metric_scores = {}
        for metric in self.metrics:
            metric_start = time.time()
            kwargs = {}
            if hasattr(metric, "ascore"):
                import inspect
                params = inspect.signature(metric.ascore).parameters
                param_map = {
                    "user_input": sample.get("user_input", ""),
                    "response": sample.get("response", ""),
                    "retrieved_contexts": sample.get("retrieved_contexts", []),
                    "reference": sample.get("reference", ""),
                }
                for p in params:
                    if p in param_map:
                        kwargs[p] = param_map[p]

                try:
                    result = metric.score(**kwargs)
                    metric_scores[metric.name] = result.value
                    elapsed = time.time() - metric_start
                    eval_logger.debug(
                        "样本 %d/%d | 指标: %s | 得分: %.3f | 耗时: %.1fs",
                        sample_idx, total, metric.name, result.value, elapsed
                    )
                except RuntimeError:
                    result = asyncio.run(metric.ascore(**kwargs))
                    metric_scores[metric.name] = result.value
                    elapsed = time.time() - metric_start
                    eval_logger.debug(
                        "样本 %d/%d | 指标: %s | 得分: %.3f | 耗时: %.1fs (async)",
                        sample_idx, total, metric.name, result.value, elapsed
                    )
                except Exception as e:
                    elapsed = time.time() - metric_start
                    eval_logger.warning(
                        "样本 %d/%d | 指标: %s | 失败: %s | 耗时: %.1fs，跳过",
                        sample_idx, total, metric.name, str(e)[:100], elapsed
                    )

        return {
            "user_input": sample.get("user_input", ""),
            "response": sample.get("response", ""),
            "retrieved_contexts": sample.get("retrieved_contexts", []),
            "reference": sample.get("reference", ""),
            **metric_scores,
        }

    def evaluate(self, data: List[Dict[str, Any]]) -> EvaluationResult:
        total = len(data)
        metric_names = [m.name for m in self.metrics]
        eval_logger.info("开始评估 | 数据量: %d 条 | 指标: %s", total, metric_names)

        scores = []
        mrr_scores = []
        ndcg_scores = []

        eval_start = time.time()

        pbar = tqdm(data, desc="评估进度", unit="条")
        for idx, sample in enumerate(pbar, 1):
            sample_start = time.time()

            row_scores = self._score_sample(sample, idx, total)
            scores.append(row_scores)

            retrieved_contexts = sample.get("retrieved_contexts", [])
            reference = sample.get("reference", "")

            mrr = calculate_mrr(retrieved_contexts, reference, self.embeddings)
            ndcg = calculate_ndcg_at_k(retrieved_contexts, reference, self.embeddings, k=3)

            mrr_scores.append(mrr)
            ndcg_scores.append(ndcg)

            sample_elapsed = time.time() - sample_start
            pbar.set_postfix({"当前耗时": f"{sample_elapsed:.1f}s"})

        total_elapsed = time.time() - eval_start
        avg_elapsed = total_elapsed / total if total > 0 else 0
        eval_logger.info(
            "评估完成 | 总耗时: %.1fs | 平均: %.1fs/条 | 数据量: %d",
            total_elapsed, avg_elapsed, total
        )

        return EvaluationResult(scores, mrr_scores, ndcg_scores)

    def evaluate_from_list(self, data: List[dict]) -> EvaluationResult:
        """
        从列表数据评估
        
        Args:
            data: 数据列表，每个元素包含 user_input, response, retrieved_contexts, reference
        
        Returns:
            EvaluationResult 实例
        """
        validated_dataset = EvaluationDataset.from_list(data)
        return self.evaluate(validated_dataset.to_list())

    def evaluate_from_json(self, path: Union[str, Path]) -> EvaluationResult:
        """
        从 JSON 文件评估
        
        Args:
            path: JSON 文件路径
        
        Returns:
            EvaluationResult 实例
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        eval_logger.info("从文件加载数据: %s | 数据量: %d 条", path, len(data))
        return self.evaluate_from_list(data)
