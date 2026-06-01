from __future__ import annotations

from typing import List, Dict, Any, Optional
from pathlib import Path
import asyncio
import time

from tqdm import tqdm
from ragas import Dataset, experiment
from ragas.metrics import DiscreteMetric
from ragas.llms.base import InstructorBaseRagasLLM

from .rag_client import BaseRAGClient
from .schema import RealtimeEvaluationDataset, RAGQueryResult, RAGQueryResultSet
from .metrics.registry import metric_registry
from .eval_logger import eval_logger


class RealtimeEvaluator:
    """
    实时评估器，支持三步拆分流程：
    
    1. query_rag()    - 请求 RAG 系统，获取回答
    2. save_rag()     - 保存 RAG 返回数据（可选）
    3. evaluate()     - 执行评估
    
    也提供 run_and_save() 便捷方法一步完成。
    """
    
    def __init__(
        self,
        llm: InstructorBaseRagasLLM,
        rag_client: BaseRAGClient,
        output_dir: str = "./eval_results"
    ):
        """
        初始化实时评估器
        
        Args:
            llm: LLM 实例，用于评估打分
            rag_client: RAG 客户端实例，用于请求 RAG 系统
            output_dir: 评估结果输出目录
        """
        self.llm = llm
        self.rag_client = rag_client
        self.output_dir = output_dir
        self._metrics: Dict[str, DiscreteMetric] = {}
    
    def add_metric(
        self,
        name: str,
        prompt: Optional[str] = None,
        allowed_values: Optional[List[str]] = None
    ) -> RealtimeEvaluator:
        """
        添加评估指标
        
        如果 name 已在注册中心注册，可省略 prompt 和 allowed_values；
        否则需要同时提供 prompt 和 allowed_values。
        
        Args:
            name: 指标名称
            prompt: 评估提示词模板（使用 {variable} 占位符）
            allowed_values: 允许的返回值列表
        
        Returns:
            self（支持链式调用）
        """
        if prompt is None or allowed_values is None:
            self._metrics[name] = metric_registry.get(name)
        else:
            self._metrics[name] = DiscreteMetric(
                name=name,
                prompt=prompt,
                allowed_values=allowed_values
            )
        return self
    
    def use_metric(self, names: str | List[str]) -> RealtimeEvaluator:
        """
        使用已注册的指标（支持批量添加）
        
        Args:
            names: 指标名称或名称列表
        
        Returns:
            self（支持链式调用）
        """
        if isinstance(names, str):
            names = [names]
        
        for name in names:
            self._metrics[name] = metric_registry.get(name)
        
        return self
    
    def create_dataset(
        self,
        name: str,
        samples: List[Dict[str, Any]]
    ) -> Dataset:
        """
        创建评估数据集（Ragas Dataset 格式）
        
        Args:
            name: 数据集名称
            samples: 样本列表，每个样本包含 question 和 grading_notes
        
        Returns:
            Dataset 实例
        """
        validated_dataset = RealtimeEvaluationDataset.from_list(samples)
        
        dataset = Dataset(
            name=name,
            backend="local/csv",
            root_dir=self.output_dir
        )
        
        for sample in validated_dataset.to_list():
            dataset.append(sample)
        
        dataset.save()
        return dataset
    
    # ==================== 拆分流程 ====================
    
    def query_rag(
        self,
        samples: List[Dict[str, Any]] | RealtimeEvaluationDataset
    ) -> RAGQueryResultSet:
        """
        第 1 步：请求 RAG 系统，获取回答
        
        遍历每条测试数据，调用 rag_client.query() 获取回答和检索上下文。
        
        Args:
            samples: 测试数据列表或 RealtimeEvaluationDataset 实例
        
        Returns:
            RAGQueryResultSet 实例，包含所有查询结果
        """
        if isinstance(samples, RealtimeEvaluationDataset):
            sample_list = samples.to_list()
        else:
            validated = RealtimeEvaluationDataset.from_list(samples)
            sample_list = validated.to_list()
        
        total = len(sample_list)
        eval_logger.info("开始请求 RAG 系统 | 数据量: %d 条", total)
        
        results = []
        pbar = tqdm(sample_list, desc="RAG 请求", unit="条")
        for idx, sample in enumerate(pbar, 1):
            query_start = time.time()
            
            try:
                response = self.rag_client.query(sample["question"])
                query_elapsed = time.time() - query_start
                
                result = RAGQueryResult(
                    question=sample["question"],
                    answer=response.get("answer", ""),
                    retrieved_contexts=response.get("retrieved_contexts", []),
                    grading_notes=sample.get("grading_notes")
                )
                results.append(result)
                
                pbar.set_postfix({"耗时": f"{query_elapsed:.1f}s"})
                eval_logger.debug(
                    "RAG 请求 %d/%d | 问题: %s | 耗时: %.1fs",
                    idx, total, sample["question"][:30], query_elapsed
                )
            except Exception as e:
                query_elapsed = time.time() - query_start
                eval_logger.warning(
                    "RAG 请求 %d/%d | 问题: %s | 失败: %s | 耗时: %.1fs，跳过",
                    idx, total, sample["question"][:30], str(e)[:100], query_elapsed
                )
        
        success_count = len(results)
        eval_logger.info(
            "RAG 请求完成 | 成功: %d/%d | 失败: %d",
            success_count, total, total - success_count
        )
        
        return RAGQueryResultSet(results=results)
    
    def evaluate(
        self,
        rag_results: RAGQueryResultSet,
        metric_name: str = "correctness"
    ) -> List[Dict[str, Any]]:
        """
        第 3 步：执行评估
        
        使用指定的指标对 RAG 查询结果进行评估打分。
        
        Args:
            rag_results: RAG 查询结果集
            metric_name: 使用的指标名称
        
        Returns:
            评估结果列表，每条包含原始数据和评分
        """
        if metric_name not in self._metrics:
            raise ValueError(f"指标 '{metric_name}' 未定义，请先使用 add_metric() 或 use_metric() 添加")
        
        metric = self._metrics[metric_name]
        total = len(rag_results.results)
        eval_logger.info("开始评估 | 数据量: %d 条 | 指标: %s", total, metric_name)
        
        eval_start = time.time()
        eval_results = []
        
        pbar = tqdm(rag_results.results, desc="评估打分", unit="条")
        for idx, result in enumerate(pbar, 1):
            score_start = time.time()
            
            score_kwargs = {"response": result.answer}
            if result.grading_notes:
                score_kwargs["grading_notes"] = result.grading_notes
            
            try:
                score = metric.score(llm=self.llm, **score_kwargs)
                score_elapsed = time.time() - score_start
                
                eval_results.append({
                    "question": result.question,
                    "response": result.answer,
                    "retrieved_contexts": result.retrieved_contexts,
                    "grading_notes": result.grading_notes,
                    "metric": metric_name,
                    "score": score.value
                })
                
                pbar.set_postfix({"得分": score.value, "耗时": f"{score_elapsed:.1f}s"})
                eval_logger.debug(
                    "评估 %d/%d | 问题: %s | 得分: %s | 耗时: %.1fs",
                    idx, total, result.question[:30], score.value, score_elapsed
                )
            except Exception as e:
                score_elapsed = time.time() - score_start
                eval_logger.warning(
                    "评估 %d/%d | 问题: %s | 失败: %s | 耗时: %.1fs，跳过",
                    idx, total, result.question[:30], str(e)[:100], score_elapsed
                )
        
        total_elapsed = time.time() - eval_start
        avg_elapsed = total_elapsed / total if total > 0 else 0
        eval_logger.info(
            "评估完成 | 指标: %s | 总耗时: %.1fs | 平均: %.1fs/条 | 成功: %d/%d",
            metric_name, total_elapsed, avg_elapsed, len(eval_results), total
        )
        
        return eval_results
    
    def save_eval_results(
        self,
        eval_results: List[Dict[str, Any]],
        file_path: str | Path
    ) -> Path:
        """
        保存评估结果到 JSON 文件
        
        Args:
            eval_results: 评估结果列表
            file_path: 保存路径
        
        Returns:
            保存的文件路径
        """
        import json
        
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(eval_results, f, ensure_ascii=False, indent=2)
        
        eval_logger.info("评估结果已保存: %s | 数据量: %d 条", file_path, len(eval_results))
        return file_path
    
    # ==================== 便捷方法 ====================
    
    def run_and_save(
        self,
        dataset: Dataset,
        metric_name: str = "correctness"
    ) -> Path:
        """
        便捷方法：一步完成 请求RAG → 评估 → 保存
        
        适合不需要查看中间结果的场景。
        
        Args:
            dataset: 评估数据集（Ragas Dataset）
            metric_name: 使用的指标名称
        
        Returns:
            结果文件路径
        """
        samples = []
        for row in dataset:
            samples.append(dict(row))
        
        eval_logger.info("run_and_save 开始 | 数据量: %d 条 | 指标: %s", len(samples), metric_name)
        
        rag_results = self.query_rag(samples)
        eval_results = self.evaluate(rag_results, metric_name)
        
        result_path = Path(self.output_dir) / f"eval_{metric_name}_results.json"
        return self.save_eval_results(eval_results, result_path)
