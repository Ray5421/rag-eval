"""
实时评估示例
演示如何实时调用 RAG 系统进行评估（三步拆分流程）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rags_eval import (
    config,
    LLMFactory,
    RealtimeEvaluator,
    BaseRAGClient,
    RealtimeEvaluationDataset,
    list_metrics
)


# 自定义 RAG 客户端示例
class MyRAGClient(BaseRAGClient):
    """自定义 RAG 客户端，替换为你实际的 RAG 系统"""
    
    def query(self, question: str):
        # 这里替换为你实际的 RAG 系统调用
        # 示例：返回模拟数据
        return {
            "answer": f"这是对 '{question}' 的回答",
            "retrieved_contexts": ["上下文1", "上下文2"]
        }


def main():
    # 1. 初始化 LLM
    llm = LLMFactory.from_config(config)
    
    # 2. 创建 RAG 客户端（替换为你实际的 RAG 系统）
    # 需要改造rag，要返回answer和retrieved_contexts
    rag_client = MyRAGClient()
    
    # 3. 查看可用的指标
    print("可用指标:", list_metrics())
    
    # 4. 创建实时评估器
    evaluator = RealtimeEvaluator(
        llm=llm,
        rag_client=rag_client,
        output_dir="./eval_results"
    )
    
    # 5. 使用已注册的指标（插件式，支持批量添加）
    evaluator.use_metric(["correctness", "relevance"])

    # 或者添加自定义指标
    # evaluator.add_metric(
    #     name="my_custom_metric",
    #     prompt="检查回答是否满足要求，返回 'good' 或 'bad'。\n回答: {response}",
    #     allowed_values=["good", "bad"]
    # )
    
    # 6. 加载评估数据
    # 6.1 创建评估数据（使用 Pydantic 模型验证）
    # from rags_eval.schema import RealtimeEvaluationSample
    # samples = [
    #     RealtimeEvaluationSample(
    #         question="什么是 RAG？",
    #         grading_notes="检索增强生成，结合检索和生成"
    #     ),
    #     RealtimeEvaluationSample(
    #         question="RAG 的优势是什么？",
    #         grading_notes="提高准确性、减少幻觉、支持知识更新"
    #     )
    # ]

    # 6.2 从 JSON 文件加载评估数据
    dataset_model = RealtimeEvaluationDataset.from_json(
        os.path.join(os.path.dirname(__file__), "eval_data.json")
    )
    
    # ==================== 三步拆分流程 ====================
    
    # 第 1 步：请求 RAG 系统，获取回答
    rag_results = evaluator.query_rag(dataset_model)
    
    # 第 2 步：保存 RAG 返回数据（可选，方便后续复用或调试）
    rag_results.save_json("./eval_results/rag_output.json")
    
    # 查看某条 RAG 返回结果
    print(f"问题: {rag_results.results[0].question}")
    print(f"回答: {rag_results.results[0].answer}")
    print(f"上下文: {rag_results.results[0].retrieved_contexts}")
    
    # 第 3 步：执行评估
    eval_results = evaluator.evaluate(rag_results, metric_name="correctness")
    
    # 保存评估结果
    result_path = evaluator.save_eval_results(
        eval_results, "./eval_results/eval_correctness_results.json"
    )
    print(f"评估结果已保存到: {result_path}")
    
    # ==================== 便捷方式（一步完成） ====================
    
    # 如果不需要查看中间结果，可以直接使用 run_and_save
    # dataset = evaluator.create_dataset(name="rag_test", samples=dataset_model.to_list())
    # result_path = evaluator.run_and_save(dataset, metric_name="correctness")
    # print(f"评估结果已保存到: {result_path}")


if __name__ == "__main__":
    main()
