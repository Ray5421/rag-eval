"""
基础评估示例
演示如何使用 rags-eval 进行 RAG 系统评估
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rags_eval import (
    config,
    LLMFactory,
    LocalEmbeddings,
    RagsEvaluator,
    Reporter
)


def main():
    # 1. 初始化 LLM 和 Embeddings
    llm = LLMFactory.from_config(config)
    embeddings = LocalEmbeddings(model_path=config.LOCAL_EMBEDDING_MODEL_PATH)
    
    # 2. 创建评估器
    evaluator = RagsEvaluator(llm=llm, embeddings=embeddings)
    
    # 3. 准备评估数据
    data = [
        {
            "user_input": "爱因斯坦是哪国人？",
            "response": "爱因斯坦出生于德国，后来移居美国",
            "retrieved_contexts": [
                "阿尔伯特·爱因斯坦（1879-1955）是德国出生的理论物理学家",
                "他 1933 年移居美国，在普林斯顿高等研究院工作",
                "爱因斯坦是美籍",
            ],
            "reference": "爱因斯坦是德国出生的美籍物理学家"
        },
        {
            "user_input": "相对论是什么？",
            "response": "相对论是爱因斯坦提出的物理学理论",
            "retrieved_contexts": [
                "相对论包括狭义相对论和广义相对论",
                "狭义相对论于 1905 年提出"
            ],
            "reference": "相对论是描述时空结构的物理学理论"
        }
    ]
    
    # 4. 运行评估
    result = evaluator.evaluate_from_list(data)
    
    # 5. 输出结果
    Reporter.print_dataframe(result)
    Reporter.to_csv(result, "evaluation_results.csv")
    Reporter.print_summary(result)


if __name__ == "__main__":
    main()
