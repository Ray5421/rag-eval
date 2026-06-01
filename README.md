# 前情提要
RAG是zf相关的，代码就不贴了，ragas评估是公共的，可以分享一下

# RAG 评估工具

一个用于评估 RAG（检索增强生成）系统的 Python 工具包，支持**离线评估**和**实时评估**两种模式。

## 功能特性

- **离线评估**：评估预先收集好的 RAG 输出数据
- **实时评估**：实时调用 RAG 系统进行评估
- **多种指标**：支持 Ragas 内置指标和自定义指标
- **数据验证**：使用 Pydantic 进行数据格式验证

## 快速开始

### 1. 安装依赖

```bash
poetry install
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env` 并填入你的 API Key：

```bash
cp .env.example .env
```

编辑 `.env` 文件：

```
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen3.6
LOCAL_EMBEDDING_MODEL_PATH=/path/to/your/model
```

### 3. 运行示例

```bash
# 离线评估示例
poetry run python examples/basic_evaluation.py

# 实时评估示例
poetry run python examples/realtime_evaluation.py
```

---

## 使用方式

### 方式一：最简单的用法（3 行代码）

```python
from rags_eval import config, LLMFactory, LocalEmbeddings, RagsEvaluator

# 1. 初始化
llm = LLMFactory.from_config(config)
embeddings = LocalEmbeddings(model_path=config.LOCAL_EMBEDDING_MODEL_PATH)
evaluator = RagsEvaluator(llm=llm, embeddings=embeddings)

# 2. 评估
result = evaluator.evaluate_from_json("your_data.json")

# 3. 保存结果
result.to_csv("output.csv")
```

### 方式二：从列表数据评估

```python
from rags_eval import config, LLMFactory, LocalEmbeddings, RagsEvaluator

llm = LLMFactory.from_config(config)
embeddings = LocalEmbeddings(model_path=config.LOCAL_EMBEDDING_MODEL_PATH)
evaluator = RagsEvaluator(llm=llm, embeddings=embeddings)

# 准备数据
data = [
    {
        "user_input": "爱因斯坦是哪国人？",
        "response": "爱因斯坦出生于德国，后来移居美国",
        "retrieved_contexts": [
            "阿尔伯特·爱因斯坦（1879-1955）是德国出生的理论物理学家",
            "他 1933 年移居美国"
        ],
        "reference": "爱因斯坦是德国出生的美籍物理学家"
    }
]

# 评估
result = evaluator.evaluate_from_list(data)
print(result)
```

---

## 数据格式

### JSON 文件格式

```json
[
    {
        "user_input": "用户问题",
        "response": "RAG 系统生成的回答",
        "retrieved_contexts": ["检索到的上下文1", "检索到的上下文2"],
        "reference": "参考答案（可选）"
    }
]
```

### 字段说明

| 字段 | 必填 | 说明 |
|------|------|------|
| `user_input` | 是 | 用户的问题 |
| `response` | 是 | RAG 系统生成的回答 |
| `retrieved_contexts` | 是 | 检索到的上下文列表 |
| `reference` | 否 | 参考答案（用于某些指标计算） |

### 数据验证

项目使用 Pydantic 进行数据验证，如果数据格式不正确会抛出错误：

**离线评估数据验证：**

```python
from rags_eval import EvaluationSample

# 正确示例
sample = EvaluationSample(
    user_input="问题",
    response="回答",
    retrieved_contexts=["上下文1", "上下文2"]
)

# 错误示例（会抛出 ValidationError）
sample = EvaluationSample(
    user_input="",  # 错误：user_input 不能为空
    response="回答",
    retrieved_contexts=[]  # 错误：retrieved_contexts 不能为空列表
)
```

**实时评估数据验证：**

```python
from rags_eval import RealtimeEvaluationSample

# 正确示例
sample = RealtimeEvaluationSample(
    question="什么是 RAG？",
    grading_notes="检索增强生成，结合检索和生成"
)

# 错误示例（会抛出 ValidationError）
sample = RealtimeEvaluationSample(
    question="",  # 错误：question 不能为空
    grading_notes=""  # 错误：grading_notes 不能为空
)
```

---

## 评估指标

### Ragas 内置指标

| 指标 | 说明 | 分数范围 |
|------|------|---------|
| **Faithfulness** | 忠实度（检测幻觉） | 0-1 |
| **AnswerRelevancy** | 答案相关性 | 0-1 |
| **LLMContextPrecisionWithReference** | 上下文精确度 | 0-1 |
| **LLMContextRecall** | 上下文召回率 | 0-1 |
| **ContextRelevance** | 上下文相关性 | 0-1 |

### 检索质量指标

| 指标 | 说明 | 分数范围 |
|------|------|---------|
| **MRR** | 第一个相关文档排名的倒数 | 0-1 |
| **NDCG@K** | 前 K 个结果的排序质量 | 0-1 |

---

## 高级用法

### 自定义指标

```python
from ragas.metrics import Faithfulness, AnswerRelevancy
from rags_eval import RagsEvaluator

# 只评估部分指标
metrics = [
    Faithfulness(llm=llm),
    AnswerRelevancy(llm=llm, embeddings=embeddings)
]

evaluator = RagsEvaluator(llm=llm, embeddings=embeddings, metrics=metrics)
```

### 使用阿里云 Embedding

```python
from rags_eval import config, AliyunEmbeddings

embeddings = AliyunEmbeddings.from_config(config)
```

### 输出结果

```python
from rags_eval import Reporter

# 打印 DataFrame
Reporter.print_dataframe(result)

# 打印摘要
Reporter.print_summary(result)

# 保存 CSV（带平均分）
Reporter.to_csv(result, "output.csv")

# 打印低分样本
Reporter.print_low_score_samples(result, metric="faithfulness", threshold=0.5)
```

---

## 实时评估

实时评估会调用 RAG 系统获取回答，然后进行评估。

### 1. 定义 RAG 客户端

```python
from rags_eval import BaseRAGClient

class MyRAGClient(BaseRAGClient):
    def query(self, question: str):
        # 调用你的 RAG 系统
        return {
            "answer": "RAG 系统的回答",
            "retrieved_contexts": ["检索到的上下文"]
        }
```

### 2. 使用预定义指标

```python
from rags_eval import config, LLMFactory, RealtimeEvaluator, list_metrics

# 查看可用指标
print(list_metrics())  # ['correctness', 'relevance', 'completeness', 'accuracy']

# 使用已注册的指标
evaluator = RealtimeEvaluator(llm=llm, rag_client=rag_client)

# 单个添加
evaluator.use_metric(["correctness"])

# 批量添加（支持链式调用）
evaluator.use_metric(["correctness", "relevance", "accuracy"])
```

### 3. 注册自定义指标

```python
from rags_eval import register_metric

# 注册自定义指标
register_metric(
    name="my_metric",
    prompt="检查回答是否满足要求，返回 'good' 或 'bad'。\n回答: {response}",
    allowed_values=["good", "bad"]
)

# 使用自定义指标
evaluator.use_metric("my_metric")
```

### 4. 三步拆分流程（推荐）

```python
from rags_eval import (
    config, LLMFactory, RealtimeEvaluator, 
    RealtimeEvaluationDataset, list_metrics
)

# 初始化
llm = LLMFactory.from_config(config)
rag_client = MyRAGClient()

# 创建评估器并使用指标
evaluator = RealtimeEvaluator(llm=llm, rag_client=rag_client)
evaluator.use_metric(["correctness", "relevance"])

# 从 JSON 文件加载测试数据
dataset_model = RealtimeEvaluationDataset.from_json("eval_data.json")

# 第 1 步：请求 RAG 系统，获取回答
rag_results = evaluator.query_rag(dataset_model)

# 第 2 步：保存 RAG 返回数据（可选，方便复用或调试）
rag_results.save_json("rag_output.json")

# 第 3 步：执行评估
eval_results = evaluator.evaluate(rag_results, metric_name="correctness")

# 保存评估结果
evaluator.save_eval_results(eval_results, "eval_results.json")
```

### 5. 便捷方式（一步完成）

```python
# 如果不需要查看中间结果，可以一步完成
dataset = evaluator.create_dataset(name="test", samples=dataset_model.to_list())
result_path = evaluator.run_and_save(dataset)
```

### 6. JSON 文件格式

创建 `eval_data.json` 文件：

```json
[
    {
        "question": "什么是 RAG？",
        "grading_notes": "检索增强生成，结合检索和生成"
    },
    {
        "question": "RAG 的优势是什么？",
        "grading_notes": "提高准确性、减少幻觉、支持知识更新"
    }
]
```

---

## 项目结构

```
rags_eval/
├── config.py              # 配置管理
├── schema.py              # 数据模型（Pydantic）
├── evaluator.py           # 离线评估主流程
├── realtime_evaluator.py  # 实时评估
├── rag_client.py          # RAG 客户端接口
├── reporter.py            # 结果输出
├── llm/
│   └── factory.py         # LLM 工厂
├── embeddings/
│   ├── local.py           # 本地 Embedding
│   └── aliyun.py          # 阿里云 Embedding
└── metrics/
    ├── ragas_metrics.py   # Ragas 指标
    ├── retrieval.py       # MRR/NDCG 指标
    └── registry.py        # 指标注册中心（插件式）
```

---

## 常见问题

### 1. 环境变量未设置

错误：`请设置 BAILIAN_API_KEY 或 LLM_API_KEY 环境变量`

解决：确保 `.env` 文件存在且包含 `BAILIAN_API_KEY`

### 2. 本地 Embedding 模型路径不存在

解决：下载模型或修改 `LOCAL_EMBEDDING_MODEL_PATH` 路径

### 3. 评估结果为 nan

原因：LLM 或 Embedding 配置错误

解决：检查 API Key 和 Base URL 是否正确
