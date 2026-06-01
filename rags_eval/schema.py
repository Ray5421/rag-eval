from typing import List, Optional
from pathlib import Path
import json

from pydantic import BaseModel, Field, field_validator


class EvaluationSample(BaseModel):
    """单条评估数据模型（离线评估）"""
    
    user_input: str = Field(..., description="用户问题")
    response: str = Field(..., description="RAG 系统生成的回答")
    retrieved_contexts: List[str] = Field(..., description="检索到的上下文列表")
    reference: Optional[str] = Field(None, description="参考答案（可选）")
    
    @field_validator("user_input")
    @classmethod
    def validate_user_input(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("user_input 不能为空")
        return v.strip()
    
    @field_validator("response")
    @classmethod
    def validate_response(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("response 不能为空")
        return v.strip()
    
    @field_validator("retrieved_contexts")
    @classmethod
    def validate_retrieved_contexts(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("retrieved_contexts 不能为空列表")
        if any(not ctx.strip() for ctx in v):
            raise ValueError("retrieved_contexts 中不能包含空字符串")
        return [ctx.strip() for ctx in v]


class EvaluationDataset(BaseModel):
    """评估数据集模型（离线评估）"""
    
    samples: List[EvaluationSample] = Field(..., description="评估样本列表")
    
    @field_validator("samples")
    @classmethod
    def validate_samples(cls, v: List[EvaluationSample]) -> List[EvaluationSample]:
        if not v:
            raise ValueError("samples 不能为空列表")
        return v
    
    def to_list(self) -> List[dict]:
        """转换为字典列表"""
        return [sample.model_dump() for sample in self.samples]
    
    @classmethod
    def from_list(cls, data: List[dict]) -> "EvaluationDataset":
        """从字典列表创建"""
        samples = [EvaluationSample(**item) for item in data]
        return cls(samples=samples)


class RealtimeEvaluationSample(BaseModel):
    """单条实时评估数据模型"""
    
    question: str = Field(..., description="测试问题")
    grading_notes: str = Field(..., description="基准答案")
    
    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("question 不能为空")
        return v.strip()
    
    @field_validator("grading_notes")
    @classmethod
    def validate_grading_notes(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("grading_notes 不能为空")
        return v.strip()


class RealtimeEvaluationDataset(BaseModel):
    """实时评估数据集模型"""
    
    samples: List[RealtimeEvaluationSample] = Field(..., description="测试样本列表")
    
    @field_validator("samples")
    @classmethod
    def validate_samples(cls, v: List[RealtimeEvaluationSample]) -> List[RealtimeEvaluationSample]:
        if not v:
            raise ValueError("samples 不能为空列表")
        return v
    
    def to_list(self) -> List[dict]:
        """转换为字典列表"""
        return [sample.model_dump() for sample in self.samples]
    
    @classmethod
    def from_list(cls, data: List[dict]) -> "RealtimeEvaluationDataset":
        """从字典列表创建"""
        samples = [RealtimeEvaluationSample(**item) for item in data]
        return cls(samples=samples)
    
    @classmethod
    def from_json(cls, file_path: str | Path) -> "RealtimeEvaluationDataset":
        """
        从 JSON 文件加载数据
        
        Args:
            file_path: JSON 文件路径
        
        Returns:
            RealtimeEvaluationDataset 实例
        
        JSON 文件格式示例:
        [
            {"question": "问题1", "grading_notes": "评分标准1"},
            {"question": "问题2", "grading_notes": "评分标准2"}
        ]
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        if file_path.suffix != ".json":
            raise ValueError(f"文件格式错误，需要 .json 文件，当前: {file_path.suffix}")
        
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            raise ValueError("JSON 文件内容必须是数组格式")
        
        return cls.from_list(data)


class RAGQueryResult(BaseModel):
    """RAG 查询结果模型（单条）"""
    
    question: str = Field(..., description="用户问题")
    answer: str = Field(..., description="RAG 系统生成的回答")
    retrieved_contexts: List[str] = Field(..., description="检索到的上下文列表")
    grading_notes: Optional[str] = Field(None, description="评分标准（可选）")
    
    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("question 不能为空")
        return v.strip()
    
    @field_validator("answer")
    @classmethod
    def validate_answer(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("answer 不能为空")
        return v.strip()
    
    @field_validator("retrieved_contexts")
    @classmethod
    def validate_retrieved_contexts(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("retrieved_contexts 不能为空列表")
        if any(not ctx.strip() for ctx in v):
            raise ValueError("retrieved_contexts 中不能包含空字符串")
        return [ctx.strip() for ctx in v]


class RAGQueryResultSet(BaseModel):
    """RAG 查询结果集模型"""
    
    results: List[RAGQueryResult] = Field(..., description="查询结果列表")
    
    @field_validator("results")
    @classmethod
    def validate_results(cls, v: List[RAGQueryResult]) -> List[RAGQueryResult]:
        if not v:
            raise ValueError("results 不能为空列表")
        return v
    
    def to_list(self) -> List[dict]:
        """转换为字典列表"""
        return [result.model_dump() for result in self.results]
    
    @classmethod
    def from_list(cls, data: List[dict]) -> "RAGQueryResultSet":
        """从字典列表创建"""
        results = [RAGQueryResult(**item) for item in data]
        return cls(results=results)
    
    def save_json(self, file_path: str | Path) -> Path:
        """
        保存 RAG 查询结果到 JSON 文件
        
        Args:
            file_path: 保存路径
        
        Returns:
            保存的文件路径
        """
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.to_list(), f, ensure_ascii=False, indent=2)
        
        return file_path
    
    @classmethod
    def from_json(cls, file_path: str | Path) -> "RAGQueryResultSet":
        """
        从 JSON 文件加载 RAG 查询结果
        
        Args:
            file_path: JSON 文件路径
        
        Returns:
            RAGQueryResultSet 实例
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        if file_path.suffix != ".json":
            raise ValueError(f"文件格式错误，需要 .json 文件，当前: {file_path.suffix}")
        
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            raise ValueError("JSON 文件内容必须是数组格式")
        
        return cls.from_list(data)
