from abc import ABC, abstractmethod
from typing import Dict, Any, Optional


class BaseRAGClient(ABC):
    """RAG 客户端基类"""
    
    @abstractmethod
    def query(self, question: str) -> Dict[str, Any]:
        """
        查询 RAG 系统
        
        Args:
            question: 用户问题
        
        Returns:
            包含 answer 和 retrieved_contexts 的字典
        """
        pass


class SimpleRAGClient(BaseRAGClient):
    """简单的 RAG 客户端示例"""
    
    def __init__(self, llm_client, retriever=None):
        """
        初始化 RAG 客户端
        
        Args:
            llm_client: LLM 客户端
            retriever: 检索器（可选）
        """
        self.llm_client = llm_client
        self.retriever = retriever
    
    def query(self, question: str) -> Dict[str, Any]:
        """查询 RAG 系统"""
        retrieved_contexts = []
        
        # 检索上下文
        if self.retriever:
            retrieved_contexts = self.retriever.retrieve(question)
        
        # 生成回答
        response = self.llm_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "你是一个有帮助的助手。"},
                {"role": "user", "content": question}
            ]
        )
        
        return {
            "answer": response.choices[0].message.content,
            "retrieved_contexts": retrieved_contexts
        }
