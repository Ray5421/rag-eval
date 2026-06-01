import os
from typing import Optional
from dotenv import load_dotenv
from dataclasses import dataclass


@dataclass
class Config:
    """配置管理类，统一管理所有环境变量"""
    
    LLM_API_KEY: str
    LLM_BASE_URL: str
    LLM_MODEL: str
    LOCAL_EMBEDDING_MODEL_PATH: str
    
    @classmethod
    def from_env(cls) -> "Config":
        """从环境变量加载配置"""
        load_dotenv()
        
        api_key = os.environ.get("BAILIAN_API_KEY") or os.environ.get("LLM_API_KEY")
        if not api_key:
            raise ValueError("请设置 BAILIAN_API_KEY 或 LLM_API_KEY 环境变量")
        
        return cls(
            LLM_API_KEY=api_key,
            LLM_BASE_URL=os.environ.get("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
            LLM_MODEL=os.environ.get("LLM_MODEL", "qwen3.6-flash-2026-04-16"),
            LOCAL_EMBEDDING_MODEL_PATH=os.environ.get("LOCAL_EMBEDDING_MODEL_PATH", ""),
        )


config = Config.from_env()
