from ragas.llms import llm_factory
from ragas.llms.base import InstructorBaseRagasLLM
from openai import AsyncOpenAI


class LLMFactory:

    @staticmethod
    def create(
        api_key: str,
        base_url: str,
        model: str
    ) -> InstructorBaseRagasLLM:
        client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        return llm_factory(
            model=model,
            client=client,
            extra_body={"enable_thinking": False},
        )

    @classmethod
    def from_config(cls, config) -> InstructorBaseRagasLLM:
        return cls.create(
            api_key=config.LLM_API_KEY,
            base_url=config.LLM_BASE_URL,
            model=config.LLM_MODEL
        )
