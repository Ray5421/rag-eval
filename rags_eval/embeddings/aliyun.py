from ragas.embeddings.base import BaseRagasEmbedding
from typing import List
from openai import OpenAI, AsyncOpenAI


class AliyunEmbeddings(BaseRagasEmbedding):

    def __init__(self, client: OpenAI, async_client: AsyncOpenAI, model: str = "text-embedding-v3"):
        super().__init__()
        self.client = client
        self.async_client = async_client
        self.model = model

    def embed_text(self, text: str, **kwargs) -> List[float]:
        response = self.client.embeddings.create(
            model=self.model,
            input=text
        )
        return response.data[0].embedding

    async def aembed_text(self, text: str, **kwargs) -> List[float]:
        response = await self.async_client.embeddings.create(
            model=self.model,
            input=text
        )
        return response.data[0].embedding

    def embed_texts(self, texts: List[str], **kwargs) -> List[List[float]]:
        response = self.client.embeddings.create(
            model=self.model,
            input=texts
        )
        return [item.embedding for item in response.data]

    async def aembed_texts(self, texts: List[str], **kwargs) -> List[List[float]]:
        response = await self.async_client.embeddings.create(
            model=self.model,
            input=texts
        )
        return [item.embedding for item in response.data]

    @classmethod
    def from_config(cls, config) -> "AliyunEmbeddings":
        client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)
        async_client = AsyncOpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)
        return cls(client=client, async_client=async_client)
