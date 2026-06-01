from ragas.embeddings.base import BaseRagasEmbedding
from sentence_transformers import SentenceTransformer
from typing import List


class LocalEmbeddings(BaseRagasEmbedding):

    def __init__(self, model_path: str):
        super().__init__()
        self.model = SentenceTransformer(model_path)

    def embed_text(self, text: str, **kwargs) -> List[float]:
        embedding = self.model.encode(text)
        return embedding.tolist()

    async def aembed_text(self, text: str, **kwargs) -> List[float]:
        return self.embed_text(text)

    def embed_texts(self, texts: List[str], **kwargs) -> List[List[float]]:
        embeddings = self.model.encode(texts)
        return embeddings.tolist()

    async def aembed_texts(self, texts: List[str], **kwargs) -> List[List[float]]:
        return self.embed_texts(texts)
