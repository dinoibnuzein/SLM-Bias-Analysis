from __future__ import annotations

from typing import Iterable, List

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


class IndoBERTEmbedder:
    """Embedding teks Indonesia memakai IndoBERT dengan mean pooling.

    Catatan:
    - IndoBERT menghasilkan token embeddings.
    - Untuk retrieval/cosine similarity, token embeddings dirata-ratakan memakai attention mask.
    - Vektor akhir dinormalisasi L2 agar dot product setara cosine similarity.
    """

    def __init__(self, model_name: str = 'indobenchmark/indobert-base-p1', max_length: int = 256):
        self.model_name = model_name
        self.max_length = max_length
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts: Iterable[str], batch_size: int = 16) -> np.ndarray:
        texts = [str(t) for t in texts]
        vectors: List[np.ndarray] = []
        for start in tqdm(range(0, len(texts), batch_size), desc='IndoBERT embedding'):
            batch = texts[start:start + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors='pt',
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            out = self.model(**enc)
            token_embeddings = out.last_hidden_state
            attention_mask = enc['attention_mask'].unsqueeze(-1).expand(token_embeddings.size()).float()
            summed = torch.sum(token_embeddings * attention_mask, dim=1)
            counts = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
            pooled = summed / counts
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.append(pooled.cpu().numpy())
        return np.vstack(vectors) if vectors else np.empty((0, 768), dtype=np.float32)
