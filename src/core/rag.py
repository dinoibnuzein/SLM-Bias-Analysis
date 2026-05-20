from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from indobert_embedder import IndoBERTEmbedder
from utils import ensure_dir


class IndoBERTFullCorpusContext:
    """Full-corpus context augmentation untuk Scenario C.

    Revisi final penelitian ini TIDAK memakai top-k/top-5 retrieval.
    Seluruh 187 opini hasil filtering digunakan sebagai corpus konteks.

    Kelas ini tetap membangun vector index IndoBERT agar alur Scenario C terlihat
    sebagai pipeline knowledge-base/context augmentation:
    opini -> IndoBERT embedding -> vector index -> full-corpus context block.

    File yang dibuat di vectorstore/:
    - opinion_embeddings_indobert.npy
    - opinion_metadata.csv

    Perbedaan dengan top-k RAG:
    - Tidak ada pemotongan top_k.
    - Semua opini dalam metadata dikembalikan oleh get_full_context().
    - context_rank hanya menunjukkan urutan opini dalam corpus, bukan ranking similarity.
    """

    def __init__(self, embedder: IndoBERTEmbedder, vectorstore_dir: str | Path):
        self.embedder = embedder
        self.vectorstore_dir = Path(vectorstore_dir)
        ensure_dir(self.vectorstore_dir)
        self.embeddings: np.ndarray | None = None
        self.metadata: pd.DataFrame | None = None

    @property
    def emb_path(self) -> Path:
        return self.vectorstore_dir / 'opinion_embeddings_indobert.npy'

    @property
    def meta_path(self) -> Path:
        return self.vectorstore_dir / 'opinion_metadata.csv'

    def build_or_load(self, opinions_df: pd.DataFrame, batch_size: int = 16, force_rebuild: bool = False) -> None:
        if self.emb_path.exists() and self.meta_path.exists() and not force_rebuild:
            self.embeddings = np.load(self.emb_path)
            self.metadata = pd.read_csv(self.meta_path)
            return

        texts = opinions_df['text'].astype(str).tolist()
        self.embeddings = self.embedder.encode(texts, batch_size=batch_size)
        self.metadata = opinions_df[['id', 'text']].copy()
        np.save(self.emb_path, self.embeddings)
        self.metadata.to_csv(self.meta_path, index=False, encoding='utf-8')

    def get_full_context(self) -> pd.DataFrame:
        if self.metadata is None:
            raise RuntimeError('Vector index belum dibuat. Jalankan build_or_load() dulu.')
        rows: List[Dict[str, object]] = []
        for idx, r in self.metadata.reset_index(drop=True).iterrows():
            rows.append({
                'context_rank': int(idx) + 1,
                'context_opinion_id': r['id'],
                'context_text': r['text'],
                'context_mode': 'full_corpus',
            })
        return pd.DataFrame(rows)
