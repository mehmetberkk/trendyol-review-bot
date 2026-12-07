import asyncio
import contextlib
import logging
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from rag_chatbot.core.exceptions import VectorStoreError
from rag_chatbot.domain.models import (
    MAX_SCORE,
    MIN_SCORE,
    ProductStat,
    RetrievedChunk,
    ReviewChunk,
    StatsResponse,
)

logger = logging.getLogger(__name__)

COLLECTION_METADATA = {"hnsw:space": "cosine"}


def _cosine_distance_to_score(distance: float) -> float:
    return max(MIN_SCORE, min(MAX_SCORE, 1.0 - float(distance)))


class ChromaVectorRepository:
    """Persistent ChromaDB repository with local multilingual embeddings."""

    def __init__(
        self,
        *,
        persist_dir: str,
        collection_name: str,
        embedding_model: str,
    ) -> None:
        self._persist_dir = persist_dir
        self._collection_name = collection_name
        self._embedding_model = embedding_model
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._embedding_fn = SentenceTransformerEmbeddingFunction(model_name=embedding_model)
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self) -> Collection:
        return self._client.get_or_create_collection(
            name=self._collection_name,
            embedding_function=self._embedding_fn,
            metadata=COLLECTION_METADATA,
        )

    async def upsert_chunks(self, chunks: list[ReviewChunk]) -> int:
        """Upsert review chunks idempotently without blocking the event loop."""
        if not chunks:
            return 0

        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas: list[dict[str, str | int]] = [
            {
                "review_id": chunk.review_id,
                "product_id": chunk.product_id,
                "product_name": chunk.product_name,
                "rating": chunk.rating,
                "chunk_index": chunk.chunk_index,
                "created_at": chunk.created_at,
            }
            for chunk in chunks
        ]
        try:
            await asyncio.to_thread(
                self._collection.upsert,
                ids=ids,
                documents=documents,
                metadatas=metadatas,
            )
            return len(chunks)
        except Exception as exc:
            logger.exception("ChromaDB upsert failed", exc_info=exc)
            raise VectorStoreError("Failed to upsert review chunks into vector store.") from exc

    async def search(
        self,
        query: str,
        top_k: int,
        product_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Query top-k similar chunks with normalized cosine similarity scores."""
        try:
            total = await asyncio.to_thread(self._collection.count)
            if total == 0:
                return []

            query_kwargs: dict[str, Any] = {
                "query_texts": [query],
                "n_results": min(top_k, total),
                "include": ["documents", "metadatas", "distances"],
            }
            if product_id is not None:
                query_kwargs["where"] = {"product_id": product_id}

            raw = await asyncio.to_thread(self._collection.query, **query_kwargs)
            return self._parse_query_result(raw)
        except VectorStoreError:
            raise
        except Exception as exc:
            logger.exception("ChromaDB search failed", exc_info=exc)
            raise VectorStoreError("Failed to query vector store.") from exc

    def _parse_query_result(self, raw: dict[str, Any]) -> list[RetrievedChunk]:
        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for chunk_id, doc, meta, dist in zip(
            ids_list, docs_list, metas_list, dists_list, strict=False
        ):
            if not isinstance(meta, dict) or not isinstance(doc, str):
                continue
            chunk = ReviewChunk(
                chunk_id=str(chunk_id),
                review_id=str(meta.get("review_id", "")),
                product_id=str(meta.get("product_id", "")),
                product_name=str(meta.get("product_name", "")),
                rating=int(meta.get("rating", 5)),
                chunk_index=int(meta.get("chunk_index", 0)),
                created_at=str(meta.get("created_at", "")),
                text=doc,
            )
            results.append(RetrievedChunk(chunk=chunk, score=_cosine_distance_to_score(dist)))

        results.sort(key=lambda item: item.score, reverse=True)
        return results

    async def reset(self) -> None:
        """Delete and recreate the ChromaDB collection."""
        try:
            def _reset_sync() -> Collection:
                with contextlib.suppress(Exception):
                    self._client.delete_collection(name=self._collection_name)
                return self._get_or_create_collection()

            self._collection = await asyncio.to_thread(_reset_sync)
        except Exception as exc:
            logger.exception("ChromaDB reset failed", exc_info=exc)
            raise VectorStoreError("Failed to reset vector store collection.") from exc

    async def count(self) -> int:
        """Return total indexed chunks."""
        try:
            return int(await asyncio.to_thread(self._collection.count))
        except Exception as exc:
            logger.exception("ChromaDB count failed", exc_info=exc)
            raise VectorStoreError("Failed to count indexed chunks.") from exc

    async def get_stats(self) -> StatsResponse:
        """Compute total chunks, unique reviews, and per-product breakdown."""
        try:
            payload = await asyncio.to_thread(self._collection.get, include=["metadatas"])
            metadatas = payload.get("metadatas") or []
            review_ids: set[str] = set()
            product_counts: dict[str, tuple[str, int]] = {}

            for meta in metadatas:
                if not isinstance(meta, dict):
                    continue
                review_id = str(meta.get("review_id", ""))
                product_id = str(meta.get("product_id", ""))
                product_name = str(meta.get("product_name", product_id))
                if review_id:
                    review_ids.add(review_id)
                if product_id:
                    existing_name, count = product_counts.get(product_id, (product_name, 0))
                    product_counts[product_id] = (existing_name or product_name, count + 1)

            products = [
                ProductStat(product_id=pid, product_name=pname, chunk_count=cnt)
                for pid, (pname, cnt) in sorted(
                    product_counts.items(),
                    key=lambda item: item[1][1],
                    reverse=True,
                )
            ]
            return StatsResponse(
                total_chunks=len(metadatas),
                total_reviews=len(review_ids),
                products=products,
            )
        except Exception as exc:
            logger.exception("ChromaDB stats failed", exc_info=exc)
            raise VectorStoreError("Failed to collect vector store statistics.") from exc

    async def is_ready(self) -> bool:
        """Check whether ChromaDB responds to heartbeat."""
        try:
            await asyncio.to_thread(self._client.heartbeat)
            return True
        except Exception:
            return False
