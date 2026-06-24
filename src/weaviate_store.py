from __future__ import annotations

import logging
import uuid as uuid_lib
from typing import Any

import weaviate

from src.models import Chunk

logger = logging.getLogger(__name__)

COLLECTION_NAME = "KnowledgeChunk"
WEAVIATE_URL = "http://localhost:8080"

SCHEMA = {
    "class": COLLECTION_NAME,
    "vectorizer": "text2vec-contextionary",
    "vectorIndexType": "hnsw",
    "properties": [
        {"name": "chunk_id", "dataType": ["text"], "description": "Unique chunk ID"},
        {"name": "document_id", "dataType": ["text"], "description": "Parent document ID"},
        {"name": "source_name", "dataType": ["text"], "description": "Source filename"},
        {"name": "text", "dataType": ["text"], "description": "Chunk text"},
    ],
}


class WeaviateStore:
    """Wrapper over Weaviate client for storing knowledge base chunks."""

    def __init__(self, url: str = WEAVIATE_URL) -> None:
        self.url = url
        self._client: weaviate.Client | None = None

    @property
    def client(self) -> weaviate.Client:
        if self._client is None:
            raise RuntimeError("Client not connected. Call connect() first.")
        return self._client

    def connect(self) -> None:
        """Connects to Weaviate and waits for readiness."""
        logger.info("Connecting to Weaviate: %s", self.url)
        self._client = weaviate.Client(url=self.url)

        if not self._client.is_ready():
            raise RuntimeError("Weaviate is not ready. Check that the Docker container is running.")

        logger.info("Weaviate ready, version: %s", self._client.get_meta()["version"])

    def clear_collection(self) -> None:
        """Deletes the KnowledgeChunk collection if it exists."""
        if self.client.schema.exists(COLLECTION_NAME):
            self.client.schema.delete_class(COLLECTION_NAME)
            logger.info("Collection %s deleted", COLLECTION_NAME)

    def create_schema(self) -> None:
        """Creates the KnowledgeChunk collection with the schema."""
        self.client.schema.create_class(SCHEMA)
        logger.info("Collection %s created", COLLECTION_NAME)

    def store_chunks(self, chunks: list[Chunk], batch_size: int = 50) -> None:
        """Uploads chunks to Weaviate in batches.

        Weaviate generates embeddings via text2vec-contextionary.
        """
        if not chunks:
            logger.warning("Chunk list is empty, nothing to upload")
            return

        logger.info("Uploading %d chunks to Weaviate...", len(chunks))

        with self.client.batch(
            batch_size=batch_size,
            dynamic=True,
        ) as batch:
            for chunk in chunks:
                data_object = {
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "source_name": chunk.source_name,
                    "text": chunk.text,
                }
                chunk_uuid = str(uuid_lib.uuid5(uuid_lib.NAMESPACE_DNS, chunk.chunk_id))
                batch.add_data_object(
                    data_object=data_object,
                    class_name=COLLECTION_NAME,
                    uuid=chunk_uuid,
                )

        logger.info("Uploaded %d objects to Weaviate", len(chunks))

    def count_objects(self) -> int:
        """Returns the number of objects in the KnowledgeChunk collection."""
        result = (
            self.client.query.aggregate(COLLECTION_NAME)
            .with_fields("meta { count }")
            .do()
        )
        count = result["data"]["Aggregate"][COLLECTION_NAME][0]["meta"]["count"]
        return count

    def get_sample_objects(self, limit: int = 3) -> list[dict[str, Any]]:
        """Returns a few objects for verification."""
        result = (
            self.client.query.get(COLLECTION_NAME, ["chunk_id", "document_id", "source_name", "text"])
            .with_limit(limit)
            .do()
        )
        objects = result["data"]["Get"][COLLECTION_NAME]
        return objects if objects else []

    def close(self) -> None:
        if self._client is not None:
            self._client = None
            logger.info("Weaviate connection closed")

    def __enter__(self) -> WeaviateStore:
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
