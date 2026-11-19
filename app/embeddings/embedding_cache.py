import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CacheWriteResult:
    entry_count: int
    pruned_entry_count: int


class EmbeddingCache:
    """SQLite-backed derivative cache for normalized float32 vectors."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def _connect(self) -> sqlite3.Connection:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self._path, timeout=30.0)
        connection.execute("PRAGMA synchronous = FULL")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
                cache_key TEXT PRIMARY KEY,
                dimension INTEGER NOT NULL,
                vector BLOB NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS cache_metadata (
                metadata_key TEXT PRIMARY KEY,
                metadata_value TEXT NOT NULL
            )
            """
        )
        connection.commit()
        return connection

    def load_many(
        self,
        cache_keys: list[str],
        dimension: int,
    ) -> dict[str, np.ndarray]:
        if dimension <= 0:
            raise ValueError("缓存向量维度必须大于0")
        unique_keys = list(dict.fromkeys(cache_keys))
        if not unique_keys:
            return {}

        loaded: dict[str, np.ndarray] = {}
        with closing(self._connect()) as connection:
            for start in range(0, len(unique_keys), 500):
                key_batch = unique_keys[start : start + 500]
                placeholders = ",".join("?" for _ in key_batch)
                rows = connection.execute(
                    f"""
                    SELECT cache_key, dimension, vector
                    FROM embeddings
                    WHERE cache_key IN ({placeholders})
                    """,
                    key_batch,
                )
                for cache_key, stored_dimension, blob in rows:
                    if stored_dimension != dimension:
                        continue
                    vector = np.frombuffer(blob, dtype="<f4").copy()
                    if vector.shape != (dimension,):
                        continue
                    if not np.isfinite(vector).all():
                        continue
                    loaded[cache_key] = vector.astype(
                        np.float32,
                        copy=False,
                    )
        return loaded

    def replace_entries(
        self,
        entries: dict[str, np.ndarray],
        build_manifest: dict[str, object],
    ) -> CacheWriteResult:
        serialized_entries: list[tuple[str, int, sqlite3.Binary]] = []
        for cache_key, vector in entries.items():
            normalized_vector = np.asarray(vector, dtype=np.float32)
            if normalized_vector.ndim != 1:
                raise ValueError("缓存向量必须是一维")
            if not np.isfinite(normalized_vector).all():
                raise ValueError("缓存向量包含非有限值")
            serialized_entries.append(
                (
                    cache_key,
                    int(normalized_vector.shape[0]),
                    sqlite3.Binary(normalized_vector.astype("<f4").tobytes()),
                )
            )

        with closing(self._connect()) as connection:
            previous_count = int(
                connection.execute(
                    "SELECT COUNT(*) FROM embeddings"
                ).fetchone()[0]
            )
            active_keys = set(entries)
            previous_keys = {
                row[0]
                for row in connection.execute(
                    "SELECT cache_key FROM embeddings"
                )
            }
            pruned_count = len(previous_keys - active_keys)

            with connection:
                connection.execute("DELETE FROM embeddings")
                connection.executemany(
                    """
                    INSERT INTO embeddings(cache_key, dimension, vector)
                    VALUES (?, ?, ?)
                    """,
                    serialized_entries,
                )
                connection.execute(
                    """
                    INSERT INTO cache_metadata(metadata_key, metadata_value)
                    VALUES ('last_build_manifest', ?)
                    ON CONFLICT(metadata_key) DO UPDATE SET
                        metadata_value = excluded.metadata_value
                    """,
                    (
                        json.dumps(
                            build_manifest,
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                    ),
                )

            entry_count = int(
                connection.execute(
                    "SELECT COUNT(*) FROM embeddings"
                ).fetchone()[0]
            )
            if entry_count != len(serialized_entries):
                raise RuntimeError("向量缓存写入条数不一致")
            if previous_count < pruned_count:
                raise RuntimeError("向量缓存清理统计异常")

        return CacheWriteResult(
            entry_count=entry_count,
            pruned_entry_count=pruned_count,
        )
