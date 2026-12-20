"""Literal text search and vector cosine search through b.sql(query, params=...).

Run:
    python examples/search.py
"""
import math
import re
import tempfile
from pathlib import Path

import pyarrow as pa

import laceleaf

VOCAB = ["budget", "enforcement", "fine", "parking", "permit", "police", "rate", "tax", "water"]
MODEL_SPACE = "example/bag-of-words-v1"


def embed_text(text):
    """Toy L2-normalized vector over VOCAB. Swap for a real embedding model in production."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    counts = [float(words.count(term)) for term in VOCAB]
    norm = math.sqrt(sum(weight * weight for weight in counts)) or 1.0
    return [weight / norm for weight in counts]


@laceleaf.tool(columns={"model": str, "vec": list[float]})
def embed_segments(row, model=MODEL_SPACE):
    return {
        "model": model,
        "vec": embed_text(row["text"]),
        "cite": row.cite(row["text"], field="text"),
    }


def main():
    with tempfile.TemporaryDirectory() as tmp_dir:
        with laceleaf.open(Path(tmp_dir) / "bucket", create=True) as bucket:
            bucket.add_table("segments", pa.table({
                "id": [1, 2, 3, 4],
                "speaker": ["Chair", "Resident A", "Resident B", "Clerk"],
                "text": [
                    "Amendment B proposes a 10% water rate increase in the budget.",
                    "Speakers objected that police enforcement of the new parking permit fine is unclear.",
                    "The 100-page budget report is posted online.",
                    "Tax and rate notices go out next month.",
                ],
            }), key="id")

            # 1. Parameterized literal search: contains() avoids ILIKE treating '%' as a wildcard.
            print("Literal search for '10%':")
            hits = bucket.sql(
                "SELECT id, speaker, text FROM segments WHERE contains(lower(text), lower($query)) ORDER BY id",
                params={"query": "10%"},
            ).fetchall()
            for row in hits:
                print(" ", row)

            # 2. Vector cosine search: filter by model space so incompatible vectors are never compared.
            bucket.run(embed_segments(model=MODEL_SPACE), over="segments", into="embeddings")
            query_vector = embed_text("police enforcement of parking permit fine")
            print("\nNearest segments by cosine similarity:")
            ranked = bucket.sql(
                """
                SELECT segments.id,
                       segments.speaker,
                       round(list_cosine_similarity(embeddings.vec, $query_vector::DOUBLE[]), 3) AS score,
                       embeddings.cite[1]
                FROM embeddings
                JOIN segments ON segments.unit_ref = embeddings.input_unit_ref
                WHERE embeddings.model = $model
                ORDER BY score DESC
                LIMIT 2
                """,
                params={"model": MODEL_SPACE, "query_vector": query_vector},
            ).fetchall()
            for segment_id, speaker, score, cite in ranked:
                citation = bucket.read(cite)
                print(f"  id={segment_id} speaker={speaker} score={score} quote={citation.quote!r}")


if __name__ == "__main__":
    main()
