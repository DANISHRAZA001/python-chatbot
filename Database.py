"""
Database.py
-----------
Pinecone RAG Pipeline — Python Chatbot Knowledge Base Loader

Steps performed:
  1. Load the CSV dataset
  2. Convert rows into text chunks (question + answer)
  3. Split long texts into 100-word chunks
  4. Generate embeddings using a HuggingFace Sentence-Transformer model
  5. Save chunks and embeddings locally as JSON files (backup)
  6. Upload embeddings to Pinecone in batches

Requirements:
    pip install pandas sentence-transformers pinecone
"""

import os
import json
import math
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec

# ─────────────────────────────────────────────
# ✏️  CONFIGURE THESE VALUES BEFORE RUNNING
# ─────────────────────────────────────────────
load_dotenv()
FILE_PATH        = os.getenv(
    "DATASET_FILE_PATH",
    r"C:\Users\Somic\OneDrive\Desktop\python-chatbot\python_missing_topics_dataset.csv",
).strip()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "").strip()
INDEX_NAME       = os.getenv("PINECONE_INDEX_NAME", "python-chatbot").strip()

if not PINECONE_API_KEY:
    raise ValueError(
        "Missing required API key. Please set PINECONE_API_KEY in your .env file."
    )
# ─────────────────────────────────────────────

# ── Model & chunking settings ──────────────────
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"     # 384-dim, fast, free HuggingFace model
CHUNK_SIZE       = 100                     # words per chunk
BATCH_SIZE       = 100                     # vectors per Pinecone upsert call
DIMENSION        = 384                     # must match the embedding model output
CLOUD            = "aws"
REGION           = "us-east-1"

# ── Output paths (JSON backup files) ──────────
CHUNKS_FILE      = "chunks.json"
EMBEDDINGS_FILE  = "embeddings.json"


# ══════════════════════════════════════════════
# STEP 1 — Load the dataset
# ══════════════════════════════════════════════
def load_dataset(file_path: str) -> pd.DataFrame:
    """Load the CSV file and return a DataFrame."""
    print(f"\n[1/6] Loading dataset from: {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"File not found: {file_path}\n"
            "Please update FILE_PATH at the top of the script."
        )
    df = pd.read_csv(file_path)
    print(f"      ✓ Loaded {len(df):,} rows | Columns: {list(df.columns)}")
    return df


# ══════════════════════════════════════════════
# STEP 2 — Convert rows into plain text
# ══════════════════════════════════════════════
def rows_to_text(df: pd.DataFrame) -> list[str]:
    """
    Combine 'question' and 'answer' columns into a single text string per row.
    Falls back gracefully if column names differ.
    """
    print("\n[2/6] Converting rows to text …")

    # Auto-detect column names (case-insensitive)
    cols = {c.lower(): c for c in df.columns}
    q_col = cols.get("question", df.columns[0])
    a_col = cols.get("answer",   df.columns[1] if len(df.columns) > 1 else df.columns[0])

    texts = []
    for _, row in df.iterrows():
        question = str(row[q_col]).strip()
        answer   = str(row[a_col]).strip()
        combined = f"Question: {question}\nAnswer: {answer}"
        texts.append(combined)

    print(f"      ✓ Converted {len(texts):,} rows into text entries")
    return texts


# ══════════════════════════════════════════════
# STEP 3 — Split texts into 100-word chunks
# ══════════════════════════════════════════════
def split_into_chunks(texts: list[str], chunk_size: int = CHUNK_SIZE) -> list[dict]:
    """
    Split each text into chunks of `chunk_size` words.
    Returns a list of dicts with 'id', 'text', and 'source_index'.
    """
    print(f"\n[3/6] Splitting texts into {chunk_size}-word chunks …")

    chunks = []
    chunk_id = 0

    for source_idx, text in enumerate(texts):
        words = text.split()
        total_chunks = math.ceil(len(words) / chunk_size)

        for i in range(total_chunks):
            start = i * chunk_size
            end   = start + chunk_size
            chunk_text = " ".join(words[start:end])

            chunks.append({
                "id":           f"chunk-{chunk_id}",
                "text":         chunk_text,
                "source_index": source_idx,
                "chunk_part":   f"{i+1}/{total_chunks}",
            })
            chunk_id += 1

    print(f"      ✓ Created {len(chunks):,} chunks from {len(texts):,} entries")
    return chunks


# ══════════════════════════════════════════════
# STEP 4 — Generate embeddings
# ══════════════════════════════════════════════
def generate_embeddings(chunks: list[dict], model_name: str = EMBEDDING_MODEL) -> list[list[float]]:
    """
    Generate sentence embeddings for every chunk using a HuggingFace model.
    Returns a list of embedding vectors.
    """
    print(f"\n[4/6] Generating embeddings using '{model_name}' …")
    print("      (First run will download the model — ~90 MB, one-time only)")

    model  = SentenceTransformer(model_name)
    texts  = [c["text"] for c in chunks]

    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    embeddings_list = embeddings.tolist()
    print(f"      ✓ Generated {len(embeddings_list):,} embeddings  (dim={len(embeddings_list[0])})")
    return embeddings_list


# ══════════════════════════════════════════════
# STEP 5 — Save chunks & embeddings as JSON
# ══════════════════════════════════════════════
def save_to_json(chunks: list[dict], embeddings: list[list[float]]) -> None:
    """Save chunks and embeddings locally as JSON backup files."""
    print(f"\n[5/6] Saving JSON backups …")

    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"      ✓ Chunks saved → {CHUNKS_FILE}  ({os.path.getsize(CHUNKS_FILE)/1024:.1f} KB)")

    with open(EMBEDDINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(embeddings, f)
    print(f"      ✓ Embeddings saved → {EMBEDDINGS_FILE}  ({os.path.getsize(EMBEDDINGS_FILE)/1024/1024:.1f} MB)")


# ══════════════════════════════════════════════
# STEP 6 — Upload to Pinecone in batches
# ══════════════════════════════════════════════
def upload_to_pinecone(
    chunks:     list[dict],
    embeddings: list[list[float]],
    api_key:    str = PINECONE_API_KEY,
    index_name: str = INDEX_NAME,
    batch_size: int = BATCH_SIZE,
) -> None:
    """
    Create the Pinecone index (if it doesn't exist) and upsert all vectors
    in batches to stay within API limits.
    """
    print(f"\n[6/6] Uploading to Pinecone index '{index_name}' …")

    # ── Connect to Pinecone ───────────────────
    pc = Pinecone(api_key=api_key)

    # ── Create index if it doesn't exist ─────
    existing_indexes = [idx.name for idx in pc.list_indexes()]
    if index_name not in existing_indexes:
        print(f"      Creating new index '{index_name}'  (dim={DIMENSION}, metric=cosine) …")
        pc.create_index(
            name      = index_name,
            dimension = DIMENSION,
            metric    = "cosine",
            spec      = ServerlessSpec(cloud=CLOUD, region=REGION),
        )
        print(f"      ✓ Index created")
    else:
        print(f"      ✓ Index '{index_name}' already exists — reusing it")

    index = pc.Index(index_name)

    # ── Build vector records ──────────────────
    vectors = [
        {
            "id":     chunk["id"],
            "values": embedding,
            "metadata": {
                "text":         chunk["text"],
                "source_index": chunk["source_index"],
                "chunk_part":   chunk["chunk_part"],
            },
        }
        for chunk, embedding in zip(chunks, embeddings)
    ]

    # ── Upsert in batches ─────────────────────
    total_batches = math.ceil(len(vectors) / batch_size)
    print(f"      Uploading {len(vectors):,} vectors in {total_batches} batches …")

    for i in range(0, len(vectors), batch_size):
        batch     = vectors[i : i + batch_size]
        batch_num = i // batch_size + 1
        index.upsert(vectors=batch)
        print(f"      Batch {batch_num}/{total_batches} uploaded  ({len(batch)} vectors)", end="\r")

    print(f"\n      ✓ All {len(vectors):,} vectors uploaded to Pinecone!")

    # ── Final stats ───────────────────────────
    stats = index.describe_index_stats()
    print(f"      Index stats: {stats.total_vector_count:,} total vectors in index")


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════
def main():
    print("=" * 60)
    print("  Pinecone RAG Pipeline — Database.py")
    print("=" * 60)

    # Guard: remind user to configure the script
    if FILE_PATH == "YOUR_FILE_PATH_HERE":
        raise ValueError(
            "\n⚠️  Please open Database.py and set FILE_PATH, "
            "PINECONE_API_KEY, and INDEX_NAME at the top of the file."
        )

    # Run all steps in order
    df         = load_dataset(FILE_PATH)
    texts      = rows_to_text(df)
    chunks     = split_into_chunks(texts, chunk_size=CHUNK_SIZE)
    embeddings = generate_embeddings(chunks, model_name=EMBEDDING_MODEL)
    save_to_json(chunks, embeddings)
    upload_to_pinecone(chunks, embeddings)

    print("\n" + "=" * 60)
    print("  ✅  Pipeline complete! Your Pinecone index is ready.")
    print("      You can now query it from your RAG chatbot.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
