"""
Chatbot.py
----------
RAG Query Engine — Python Chatbot
Powered by Pinecone (vector search) + Groq (free, ultra-fast LLM)

How it works:
  1. Takes the user's question
  2. Converts it to an embedding using the same model used in Database.py
  3. Searches Pinecone for the most relevant chunks
  4. Sends the question + retrieved chunks to Groq LLM
  5. Returns a clean, accurate answer

Requirements:
    pip install pinecone sentence-transformers groq python-dotenv
"""

import os
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from groq import Groq

# ── Load API keys from .env file ──────────────────────────────────────────────
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "").strip()
GROQ_API_KEY     = os.getenv("GROQ_API_KEY", "").strip()
INDEX_NAME       = os.getenv("PINECONE_INDEX_NAME", "python-chatbot").strip()

if not PINECONE_API_KEY or not GROQ_API_KEY:
    raise ValueError(
        "Missing required API keys. Please set PINECONE_API_KEY and GROQ_API_KEY in your .env file."
    )

# ── Settings ──────────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"        # Must match the model used in Database.py
GROQ_MODEL      = "llama-3.1-8b-instant"    # Free Groq model — 14,400 req/day
TOP_K           = 5                          # Number of Pinecone results to retrieve
MAX_TOKENS      = 1024                       # Max tokens in the response

# ── System prompt — defines the chatbot personality ───────────────────────────
SYSTEM_PROMPT = """You are a friendly and expert Python programming tutor.
Your job is to answer questions about Python clearly and accurately.

Rules:
- Use the provided context to answer the question
- If the context contains the answer, use it directly
- If the context is not enough, use your own Python knowledge to help
- Keep answers clear, beginner-friendly, and include code examples when helpful
- Format code blocks properly using Python syntax
- Do not answer questions unrelated to Python programming
- If asked something unrelated to Python, politely redirect the user back to Python topics
"""


# ══════════════════════════════════════════════════════════════════════════════
# Initialize connections (runs once when the module loads)
# ══════════════════════════════════════════════════════════════════════════════
def _init_clients():
    """Initialize Pinecone, embedding model, and Groq client."""

    # ── Pinecone ──────────────────────────────
    pc    = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(INDEX_NAME)

    # ── Embedding model ───────────────────────
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    # ── Groq client ───────────────────────────
    groq_client = Groq(api_key=GROQ_API_KEY)

    return index, embedder, groq_client


# Load once at module level so they are reused across all calls
print("🔄 Loading models and connecting to services...")
_index, _embedder, _groq_client = _init_clients()
print("✅ Ready!\n")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Embed the user's question
# ══════════════════════════════════════════════════════════════════════════════
def embed_question(question: str) -> list[float]:
    """Convert the user's question into a vector embedding."""
    embedding = _embedder.encode(question, convert_to_numpy=True)
    return embedding.tolist()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Search Pinecone for relevant chunks
# ══════════════════════════════════════════════════════════════════════════════
def search_pinecone(question_embedding: list[float], top_k: int = TOP_K) -> list[str]:
    """
    Query Pinecone with the question embedding and return
    the top_k most relevant text chunks.
    """
    results = _index.query(
        vector           = question_embedding,
        top_k            = top_k,
        include_metadata = True,
    )

    chunks = []
    for match in results["matches"]:
        text = match.get("metadata", {}).get("text", "")
        if text:
            chunks.append(text)

    return chunks


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Build prompt with retrieved context
# ══════════════════════════════════════════════════════════════════════════════
def build_prompt(question: str, chunks: list[str]) -> str:
    """
    Combine the retrieved chunks and the user's question
    into a single prompt for Groq.
    """
    if chunks:
        context = "\n\n---\n\n".join(chunks)
        prompt  = f"""Use the following context to answer the question about Python.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""
    else:
        # No relevant chunks — let Groq answer from its own knowledge
        prompt = f"""No specific context was found in the knowledge base.
Please answer the following Python question using your own knowledge.

QUESTION:
{question}

ANSWER:"""

    return prompt


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Generate answer using Groq
# ══════════════════════════════════════════════════════════════════════════════
def generate_answer(prompt: str) -> str:
    """Send the prompt to Groq and return the generated answer."""
    response = _groq_client.chat.completions.create(
        model      = GROQ_MODEL,
        max_tokens = MAX_TOKENS,
        temperature = 0.3,      # Lower = more factual answers
        messages   = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
    )
    return response.choices[0].message.content.strip()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN FUNCTION — Ask a question and get an answer
# ══════════════════════════════════════════════════════════════════════════════
def ask(question: str) -> str:
    """
    Full RAG pipeline:
      question → embed → search Pinecone → build prompt → Groq → answer

    Usage:
        from Chatbot import ask
        answer = ask("What is a list in Python?")
        print(answer)
    """
    # Step 1: Embed the question
    question_embedding = embed_question(question)

    # Step 2: Search Pinecone for relevant chunks
    relevant_chunks = search_pinecone(question_embedding)

    # Step 3: Build the prompt with context
    prompt = build_prompt(question, relevant_chunks)

    # Step 4: Generate the answer with Groq
    answer = generate_answer(prompt)

    return answer


# ══════════════════════════════════════════════════════════════════════════════
# Quick test — run this file directly to test in the terminal
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  Python RAG Chatbot — Terminal Test Mode")
    print("  Type 'quit' or 'exit' to stop")
    print("=" * 60 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ("quit", "exit", "q"):
                print("Goodbye! 👋")
                break

            print("\n🤔 Thinking...\n")
            response = ask(user_input)
            print(f"Bot: {response}\n")
            print("-" * 60 + "\n")

        except KeyboardInterrupt:
            print("\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"❌ Error: {e}\n")