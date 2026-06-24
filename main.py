from __future__ import annotations

import argparse
import logging
import sys

from src.chunking import CHUNK_SIZE, OVERLAP, chunk_documents
from src.generator import Generator
from src.heuristics import best_overlap
from src.loader import load_documents
from src.models import RetrievalQuality
from src.pipeline import RAGPipeline
from src.retriever import Retriever
from src.weaviate_store import WeaviateStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

KNOWLEDGE_BASE_DIR = "knowledge_base"

DEMO_QUERIES = [
    "How to dress for winter running?",
    "What shoes to use for running on snow?",
    "What to do if your hands get cold on a run?",
    "How to recover after a winter run?",
    "What mistakes do beginner runners make in winter?",
]

BAD_QUERIES = [
    "How to cook borscht?",
    "How to configure Docker Compose for PostgreSQL?",
    "Which skis are best for freeride?",
    "How to learn Japanese?",
    "How to invest in cryptocurrency?",
]

QUALITY_ICONS = {
    RetrievalQuality.GOOD: "🟢",
    RetrievalQuality.WEAK: "🟡",
    RetrievalQuality.EMPTY: "🔴",
}


# ── demo ──────────────────────────────────────────────────────


def cmd_demo() -> None:
    """Full pipeline: load → chunk → Weaviate → retrieval → RAG → quality check."""
    try:
        documents = load_documents(KNOWLEDGE_BASE_DIR)
    except (FileNotFoundError, RuntimeError) as exc:
        logger.error("%s", exc)
        sys.exit(1)

    print()
    print(f"{'#':<3} {'Filename':<28} {'Title':<40} {'Chars':>6}")
    print("-" * 80)

    for i, doc in enumerate(documents, start=1):
        preview = doc.cleaned_text[:80].replace("\n", " ")
        print(
            f"{i:<3} {doc.filename:<28} {doc.title:<40} {doc.char_count:>6}"
        )
        print(f"    └─ preview: {preview}...")

    print("-" * 80)
    print(f"Total documents: {len(documents)}")
    print(
        f"Total size: {sum(d.char_count for d in documents)} characters"
    )

    # ── Chunking ──────────────────────────────────────────────
    print(f"\n{'=' * 80}")
    print(
        f"Chunking: chunk_size={CHUNK_SIZE} characters, "
        f"overlap={OVERLAP}"
    )
    print(f"{'=' * 80}\n")

    chunks = chunk_documents(documents)

    print(f"{'#':<4} {'Chunk ID':<22} {'Source':<26} {'Chars':>6}")
    print("-" * 80)

    for i, chunk in enumerate(chunks, start=1):
        print(
            f"{i:<4} {chunk.chunk_id:<22} {chunk.source_name:<26} "
            f"{chunk.char_count:>6}"
        )

    print("-" * 80)
    print(f"Total chunks: {len(chunks)}")
    avg_chars = sum(c.char_count for c in chunks) / len(chunks) if chunks else 0
    print(f"Average chunk size: {avg_chars:.0f} characters")

    print(f"\n{'=' * 80}")
    print("Sample chunks (first 3)")
    print(f"{'=' * 80}")

    for chunk in chunks[:3]:
        print(f"\n--- {chunk.chunk_id} ---")
        print(f"document_id : {chunk.document_id}")
        print(f"source_name : {chunk.source_name}")
        print(f"chars       : {chunk.char_count}")
        print(f"text        : {chunk.text[:200]}...")

    print(f"\n✅ Chunking complete.\n")

    # ── Weaviate: upload chunks ───────────────────────────────
    print(f"{'=' * 80}")
    print("Weaviate: uploading chunks to vector DB")
    print(f"{'=' * 80}\n")

    try:
        with WeaviateStore() as store:
            store.clear_collection()
            store.create_schema()
            store.store_chunks(chunks)

            count = store.count_objects()
            print(f"\nObjects in Weaviate: {count}")

            samples = store.get_sample_objects(limit=3)
            print(f"\nSample objects from Weaviate:")
            for obj in samples:
                print(f"  └─ chunk_id   : {obj.get('chunk_id', 'N/A')}")
                print(f"     document_id: {obj.get('document_id', 'N/A')}")
                print(f"     source_name: {obj.get('source_name', 'N/A')}")
                print(f"     text       : {obj.get('text', '')[:100]}...")
                print()

            if count == len(chunks):
                print(f"✅ All {count} chunks uploaded to Weaviate. Ready for retrieval.\n")
            else:
                print(f"⚠️  Expected {len(chunks)} chunks, found {count}. Check logs.\n")

            _run_retrieval_demo(store, DEMO_QUERIES)
            _run_rag_demo(store, DEMO_QUERIES)
            _run_quality_demo(store, DEMO_QUERIES, BAD_QUERIES)
    except Exception as exc:
        logger.error("Weaviate error: %s", exc)
        print(f"\n❌ Weaviate unavailable. Run: docker compose up -d")
        sys.exit(1)


def _run_retrieval_demo(store: WeaviateStore, queries: list[str]) -> None:
    print(f"{'=' * 80}")
    print("Retrieval: test queries (semantic vs hybrid)")
    print(f"{'=' * 80}\n")

    retriever = Retriever(store, top_k=5)

    for qi, query in enumerate(queries, start=1):
        print(f"\n{'─' * 80}")
        print(f"Q{qi}: {query}")
        print(f"{'─' * 80}")

        sem_results = retriever.search_semantic(query)
        print(f"\n  Semantic (nearText):")
        print(f"  {'#':<4} {'Score':>6} {'Dist':>6} {'Source':<26} {'Chunk ID':<22}")
        print(f"  {'-' * 70}")
        for i, r in enumerate(sem_results, start=1):
            print(f"  {i:<4} {r.score:>6.4f} {r.distance:>6.4f} {r.source_name:<26} {r.chunk_id:<22}")
            print(f"       └─ {r.text[:100].replace(chr(10), ' ')}...")

        hyb_results = retriever.search_hybrid(query)
        print(f"\n  Hybrid (alpha=0.5):")
        print(f"  {'#':<4} {'Score':>6} {'Dist':>6} {'Source':<26} {'Chunk ID':<22}")
        print(f"  {'-' * 70}")
        for i, r in enumerate(hyb_results, start=1):
            print(f"  {i:<4} {r.score:>6.4f} {r.distance:>6.4f} {r.source_name:<26} {r.chunk_id:<22}")
            print(f"       └─ {r.text[:100].replace(chr(10), ' ')}...")

    print(f"\n✅ Retrieval tested on {len(queries)} queries.\n")


def _run_rag_demo(store: WeaviateStore, queries: list[str]) -> None:
    print(f"{'=' * 80}")
    print("RAG Pipeline — answer generation")
    print(f"{'=' * 80}\n")

    retriever = Retriever(store, top_k=5)
    generator = Generator()
    pipeline = RAGPipeline(retriever, generator, mode="semantic")

    for qi, query in enumerate(queries, start=1):
        print(f"\n{'━' * 80}")
        print(f"Q{qi}: {query}")
        print(f"{'━' * 80}")

        print(f"\n  📌 Without retrieval (direct LLM query):")
        print(f"  {'─' * 76}")
        baseline_answer = pipeline.answer_without_retrieval(query)
        for line in baseline_answer.split("\n"):
            print(f"  {line}")
        print()

        rag_answer = pipeline.answer(query)

        print(f"\n  📎 With retrieval (RAG pipeline):")
        print(f"  {'─' * 76}")
        for line in rag_answer.answer.split("\n"):
            print(f"  {line}")

        if rag_answer.sources:
            print(f"\n  Sources:")
            for chunk in rag_answer.sources:
                print(
                    f"    - [{chunk.chunk_id}] {chunk.source_name} "
                    f"(score={chunk.score:.4f})"
                )
        else:
            print(f"\n  Sources: none (context not found)")

        print()

    print(f"✅ RAG pipeline tested on {len(queries)} queries.\n")


def _run_quality_demo(
    store: WeaviateStore,
    good_queries: list[str],
    bad_queries: list[str],
) -> None:
    print(f"{'=' * 80}")
    print("Retrieval quality and hallucination prevention")
    print(f"{'=' * 80}\n")

    retriever = Retriever(store, top_k=5)
    generator = Generator()
    pipeline = RAGPipeline(retriever, generator, mode="semantic")

    print(f"{'━' * 80}")
    print("Good queries (knowledge base should answer)")
    print(f"{'━' * 80}")

    for qi, query in enumerate(good_queries, start=1):
        rag_answer = pipeline.answer(query)
        icon = QUALITY_ICONS[rag_answer.quality]

        print(f"\n  {icon} G{qi}: {query}")
        print(f"     Quality: {rag_answer.quality.value}")
        print(f"     Chunks found: {len(rag_answer.all_chunks)} → "
              f"relevant: {len(rag_answer.sources)}")
        if rag_answer.all_chunks:
            best = min(rag_answer.all_chunks, key=lambda c: c.distance)
            worst = max(rag_answer.all_chunks, key=lambda c: c.distance)
            ov = best_overlap(query, rag_answer.all_chunks)
            print(f"     Distance: best={best.distance:.4f} worst={worst.distance:.4f}")
            print(f"     Keyword overlap: {ov:.2f}")
        print(f"     Answer: {rag_answer.answer[:200]}")
        if rag_answer.sources:
            print(f"     Sources:")
            for chunk in rag_answer.sources:
                print(f"       - [{chunk.chunk_id}] {chunk.source_name} "
                      f"(dist={chunk.distance:.4f})")

    print(f"\n{'━' * 80}")
    print("Bad queries (knowledge base should not answer)")
    print(f"{'━' * 80}")

    for qi, query in enumerate(bad_queries, start=1):
        rag_answer = pipeline.answer(query)
        icon = QUALITY_ICONS[rag_answer.quality]

        print(f"\n  {icon} B{qi}: {query}")
        print(f"     Quality: {rag_answer.quality.value}")
        print(f"     Chunks found: {len(rag_answer.all_chunks)} → "
              f"relevant: {len(rag_answer.sources)}")
        if rag_answer.all_chunks:
            best = min(rag_answer.all_chunks, key=lambda c: c.distance)
            ov = best_overlap(query, rag_answer.all_chunks)
            print(f"     Distance: best={best.distance:.4f}")
            print(f"     Keyword overlap: {ov:.2f}")
        print(f"     Answer: {rag_answer.answer[:200]}")

    print(f"\n{'━' * 80}")
    print("Retrieval quality summary")
    print(f"{'━' * 80}\n")

    all_test = good_queries + bad_queries
    good_count = 0
    empty_count = 0
    weak_count = 0

    for query in all_test:
        rag = pipeline.answer(query)
        if rag.quality == RetrievalQuality.GOOD:
            good_count += 1
        elif rag.quality == RetrievalQuality.WEAK:
            weak_count += 1
        else:
            empty_count += 1

    total = len(all_test)
    print(f"  Total queries: {total}")
    print(f"  🟢 GOOD  (overlap>=0.30): {good_count}")
    print(f"  🟡 WEAK  (overlap>=0.15): {weak_count}")
    print(f"  🔴 EMPTY (overlap<0.15):  {empty_count}")

    good_correct = sum(
        1 for q in good_queries
        if pipeline.answer(q).quality != RetrievalQuality.EMPTY
    )
    bad_correct = sum(
        1 for q in bad_queries
        if pipeline.answer(q).quality == RetrievalQuality.EMPTY
    )

    print(f"\n  Good queries — answered: {good_correct}/{len(good_queries)}")
    print(f"  Bad queries — rejected: {bad_correct}/{len(bad_queries)}")
    print(f"\n✅ Quality check complete.\n")


# ── ask ───────────────────────────────────────────────────────


def _print_answer(rag_answer) -> None:
    icon = QUALITY_ICONS[rag_answer.quality]
    print(f"\n  {icon} Quality: {rag_answer.quality.value}")
    print(f"  {'─' * 76}")
    for line in rag_answer.answer.split("\n"):
        print(f"  {line}")

    if rag_answer.sources:
        print(f"\n  Sources:")
        for chunk in rag_answer.sources:
            print(
                f"    - [{chunk.chunk_id}] {chunk.source_name} "
                f"(score={chunk.score:.4f}, dist={chunk.distance:.4f})"
            )
    else:
        print(f"\n  Sources: none (context not found)")
    print()


def _read_line() -> str:
    """Reads a line from stdin as UTF-8, avoiding macOS surrogateescape issues."""
    raw = sys.stdin.buffer.readline()
    return raw.decode("utf-8", errors="replace").strip()


def cmd_ask(query: str | None) -> None:
    """Asks the RAG system a question. Without an argument — interactive REPL."""
    try:
        with WeaviateStore() as store:
            retriever = Retriever(store, top_k=5)
            generator = Generator()
            pipeline = RAGPipeline(retriever, generator, mode="semantic")

            if query is not None:
                rag_answer = pipeline.answer(query)
                _print_answer(rag_answer)
                return

            print("RAG REPL — type questions, /quit to exit\n")
            while True:
                try:
                    user_input = _read_line()
                except (EOFError, KeyboardInterrupt):
                    print("\nBye!")
                    break

                if not user_input:
                    continue
                if user_input in ("/quit", "/exit", "/q"):
                    print("Bye!")
                    break

                rag_answer = pipeline.answer(user_input)
                _print_answer(rag_answer)
    except Exception as exc:
        logger.error("Error: %s", exc)
        print(f"\n❌ Weaviate unavailable. Run: docker compose up -d")
        sys.exit(1)


# ── serve ─────────────────────────────────────────────────────


def cmd_serve(host: str, port: int) -> None:
    """Starts the FastAPI server."""
    import uvicorn

    from src.api import create_app

    app = create_app()
    logger.info("Starting FastAPI on %s:%d", host, port)
    uvicorn.run(app, host=host, port=port)


# ── CLI ───────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG mini-product on Weaviate + Ollama",
    )
    sub = parser.add_subparsers(dest="command", help="Available commands")

    sub.add_parser("demo", help="Full pipeline: load → Weaviate → retrieval → RAG → quality")

    ask_parser = sub.add_parser("ask", help="Ask the RAG system a question")
    ask_parser.add_argument(
        "query",
        nargs="?",
        default=None,
        help="Question (without argument — interactive REPL)",
    )

    serve_parser = sub.add_parser("serve", help="Start the FastAPI server")
    serve_parser.add_argument("--host", default="0.0.0.0", help="Host (default 0.0.0.0)")
    serve_parser.add_argument("--port", type=int, default=8000, help="Port (default 8000)")

    args = parser.parse_args()

    if args.command == "demo":
        cmd_demo()
    elif args.command == "ask":
        cmd_ask(args.query)
    elif args.command == "serve":
        cmd_serve(args.host, args.port)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
