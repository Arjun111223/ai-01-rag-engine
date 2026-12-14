"""Demo driver for the RAG engine."""
from corpus import DOCS, EVAL_CASES
from rag_engine import RAGEngine, evaluate


def main() -> None:
    engine = RAGEngine()
    for doc_id, text in DOCS.items():
        engine.add_document(doc_id, text)
    engine.build()
    print(f"Indexed {len(DOCS)} documents -> {len(engine.chunks)} chunks\n")

    for q in ["How does hybrid search combine retrievers?",
              "What is indirect prompt injection?",
              "What is the difference between data drift and concept drift?"]:
        res = engine.generate(q)
        print("Q:", q)
        print("A:", res.answer)
        print(f"   faithfulness={res.faithfulness:.2f} "
              f"dropped_unsupported={res.dropped_unsupported}")
        for rc in res.contexts:
            print(f"   [{rc.citation}] {rc.chunk.doc_id} (score={rc.score:.3f})")
        print()

    print("Retrieval evaluation over golden set:")
    for k, v in evaluate(engine, EVAL_CASES).items():
        print(f"  {k:20s} {v}")


if __name__ == "__main__":
    main()
