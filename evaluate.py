"""Evaluate the Arabic Text-to-SQL RAG pipeline.

For each sampled example, the Arabic question is sent through the full pipeline
(retrieval + Gemini). The example itself, and any entry with the same question
text, is excluded from retrieval so the model can never just copy the answer.

Metrics:
  * Exact match (EM): normalized generated SQL == gold SQL (see sql_eval.normalize_sql)
  * Execution accuracy (EX): both queries return the same rows. This needs the
    Spider SQLite databases (pass --spider-db-dir path/to/spider/database).
  * Gold SQL in context: how often the exact gold SQL appeared among the retrieved
    examples (Spider often has several paraphrases of the same question).

Usage:
  python evaluate.py --limit 100
  python evaluate.py --limit 200 --spider-db-dir spider/database --delay 4
"""
import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv  # type: ignore

from rag_system import RAGSystem
from sql_eval import execution_match, exact_match, normalize_sql


def generate_with_retry(llm, question, retrieved, retries=5):
    delay = 5.0
    for attempt in range(retries):
        try:
            return llm.generate_response(question, retrieved, language="arabic")
        except Exception as e:  # rate limits / transient API errors
            if attempt == retries - 1:
                raise
            print(f"  API error ({e.__class__.__name__}: {str(e)[:80]}), retrying in {delay:.0f}s")
            time.sleep(delay)
            delay *= 2


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/AR_spider.jsonl")
    parser.add_argument("--limit", type=int, default=100, help="Number of examples to evaluate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--delay", type=float, default=0.0,
                        help="Seconds to wait between API calls (use ~4-6 on the free tier)")
    parser.add_argument("--spider-db-dir", default=None,
                        help="Spider 'database' folder (contains <db_id>/<db_id>.sqlite)")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY is not set (see .env.example)")

    rag = RAGSystem(gemini_api_key=api_key)
    rag.build_index(args.data)
    chunks = rag.vector_db.chunks

    # Every index sharing an example's Arabic or English question is excluded from its retrieval
    same_question = defaultdict(set)
    for i, c in enumerate(chunks):
        same_question[("ar", c.get("arabic", "").strip())].add(i)
        same_question[("en", c.get("question", "").strip())].add(i)

    sample = random.Random(args.seed).sample(range(len(chunks)), min(args.limit, len(chunks)))
    out_dir = Path(args.output)
    out_dir.mkdir(exist_ok=True)
    records = []

    for n, idx in enumerate(sample, 1):
        ex = chunks[idx]
        question, gold = ex["arabic"], ex["query"]
        exclude = same_question[("ar", question.strip())] | same_question[("en", ex.get("question", "").strip())]

        retrieved = rag.vector_db.search(question, top_k=args.top_k, exclude_indices=exclude)
        try:
            pred = generate_with_retry(rag.llm, question, retrieved)
        except Exception as e:
            pred, error = "", str(e)
        else:
            error = None

        record = {
            "index": idx, "db_id": ex.get("db_id"), "question": question,
            "gold": gold, "pred": pred, "error": error,
            "exact_match": exact_match(pred, gold) if pred else False,
            "gold_in_context": any(normalize_sql(r["chunk"].get("query", "")) == normalize_sql(gold)
                                   for r in retrieved),
            "execution_match": None,
        }
        if args.spider_db_dir and pred:
            db_path = Path(args.spider_db_dir) / ex["db_id"] / f"{ex['db_id']}.sqlite"
            if db_path.exists():
                record["execution_match"] = execution_match(pred, gold, str(db_path))
        records.append(record)

        em = sum(r["exact_match"] for r in records) / len(records)
        print(f"[{n}/{len(sample)}] EM so far: {em:.3f}  {'OK ' if record['exact_match'] else 'MISS'} {ex.get('db_id')}")
        if args.delay:
            time.sleep(args.delay)

    total = len(records)
    executed = [r for r in records if r["execution_match"] is not None]
    summary = {
        "examples": total,
        "model": rag.llm.model_name,
        "top_k": args.top_k,
        "seed": args.seed,
        "exact_match": sum(r["exact_match"] for r in records) / total,
        "execution_accuracy": (sum(r["execution_match"] for r in executed) / len(executed)) if executed else None,
        "execution_evaluated": len(executed),
        "gold_sql_in_context": sum(r["gold_in_context"] for r in records) / total,
        "errors": sum(1 for r in records if r["error"]),
    }

    with open(out_dir / "eval_predictions.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + json.dumps(summary, indent=2))
    print(f"Per-example results: {out_dir / 'eval_predictions.jsonl'}")


if __name__ == "__main__":
    main()
