#!/usr/bin/env python3
"""Prepare article-disjoint question sets from a local official SQuAD 1.1 JSON."""
import argparse
import hashlib
import json
import random
from pathlib import Path


def prepare(source, output, dev_n=100, eval_n=500, seed=451):
    raw = source.read_bytes()
    articles = json.loads(raw)["data"]
    titles = sorted({a["title"] for a in articles})
    rng = random.Random(seed)
    rng.shuffle(titles)
    dev_titles = set(titles[:max(1, len(titles) // 5)])
    corpus, pools = {}, {"dev": [], "eval": []}
    for article in articles:
        split = "dev" if article["title"] in dev_titles else "eval"
        for i, paragraph in enumerate(article["paragraphs"]):
            doc_id = hashlib.sha256(f"{article['title']}:{i}".encode()).hexdigest()[:16]
            corpus[doc_id] = dict(id=doc_id, title=article["title"], text=paragraph["context"])
            for qa in paragraph["qas"]:
                if qa.get("answers"):
                    pools[split].append(dict(id=qa["id"], question=qa["question"],
                                             evidence_id=doc_id, title=article["title"],
                                             answers=[a["text"] for a in qa["answers"]]))
    selected = {"dev": rng.sample(pools["dev"], dev_n),
                "eval": rng.sample(pools["eval"], eval_n)}
    assert not ({x["title"] for x in selected["dev"]} & {x["title"] for x in selected["eval"]})
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in {"corpus": list(corpus.values()), **selected}.items():
        (output / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest = dict(source_sha256=hashlib.sha256(raw).hexdigest(), seed=seed,
                    dev_questions=dev_n, eval_questions=eval_n, passages=len(corpus),
                    corpus="all input paragraphs, including distractors; no answer-based filtering",
                    dev_articles=sorted({x["title"] for x in selected["dev"]}),
                    eval_articles=sorted({x["title"] for x in selected["eval"]}))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if not k.endswith("articles")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dev-n", type=int, default=100)
    parser.add_argument("--eval-n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=451)
    args = parser.parse_args()
    prepare(args.source, args.output, args.dev_n, args.eval_n, args.seed)
