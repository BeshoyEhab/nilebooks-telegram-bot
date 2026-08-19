"""
BM25 lexical retrieval over structured store data (catalog + policies).

This avoids sentence-transformers entirely — rank_bm25 is a tiny pure-Python
package (no model weights to download), and BM25 is a real, well-established
retrieval algorithm (it's what Elasticsearch uses by default), not a toy
keyword-matcher. It works offline the moment `pip install` finishes.

Each catalog entry is expanded into a formatted response string, so the bot
answers with real store data (price, stock, specs) rather than a canned line.
"""

import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

# Common English stopwords + generic store-chat filler words. Filtering these
# out is what actually makes BM25 usable here — without it, words like "do",
# "have", "your", "is" dominate the score and drown out the real signal
# (e.g. a book title or product name).
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "have", "how", "i", "if", "in", "is", "it", "me", "my",
    "of", "on", "or", "our", "please", "than", "that", "the", "there",
    "this", "to", "was", "we", "what", "when", "where", "which", "who",
    "will", "with", "you", "your", "yours",
}


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in _STOPWORDS]


class StoreRetriever:
    """
    Generic retriever over a list of catalog items + a list of FAQ/policy items.
    Call with your own `format_catalog_item` function to control how a catalog
    row becomes a natural-language response.
    """

    def __init__(
        self,
        catalog_path: str,
        policies_path: str,
        format_catalog_item,
        score_threshold: float = 2.0,
    ):
        self.score_threshold = score_threshold
        self.entries: list[dict] = []  # each: {"search_text", "response_text", "kind"}

        with open(catalog_path, "r", encoding="utf-8") as f:
            catalog = json.load(f)
        for item in catalog:
            # Include field *names* (price, stock, format, etc.), not just values —
            # otherwise a query like "is it in stock" has nothing to match against,
            # since the word "stock" never appears, only the number.
            search_text = " ".join(f"{k.replace('_', ' ')} {v}" for k, v in item.items())
            self.entries.append({
                "search_text": search_text,
                "response_text": format_catalog_item(item),
                "kind": "catalog",
                "raw": item,
            })

        with open(policies_path, "r", encoding="utf-8") as f:
            policies = json.load(f)
        for item in policies:
            self.entries.append({
                "search_text": f"{item['question']} {item['answer']}",
                "response_text": item["answer"],
                "kind": "policy",
                "raw": item,
            })

        tokenized_corpus = [_tokenize(e["search_text"]) for e in self.entries]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        tokenized_query = _tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results = []
        for idx in ranked:
            results.append({
                "response_text": self.entries[idx]["response_text"],
                "kind": self.entries[idx]["kind"],
                "score": float(scores[idx]),
            })
        return results

    def has_confident_match(self, results: list[dict]) -> bool:
        return bool(results) and results[0]["score"] >= self.score_threshold

    def build_context(self, results: list[dict]) -> str:
        return "\n\n".join(r["response_text"] for r in results)
