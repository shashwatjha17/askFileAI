import re


class ReRanker:
    """LLM-based semantic re-ranking"""

    _SCORE_RE = re.compile(r"[01](?:\.\d+)?|\.\d+")

    def __init__(self, llm_client):
        self.llm = llm_client

    def _parse_score(self, raw: str) -> float:
        """Pull the first 0-1 number out of the model's reply."""
        match = self._SCORE_RE.search(raw or "")
        if not match:
            return 0.0
        return max(0.0, min(1.0, float(match.group())))

    def rerank(self, question: str, retrieved_docs: list, top_k: int = 3):
        scored_docs = []

        for doc in retrieved_docs:
            text = doc["text"][:500]  # limit length for efficiency

            prompt = (
                f"Question: {question}\n"
                f"Content: {text}\n\n"
                "Rate how relevant this content is to the question on a scale from 0 to 1. "
                "Only output the number."
            )

            try:
                score = self._parse_score(self.llm.generate(prompt))
            except Exception:
                score = 0.0

            doc["rerank_score"] = score
            scored_docs.append(doc)

        # Sort by score descending; ties keep vector-search order (sort is stable)
        scored_docs.sort(key=lambda x: x["rerank_score"], reverse=True)

        return scored_docs[:top_k]
