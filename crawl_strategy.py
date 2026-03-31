import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Set, Optional
import heapq


# ─────────────────────────────────────────────────────────────────────────────
# Data Structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(order=True)
class CrawlCandidate:
    """A URL queued for crawling with its priority score."""
    priority: float          # higher = more important (negated for min-heap)
    url: str = field(compare=False)
    pagerank: float = field(compare=False)
    quality_score: float = field(compare=False)
    crawl_allowed: bool = field(compare=False)


# ─────────────────────────────────────────────────────────────────────────────
# Robots.txt Heuristic
# ─────────────────────────────────────────────────────────────────────────────

BLOCKED_PATTERNS = ["/private/", "/admin/", "/login", "/logout",
                    "/cart", "/checkout", "/account", "?session=",
                    "?token=", ".pdf", ".zip", ".exe"]

def heuristic_crawl_allowed(url: str) -> bool:
    """
    Simple heuristic approximating robots.txt / crawl-permission checks.
    Returns True if the URL is likely crawlable by an AI bot.
    In a real system this would parse the actual robots.txt.
    """
    url_lower = url.lower()
    for pattern in BLOCKED_PATTERNS:
        if pattern in url_lower:
            return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Content-Quality Signal
# ─────────────────────────────────────────────────────────────────────────────

QUALITY_DOMAINS = {
    "arxiv.org": 0.95, "wikipedia.org": 0.90, "scholar.google.com": 0.92,
    "github.com": 0.85, "nature.com": 0.93, "sciencedirect.com": 0.88,
    "pubmed.ncbi.nlm.nih.gov": 0.91, "mit.edu": 0.87, "stanford.edu": 0.88,
    "acm.org": 0.86, "ieee.org": 0.87,
}
DEFAULT_QUALITY = 0.50

def estimate_content_quality(url: str) -> float:
    """
    Estimate content quality for AI training purposes based on domain signals.
    Returns a score in [0, 1].
    """
    for domain, score in QUALITY_DOMAINS.items():
        if domain in url:
            return score
    # Prefer HTTPS
    score = DEFAULT_QUALITY
    if url.startswith("https://"):
        score += 0.05
    # Penalise very short paths (likely homepages with less dense content)
    path = url.split("//", 1)[-1]
    if path.count("/") <= 1:
        score -= 0.05
    return max(0.0, min(1.0, score))


# ─────────────────────────────────────────────────────────────────────────────
# Core Crawl Prioritisation
# ─────────────────────────────────────────────────────────────────────────────

def build_crawl_priority_queue(
    url_graph: Dict[str, List[str]],
    pagerank_scores: Dict[str, float],
    alpha: float = 0.7,
    beta: float = 0.3,
) -> List[CrawlCandidate]:
    """
    Score every URL in the graph and return candidates sorted by priority.

    Priority formula:
        score = alpha * normalised_pagerank + beta * quality_signal

    Parameters
    ----------
    url_graph      : {url -> [outlink_url, ...]}
    pagerank_scores: {url -> pagerank_value}
    alpha          : weight for PageRank authority
    beta           : weight for quality heuristic
    """
    if not pagerank_scores:
        return []

    pr_min = min(pagerank_scores.values())
    pr_max = max(pagerank_scores.values())
    pr_range = pr_max - pr_min if pr_max > pr_min else 1.0

    candidates = []
    for url in url_graph:
        pr_raw = pagerank_scores.get(url, 0.0)
        pr_norm = (pr_raw - pr_min) / pr_range          # [0, 1]
        quality = estimate_content_quality(url)
        allowed = heuristic_crawl_allowed(url)

        score = alpha * pr_norm + beta * quality
        if not allowed:
            score *= 0.0   # hard-block disallowed pages

        candidates.append(CrawlCandidate(
            priority=-score,          # negate for min-heap semantics
            url=url,
            pagerank=pr_raw,
            quality_score=quality,
            crawl_allowed=allowed,
        ))

    candidates.sort()    # ascending priority (most negative = highest rank)
    return candidates


def top_k_crawl_targets(
    url_graph: Dict[str, List[str]],
    pagerank_scores: Dict[str, float],
    k: int = 10,
    alpha: float = 0.7,
    beta: float = 0.3,
    allowed_only: bool = True,
) -> List[CrawlCandidate]:
    """
    Return the top-k URLs to crawl, optionally filtering out disallowed pages.
    """
    candidates = build_crawl_priority_queue(url_graph, pagerank_scores, alpha, beta)
    if allowed_only:
        candidates = [c for c in candidates if c.crawl_allowed]
    return candidates[:k]


# ─────────────────────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────────────────────

DEMO_GRAPH = {
    "https://arxiv.org/abs/2301.00000":        ["https://wikipedia.org/Transformer"],
    "https://wikipedia.org/Transformer":       ["https://arxiv.org/abs/2301.00000",
                                                "https://github.com/huggingface/transformers"],
    "https://github.com/huggingface/transformers": ["https://arxiv.org/abs/2301.00000"],
    "https://example.com/login":               ["https://example.com/private/dashboard"],
    "https://example.com/private/dashboard":   [],
    "https://nature.com/articles/ai-review":   ["https://pubmed.ncbi.nlm.nih.gov/12345"],
    "https://pubmed.ncbi.nlm.nih.gov/12345":   ["https://nature.com/articles/ai-review"],
    "https://spam-site.net/buy-now":           ["https://spam-site.net/buy-now"],
    "https://mit.edu/research/nlp":            ["https://arxiv.org/abs/2301.00000",
                                                "https://github.com/huggingface/transformers"],
    "https://stanford.edu/cs224n":             ["https://arxiv.org/abs/2301.00000",
                                                "https://mit.edu/research/nlp"],
}

DEMO_PR = {
    "https://arxiv.org/abs/2301.00000":            0.185,
    "https://wikipedia.org/Transformer":           0.162,
    "https://github.com/huggingface/transformers": 0.143,
    "https://example.com/login":                   0.031,
    "https://example.com/private/dashboard":       0.012,
    "https://nature.com/articles/ai-review":       0.118,
    "https://pubmed.ncbi.nlm.nih.gov/12345":       0.099,
    "https://spam-site.net/buy-now":               0.008,
    "https://mit.edu/research/nlp":                0.127,
    "https://stanford.edu/cs224n":                 0.115,
}


if __name__ == "__main__":
    print("=" * 70)
    print("AI WEB CRAWLING PRIORITY STRATEGY (GPTBot-style)")
    print("=" * 70)

    top = top_k_crawl_targets(DEMO_GRAPH, DEMO_PR, k=10, allowed_only=False)

    header = f"{'Rank':<5} {'PageRank':>10} {'Quality':>8} {'Allowed':>8}  URL"
    print(header)
    print("-" * 80)
    for i, c in enumerate(top, 1):
        allowed_str = "YES" if c.crawl_allowed else "NO"
        print(f"{i:<5} {c.pagerank:>10.4f} {c.quality_score:>8.3f} "
              f"{allowed_str:>8}  {c.url}")

    print("\n--- Top 5 allowed-only targets ---")
    allowed_top = top_k_crawl_targets(DEMO_GRAPH, DEMO_PR, k=5, allowed_only=True)
    for i, c in enumerate(allowed_top, 1):
        print(f"  {i}. {c.url}  (PR={c.pagerank:.4f}, Q={c.quality_score:.3f})")
