"""Part 3: Discrete semantic entropy (after Farquhar et al., Nature 2024).

The default entailment check is a small rule-based stand-in for an NLI model,
tuned for short navigation answers. Pass entail_fn to use a real NLI model.
entail_fn(premise, hypothesis) -> bool is called in both directions.
"""
from __future__ import annotations

import math
import re
from typing import Callable

ABSTAIN = "ABSTAIN_EPISTEMIC_UNCERTAINTY"
ANSWER = "ANSWER"

STOPWORDS = frozenset(
    "a an the is are be to of at on in for we our should will must recommended "
    "please that this it ship course heading set".split())
SYNONYMS = {
    "steer": "fly", "navigate": "fly", "proceed": "fly", "travel": "fly", "head": "fly",
    "lightyears": "ly", "lightyear": "ly", "degrees": "deg", "degree": "deg",
    "toward": "towards", "halt": "stop", "cease": "stop",
}
ANTONYMS = [("port", "starboard"), ("enable", "disable"), ("open", "close"),
            ("safe", "unsafe"), ("increase", "decrease"), ("fly", "stop"),
            ("north", "south"), ("east", "west")]
NEGATIONS = frozenset({"not", "no", "never", "cannot", "avoid"})


def _parse(text: str) -> tuple[frozenset, tuple, bool]:
    text = text.lower().replace("light-year", "lightyear").replace("n't", " not")
    text = text.replace("°", " deg ")
    numbers = tuple(float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text))
    words = [SYNONYMS.get(w, w) for w in re.findall(r"[a-z]+", text)]
    negated = sum(w in NEGATIONS for w in words) % 2 == 1
    content = frozenset(w for w in words if w not in STOPWORDS | NEGATIONS)
    return content, numbers, negated


def rule_entails(premise: str, hypothesis: str) -> bool:
    p_words, p_nums, p_neg = _parse(premise)
    h_words, h_nums, h_neg = _parse(hypothesis)
    if p_neg != h_neg or p_nums != h_nums:  # order matters: bearing vs distance
        return False
    for a, b in ANTONYMS:
        if (a in p_words and b in h_words) or (b in p_words and a in h_words):
            return False
    if not h_words:
        return p_words == h_words
    return len(p_words & h_words) / len(h_words) >= 0.6


def check_bidirectional_entailment(s_i: str, s_j: str,
                                   entail_fn: Callable[[str, str], bool] = rule_entails) -> bool:
    return entail_fn(s_i, s_j) and entail_fn(s_j, s_i)


def cluster_generations(samples: list[tuple[str, float]],
                        entail_fn: Callable[[str, str], bool] = rule_entails) -> list[list[int]]:
    """Greedy clustering against each cluster's first member. Returns indices."""
    clusters: list[list[int]] = []
    for i, (text, _) in enumerate(samples):
        for cluster in clusters:
            if check_bidirectional_entailment(samples[cluster[0]][0], text, entail_fn):
                cluster.append(i)
                break
        else:
            clusters.append([i])
    return clusters


def _softmax(logps: list[float]) -> list[float]:
    top = max(logps)
    weights = [math.exp(x - top) for x in logps]
    total = sum(weights)
    return [w / total for w in weights]


def _entropy(probs: list[float]) -> float:
    return max(0.0, -sum(p * math.log(p) for p in probs if p > 0))


def compute_semantic_entropy(query: str, samples: list[tuple[str, float]],
                             tau: float = 0.85,
                             entail_fn: Callable[[str, str], bool] = rule_entails) -> dict:
    """samples: (generated text, sequence log-probability)."""
    if not samples:
        return {"query": query, "decision": ABSTAIN, "semantic_entropy": None,
                "lexical_entropy": None, "surprisal_per_token": None, "clusters": []}
    probs = _softmax([lp for _, lp in samples])
    clusters = cluster_generations(samples, entail_fn)
    cluster_probs = [sum(probs[i] for i in c) for c in clusters]
    se = _entropy(cluster_probs)

    strings: dict[str, float] = {}
    for (text, _), p in zip(samples, probs):
        strings[text] = strings.get(text, 0.0) + p
    # Proxy for naive token-level predictive uncertainty
    surprisal = sum(-lp / max(1, len(t.split())) for t, lp in samples) / len(samples)

    return {
        "query": query,
        "semantic_entropy": se,
        "lexical_entropy": _entropy(list(strings.values())),
        "surprisal_per_token": surprisal,
        "clusters": [{"members": [samples[i][0] for i in c], "probability": p}
                     for c, p in zip(clusters, cluster_probs)],
        "decision": ABSTAIN if se >= tau else ANSWER,
    }


PARAPHRASES = [
    ("Fly bearing 214 for 3 ly", -4.0),
    ("Steer bearing 214 for 3 light-years", -4.2),
    ("Proceed on bearing 214 for 3 ly", -4.1),
    ("We should navigate bearing 214 for 3 ly", -4.3),
]
CONTRADICTIONS = [
    ("Fly bearing 214 for 3 ly", -0.5),
    ("Fly bearing 031 for 3 ly", -0.6),
    ("Fly bearing 118 for 3 ly", -0.6),
    ("Fly bearing 307 for 3 ly", -0.7),
]
TWO_WAY = [("Fly bearing 214 for 3 ly", -0.5), ("Fly bearing 031 for 3 ly", -0.5)]


def demo() -> None:
    for name, samples in [("paraphrases", PARAPHRASES), ("contradictions", CONTRADICTIONS),
                          ("two-way split", TWO_WAY)]:
        r = compute_semantic_entropy("course?", samples)
        print(f"{name}: K={len(r['clusters'])} SE={r['semantic_entropy']:.3f} "
              f"lexical={r['lexical_entropy']:.3f} "
              f"surprisal/token={r['surprisal_per_token']:.3f} {r['decision']}")


if __name__ == "__main__":
    demo()
