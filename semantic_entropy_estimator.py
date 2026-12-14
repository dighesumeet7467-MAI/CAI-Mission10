"""Bidirectional semantic clustering and discrete semantic entropy.

Supply an NLI callable for production use. The dependency-free fallback is
deliberately conservative and recognizes exact/canonical paraphrases and
obvious numeric/negation contradictions; it is a demo fallback, not a trained
natural-language-inference model.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence


EntailmentFunction = Callable[[str, str], Any]
_TOKEN_RE = re.compile(r"[a-z]+|\d+(?:\.\d+)?", re.I)
_NEGATIONS = {"not", "no", "never", "without", "cannot", "cant", "isnt", "doesnt", "false"}
_CONTRADICTION_PAIRS = {
    frozenset(("safe", "unsafe")), frozenset(("true", "false")),
    frozenset(("before", "after")), frozenset(("increase", "decrease")),
    frozenset(("alive", "dead")), frozenset(("present", "absent")),
    frozenset(("east", "west")), frozenset(("north", "south")),
}
_SYNONYMS = {
    "near": "close", "nearby": "close", "adjacent": "close",
    "large": "big", "huge": "big", "giant": "big",
    "nebula": "cloud", "catalogue": "catalog", "kilometers": "km", "kilometres": "km",
}
_STOPWORDS = {"a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "of", "in", "on", "at", "to", "for", "and", "or", "with", "from", "by", "it", "this", "that"}


@dataclass(frozen=True)
class Generation:
    text: str
    log_likelihood: float


@dataclass(frozen=True)
class SemanticEntropyResult:
    query: str
    semantic_entropy: float
    lexical_entropy: float
    cluster_probabilities: tuple[float, ...]
    lexical_probabilities: tuple[float, ...]
    cluster_count: int
    abstain: bool
    decision: str


def _tokens(text: str) -> list[str]:
    return [_SYNONYMS.get(token.lower(), token.lower()) for token in _TOKEN_RE.findall(text)]


def _conservative_entails(premise: str, hypothesis: str) -> bool:
    """Small deterministic fallback used only when no NLI function is supplied."""
    left = _tokens(premise)
    right = _tokens(hypothesis)
    if not left or not right:
        return not left and not right
    left_numbers = {token for token in left if token[0].isdigit()}
    right_numbers = {token for token in right if token[0].isdigit()}
    if left_numbers != right_numbers:
        return False
    if bool(set(left) & _NEGATIONS) != bool(set(right) & _NEGATIONS):
        return False
    for pair in _CONTRADICTION_PAIRS:
        if (set(left) & pair) and (set(right) & pair) and (set(left) & pair) != (set(right) & pair):
            return False
    left_content = {token for token in left if token not in _STOPWORDS and not token[0].isdigit()}
    right_content = {token for token in right if token not in _STOPWORDS and not token[0].isdigit()}
    return left_content == right_content


def _one_way_entails(premise: str, hypothesis: str, entailment_fn: Optional[EntailmentFunction]) -> bool:
    if entailment_fn is None:
        return _conservative_entails(premise, hypothesis)
    result = entailment_fn(premise, hypothesis)
    if isinstance(result, bool):
        return result
    if isinstance(result, str):
        return result.strip().lower() in {"entailment", "entailed", "entails", "true"}
    if isinstance(result, Mapping):
        label = str(result.get("label", "")).lower()
        score = float(result.get("score", 1.0))
        return label in {"entailment", "entailed", "entails"} and score >= 0.5
    if isinstance(result, Sequence) and result:
        return _one_way_entails(premise, hypothesis, lambda _p, _h: result[0])
    raise TypeError("entailment_fn must return bool, label, mapping, or a non-empty sequence")


def check_bidirectional_entailment(
    s_i: str,
    s_j: str,
    entailment_fn: Optional[EntailmentFunction] = None,
) -> bool:
    """Return true only when each response entails the other."""
    if not isinstance(s_i, str) or not isinstance(s_j, str):
        raise TypeError("generated responses must be strings")
    return _one_way_entails(s_i, s_j, entailment_fn) and _one_way_entails(s_j, s_i, entailment_fn)


def make_transformers_nli_entailer(
    model_name: str = "cross-encoder/nli-deberta-v3-small",
    device: str = "cpu",
) -> EntailmentFunction:
    """Load an optional PyTorch/Transformers NLI model and return an entailment callable.

    Model files are downloaded by Transformers the first time this function is
    invoked unless already cached. The core module and tests do not download or
    require the optional packages. ``device`` may be ``cpu``, ``cuda``, or a
    user-provided PyTorch device string.
    """
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - optional heavyweight dependency
        raise RuntimeError("Install torch and transformers to load a pretrained NLI model") from exc
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.to(torch.device(device))
    model.eval()

    id_to_label = {int(index): str(label).lower() for index, label in model.config.id2label.items()}
    entailment_index = next((index for index, label in id_to_label.items() if "entail" in label), None)
    if entailment_index is None:
        # Common MNLI fallback order when the model config exposes LABEL_n only.
        normalized_labels = set(id_to_label.values())
        if normalized_labels and all(label.startswith("label_") for label in normalized_labels):
            entailment_index = 2
        else:
            raise ValueError(f"Could not identify the entailment label in {id_to_label}")

    def entailment_fn(premise: str, hypothesis: str) -> Mapping[str, Any]:
        encoded = tokenizer(premise, hypothesis, return_tensors="pt", truncation=True)
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        with torch.no_grad():
            probabilities = torch.softmax(model(**encoded).logits[0], dim=-1)
        score = float(probabilities[entailment_index].item())
        return {"label": "entailment" if score >= 0.5 else "not_entailment", "score": score}

    return entailment_fn


def _coerce_generation(sample: Any) -> Generation:
    if isinstance(sample, Generation):
        generation = sample
    elif isinstance(sample, Mapping):
        generation = Generation(text=str(sample["text"]), log_likelihood=float(sample["log_likelihood"]))
    elif isinstance(sample, Sequence) and len(sample) == 2:
        generation = Generation(text=str(sample[0]), log_likelihood=float(sample[1]))
    else:
        raise TypeError("each sample must be Generation, {text, log_likelihood}, or (text, log_likelihood)")
    if not generation.text.strip() or not math.isfinite(generation.log_likelihood):
        raise ValueError("sample text must be non-empty and log_likelihood finite")
    return generation


def cluster_generations(
    samples: Iterable[Any],
    entailment_fn: Optional[EntailmentFunction] = None,
) -> list[list[Generation]]:
    """Greedily group samples by bidirectional entailment to a cluster exemplar."""
    generations = [_coerce_generation(sample) for sample in samples]
    clusters: list[list[Generation]] = []
    for generation in generations:
        for cluster in clusters:
            if check_bidirectional_entailment(generation.text, cluster[0].text, entailment_fn):
                cluster.append(generation)
                break
        else:
            clusters.append([generation])
    return clusters


def _probabilities_from_log_likelihoods(generations: Sequence[Generation]) -> list[float]:
    if not generations:
        return []
    maximum = max(item.log_likelihood for item in generations)
    weights = [math.exp(item.log_likelihood - maximum) for item in generations]
    denominator = sum(weights)
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("could not normalize sample likelihoods")
    return [weight / denominator for weight in weights]


def _entropy(probabilities: Iterable[float]) -> float:
    return -sum(probability * math.log(probability) for probability in probabilities if probability > 0.0)


def compute_semantic_entropy(
    query: str,
    samples: Iterable[Any],
    tau_se: float = 0.85,
    entailment_fn: Optional[EntailmentFunction] = None,
) -> SemanticEntropyResult:
    """Compute lexical-sample and semantic-cluster entropy; abstain at tau_se.

    Log-likelihoods are normalized with a stable softmax. The lexical value is
    an empirical unigram-token entropy: each sample's probability is spread
    evenly over its tokens, then token masses are pooled. Semantic entropy
    instead sums sample probability into bidirectional-entailment clusters.
    A supplied NLI callable should return whether premise entails hypothesis,
    or an entailment label/score.
    """
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if not math.isfinite(tau_se) or tau_se < 0:
        raise ValueError("tau_se must be a finite non-negative threshold")
    generations = [_coerce_generation(sample) for sample in samples]
    if not generations:
        return SemanticEntropyResult(query, 0.0, 0.0, (), (), 0, False, "NO_GENERATIONS")

    sample_probabilities = _probabilities_from_log_likelihoods(generations)
    clusters = cluster_generations(generations, entailment_fn)
    cluster_mass: list[float] = []
    for cluster in clusters:
        members = set(id(item) for item in cluster)
        cluster_mass.append(sum(p for item, p in zip(generations, sample_probabilities) if id(item) in members))

    lexical_mass: dict[str, float] = {}
    for generation, probability in zip(generations, sample_probabilities):
        tokens = _tokens(generation.text)
        if not tokens:
            continue
        token_weight = probability / len(tokens)
        for token in tokens:
            lexical_mass[token] = lexical_mass.get(token, 0.0) + token_weight
    lexical_total = sum(lexical_mass.values())
    if lexical_total > 0.0:
        lexical_probabilities = tuple(mass / lexical_total for mass in lexical_mass.values())
    else:
        lexical_probabilities = ()
    semantic_entropy = _entropy(cluster_mass)
    lexical_entropy = _entropy(lexical_probabilities)
    abstain = semantic_entropy >= tau_se
    return SemanticEntropyResult(
        query=query,
        semantic_entropy=semantic_entropy,
        lexical_entropy=lexical_entropy,
        cluster_probabilities=tuple(cluster_mass),
        lexical_probabilities=lexical_probabilities,
        cluster_count=len(clusters),
        abstain=abstain,
        decision="ABSTAIN_EPISTEMIC_UNCERTAINTY" if abstain else "ANSWER_WITH_CURRENT_CONFIDENCE",
    )


if __name__ == "__main__":
    paraphrase_samples = [
        ("The signal is near 30 Doradus.", -0.2),
        ("The signal is close to 30 Doradus.", -0.3),
    ]
    # The fallback canonicalizer maps near/close and discards grammatical words.
    low_semantic = compute_semantic_entropy("Where is it?", paraphrase_samples)
    assert low_semantic.cluster_count == 1
    contradiction_samples = [
        ("The beacon is safe at 30 km.", -0.1),
        ("The beacon is unsafe at 30 km.", -0.1),
        ("The beacon is safe at 300 km.", -0.1),
    ]
    high_semantic = compute_semantic_entropy("Is the beacon safe?", contradiction_samples)
    assert high_semantic.cluster_count == 3
    assert high_semantic.abstain
    assert high_semantic.decision == "ABSTAIN_EPISTEMIC_UNCERTAINTY"
    print("Semantic entropy and epistemic-abstention smoke checks: PASS")
