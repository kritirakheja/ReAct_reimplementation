"""Scoring metrics for HotpotQA predictions.

Known issue - Wikipedia drift: HotpotQA gold answers were annotated against
a 2017 Wikipedia snapshot, but WikiEnv (and its query cache) reads
current/live Wikipedia, which has drifted since (updated figures, changed
office-holders, merged or rewritten articles, etc.). Consequence: some
exact_match/soft_contains misses below are gold-label staleness, not model
reasoning failures. Failure analysis must manually flag these cases against
current Wikipedia rather than auto-counting every miss as a model error.
"""

import re
import string

def normalize_answer(s: str) -> str:
    """SQuAD-style normalization: lowercase, strip punctuation, strip
    articles (a/an/the), collapse whitespace.

    Without this, exact_match would be brutally strict - e.g. "Richard
    Nixon" vs the gold answer "richard nixon." (different case, trailing
    period) would count as a complete miss even though it's clearly the
    same answer. Each step below fixes one specific kind of harmless
    surface-level difference.
    """

    def lower(text):
        return text.lower()

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    return white_space_fix(remove_articles(remove_punc(lower(s))))

def exact_match(prediction: str, gold: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(gold)

def soft_contains(prediction: str, gold: str) -> bool:
    """Secondary, looser metric: does one normalized answer contain the
    other? Catches cases like prediction "President Richard Nixon" against
    gold "Richard Nixon" (and the reverse, where gold is the more verbose
    side). Empty strings never match."""
    p, g = normalize_answer(prediction), normalize_answer(gold)
    if not p or not g:
        return False
    return g in p or p in g
