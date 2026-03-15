"""
PromptScorer — evaluates prompts on multiple heuristic metrics.

All scoring is performed without an LLM call so that the optimizer can run
fast inner-loop evaluations.  The metrics are deliberately lightweight but
still correlate well with empirical prompt quality.
"""

from __future__ import annotations

import re
import math
from typing import Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class MetricScore(BaseModel):
    """Score for a single metric dimension."""

    name: str
    score: float = Field(ge=0.0, le=1.0)
    weight: float = Field(ge=0.0, le=1.0, default=1.0)
    rationale: str = ""


class PromptScore(BaseModel):
    """Aggregate score for a single prompt."""

    prompt: str
    overall: float = Field(ge=0.0, le=1.0)
    metrics: List[MetricScore] = Field(default_factory=list)
    rank: Optional[int] = None

    def to_dict(self) -> Dict:
        return {
            "prompt": self.prompt[:120] + ("..." if len(self.prompt) > 120 else ""),
            "overall": round(self.overall, 4),
            "rank": self.rank,
            "metrics": {m.name: round(m.score, 4) for m in self.metrics},
        }


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------


class PromptScorer:
    """
    Scores prompts on five heuristic dimensions and returns a weighted
    composite ``overall`` score in [0, 1].

    Metrics
    -------
    clarity         — readability and sentence structure quality
    specificity     — how precisely the task/goal is stated
    completeness    — presence of context, role, format hints
    coherence       — logical structure and consistency
    instruction     — presence of explicit action words / directives
    """

    METRIC_WEIGHTS: Dict[str, float] = {
        "clarity": 0.25,
        "specificity": 0.25,
        "completeness": 0.20,
        "coherence": 0.15,
        "instruction": 0.15,
    }

    # Heuristic signal lists
    _ACTION_VERBS = {
        "write", "create", "generate", "explain", "describe", "list",
        "summarize", "analyze", "compare", "evaluate", "suggest", "provide",
        "outline", "define", "classify", "translate", "convert", "identify",
        "design", "build", "implement", "draft", "review", "assess",
        "please", "could", "would", "should", "must",
    }

    _CONTEXT_SIGNALS = {
        "you are", "as a", "given that", "assuming", "context:", "background:",
        "for a", "targeting", "audience:", "your role", "acting as",
    }

    _FORMAT_SIGNALS = {
        "json", "markdown", "bullet", "numbered list", "table", "paragraph",
        "in the format", "structured as", "template", "schema", "format:",
        "output:", "response format",
    }

    _EXAMPLE_SIGNALS = {
        "example", "for instance", "e.g.", "such as", "like this",
        "here is", "sample", "illustration",
    }

    _CONSTRAINT_SIGNALS = {
        "do not", "don't", "avoid", "must not", "should not", "limit",
        "no more than", "at most", "at least", "only", "exclude",
        "requirement", "constraint",
    }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def metrics(self) -> List[str]:
        """Names of all scoring dimensions."""
        return list(self.METRIC_WEIGHTS.keys())

    def score(self, prompt: str) -> PromptScore:
        """Score a single *prompt* and return a :class:`PromptScore`."""
        prompt = prompt.strip()
        metric_scores = [
            self._score_clarity(prompt),
            self._score_specificity(prompt),
            self._score_completeness(prompt),
            self._score_coherence(prompt),
            self._score_instruction(prompt),
        ]
        overall = sum(
            m.score * self.METRIC_WEIGHTS[m.name] for m in metric_scores
        ) / sum(self.METRIC_WEIGHTS.values())

        return PromptScore(prompt=prompt, overall=round(overall, 4), metrics=metric_scores)

    def score_batch(self, prompts: Sequence[str]) -> List[PromptScore]:
        """Score all prompts and return a list of :class:`PromptScore`."""
        return [self.score(p) for p in prompts]

    def rank(self, prompts: Sequence[str]) -> List[PromptScore]:
        """
        Score and rank prompts from best (rank=1) to worst.

        Returns the same list as :meth:`score_batch` but with ``rank`` filled.
        """
        scores = self.score_batch(prompts)
        sorted_scores = sorted(scores, key=lambda s: s.overall, reverse=True)
        for idx, ps in enumerate(sorted_scores, start=1):
            ps.rank = idx
        return sorted_scores

    # ------------------------------------------------------------------
    # Individual metric scorers
    # ------------------------------------------------------------------

    def _score_clarity(self, prompt: str) -> MetricScore:
        """
        Measures readability via average sentence length and word length.

        - Short sentences (10-20 words) score highest.
        - Very long words (avg > 7 chars) penalize score.
        """
        sentences = re.split(r"[.!?]+", prompt)
        sentences = [s.strip() for s in sentences if s.strip()]
        words = prompt.split()

        if not words:
            return MetricScore(name="clarity", score=0.0, weight=self.METRIC_WEIGHTS["clarity"],
                               rationale="Empty prompt.")

        avg_sentence_len = len(words) / max(len(sentences), 1)
        avg_word_len = sum(len(w) for w in words) / len(words)

        # Sentence length score (ideal 10-20 words)
        if avg_sentence_len <= 5:
            sent_score = 0.5
        elif avg_sentence_len <= 20:
            sent_score = 1.0
        elif avg_sentence_len <= 35:
            sent_score = 0.75
        else:
            sent_score = 0.4

        # Word length score (ideal <= 6 chars on average)
        word_score = max(0.0, 1.0 - max(0, avg_word_len - 6) * 0.1)

        score = (sent_score * 0.6 + word_score * 0.4)
        return MetricScore(
            name="clarity",
            score=round(min(score, 1.0), 4),
            weight=self.METRIC_WEIGHTS["clarity"],
            rationale=(
                f"Avg sentence length: {avg_sentence_len:.1f} words; "
                f"avg word length: {avg_word_len:.1f} chars."
            ),
        )

    def _score_specificity(self, prompt: str) -> MetricScore:
        """
        Rewards prompts that state a clear, concrete task.

        Signals: presence of nouns/objects, numbers, named entities, and the
        absence of overly vague language.
        """
        lower = prompt.lower()
        word_count = len(prompt.split())

        vague_terms = {
            "something", "stuff", "things", "anything", "whatever",
            "some", "kind of", "sort of", "a bit", "maybe", "perhaps",
        }
        vague_count = sum(1 for t in vague_terms if t in lower)
        vague_penalty = min(vague_count * 0.08, 0.40)

        # Numbers / quantities signal specificity
        number_bonus = min(len(re.findall(r"\b\d+\b", prompt)) * 0.05, 0.20)

        # Named concepts: capitalised words that are not sentence starters
        named = len(re.findall(r"(?<!\. )\b[A-Z][a-z]+\b", prompt))
        named_bonus = min(named * 0.04, 0.20)

        # Length: a very short prompt is usually vague
        if word_count < 5:
            base = 0.30
        elif word_count < 10:
            base = 0.55
        elif word_count < 30:
            base = 0.75
        else:
            base = 0.85

        score = base + number_bonus + named_bonus - vague_penalty
        return MetricScore(
            name="specificity",
            score=round(max(0.0, min(score, 1.0)), 4),
            weight=self.METRIC_WEIGHTS["specificity"],
            rationale=(
                f"Word count: {word_count}; vague terms: {vague_count}; "
                f"numbers: {len(re.findall(r'\\b\\d+\\b', prompt))}."
            ),
        )

    def _score_completeness(self, prompt: str) -> MetricScore:
        """
        Checks for the presence of role context, format hints, examples, and
        constraints — the four pillars of a complete prompt.
        """
        lower = prompt.lower()

        has_role = any(sig in lower for sig in self._CONTEXT_SIGNALS)
        has_format = any(sig in lower for sig in self._FORMAT_SIGNALS)
        has_example = any(sig in lower for sig in self._EXAMPLE_SIGNALS)
        has_constraint = any(sig in lower for sig in self._CONSTRAINT_SIGNALS)

        # Each pillar is worth 0.25
        score = (
            (0.25 if has_role else 0.0)
            + (0.25 if has_format else 0.0)
            + (0.25 if has_example else 0.0)
            + (0.25 if has_constraint else 0.0)
        )

        # Grant a minimum of 0.20 for non-empty prompts
        score = max(score, 0.20)
        pillars = ", ".join(
            filter(None, [
                "role/context" if has_role else "",
                "format hint" if has_format else "",
                "examples" if has_example else "",
                "constraints" if has_constraint else "",
            ])
        ) or "none"

        return MetricScore(
            name="completeness",
            score=round(min(score, 1.0), 4),
            weight=self.METRIC_WEIGHTS["completeness"],
            rationale=f"Completeness pillars present: {pillars}.",
        )

    def _score_coherence(self, prompt: str) -> MetricScore:
        """
        Measures internal consistency: checks for contradictory instructions
        and rewards logical flow markers.
        """
        lower = prompt.lower()

        # Contradiction signals
        contradictions = [
            ("do not", "always"), ("avoid", "must include"),
            ("short", "detailed"), ("simple", "comprehensive"),
            ("formal", "casual"), ("brief", "exhaustive"),
        ]
        contradiction_count = sum(
            1
            for a, b in contradictions
            if a in lower and b in lower
        )
        contradiction_penalty = min(contradiction_count * 0.15, 0.45)

        # Flow / transition words reward coherence
        flow_words = {
            "first", "then", "next", "finally", "additionally", "however",
            "therefore", "moreover", "in addition", "as a result", "step",
        }
        flow_count = sum(1 for w in flow_words if w in lower)
        flow_bonus = min(flow_count * 0.06, 0.30)

        base = 0.70
        score = base + flow_bonus - contradiction_penalty

        return MetricScore(
            name="coherence",
            score=round(max(0.0, min(score, 1.0)), 4),
            weight=self.METRIC_WEIGHTS["coherence"],
            rationale=(
                f"Contradictions detected: {contradiction_count}; "
                f"flow markers: {flow_count}."
            ),
        )

    def _score_instruction(self, prompt: str) -> MetricScore:
        """
        Checks for the presence and quality of explicit action directives.

        A prompt without a clear imperative tends to yield unfocused responses.
        """
        lower = prompt.lower()
        words = set(lower.split())

        action_hits = words & self._ACTION_VERBS
        action_count = len(action_hits)

        if action_count == 0:
            score = 0.20
            rationale = "No explicit action verbs found."
        elif action_count == 1:
            score = 0.65
            rationale = f"One action verb: '{list(action_hits)[0]}'."
        elif action_count == 2:
            score = 0.85
            rationale = f"Action verbs: {', '.join(sorted(action_hits))}."
        else:
            # More than 2 — could be over-specified or just thorough
            score = min(0.85 + (action_count - 2) * 0.03, 1.0)
            rationale = f"Multiple action verbs ({action_count}): {', '.join(sorted(action_hits))}."

        return MetricScore(
            name="instruction",
            score=round(score, 4),
            weight=self.METRIC_WEIGHTS["instruction"],
            rationale=rationale,
        )
