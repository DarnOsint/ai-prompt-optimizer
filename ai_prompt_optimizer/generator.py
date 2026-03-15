"""
VariantGenerator — creates diverse prompt variants from a base prompt.

Each method applies a distinct transformation strategy so that the optimizer
has a broad search space to evaluate.
"""

from __future__ import annotations

import re
import textwrap
from typing import List, Optional


class VariantGenerator:
    """
    Generates prompt variants using a set of well-known prompt-engineering
    techniques.

    All methods are pure-Python text transformations — no LLM call required
    for generation itself (scoring is handled separately by PromptScorer).
    """

    # ------------------------------------------------------------------
    # Core public API
    # ------------------------------------------------------------------

    def rephrase(self, prompt: str) -> str:
        """
        Return a rephrased version of *prompt* that preserves meaning but
        varies sentence structure and vocabulary.

        Strategy: flip imperative phrasing to a question, or vice-versa;
        prepend a role directive; restructure compound sentences.
        """
        prompt = prompt.strip()

        # Detect whether the prompt already has a system/role prefix
        has_role = prompt.lower().startswith("you are")

        if has_role:
            # Strip the role prefix and re-inject at the end as a reminder
            body = re.sub(r"^you are[^.]*\.\s*", "", prompt, flags=re.IGNORECASE)
            rephrased = (
                f"Please {body.lower().rstrip('.')}. "
                "Keep your expert perspective in mind throughout your response."
            )
        else:
            # Convert imperative to interrogative / request style
            first_word = prompt.split()[0].lower() if prompt.split() else ""
            imperative_verbs = {
                "write", "create", "make", "build", "explain", "describe",
                "list", "summarize", "generate", "produce", "draft", "outline",
            }
            if first_word in imperative_verbs:
                rest = prompt[len(first_word):].strip()
                rephrased = f"Could you please {first_word} {rest}? Provide a thorough and accurate response."
            else:
                rephrased = f"I need you to help me with the following task: {prompt}"

        return rephrased

    def add_examples(self, prompt: str, num_examples: int = 2) -> str:
        """
        Augment *prompt* with a placeholder few-shot example block.

        The caller is expected to replace the placeholder tokens with real
        domain examples; this method scaffolds the structure.
        """
        prompt = prompt.strip()
        example_block = "\n\n".join(
            f"Example {i}:\n  Input: <example_input_{i}>\n  Output: <example_output_{i}>"
            for i in range(1, num_examples + 1)
        )
        return (
            f"{prompt}\n\n"
            "Here are some examples to guide your response:\n\n"
            f"{example_block}\n\n"
            "Now apply the same pattern to produce your answer."
        )

    def add_constraints(
        self,
        prompt: str,
        constraints: Optional[List[str]] = None,
    ) -> str:
        """
        Append an explicit constraint block to *prompt*.

        If *constraints* is not supplied a sensible default set is used that
        applies to most generation tasks.
        """
        prompt = prompt.strip()
        if constraints is None:
            constraints = [
                "Be concise — avoid unnecessary filler or repetition.",
                "Use clear, plain language appropriate for the target audience.",
                "Structure your response with logical sections where relevant.",
                "Do not include information you are not confident about.",
                "End with a brief summary or conclusion.",
            ]
        constraint_lines = "\n".join(f"  - {c}" for c in constraints)
        return (
            f"{prompt}\n\n"
            "Requirements and constraints for your response:\n"
            f"{constraint_lines}"
        )

    def change_tone(
        self,
        prompt: str,
        tone: str = "formal",
    ) -> str:
        """
        Prepend a tone directive to *prompt*.

        Supported tones: ``formal``, ``casual``, ``technical``, ``friendly``,
        ``concise``, ``detailed``, ``academic``, ``persuasive``.
        """
        tone = tone.lower().strip()
        tone_directives: dict[str, str] = {
            "formal": (
                "Respond in a formal, professional tone. Use complete sentences, "
                "avoid contractions, and maintain a neutral, objective perspective."
            ),
            "casual": (
                "Respond in a casual, conversational tone. Feel free to use "
                "everyday language and a relaxed style."
            ),
            "technical": (
                "Respond with technical precision. Use domain-specific terminology, "
                "include implementation details where relevant, and assume the reader "
                "has expert-level knowledge."
            ),
            "friendly": (
                "Respond in a warm, encouraging, and friendly tone. Make the reader "
                "feel supported and motivated."
            ),
            "concise": (
                "Be extremely concise. Omit all preamble. Deliver only the core "
                "information in as few words as possible."
            ),
            "detailed": (
                "Provide a thorough, detailed response. Cover edge cases, nuances, "
                "and background context. Do not leave important details out."
            ),
            "academic": (
                "Respond in an academic style. Use precise terminology, cite reasoning "
                "clearly, and structure arguments logically as you would in a scholarly paper."
            ),
            "persuasive": (
                "Respond persuasively. Build a compelling argument with evidence, "
                "anticipate counterarguments, and guide the reader toward a conclusion."
            ),
        }
        directive = tone_directives.get(
            tone,
            f"Respond in a {tone} tone.",
        )
        return f"{directive}\n\n{prompt.strip()}"

    def add_cot(self, prompt: str) -> str:
        """
        Inject a chain-of-thought (CoT) scaffold into *prompt*.

        The model is instructed to reason step-by-step before producing its
        final answer, which reliably improves performance on reasoning tasks.
        """
        prompt = prompt.strip()
        cot_suffix = textwrap.dedent(
            """

            Think through this step by step:
            1. First, identify the core question or task being asked.
            2. Break the problem down into its component parts.
            3. Work through each part carefully and methodically.
            4. Check your reasoning for errors or gaps before concluding.
            5. Synthesize your reasoning into a clear, final answer.

            Show your reasoning process before giving your final answer.
            """
        )
        return f"{prompt}{cot_suffix}"

    # ------------------------------------------------------------------
    # Bulk generation helper
    # ------------------------------------------------------------------

    def generate_all(
        self,
        prompt: str,
        tone: str = "formal",
        num_examples: int = 2,
        constraints: Optional[List[str]] = None,
    ) -> List[str]:
        """
        Return a list of all variant types for *prompt* in one call.

        Returns:
            [original, rephrased, with_examples, with_constraints, toned, cot]
        """
        return [
            prompt,
            self.rephrase(prompt),
            self.add_examples(prompt, num_examples=num_examples),
            self.add_constraints(prompt, constraints=constraints),
            self.change_tone(prompt, tone=tone),
            self.add_cot(prompt),
        ]
