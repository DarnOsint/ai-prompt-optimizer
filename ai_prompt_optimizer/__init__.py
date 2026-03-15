"""
AI Prompt Optimizer
-------------------
Automatically optimizes prompts for better LLM performance —
tests variations, scores outputs, and finds the best prompt.
"""

from ai_prompt_optimizer.optimizer import PromptOptimizer
from ai_prompt_optimizer.generator import VariantGenerator
from ai_prompt_optimizer.scorer import PromptScorer
from ai_prompt_optimizer.tester import PromptTester
from ai_prompt_optimizer.history import OptimizationHistory
from ai_prompt_optimizer.templates import PromptTemplates

__all__ = [
    "PromptOptimizer",
    "VariantGenerator",
    "PromptScorer",
    "PromptTester",
    "OptimizationHistory",
    "PromptTemplates",
]

__version__ = "0.1.0"
__author__ = "DarnOsint"
