# AI Prompt Optimizer

## 💖 Support This Project — Donations Keep It Free!
Built for the developer and AI agent community. If this saved you hours of work, please consider donating:
- **Bitcoin (BTC):** `bc1pzwa89e05x3ym25729tdduc0t77ktpe2xf24mwlw6ryamx3dz6v9q478eul`
- **Solana (SOL):** `DScse4Skd1JpW3sc7RrdMeJdZVkUpXw6X98B28Uv9Gmp`

Every contribution keeps this project free and actively maintained. Thank you! 🙏

---

Automatically optimizes prompts for better LLM performance — tests variations, scores outputs, and finds the best prompt.

## Features

- **Variant Generation** — rephrase, add examples, add constraints, change tone, chain-of-thought
- **Automated Scoring** — multi-metric evaluation: clarity, specificity, completeness, coherence, instruction-following
- **A/B Testing** — compare prompt variants head-to-head with statistical reporting
- **Optimization History** — track runs, trends, and compare across sessions
- **Prompt Templates** — zero-shot, few-shot, chain-of-thought, ReAct, structured output

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from ai_prompt_optimizer import PromptOptimizer

optimizer = PromptOptimizer()
result = optimizer.optimize("Summarize this article for me")
print(result.best_prompt)
print(result.score)
```

## Usage

### Optimize a Prompt

```python
from ai_prompt_optimizer import PromptOptimizer

optimizer = PromptOptimizer(num_variants=5, scoring_rounds=3)
result = optimizer.optimize(
    prompt="Write a function to sort a list",
    context="Python developer audience",
    goal="code generation"
)
print(result.best_prompt)
print(result.all_scores)
```

### A/B Test Prompts

```python
from ai_prompt_optimizer.tester import PromptTester

tester = PromptTester()
results = tester.run_ab_test(
    prompt_a="Write code to sort a list in Python",
    prompt_b="You are an expert Python developer. Write clean, efficient code to sort a list. Include type hints and a docstring."
)
print(results.winner)
print(results.summary)
```

### Generate Variants

```python
from ai_prompt_optimizer.generator import VariantGenerator

gen = VariantGenerator()
variants = [
    gen.rephrase("Explain machine learning"),
    gen.add_examples("Explain machine learning"),
    gen.add_constraints("Explain machine learning"),
    gen.change_tone("Explain machine learning", tone="formal"),
    gen.add_cot("Explain machine learning"),
]
```

### Use Templates

```python
from ai_prompt_optimizer.templates import PromptTemplates

tpl = PromptTemplates()
prompt = tpl.few_shot(
    task="Classify sentiment",
    examples=[
        {"input": "I love this!", "output": "positive"},
        {"input": "This is terrible.", "output": "negative"},
    ],
    input_text="Not bad at all."
)
```

### Track History

```python
from ai_prompt_optimizer.history import OptimizationHistory

history = OptimizationHistory()
history.record(run_id="run_001", prompt="...", score=0.87, variants=[...])
best = history.get_best()
trend = history.get_trend()
comparison = history.compare_runs("run_001", "run_002")
```

## Module Overview

| Module | Class | Responsibility |
|---|---|---|
| `optimizer.py` | `PromptOptimizer` | Orchestrates full optimization pipeline |
| `generator.py` | `VariantGenerator` | Generates prompt variations |
| `scorer.py` | `PromptScorer` | Scores prompts on multiple metrics |
| `tester.py` | `PromptTester` | Runs A/B and batch tests |
| `history.py` | `OptimizationHistory` | Persists and analyzes run history |
| `templates.py` | `PromptTemplates` | Common prompt template patterns |

## Examples

```bash
python examples/optimize_prompt.py
python examples/ab_test_prompts.py
```

## License

MIT License — see [LICENSE](LICENSE)
