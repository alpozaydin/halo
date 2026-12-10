"""IFEval instruction checkers, vendored unchanged from lm-evaluation-harness 0.4.9 (lm_eval/tasks/ifeval/),
which copied them from google-research/instruction_following_eval. Apache-2.0 (headers kept in each file).

Local edits, and only these:
- package-relative imports (`from . import ...`) instead of `from lm_eval.tasks.ifeval import ...`;
- the import-time `download_nltk_resources()` call is removed; geneval.scorers.ifeval calls it lazily.
Source: https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.9/lm_eval/tasks/ifeval
"""
