"""geneval: base-vs-LoRA general-capability check for Muse Glimmer 30B, served by vLLM.

Modules:
    config    benchmark registry (HF id, pinned revision, subset sizes, max tokens, scorer)
    data      loaders: HF rows -> Item (messages, tools, gold), deterministic subsets
    client    async OpenAI-API client for a vLLM server (base and LoRA by served name)
    scorers   ifeval, math, mcq, bfcl (AST match), vqa (relaxed accuracy, ANLS)
    stats     seed-averaged paired bootstrap, McNemar, sign-flip test, verdicts
    power     simulation of sample size vs detectable drop
    run       python -m geneval.run --model base|lora --seeds 3
    compare   python -m geneval.compare --a base --b lora
    cost      python -m geneval.cost --probe <probe results>
    scale_adapter  python -m geneval.scale_adapter --adapter A --scale 0.75 --out A-s075
"""

__version__ = "0.1.0"
