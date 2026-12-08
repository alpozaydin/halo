"""Run vLLM 0.32.0's chat-template content-format detector (renderers/hf.py:323-509, copied verbatim, minus the
transformers compile step) on the Halo Glimmer template. Usage: python -I content_format_probe.py <vllm hf.py> <jinja>"""
import sys
from collections import deque  # noqa: F401  (used by the copied code)

import jinja2
import jinja2.ext
import jinja2.nodes
import jinja2.sandbox

src = open(sys.argv[1]).read()
start = src.index("def _is_var_access(")
end = src.index("def _try_extract_ast(")
ns = {"jinja2": jinja2, "deque": deque}
exec(compile(src[start:end], "vllm_hf_copy", "exec"), ns)
tpl = open(sys.argv[2]).read()
env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
ast = env.parse(tpl)
loops = list(ns["_iter_nodes_assign_content_item"](ast))
print("content loops found:", [(l.lineno, name) for l, name in loops])
print("detected format:", "openai" if loops else "string")
