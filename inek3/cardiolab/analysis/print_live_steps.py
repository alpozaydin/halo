#!/usr/bin/env python3
"""Print a compact live step table from a Halo trainer log piped on stdin."""

import ast
import re
import sys

steps = []
for line in sys.stdin:
    m = re.search(r"(\{'loss':.*?\})\s*$", line)
    if m:
        raw = re.sub(r"\bnan\b|\binf\b", "None", m.group(1))
        try:
            steps.append(ast.literal_eval(raw))
        except Exception:
            pass

print(f"Completed steps: {len(steps)}")
print("  # |     rew |   wstd |  term |  gate |  verd |       kl |  gnorm |   ent |    sec |  deg |  err | wc_flag")
for i, s in enumerate(steps, 1):
    def g(k):
        v = s.get(k, 0)
        return float(v) if v is not None else 0.0
    wc = s.get("whitecircle/scientific_integrity/flagged")
    wc_s = f"{float(wc):6.3f}" if wc is not None else "   n/a"
    print(
        f"{i:3d} | {g('reward'):7.4f} | {g('reward/within_group_std'):6.3f} | "
        f"{g('episode/natural_termination_rate'):5.2f} | {g('outcome/gate_passed'):5.2f} | "
        f"{g('outcome/verdict'):5.2f} | {g('kl'):8.5f} | {g('grad_norm'):6.3f} | "
        f"{g('entropy'):5.3f} | {g('step_time'):6.1f} | {g('sampling/degenerate_group_frac'):4.2f} | "
        f"{g('episode/error_rate'):4.2f} | {wc_s}"
    )
if steps:
    avg_s = sum(float(s.get("step_time", 0) or 0) for s in steps) / len(steps)
    ss = steps[1:] if len(steps) > 1 else steps
    avg_ss = sum(float(s.get("step_time", 0) or 0) for s in ss) / len(ss)
    print(
        f"Avg step_time: all={avg_s:.1f}s, steady(>=2)={avg_ss:.1f}s "
        f"-> 20 steps est={(avg_s + 19*avg_ss)/60:.1f}m, 30 steps est={(avg_s + 29*avg_ss)/60:.1f}m"
    )
    if "--detail" in sys.argv:
        print("\n--- Per-step outcomes & task families ---")
        for i, s in enumerate(steps, 1):
            out = {k.replace("outcome/", ""): s[k] for k in sorted(s) if k.startswith("outcome/")}
            fams = sorted(set(k.split("/")[1] for k in s if k.startswith("task_family/")))
            print(f"Step {i:2d}: lr={s.get('learning_rate')} | fams={fams} | out={out}")
