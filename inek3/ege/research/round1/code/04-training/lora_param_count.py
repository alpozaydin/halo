"""Count LoRA trainable parameters for Muse Glimmer 30B target options, from the safetensors headers
(revision 1297fd7). Usage: python3 -I lora_param_count.py <hdr1.json> <hdr2.json> [rank]"""
import json, re, sys

shapes = {}
for p in sys.argv[1:3]:
    h = json.load(open(p))
    for k, v in h.items():
        if k != "__metadata__":
            shapes[k] = v["shape"]
r = int(sys.argv[3]) if len(sys.argv) > 3 else 64

stock = re.compile(r".*language_model\.layers\.\d+\.(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))\.weight$")
lm_gate = re.compile(r".*language_model\.layers\.\d+\.self_attn\.gate_proj\.weight$")
tower = re.compile(r"model\.vision_tower\.layers\.\d+\.(attn\.(q_proj|k_proj|v_proj|proj)|mlp\.(fc1|fc2))\.weight$")
proj = re.compile(r"model\.vision_(adapter\.fc[12]|projection)\.weight$")
head = re.compile(r"^lm_head\.weight$")

def lora(names):
    tot, n = 0, 0
    for k in names:
        s = shapes[k]
        if len(s) != 2:
            continue
        out_f, in_f = s
        tot += r * (in_f + out_f)
        n += 1
    return tot, n

groups = {
    "stock (LM 7 proj)": [k for k in shapes if stock.match(k)],
    "LM attention gate_proj": [k for k in shapes if lm_gate.match(k)],
    "tower linears (q,k,v,proj,fc1,fc2)": [k for k in shapes if tower.match(k)],
    "projector (adapter fc1, fc2, projection)": [k for k in shapes if proj.match(k)],
    "lm_head": [k for k in shapes if head.match(k)],
}
for g, ks in groups.items():
    tot, n = lora(ks)
    ex = ks[0] if ks else None
    print(f"{g:45s} modules={n:4d} lora_params(r={r})={tot/1e6:9.2f}M  e.g. {ex} {shapes.get(ex)}")
tot_params = sum(eval('*'.join(map(str, s))) if s else 1 for s in shapes.values())
print("total params", tot_params / 1e9, "B")
vis = sum(eval('*'.join(map(str, s))) for k, s in shapes.items() if k.startswith("model.vision"))
print("vision tower + projector params", vis / 1e9, "B")
