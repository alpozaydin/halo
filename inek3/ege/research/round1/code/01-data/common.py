"""Shared loaders for the PTB-XL / PTB-XL+ metadata analysis.

Usage pattern (all scripts):
    python3 -B -I <script>.py <ptbxl_dir> <ptbxlplus_dir> <out_dir>

<ptbxl_dir>     holds ptbxl_database.csv and scp_statements.csv (PTB-XL v1.0.3)
<ptbxlplus_dir> holds 12sl_features.csv, unig_features.csv, feature_description.csv,
                12sl_statements.csv (PTB-XL+ v1.0.1)

Scripts are run with `python3 -I`, so each script adds its own folder to sys.path to import this module.
"""
import ast
import os
import sys

import numpy as np
import pandas as pd

SUPERS = ["NORM", "MI", "STTC", "CD", "HYP"]
RHYTHMS = ["SR", "AFIB", "STACH", "SARRH", "SBRAD", "PACE", "SVARR", "BIGU",
           "AFLT", "SVTAC", "PSVT", "TRIGU"]


def args():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    return sys.argv[1], sys.argv[2], sys.argv[3]


def load_ptbxl(ptbxl_dir):
    df = pd.read_csv(os.path.join(ptbxl_dir, "ptbxl_database.csv"), index_col="ecg_id")
    df["scp"] = df.scp_codes.apply(ast.literal_eval)
    st = pd.read_csv(os.path.join(ptbxl_dir, "scp_statements.csv"), index_col=0)
    return df, st


def diag_map(st):
    d = st[st.diagnostic == 1]
    return d.diagnostic_class.to_dict()


def supers_at(df, st, min_lik=None):
    """Set of diagnostic superclasses per record.

    min_lik=None reproduces the PTB-XL benchmark convention (every diagnostic code
    counts, whatever its likelihood; Strodthoff et al. 2021 / helme repo utils.py).
    min_lik=k keeps only codes with likelihood >= k (NOTE: this treats likelihood 0 as absent;
    used only for the descriptive 'non-strict' tables).
    """
    dm = diag_map(st)
    def f(codes):
        return frozenset(dm[c] for c, v in codes.items()
                         if c in dm and (min_lik is None or v >= min_lik))
    return df.scp.apply(f)


def rhythms_of(df):
    return df.scp.apply(lambda c: frozenset(k for k in c if k in RHYTHMS))


def load_plus(plus_dir, which, cols):
    path = os.path.join(plus_dir, f"{which}_features.csv")
    f = pd.read_csv(path, usecols=["ecg_id"] + cols, index_col="ecg_id")
    return f


def load_12sl_statements(plus_dir):
    s = pd.read_csv(os.path.join(plus_dir, "12sl_statements.csv"), index_col="ecg_id")
    return s.statements.apply(lambda x: frozenset(ast.literal_eval(x)))


def md_table(df, floatfmt="{:.1f}"):
    """Minimal markdown table writer (no tabulate dependency)."""
    df = df.copy()
    cols = [str(c) for c in df.columns]
    idx_name = df.index.name or ""
    lines = ["| " + " | ".join([str(idx_name)] + cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for i, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else (str(int(v)) if float(v).is_integer() else floatfmt.format(v)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join([str(i)] + cells) + " |")
    return "\n".join(lines)


class Report:
    def __init__(self, out_dir, name):
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, name)
        self.parts = []

    def h(self, t, lvl=2):
        self.parts.append("\n" + "#" * lvl + " " + t + "\n")

    def p(self, t):
        self.parts.append(str(t) + "\n")

    def t(self, df, **kw):
        self.parts.append(md_table(df, **kw) + "\n")

    def save(self):
        with open(self.path, "w") as fh:
            fh.write("\n".join(self.parts))
        print("wrote", self.path)
