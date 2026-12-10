"""Q4c: 12SL HR distribution of PTB-XL SBRAD vs SR-with-HR<60 records (eligible pool). Usage: python3 -I q4c_hr_dist.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import records_by_id  # noqa: E402
rs = [r for r in records_by_id().values() if r.superclasses and r.heart_rate is not None]
for name, sel in (("PTB-XL SBRAD", [r.heart_rate for r in rs if "SBRAD" in r.rhythms]),
                  ("PTB-XL SR & HR<60", [r.heart_rate for r in rs if "SR" in r.rhythms and r.heart_rate < 60]),
                  ("PTB-XL STACH", [r.heart_rate for r in rs if "STACH" in r.rhythms]),
                  ("PTB-XL SR & HR>100", [r.heart_rate for r in rs if "SR" in r.rhythms and r.heart_rate > 100])):
    a = np.array(sel)
    print(f"{name:20s} n={len(a):5d} quartiles={np.percentile(a, [5, 25, 50, 75, 95]).round(1)}")
for cut in (50, 52, 54, 55, 56, 58):
    sb = sum(r.heart_rate < cut for r in rs if "SBRAD" in r.rhythms); sr = sum(r.heart_rate < cut for r in rs if "SR" in r.rhythms)
    print(f"HR<{cut}: SBRAD {sb}, SR {sr}, SBRAD share {sb/(sb+sr):.2f}")
