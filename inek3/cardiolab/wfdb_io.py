"""Zero-dependency MIT WFDB reader for real 12-lead ECGs (PTB-XL 1.0.3 & LUDB 1.0.1).

Supports:
  - Format-16 interleaved signed 16-bit WFDB `.hea` + `.dat` files
  - Exact per-channel ADC gain(baseline)/units parsing (`mV` and `uV` -> canonical `mV`)
  - Canonical 12-lead ordering `(I, II, III, aVR, aVL, aVF, V1..V6)` (case-insensitive)
  - Per-channel 16-bit WFDB checksum and initial-value integrity verification
  - Exact MIT binary delineation annotation decoding (`.ii`, `.v1`, `.v5`, etc.) for LUDB
    cardiologist-annotated P/QRS/T wave onsets, peaks, and offsets.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from inek3.cardiolab.physics import LEAD_IDX, LEAD_NAMES

_CANONICAL_LEAD_MAP: dict[str, str] = {name.lower(): name for name in LEAD_NAMES}
_GAIN_RE = re.compile(r"^([-+]?\d+(?:\.\d+)?)(?:\(([-+]?\d+)\))?(?:/([a-zA-Z]+))?$")

# Standard MIT WFDB annotation codes relevant to LUDB cardiologist delineation
_MIT_CODES: dict[int, str] = {
    1: "N",    # Normal beat / QRS peak
    24: "p",   # P-wave peak
    27: "t",   # T-wave peak
    39: "(",   # Waveform onset
    40: ")",   # Waveform offset
}


@dataclass(frozen=True)
class WfdbSignalMeta:
    record_name: str
    fs: float
    n_samples: int
    n_channels: int
    raw_leads: tuple[str, ...]
    canonical_leads: tuple[str, ...]
    gains_per_mv: tuple[float, ...]
    baselines: tuple[int, ...]
    units: tuple[str, ...]
    checksum_verified: bool
    einthoven_max_err_mv: float


def _parse_gain_token(tok: str) -> tuple[float, int, str]:
    """Parse WFDB ADC gain token like `1000.0(0)/mV`, `1716(6)/mV`, or `200`."""
    m = _GAIN_RE.match(tok.strip())
    if not m:
        raise ValueError(f"Unrecognized WFDB gain specification: {tok!r}")
    gain = float(m.group(1))
    baseline = int(m.group(2)) if m.group(2) is not None else 0
    unit = (m.group(3) or "mV").strip()
    if gain <= 0.0 or not math.isfinite(gain):
        raise ValueError(f"Invalid non-positive WFDB ADC gain: {gain}")
    if unit.lower() == "mv":
        gain_per_mv = gain
    elif unit.lower() in ("uv", "µv"):
        gain_per_mv = gain * 1000.0
    else:
        raise ValueError(f"Unsupported WFDB physical unit: {unit!r}")
    return gain_per_mv, baseline, unit


def read_wfdb_12lead(record_base: Path, *, verify_checksum: bool = True) -> tuple[np.ndarray, WfdbSignalMeta]:
    """Read a standard format-16 12-lead WFDB record into canonical `(N, 12)` float32 mV array.

    Strictly ignores `.hea` comment lines (`#...`, which often embed clinical diagnoses in LUDB!).
    """
    hea_path = record_base.with_suffix(".hea")
    if not hea_path.exists():
        raise FileNotFoundError(f"WFDB header not found: {hea_path}")

    lines = [
        ln.strip()
        for ln in hea_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError(f"Empty WFDB header: {hea_path}")

    header_parts = lines[0].split()
    record_name = header_parts[0]
    n_sig = int(header_parts[1])
    fs_token = header_parts[2].split("/")[0]
    fs = float(fs_token)
    n_samples = int(header_parts[3])

    if n_sig != 12:
        raise ValueError(f"Expected 12 leads in {hea_path}, got {n_sig}")
    if len(lines) < 1 + n_sig:
        raise ValueError(f"Truncated signal lines in {hea_path}")

    dat_files: set[str] = set()
    raw_leads: list[str] = []
    canon_leads: list[str] = []
    gains_per_mv: list[float] = []
    baselines: list[int] = []
    units: list[str] = []
    init_vals: list[int] = []
    checksums: list[int] = []

    for ch in range(n_sig):
        parts = lines[1 + ch].split()
        dat_file = parts[0]
        fmt = parts[1].split("+")[0]
        if fmt != "16":
            raise ValueError(f"Unsupported WFDB format {fmt!r} in {hea_path} (expected format 16)")
        dat_files.add(dat_file)
        g_mv, base, unit = _parse_gain_token(parts[2])
        # WFDB format: file fmt gain(base)/unit adc_res adc_zero init_val checksum block_size desc...
        adc_zero = int(parts[4]) if len(parts) > 4 else 0
        # Baseline inside gain(baseline) takes precedence when explicitly present; else adc_zero
        eff_baseline = base if "(" in parts[2] else adc_zero
        init_val = int(parts[5]) if len(parts) > 5 else 0
        cksum = int(parts[6]) if len(parts) > 6 else 0
        lead_raw = parts[8] if len(parts) > 8 else parts[-1]
        lead_key = lead_raw.strip().lower()
        if lead_key not in _CANONICAL_LEAD_MAP:
            raise ValueError(f"Unknown ECG lead name {lead_raw!r} in {hea_path}")

        raw_leads.append(lead_raw)
        canon_leads.append(_CANONICAL_LEAD_MAP[lead_key])
        gains_per_mv.append(g_mv)
        baselines.append(eff_baseline)
        units.append(unit)
        init_vals.append(init_val)
        checksums.append(cksum)

    if len(dat_files) != 1:
        raise ValueError(f"Multi-file WFDB record unsupported here: {dat_files}")
    if set(canon_leads) != set(LEAD_NAMES):
        raise ValueError(f"Missing/duplicate canonical leads in {hea_path}: {canon_leads}")

    dat_path = hea_path.parent / next(iter(dat_files))
    raw_i16 = np.fromfile(dat_path, dtype="<i2")
    expected_len = n_samples * n_sig
    if raw_i16.size != expected_len:
        raise ValueError(f"Unexpected .dat length in {dat_path}: got {raw_i16.size}, expected {expected_len}")
    raw_mat = raw_i16.reshape(n_samples, n_sig)

    ck_ok = True
    if verify_checksum:
        for ch in range(n_sig):
            if int(raw_mat[0, ch]) != init_vals[ch]:
                raise ValueError(f"Initial sample mismatch on ch {ch} ({raw_leads[ch]}) in {hea_path}")
            # WFDB 16-bit checksum is signed int16 wrap-around sum modulo 65536
            computed_u16 = int(np.sum(raw_mat[:, ch], dtype=np.int64)) & 0xFFFF
            expected_u16 = checksums[ch] & 0xFFFF
            if computed_u16 != expected_u16:
                ck_ok = False
                raise ValueError(
                    f"WFDB checksum mismatch on ch {ch} ({raw_leads[ch]}) in {hea_path}: "
                    f"got {computed_u16}, expected {expected_u16}"
                )

    # Convert ADC units to physical mV and reorder strictly into canonical LEAD_NAMES order
    sig_mv = np.zeros((n_samples, 12), dtype=np.float32)
    for ch, cname in enumerate(canon_leads):
        dest_idx = LEAD_IDX[cname]
        sig_mv[:, dest_idx] = ((raw_mat[:, ch].astype(np.float64) - float(baselines[ch])) / gains_per_mv[ch]).astype(
            np.float32
        )

    if not np.all(np.isfinite(sig_mv)):
        raise ValueError(f"Non-finite values found after WFDB conversion in {hea_path}")

    # Verify Einthoven's algebraic identity I + III = II on real recording (diagnostic QC telemetry)
    einthoven_err = float(
        np.max(np.abs(sig_mv[:, LEAD_IDX["I"]] + sig_mv[:, LEAD_IDX["III"]] - sig_mv[:, LEAD_IDX["II"]]))
    )

    meta = WfdbSignalMeta(
        record_name=record_name,
        fs=fs,
        n_samples=n_samples,
        n_channels=12,
        raw_leads=tuple(raw_leads),
        canonical_leads=LEAD_NAMES,
        gains_per_mv=tuple(gains_per_mv),
        baselines=tuple(baselines),
        units=tuple(units),
        checksum_verified=ck_ok,
        einthoven_max_err_mv=round(einthoven_err, 5),
    )
    return sig_mv, meta


def parse_mit_delineation(ann_path: Path) -> list[tuple[int, str]]:
    """Decode standard MIT WFDB binary delineation file (e.g., LUDB `1.ii`) into `(sample_idx, symbol)` pairs."""
    data = ann_path.read_bytes()
    i = 0
    t = 0
    events: list[tuple[int, str]] = []
    while i + 1 < len(data):
        word = data[i] | (data[i + 1] << 8)
        i += 2
        code = (word >> 10) & 0x3F
        ival = word & 0x3FF
        if code == 0 and ival == 0:
            break
        if code == 59:  # SKIP: 4-byte PDP-11 middle-endian signed int32
            if i + 4 > len(data):
                break
            b0, b1, b2, b3 = data[i], data[i + 1], data[i + 2], data[i + 3]
            i += 4
            val = (b1 << 24) | (b0 << 16) | (b3 << 8) | b2
            if val >= 0x80000000:
                val -= 0x100000000
            t += val
        elif code in (60, 61, 62):  # NUM, SUB, CHN
            continue
        elif code == 63:  # AUX string (padded to even bytes)
            i += ival + (ival % 2)
        else:
            t += ival
            sym = _MIT_CODES.get(code)
            if sym is not None:
                events.append((t, sym))
    return events


def extract_ludb_expert_measurements(
    record_base: Path,
    *,
    fs: float = 500.0,
    leads: tuple[str, ...] = ("ii", "v1", "v5", "i", "avf"),
) -> dict[str, Any]:
    """Extract independent cardiologist-annotated HR, QRS, QT, and QTc (Fridericia) from LUDB delineation files.

    Explicitly tags `annotation_provenance = "ludb_cardiologist_delineation"` so expert measurements
    are never conflated with automated DSP outputs.
    """
    rr_list: list[float] = []
    qrs_list: list[float] = []
    qt_list: list[float] = []
    leads_used: list[str] = []

    for ld in leads:
        ann_path = record_base.with_suffix(f".{ld}")
        if not ann_path.exists():
            continue
        events = parse_mit_delineation(ann_path)
        if not events:
            continue
        leads_used.append(ld.upper())

        # Extract R-peaks (symbol 'N'), QRS intervals ('(', 'N', ')'), and QT intervals ('(' before N -> ')' after t)
        r_peaks = [pos for pos, sym in events if sym == "N"]
        if len(r_peaks) >= 2:
            for r0, r1 in zip(r_peaks[:-1], r_peaks[1:], strict=True):
                rr_s = (r1 - r0) / fs
                if 0.25 <= rr_s <= 2.5:
                    rr_list.append(rr_s)

        for idx, (pos, sym) in enumerate(events):
            if sym != "N":
                continue
            # Look immediately backward for '(' and forward for ')'
            qrs_on = events[idx - 1][0] if idx > 0 and events[idx - 1][1] == "(" else None
            qrs_off = events[idx + 1][0] if idx + 1 < len(events) and events[idx + 1][1] == ")" else None
            if qrs_on is not None and qrs_off is not None:
                qrs_ms = (qrs_off - qrs_on) * 1000.0 / fs
                if 40.0 <= qrs_ms <= 260.0:
                    qrs_list.append(qrs_ms)
            # Search forward up to next beat for T-wave offset (sequence '(', 't', ')')
            if qrs_on is not None:
                for j in range(idx + 1, min(len(events) - 1, idx + 8)):
                    if events[j][1] == "N":
                        break
                    if events[j][1] == "t" and events[j + 1][1] == ")":
                        t_off = events[j + 1][0]
                        qt_ms = (t_off - qrs_on) * 1000.0 / fs
                        if 200.0 <= qt_ms <= 750.0:
                            qt_list.append(qt_ms)
                        break

    if not rr_list or not qrs_list or not qt_list:
        return {
            "complete": False,
            "annotation_provenance": "ludb_cardiologist_delineation",
            "leads_used": leads_used,
        }

    rr_med = float(np.median(rr_list))
    hr_bpm = 60.0 / rr_med
    qrs_ms = float(np.median(qrs_list))
    qt_ms = float(np.median(qt_list))
    qtc_ms = qt_ms / (rr_med ** (1.0 / 3.0))  # Fridericia (AHA/ACC/HRS recommended)

    return {
        "complete": True,
        "annotation_provenance": "ludb_cardiologist_delineation",
        "leads_used": leads_used,
        "n_rr_beats": len(rr_list),
        "n_qrs_beats": len(qrs_list),
        "n_qt_beats": len(qt_list),
        "hr_bpm": round(hr_bpm, 2),
        "qrs_ms": round(qrs_ms, 2),
        "qt_ms": round(qt_ms, 2),
        "qtc_ms": round(qtc_ms, 2),
    }
