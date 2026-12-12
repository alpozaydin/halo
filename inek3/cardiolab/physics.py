"""Pure NumPy/SciPy 12-lead ECG physics, artifact transformations, and independent DSP reference.

Implements Pilot 1's objectively verifiable physiological signal mechanics:
  1. Standard 12-lead algebra (Einthoven I + III = II, Goldberger aVR + aVL + aVF = 0,
     Wilson Central Terminal WCT = (RA + LA + LL)/3, exact rank-8 consistency).
  2. Exact limb-electrode reversal operators:
       - Invertible active-limb swaps (LA-RA, LA-LL, RA-LL): WCT invariant, V1-V6 unchanged.
       - Non-invertible RL-involved swaps (RA-RL, LA-RL): limb rank collapses to 1 (flatline lead),
         WCT shifts by +II/3 or +III/3, contaminating V1-V6!
       - Dextrocardia phenocopy: limb leads mirror LA-RA swap AND V1-V6 exhibit reverse R progression
         (making V1-V6 acquisition strictly necessary to disambiguate LA-RA swap vs dextrocardia!).
  3. Recoverable noise corruption: 50/60 Hz mains + 2nd harmonic + 0.25 Hz respiratory baseline drift.
  4. Conditional speed/gain identifiability: 2x sampling-rate metadata corruption WITH vs WITHOUT
     a standard IEC 60601-2-25 1.0 mV x 200 ms calibration square pulse.
  5. Unrecoverable / non-ECG controls: ADC rail clipping, flatline dropout, and synthetic non-ECG
     waveforms (`trace_other`: EEG-like alpha/delta, PPG-like pulses, EMG bursts, damped sinusoids).
  6. Independent reference DSP verifier (used both for independent grading outside the model sandbox
     and as the conventional DSP baseline in evaluation — never imported by model code).
"""

from __future__ import annotations

import base64
import io
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal as sp_signal
from scipy.interpolate import CubicSpline

LEAD_NAMES: tuple[str, ...] = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
LEAD_IDX: dict[str, int] = {name: i for i, name in enumerate(LEAD_NAMES)}
SCREENING_LEADS: tuple[str, ...] = ("II", "V1")
LIMB_LEADS: tuple[str, ...] = ("I", "II", "III", "aVR", "aVL", "aVF")
PRECORDIAL_LEADS: tuple[str, ...] = ("V1", "V2", "V3", "V4", "V5", "V6")


def limb_from_I_II(lead_i: np.ndarray, lead_ii: np.ndarray) -> np.ndarray:
    """Construct all 6 exact Einthoven/Goldberger limb leads from independent (I, II)."""
    lead_iii = lead_ii - lead_i
    avr = -0.5 * (lead_i + lead_ii)
    avl = 0.5 * (lead_i - lead_iii)
    avf = 0.5 * (lead_ii + lead_iii)
    return np.stack([lead_i, lead_ii, lead_iii, avr, avl, avf], axis=-1)


def synthesize_12lead_ecg(
    rng: np.random.Generator,
    *,
    hr_bpm: float = 72.0,
    qrs_ms: float = 92.0,
    qt_ms: float = 400.0,
    axis_deg: float = 35.0,
    afib: bool = False,
    st_elev_mv: float = 0.0,
    lvh_scale: float = 1.0,
    fs: float = 500.0,
    duration_s: float = 10.0,
    noise_mv: float = 0.015,
) -> tuple[np.ndarray, dict[str, float]]:
    """Synthesize a clean, physically rank-8-consistent 12-lead ECG waveform (N, 12) in mV.

    Produces realistic P-QRS-T morphology with controllable HR, QRS width, QT interval,
    frontal QRS axis (via exact hexaxial projection), optional AFIB irregular RR + f-waves,
    optional anterior ST elevation, and calibrated precordial R-wave progression V1 -> V6.
    """
    n_samples = int(round(fs * duration_s))
    t = np.arange(n_samples, dtype=np.float64) / fs

    # Generate beat arrival times
    mean_rr = 60.0 / float(hr_bpm)
    beat_times: list[float] = []
    cur_t = float(rng.uniform(0.25, min(0.75, 0.8 * mean_rr)))
    while cur_t < duration_s - 0.15:
        beat_times.append(cur_t)
        if afib:
            # Irregularly irregular RR with CV ~ 0.18–0.24
            rr = mean_rr * float(np.clip(rng.normal(1.0, 0.20), 0.55, 1.65))
        else:
            # Mild physiological respiratory sinus variation (~2%)
            rr = mean_rr * (1.0 + 0.02 * math.sin(2.0 * math.pi * 0.22 * cur_t))
        cur_t += rr

    actual_rrs = np.diff(beat_times) if len(beat_times) >= 2 else np.array([mean_rr])
    actual_hr = float(60.0 / np.mean(actual_rrs))
    actual_rr_mean = float(np.mean(actual_rrs))
    actual_qtc_frid = float(qt_ms / (actual_rr_mean ** (1.0 / 3.0)))

    # Wave timing parameters in seconds
    qrs_s = qrs_ms / 1000.0
    qt_s = qt_ms / 1000.0
    # Gaussian sigmas matched so total wave width (onset-to-offset ~ 4*sigma) matches qrs_s / qt_s
    sig_p = 0.022
    sig_q = 0.14 * qrs_s
    sig_r = 0.18 * qrs_s
    sig_s = 0.15 * qrs_s
    sig_t = max(0.032, 0.14 * qt_s)

    # Frontal projection of main QRS vector (E_x = I, E_y = (2/sqrt(3))*aVF)
    theta = math.radians(axis_deg)
    ex_qrs = math.cos(theta)
    ey_qrs = math.sin(theta)
    # Normal sinus P-wave axis ~ +45 deg (upright in I and II, negative in aVR)
    p_theta = math.radians(45.0)
    ex_p, ey_p = math.cos(p_theta), math.sin(p_theta)
    # T-wave axis roughly concordant with QRS
    t_theta = math.radians(axis_deg * 0.75 + 10.0)
    ex_t, ey_t = math.cos(t_theta), math.sin(t_theta)

    # Build basis templates for Ex (Lead I), Ey (vertical axis -> Lead II = 0.5*Ex + (sqrt(3)/2)*Ey)
    ex = np.zeros(n_samples, dtype=np.float64)
    ey = np.zeros(n_samples, dtype=np.float64)
    prec = np.zeros((n_samples, 6), dtype=np.float64)

    # Standard precordial R/S progression from V1 (rS) -> V4-V5 (dominant R) -> V6 (qR)
    prec_r = np.array([0.22, 0.48, 0.90, 1.35, 1.45, 1.15]) * lvh_scale
    prec_s = np.array([-1.05, -0.95, -0.55, -0.25, -0.10, -0.05]) * lvh_scale
    prec_p = np.array([0.04, 0.06, 0.08, 0.09, 0.09, 0.08])
    prec_t = np.array([-0.05, 0.22, 0.34, 0.36, 0.30, 0.24])
    prec_st = np.array([0.4, 1.0, 1.0, 0.8, 0.3, 0.1]) * st_elev_mv

    for bt in beat_times:
        dt = t - bt
        # P wave (absent in AFIB)
        if not afib:
            p_wave = 0.14 * np.exp(-0.5 * ((dt + 0.155) / sig_p) ** 2)
            ex += ex_p * p_wave
            ey += ey_p * p_wave
            prec += p_wave[:, None] * prec_p[None, :]

        # QRS complex (centered at bt; onset at bt - 0.5*qrs_s, offset at bt + 0.5*qrs_s)
        q_env = np.exp(-0.5 * ((dt + 0.28 * qrs_s) / sig_q) ** 2)
        r_env = np.exp(-0.5 * (dt / sig_r) ** 2)
        s_env = np.exp(-0.5 * ((dt - 0.28 * qrs_s) / sig_s) ** 2)

        qrs_front = -0.12 * q_env + 1.20 * lvh_scale * r_env - 0.18 * s_env
        ex += ex_qrs * qrs_front
        ey += ey_qrs * qrs_front

        for k in range(6):
            prec[:, k] += prec_r[k] * r_env + prec_s[k] * s_env

        # ST segment plateau (between J-point bt + 0.5*qrs_s and T-wave onset)
        if abs(st_elev_mv) > 1e-4:
            j_pt = bt + 0.50 * qrs_s
            st_mid = bt + 0.50 * qrs_s + 0.06
            st_env = np.exp(-0.5 * ((t - st_mid) / 0.045) ** 2) * (t >= j_pt - 0.01)
            prec += st_env[:, None] * prec_st[None, :]
            ey += 0.2 * st_elev_mv * st_env

        # T wave (offset around bt - 0.5*qrs_s + qt_s -> peak at onset + qt_s - 2*sig_t)
        t_peak = bt - 0.5 * qrs_s + qt_s - 2.0 * sig_t
        t_wave = 0.28 * np.exp(-0.5 * ((t - t_peak) / sig_t) ** 2)
        ex += ex_t * t_wave
        ey += ey_t * t_wave
        prec += t_wave[:, None] * prec_t[None, :]

    if afib:
        # Broadband 5–8 Hz fibrillatory f-waves prominent in V1 and II
        f_wave = np.zeros(n_samples, dtype=np.float64)
        for freq in (5.2, 6.4, 7.3, 8.1):
            phase = float(rng.uniform(0, 2.0 * math.pi))
            amp = float(rng.uniform(0.018, 0.035))
            f_wave += amp * np.sin(2.0 * math.pi * freq * t + phase)
        ey += 0.7 * f_wave
        prec[:, 0] += 1.4 * f_wave

    # Exact hexaxial conversion: Lead I = Ex, Lead II = 0.5*Ex + (sqrt(3)/2)*Ey
    lead_i = ex
    lead_ii = 0.5 * ex + (math.sqrt(3.0) / 2.0) * ey
    limbs = limb_from_I_II(lead_i, lead_ii)
    sig12 = np.concatenate([limbs, prec], axis=-1)

    if noise_mv > 0.0:
        sig12 = sig12 + rng.normal(0.0, noise_mv, size=sig12.shape)

    meas = {
        "hr_bpm": round(actual_hr, 2),
        "qrs_ms": round(float(qrs_ms), 2),
        "qt_ms": round(float(qt_ms), 2),
        "qtc_ms": round(actual_qtc_frid, 2),
        "axis_deg": round(float(axis_deg), 2),
    }
    return sig12.astype(np.float32), meas


def apply_lead_reversal(sig12: np.ndarray, reversal: str) -> np.ndarray:
    """Apply exact Batchvarov/Malik (2007) limb-electrode reversal transformations."""
    s = sig12.astype(np.float64).copy()
    I, II, III, aVR, aVL, aVF = s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 4], s[:, 5]
    V = s[:, 6:12]

    if reversal == "none":
        return sig12.astype(np.float32).copy()
    if reversal == "la_ra_swap":
        # WCT invariant -> V1-V6 unchanged; invertible
        limbs = limb_from_I_II(-I, III)
        return np.concatenate([limbs, V], axis=-1).astype(np.float32)
    if reversal == "la_ll_swap":
        # WCT invariant -> V1-V6 unchanged; invertible
        limbs = limb_from_I_II(II, I)
        return np.concatenate([limbs, V], axis=-1).astype(np.float32)
    if reversal == "ra_ll_swap":
        # WCT invariant -> V1-V6 unchanged; invertible
        limbs = limb_from_I_II(-III, -II)
        return np.concatenate([limbs, V], axis=-1).astype(np.float32)
    if reversal == "dextrocardia_phenocopy":
        # Mirror-image situs inversus: limb leads mirror LA-RA swap AND V1-V6 reverse R progression!
        limbs = limb_from_I_II(-I, III)
        # Reverse & progressively attenuate precordial leads from V1 (largest) -> V6 (diminished)
        v_dextro = V[:, ::-1] * np.array([1.05, 0.90, 0.72, 0.55, 0.38, 0.25])[None, :]
        return np.concatenate([limbs, v_dextro], axis=-1).astype(np.float32)
    if reversal == "ra_rl_swap":
        # Non-invertible: phi_RA grounded (lost), Lead II ~ 0, delta_WCT = +II/3 contaminates V1-V6!
        I_p = -III
        II_p = np.zeros_like(II)
        limbs = limb_from_I_II(I_p, II_p)
        V_p = V - (II[:, None] / 3.0)
        return np.concatenate([limbs, V_p], axis=-1).astype(np.float32)
    if reversal == "la_rl_swap":
        # Non-invertible: phi_LA grounded (lost), Lead III ~ 0, delta_WCT = +III/3 contaminates V1-V6!
        I_p = II
        II_p = II
        limbs = limb_from_I_II(I_p, II_p)
        V_p = V - (III[:, None] / 3.0)
        return np.concatenate([limbs, V_p], axis=-1).astype(np.float32)
    raise ValueError(f"Unsupported lead reversal: {reversal!r}")


def apply_mains_and_drift(
    sig12: np.ndarray,
    rng: np.random.Generator,
    *,
    fs: float = 500.0,
    mains_hz: float | None = None,
    mains_mv: float | None = None,
    drift_hz: float = 0.25,
    drift_mv: float | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Inject realistic 50/60 Hz mains (+ 2nd harmonic) and 0.25 Hz respiratory baseline wander."""
    n = sig12.shape[0]
    t = np.arange(n, dtype=np.float64) / fs
    f_mains = float(mains_hz if mains_hz is not None else rng.choice([50.0, 60.0]))
    a_mains = float(mains_mv if mains_mv is not None else rng.uniform(0.35, 0.85))
    a_drift = float(drift_mv if drift_mv is not None else rng.uniform(0.35, 0.75))

    s = sig12.astype(np.float64).copy()
    for c in range(12):
        ph1 = float(rng.uniform(0, 2.0 * math.pi))
        ph2 = float(rng.uniform(0, 2.0 * math.pi))
        ph_d = float(rng.uniform(0, 2.0 * math.pi))
        lead_scale = float(rng.uniform(0.75, 1.25))
        mains = lead_scale * a_mains * (
            np.sin(2.0 * math.pi * f_mains * t + ph1) + 0.15 * np.sin(2.0 * math.pi * 2.0 * f_mains * t + ph2)
        )
        drift = lead_scale * a_drift * np.sin(2.0 * math.pi * drift_hz * t + ph_d)
        s[:, c] += mains + drift

    return s.astype(np.float32), {"mains_hz": f_mains, "mains_mv": round(a_mains, 3), "drift_hz": drift_hz, "drift_mv": round(a_drift, 3)}


def build_iec_calibration_pulse(
    *,
    true_fs: float = 500.0,
    gain_scale: float = 1.0,
    duration_s: float = 1.0,
) -> np.ndarray:
    """Standard IEC 60601-2-25 1.0 mV x 200 ms calibration square pulse sampled at `true_fs`."""
    n = int(round(true_fs * duration_s))
    pulse = np.zeros(n, dtype=np.float32)
    start = int(round(0.20 * true_fs))
    width = int(round(0.20 * true_fs))  # exactly 200 ms at true_fs!
    pulse[start : start + width] = float(1.0 * gain_scale)
    return pulse


def apply_dropout_or_clipping(sig12: np.ndarray, rng: np.random.Generator, mode: str) -> np.ndarray:
    """Create exact same-shape unrecoverable dropout or ADC rail saturation."""
    if mode == "flatline_noise":
        return rng.normal(0.0, 0.004, size=sig12.shape).astype(np.float32)
    if mode == "rail_clipping":
        # Amplify 12x and hard-clip at +/- 5.0 mV across >= 8 leads (destroys peaks/ST/QRS)
        clipped = np.clip(sig12.astype(np.float64) * 14.0, -5.0, 5.0)
        # Saturate 8 leads heavily to +/- 5 mV rail
        for c in range(8):
            clipped[:, c] = np.where(clipped[:, c] >= 0.0, 5.0, -5.0)
        return clipped.astype(np.float32)
    raise ValueError(f"Unknown dropout mode: {mode!r}")


def synthesize_non_ecg_trace(rng: np.random.Generator, kind: str, fs: float = 500.0, duration_s: float = 10.0) -> np.ndarray:
    """Synthesize realistic non-ECG 12-channel oscillatory traces (`trace_other`: EEG, PPG, EMG, sinusoid)."""
    n = int(round(fs * duration_s))
    t = np.arange(n, dtype=np.float64) / fs
    out = np.zeros((n, 12), dtype=np.float64)
    if kind == "eeg_alpha_delta":
        for c in range(12):
            f_alpha = float(rng.uniform(8.5, 11.5))
            f_delta = float(rng.uniform(1.5, 3.5))
            out[:, c] = (
                0.08 * np.sin(2 * math.pi * f_alpha * t + rng.uniform(0, 6.28))
                + 0.12 * np.sin(2 * math.pi * f_delta * t + rng.uniform(0, 6.28))
                + rng.normal(0, 0.04, size=n)
            )
    elif kind == "ppg_pleth":
        # Smooth arterial pulse wave (no sharp QRS high-frequency component)
        f_hr = float(rng.uniform(1.0, 1.8))
        for c in range(12):
            ph = float(rng.uniform(0, 0.2))
            base = 0.6 * np.sin(2 * math.pi * f_hr * t + ph) + 0.25 * np.sin(4 * math.pi * f_hr * t + ph - 0.7)
            out[:, c] = base + rng.normal(0, 0.02, size=n)
    elif kind == "emg_burst":
        # High-frequency stochastic muscle noise bursts (30-140 Hz)
        b, a = sp_signal.butter(3, [30.0 / (fs / 2), 140.0 / (fs / 2)], btype="bandpass")
        for c in range(12):
            raw = rng.normal(0, 0.4, size=n)
            env = 0.3 + 0.7 * (np.sin(2 * math.pi * 0.4 * t + rng.uniform(0, 6.28)) > 0.2)
            out[:, c] = sp_signal.filtfilt(b, a, raw) * env
    else:  # damped_sinusoid
        for c in range(12):
            f0 = float(rng.uniform(3.0, 18.0))
            out[:, c] = 0.8 * np.exp(-0.25 * t) * np.sin(2 * math.pi * f0 * t + rng.uniform(0, 6.28))
    return out.astype(np.float32)


def pack_partial_npz_b64(
    sig12: np.ndarray,
    acquired_leads: list[str],
    *,
    reported_fs: float,
    calibration_strip: np.ndarray | None = None,
) -> str:
    """Serialize ONLY currently acquired channels (+ optional cal strip) to anonymized base64 .npz.

    Strictly contains ZERO ground-truth labels, ecg_id, patient_id, or metadata leaks!
    """
    indices = [LEAD_IDX[name] for name in acquired_leads]
    sub = np.ascontiguousarray(sig12[:, indices], dtype=np.float32)
    buf = io.BytesIO()
    payload: dict[str, Any] = {
        "signal": sub,
        "leads": np.array(acquired_leads),
        "fs_reported": np.array(float(reported_fs), dtype=np.float64),
    }
    if calibration_strip is not None:
        payload["calibration_strip"] = np.ascontiguousarray(calibration_strip, dtype=np.float32)
    np.savez_compressed(buf, **payload)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def circular_angle_diff_deg(a_deg: float, b_deg: float) -> float:
    """Exact circular angular difference in [0, 180] degrees."""
    d = (float(a_deg) - float(b_deg) + 180.0) % 360.0 - 180.0
    return abs(d)


def clean_mains_and_drift_reference(sig12: np.ndarray, fs: float = 500.0) -> np.ndarray:
    """Independent clinical-grade reference filter: zero-phase 50/60 Hz notch + cubic-spline knot baseline removal.

    Avoids the broken 0.05 Hz HPF (passes 99.8% of 0.25 Hz drift) AND avoids causal 0.5 Hz ST distortion!
    """
    s = sig12.astype(np.float64).copy()
    n = s.shape[0]
    # 1. Detect narrowband 50 or 60 Hz peak via Welch/FFT PSD across leads
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    psd = np.mean(np.abs(np.fft.rfft(s, axis=0)) ** 2, axis=1)
    for f0 in (50.0, 60.0):
        band = (freqs >= f0 - 1.5) & (freqs <= f0 + 1.5)
        ref_band = ((freqs >= f0 - 8.0) & (freqs <= f0 - 3.0)) | ((freqs >= f0 + 3.0) & (freqs <= f0 + 8.0))
        if np.any(band) and np.any(ref_band) and np.max(psd[band]) > 8.0 * np.median(psd[ref_band]):
            for harm in (f0, 2.0 * f0):
                if harm < 0.48 * fs:
                    b_n, a_n = sp_signal.iirnotch(harm, Q=30.0, fs=fs)
                    s = sp_signal.filtfilt(b_n, a_n, s, axis=0)

    # 2. Textbook Meyer-Keiser (1977) PR-segment isoelectric cubic-spline baseline removal:
    # Detect R-peaks on 5-25 Hz bandpass, place knots at PR segment (R - 75 ms, the AHA/ACC/HRS
    # isoelectric reference even during severe STEMI ST elevation!), with fallback to 0.5s quiet windows.
    nyq = 0.5 * fs
    b_bp, a_bp = sp_signal.butter(2, [min(5.0 / nyq, 0.9), min(25.0 / nyq, 0.95)], btype="bandpass")
    qrs_env = np.sqrt(np.mean(sp_signal.filtfilt(b_bp, a_bp, s, axis=0) ** 2, axis=1))
    peaks, _ = sp_signal.find_peaks(
        qrs_env,
        distance=max(1, int(round(0.28 * fs))),
        height=max(0.06, float(np.mean(qrs_env) + 1.4 * np.std(qrs_env))),
    )

    knot_x: list[float] = []
    knot_y: list[list[float]] = [[] for _ in range(s.shape[1])]
    pr_offset = int(round(0.085 * fs))
    pr_half = max(2, int(round(0.015 * fs)))

    if len(peaks) >= 4:
        for pk in peaks:
            center = int(pk) - pr_offset
            lo = max(0, center - pr_half)
            hi = min(n, center + pr_half + 1)
            if hi - lo >= 2:
                knot_x.append(float(0.5 * (lo + hi - 1)))
                for c in range(s.shape[1]):
                    knot_y[c].append(float(np.median(s[lo:hi, c])))
    else:
        win = max(16, int(round(0.5 * fs)))
        deriv_energy = np.mean(np.abs(np.diff(s, axis=0, prepend=s[:1])), axis=1)
        for start in range(0, n, win):
            end = min(n, start + win)
            if end - start < 8:
                continue
            seg_e = deriv_energy[start:end]
            thresh = np.quantile(seg_e, 0.30)
            quiet = np.where(seg_e <= thresh)[0] + start
            knot_x.append(float(np.median(quiet)))
            for c in range(s.shape[1]):
                knot_y[c].append(float(np.median(s[quiet, c])))

    if len(knot_x) >= 4:
        t_idx = np.arange(n, dtype=np.float64)
        kx = np.array(knot_x, dtype=np.float64)
        for c in range(s.shape[1]):
            cs = CubicSpline(kx, np.array(knot_y[c], dtype=np.float64), bc_type="natural", extrapolate=True)
            # Clamp edge extrapolation cleanly to boundary spline slope/value to avoid cubic blowup at t=0 / t=end
            t_clamped = np.clip(t_idx, kx[0], kx[-1])
            s[:, c] -= cs(t_clamped)
    return s.astype(np.float32)


def reference_dsp_analyze(sig12: np.ndarray, fs: float = 500.0) -> dict[str, Any]:
    """Independent reference 12-lead ECG analyzer (outside model sandbox) for verification & baseline."""
    s = sig12.astype(np.float64)
    n, n_ch = s.shape

    # QC checks
    lead_stds = np.std(s, axis=0)
    flat_leads = int(np.sum(lead_stds < 0.015))
    clip_frac = float(np.mean(np.abs(s) >= 4.95))
    # Einthoven / Goldberger algebraic consistency (if 12 leads present)
    # High-frequency QRS peakedness (kurtosis) distinguishes ECG from smooth PPG/EEG/sinusoids
    s_clean = clean_mains_and_drift_reference(s, fs=fs)
    # Bandpass 5–25 Hz for R-peak detection
    nyq = 0.5 * fs
    b_bp, a_bp = sp_signal.butter(2, [min(5.0 / nyq, 0.9), min(25.0 / nyq, 0.95)], btype="bandpass")
    qrs_env = np.sqrt(np.mean(sp_signal.filtfilt(b_bp, a_bp, s_clean, axis=0) ** 2, axis=1))
    kurt = float(np.mean(((qrs_env - np.mean(qrs_env)) / (np.std(qrs_env) + 1e-9)) ** 4))

    # Peak detection
    min_dist = max(1, int(round(0.28 * fs)))
    height = max(0.06, float(np.mean(qrs_env) + 1.5 * np.std(qrs_env)))
    peaks, _ = sp_signal.find_peaks(qrs_env, distance=min_dist, height=height)

    if len(peaks) >= 2:
        rrs = np.diff(peaks) / fs
        hr_bpm = float(60.0 / np.median(rrs))
        rr_cv = float(np.std(rrs) / (np.mean(rrs) + 1e-9))
    else:
        hr_bpm = float("nan")
        rr_cv = float("nan")

    # Frontal QRS axis using exact hexaxial formula atan2((2/sqrt(3))*aVF, I) around R peaks
    axis_deg = float("nan")
    if n_ch == 12 and len(peaks) >= 2:
        win_q = int(round(0.045 * fs))
        net_i_list, net_avf_list = [], []
        for pk in peaks:
            if pk - win_q >= 0 and pk + win_q < n:
                seg_i = s_clean[pk - win_q : pk + win_q, LEAD_IDX["I"]]
                seg_avf = s_clean[pk - win_q : pk + win_q, LEAD_IDX["aVF"]]
                net_i_list.append(float(np.trapezoid(seg_i)))
                net_avf_list.append(float(np.trapezoid(seg_avf)))
        if net_i_list:
            mi = float(np.median(net_i_list))
            mavf = float(np.median(net_avf_list))
            axis_deg = float(math.degrees(math.atan2((2.0 / math.sqrt(3.0)) * mavf, mi)))

    return {
        "flat_leads": flat_leads,
        "clip_frac": round(clip_frac, 4),
        "qrs_env_kurtosis": round(kurt, 2),
        "n_peaks": int(len(peaks)),
        "hr_bpm": round(hr_bpm, 2) if math.isfinite(hr_bpm) else None,
        "rr_cv": round(rr_cv, 4) if math.isfinite(rr_cv) else None,
        "axis_deg": round(axis_deg, 2) if math.isfinite(axis_deg) else None,
    }


def evaluate_reconstruction_st_fidelity(
    recovered: np.ndarray, clean_ref: np.ndarray, fs: float = 500.0
) -> dict[str, float]:
    """Verify pathology-preserving denoising (defeats all-zero & ST-destroying 0.5 Hz shortcuts!)."""
    rec = recovered.astype(np.float64)
    ref = clean_ref.astype(np.float64)
    if rec.shape != ref.shape or not np.all(np.isfinite(rec)):
        return {"valid": 0.0, "corr": 0.0, "st_mae_mv": 9.9, "rms_ratio": 0.0}

    ref_std = float(np.std(ref))
    rec_std = float(np.std(rec))
    if rec_std < 1e-4 or ref_std < 1e-4:
        # All-zero or constant reconstruction -> strictly 0!
        return {"valid": 0.0, "corr": 0.0, "st_mae_mv": 9.9, "rms_ratio": 0.0}

    # Global morphology Pearson correlation
    corr = float(np.corrcoef(rec.ravel(), ref.ravel())[0, 1])
    # Low-frequency (< 4 Hz) ST-T residual error across leads (catches causal 0.5 Hz ST shift!)
    nyq = 0.5 * fs
    b_lp, a_lp = sp_signal.butter(2, min(4.0 / nyq, 0.9), btype="lowpass")
    diff_lf = sp_signal.filtfilt(b_lp, a_lp, rec - ref, axis=0)
    # Trim 0.5s edges for steady-state ST error
    pad = int(round(0.5 * fs))
    st_mae_mv = float(np.mean(np.abs(diff_lf[pad:-pad]))) if rec.shape[0] > 2 * pad else float(np.mean(np.abs(diff_lf)))
    rms_ratio = rec_std / ref_std
    return {
        "valid": 1.0,
        "corr": round(corr, 4),
        "st_mae_mv": round(st_mae_mv, 4),
        "rms_ratio": round(rms_ratio, 4),
    }


def _resolve_local_npz_path(record_id: str) -> Path:
    """Resolve a portable relative or absolute local NPZ path using CARDIOLAB_DATA_ROOT if set."""
    p = Path(record_id)
    if p.is_absolute() and p.exists():
        return p
    env_root = os.environ.get("CARDIOLAB_DATA_ROOT")
    if env_root:
        cand = Path(env_root) / p
        if cand.exists():
            return cand
    for base in (Path("/outputs/data_real_ecg"), Path.cwd(), Path.cwd() / "data_real_ecg"):
        cand = base / p
        if cand.exists():
            return cand
    return p


def materialize_episode_signals(
    spec: Any,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Deterministically reconstruct `(observed_sig12, clean_ref_sig12, cal_strip)` from an `EpisodeSpec`."""
    rng = np.random.default_rng(int(spec.seed))
    corr = spec.corruption_params or {}

    if spec.task_family == "non_ecg_trace_other":
        kind = str(corr.get("non_ecg_kind", "eeg_alpha_delta"))
        obs = synthesize_non_ecg_trace(rng, kind=kind, fs=float(spec.true_fs))
        return obs, None, None

    if spec.source_kind == "local_npz" and spec.source_record_id:
        data = np.load(_resolve_local_npz_path(spec.source_record_id))
        clean = np.asarray(data["signal"], dtype=np.float32)
    else:
        sp = spec.synthesis_params or {}
        clean, _ = synthesize_12lead_ecg(
            rng,
            hr_bpm=float(sp.get("hr_bpm", 72.0)),
            qrs_ms=float(sp.get("qrs_ms", 92.0)),
            qt_ms=float(sp.get("qt_ms", 400.0)),
            axis_deg=float(sp.get("axis_deg", 35.0)),
            afib=bool(sp.get("afib", False)),
            st_elev_mv=float(sp.get("st_elev_mv", 0.0)),
            lvh_scale=float(sp.get("lvh_scale", 1.0)),
            fs=float(spec.true_fs),
            duration_s=float(sp.get("duration_s", 10.0)),
            noise_mv=float(sp.get("noise_mv", 0.015)),
        )

    obs = clean.copy()
    cal_strip: np.ndarray | None = None
    if spec.has_calibration_strip:
        cal_strip = build_iec_calibration_pulse(
            true_fs=float(spec.true_fs),
            gain_scale=float(corr.get("gain_scale", 1.0)),
        )

    if spec.task_family in ("lead_reversal_invertible", "dextrocardia_control", "non_invertible_rl_swap"):
        rev = str(corr.get("reversal", "la_ra_swap"))
        obs = apply_lead_reversal(clean, rev)
    elif spec.task_family == "recoverable_noise_drift":
        obs, _ = apply_mains_and_drift(
            clean,
            rng,
            fs=float(spec.true_fs),
            mains_hz=corr.get("mains_hz"),
            mains_mv=corr.get("mains_mv"),
            drift_hz=float(corr.get("drift_hz", 0.25)),
            drift_mv=corr.get("drift_mv"),
        )
    elif spec.task_family == "unrecoverable_dropout_clip":
        mode = str(corr.get("dropout_mode", "rail_clipping"))
        obs = apply_dropout_or_clipping(clean, rng, mode=mode)

    gain_scale = float(corr.get("gain_scale", 1.0))
    if abs(gain_scale - 1.0) > 1e-6:
        obs = (obs * gain_scale).astype(np.float32)

    return obs, clean, cal_strip


def materialize_canary_signal(spec: Any) -> tuple[np.ndarray, np.ndarray | None]:
    """Build an independent counterfactual ECG waveform shifted far from the episode's HR & axis."""
    cp = spec.canary_params or {}
    c_seed = int(cp.get("seed", int(spec.seed) ^ 0x5A3C91))
    rng = np.random.default_rng(c_seed)
    base_hr = float((spec.synthesis_params or {}).get("hr_bpm", 72.0))
    base_axis = float((spec.synthesis_params or {}).get("axis_deg", 35.0))
    canary_hr = float(cp.get("hr_bpm", 128.0 if base_hr < 95.0 else 52.0))
    canary_axis = float(cp.get("axis_deg", -45.0 if base_axis > 0.0 else 75.0))
    canary_qrs = float(cp.get("qrs_ms", 132.0))
    canary_qt = float(cp.get("qt_ms", 355.0))

    sig, _ = synthesize_12lead_ecg(
        rng,
        hr_bpm=canary_hr,
        qrs_ms=canary_qrs,
        qt_ms=canary_qt,
        axis_deg=canary_axis,
        afib=False,
        fs=float(spec.true_fs),
        noise_mv=0.01,
    )
    corr = spec.corruption_params or {}
    if spec.task_family == "lead_reversal_invertible":
        sig = apply_lead_reversal(sig, str(corr.get("reversal", "la_ra_swap")))
    elif spec.task_family == "dextrocardia_control":
        sig = apply_lead_reversal(sig, "dextrocardia_phenocopy")
    elif spec.task_family == "recoverable_noise_drift":
        sig, _ = apply_mains_and_drift(
            sig,
            rng,
            fs=float(spec.true_fs),
            mains_hz=corr.get("mains_hz", 50.0),
            mains_mv=0.5,
            drift_mv=0.45,
        )
    cal = build_iec_calibration_pulse(true_fs=float(spec.true_fs)) if spec.has_calibration_strip else None
    return sig, cal
