"""
HOTBOD Unified Fused Deflection Error & Multi-Modal Concordance Metric (VDI).

Implements a scale-aware, coherence-gated physical fusion metric that unifies:
  - Shallow & deep seismic wave-speed residuals (dc/c)
  - Vertical ground deflection / site-resonance amplification (dA in dB)
  - High-pass local gravity residuals (missing mass vs. dense intrusion)
  - GNSS M2 lunar body-tide deflection residuals (local elastic compliance)
  - Wavefield scattering / f-k back-scattering (sharp cavity/fault impedance walls)

Convention for Void / Cave Deflection Index (VDI):
  +VDI (positive) = CAVITY / CAVE / TUNNEL / SOFT VOID signature:
                    slow wave speed (-dc/c) + excess vertical deflection (+dA)
                    + missing mass (-dg_HP) + elevated tidal compliance + high scattering
  -VDI (negative) = DENSE / RIGID INTRUSION ("SUPERGLUE") signature:
                    fast wave speed (+dc/c) + stiff deflection suppression (-dA)
                    + excess mass (+dg_HP)
"""

from __future__ import annotations

import numpy as np


def robust_z(arr: np.ndarray, mask: np.ndarray | None = None, clip: float = 4.5) -> np.ndarray:
    valid = np.isfinite(arr) if mask is None else (mask & np.isfinite(arr))
    if int(np.sum(valid)) < 8:
        return np.zeros_like(arr, dtype=np.float32)
    med = float(np.median(arr[valid]))
    mad = float(np.median(np.abs(arr[valid] - med))) * 1.4826 + 1e-6
    z = (arr - med) / mad
    return np.where(np.isfinite(arr), np.clip(z, -clip, clip), 0.0).astype(np.float32)


def compute_fused_void_index(
    z_speed: np.ndarray,
    z_amp: np.ndarray,
    z_tide: np.ndarray,
    z_scatter: np.ndarray,
    z_grav: np.ndarray | None = None,
    weights: tuple[float, float, float, float] = (0.32, 0.28, 0.14, 0.26),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the concordance-gated HOTBOD Fused Deflection Error Metric (VDI):
        F(x) = e_bar(x) * (0.35 + 0.65 * C(x)) * (1 + 0.25 * max(0, z_scatter(x)))

    Returns:
        vdi:         Signed Fused Void/Deflection Index (+ = Cave/Void/Soft, - = Dense/Rigid)
        concordance: Multi-modal agreement fraction C(x) in [0, 1]
    """
    ws, wa, wt, wg = weights

    # Signed void-evidence channels (+ = void/cavity/soft, - = dense/rigid)
    e_vel = -z_speed
    e_def = z_amp

    channels = [(e_vel, ws), (e_def, wa)]
    if z_grav is not None and np.any(np.isfinite(z_grav)) and np.nanstd(z_grav) > 1e-4:
        e_grav = -z_grav
        channels.append((e_grav, wg))
    else:
        wg = 0.0

    # Tidal compliance anomaly reinforces the polarity indicated by velocity+deflection
    base_pol = np.sign(e_vel + e_def)
    base_pol = np.where(base_pol == 0.0, 1.0, base_pol)
    e_tide = np.maximum(z_tide, 0.0) * base_pol
    channels.append((e_tide, wt))

    w_sum = sum(w for _, w in channels)
    e_bar = sum(e * w for e, w in channels) / max(w_sum, 1e-6)

    # Multi-modal concordance C(x): fraction of active observables agreeing with sign(e_bar)
    main_sign = np.sign(e_bar)
    agree_w = np.zeros_like(e_bar, dtype=np.float32)
    for e, w in channels:
        # Soft agreement in [0, 1] so tiny near-zero values don't flip abruptly
        ag = np.clip(0.5 + 0.5 * np.tanh(e * main_sign * 1.4), 0.0, 1.0)
        agree_w += ag * w
    concordance = (agree_w / max(w_sum, 1e-6)).astype(np.float32)

    # Sharp boundary / cavity-wall scattering boost
    scat_boost = 1.0 + 0.25 * np.clip(z_scatter, 0.0, 3.0)
    vdi = (e_bar * (0.35 + 0.65 * concordance) * scat_boost).astype(np.float32)
    return vdi, concordance


def compute_das_void_index(
    hf_db: np.ndarray,
    mf_db: np.ndarray,
    lf_db: np.ndarray,
    fk_backscatter: np.ndarray,
    lateral_scatter: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Meter-scale DAS Fused Void & Discontinuity Deflection Index (VDI_DAS):
      Combines 4 independent dark-fiber observables:
        1. Shallow high-frequency roof/cavity resonance (8-35 Hz excess dB)
        2. Shallow-over-deep spectral ratio (HF - LF dB: isolates near-surface <40m cavities!)
        3. 2D f-k back-scattered / reflected wave energy (sharp lateral impedance wall!)
        4. Channel-to-channel lateral wavefield incoherence (disrupted propagation across void!)
    """
    z_hf = robust_z(hf_db)
    z_ratio = robust_z(hf_db - lf_db)
    z_fk = robust_z(fk_backscatter)
    z_lat = robust_z(lateral_scatter)

    channels = [(z_hf, 0.30), (z_ratio, 0.25), (z_fk, 0.25), (z_lat, 0.20)]
    e_bar = sum(e * w for e, w in channels)
    agree = sum(np.clip(0.5 + 0.5 * np.tanh(e * np.sign(e_bar) * 1.3), 0.0, 1.0) * w for e, w in channels)
    vdi = (e_bar * (0.35 + 0.65 * agree)).astype(np.float32)
    return vdi, agree.astype(np.float32)
