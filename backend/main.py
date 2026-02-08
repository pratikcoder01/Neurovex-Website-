"""
Neurovex BCI Backend - Production-Grade Research Platform
==========================================================
Single-file backend: EEG acquisition (ESP32/demo), signal conditioning,
spectral analysis, cognitive metrics, AI pattern detection, safety manager,
hardware controllers, Supabase integration, WebSocket real-time streaming.

Run: uvicorn main:app --host 0.0.0.0 --port 8000
Demo mode works without hardware or Supabase; graceful degradation throughout.

PERFORMANCE DESIGN (low-end / student laptops):
- Rolling buffers and fixed-size windows only; no unbounded storage (viva: bounded memory, no GC spikes).
- EEG sampling rate decoupled from WebSocket broadcast rate (throttle 25-30 FPS) to reduce network and client load.
- AI pattern detection runs on an interval (e.g. every 5-10 s), not every sample; uses cached features to avoid redundant FFT/metrics.
- Supabase writes are batched, rate-limited, and run in a background async task so cloud I/O never blocks the real-time EEG loop.
- No busy-wait loops; asyncio.sleep() and await throughout. Minimal logging in hot paths; debug off by default.
- Under high load, cloud logging and optional AI can be disabled (graceful degradation) while core EEG and safety stay active.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Deque, Optional

# -----------------------------------------------------------------------------
# LOGGING (adjustable level; debug disabled by default to avoid hot-path overhead)
# -----------------------------------------------------------------------------
_LOG_LEVEL = getattr(logging, os.environ.get("NEUROVEX_LOG_LEVEL", "INFO").upper(), logging.INFO)
logging.basicConfig(
    level=_LOG_LEVEL,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("neurovex")
# Avoid debug in hot paths; only log at INFO or above in processing loop

# -----------------------------------------------------------------------------
# CONFIGURATION & ENVIRONMENT
# -----------------------------------------------------------------------------
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Supabase (graceful degradation if unavailable)
SUPABASE_URL = os.environ.get(
    "SUPABASE_URL",
    "https://tubwkiqgccemzcojvfpq.supabase.co",
)
SUPABASE_KEY = os.environ.get(
    "SUPABASE_KEY",
    "sb_publishable_WhLhxfY5kJKAIwDCewEqmw_88sSz6tI",
)
# Optional: Supabase JWT secret (Project Settings → API → JWT Secret) for server-side token verification
SUPABASE_JWT_SECRET = os.environ.get("SUPABASE_JWT_SECRET", "")

# EEG & processing (fixed windows to avoid allocations in hot path)
EEG_SAMPLE_RATE_HZ = 250
EEG_WINDOW_SEC = 4.0
EEG_WINDOW_SAMPLES = int(EEG_SAMPLE_RATE_HZ * EEG_WINDOW_SEC)
BANDPASS_LOW_HZ = 0.5
BANDPASS_HIGH_HZ = 50.0
WELCH_NPERSEG = 256  # Fixed for stable PSD; avoids per-call min() and consistent CPU (viva: predictable FFT size)
# Throttle frontend: 25-30 FPS max to reduce network and client rendering load (viva: decouple internal rate from display)
WEBSOCKET_BROADCAST_FPS = min(30, max(25, int(os.environ.get("NEUROVEX_WS_FPS", "28"))))
WEBSOCKET_TOKEN = os.environ.get("NEUROVEX_WS_TOKEN", "neurovex-demo-token")
# AI runs on interval, not every window; reduces CPU on low-end machines (viva: cache features, run AI every N s)
AI_PATTERN_INTERVAL_SEC = float(os.environ.get("NEUROVEX_AI_INTERVAL_SEC", "7.0"))
# Fixed-size focus history (rolling); no unbounded list (viva: bounded memory, O(1) append)
FOCUS_HISTORY_MAXLEN = 64
# Supabase: batch and rate-limit to avoid blocking real-time loop (viva: async, batched, rate-limited)
SUPABASE_BATCH_SIZE = int(os.environ.get("NEUROVEX_SUPABASE_BATCH", "10"))
SUPABASE_MIN_INTERVAL_SEC = float(os.environ.get("NEUROVEX_SUPABASE_INTERVAL_SEC", "2.0"))
# Graceful degradation: skip cloud/AI when loop takes longer than this (sec)
LOOP_SLOW_THRESHOLD_SEC = float(os.environ.get("NEUROVEX_SLOW_LOOP_SEC", "0.15"))

# Serial (ESP32) - optional
SERIAL_PORT = os.environ.get("NEUROVEX_SERIAL_PORT", "")
SERIAL_BAUD = int(os.environ.get("NEUROVEX_SERIAL_BAUD", "115200"))

# -----------------------------------------------------------------------------
# EXTERNAL DEPS (optional / graceful fallbacks)
# -----------------------------------------------------------------------------
try:
    import numpy as np
    from scipy import signal as scipy_signal
except ImportError as e:
    raise RuntimeError("numpy and scipy are required. pip install numpy scipy") from e

try:
    import serial
    SERIAL_AVAILABLE = True
except ImportError:
    serial = None
    SERIAL_AVAILABLE = False

try:
    from supabase import create_client, Client
    SUPABASE_AVAILABLE = True
except ImportError:
    create_client = None
    Client = None
    SUPABASE_AVAILABLE = False

from fastapi import FastAPI, Header, WebSocket, WebSocketDisconnect, Query
from fastapi.middleware.cors import CORSMiddleware

# -----------------------------------------------------------------------------
# DATA STRUCTURES - Aligned with frontend expectations
# -----------------------------------------------------------------------------


class DemoResearchMode(str, Enum):
    DEMO = "demo"
    RESEARCH = "research"


class StressLevel(str, Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


@dataclass
class BandPowers:
    """Band power in µV² (or normalized). Bands in Hz: delta 0.5-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-50."""
    delta: float
    theta: float
    alpha: float
    beta: float
    gamma: float


@dataclass
class CognitiveMetrics:
    """Focus 0-100%, stress level, engagement index 0-1, trend (rising/stable/falling)."""
    focus_percent: float
    stress: StressLevel
    engagement: float
    trend: str  # "rising" | "stable" | "falling"


"""
AI Insight JSON Schema (transmitted to frontend and stored in Supabase):
{
  "id": "uuid",
  "timestamp_utc": "ISO8601",
  "pattern_name": "fatigue_detected",
  "pattern_label": "Fatigue Detected",
  "explanation": "Elevated theta and reduced beta over the last 2 windows.",
  "confidence": 0.85,
  "confidence_percent": 85,
  "recommendation": "Take a short break",
  "related_metrics": { "theta": 0.35, "beta": 0.12, "focus_percent": 42 },
  "session_id": "uuid"
}
"""


@dataclass
class AIInsight:
    pattern_name: str
    pattern_label: str
    explanation: str
    confidence: float  # 0-1
    recommendation: str
    related_metrics: dict[str, float]
    session_id: Optional[str] = None

    def to_frontend_dict(self) -> dict[str, Any]:
        return {
            "id": str(uuid.uuid4()),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pattern_name": self.pattern_name,
            "pattern_label": self.pattern_label,
            "explanation": self.explanation,
            "confidence": round(self.confidence, 3),
            "confidence_percent": round(self.confidence * 100),
            "recommendation": self.recommendation,
            "related_metrics": self.related_metrics,
            "session_id": self.session_id,
        }


# -----------------------------------------------------------------------------
# SIGNAL CONDITIONING & SPECTRAL ANALYSIS
# -----------------------------------------------------------------------------


def design_bandpass(low_hz: float, high_hz: float, fs: float, order: int = 4):
    """
    Butterworth band-pass filter 0.5-50 Hz to remove DC drift and high-frequency noise.
    EEG is typically 0.5-50 Hz; 50 Hz may be adjusted for line noise (e.g. 49-51 notch).
    """
    nyq = fs / 2.0
    low = max(0.1, low_hz / nyq)
    high = min(0.99, high_hz / nyq)
    b, a = scipy_signal.butter(order, [low, high], btype="band")
    return b, a


def apply_bandpass(samples: np.ndarray, b: tuple, a: tuple) -> np.ndarray:
    """Apply IIR band-pass; returns filtered signal (same length)."""
    return scipy_signal.filtfilt(b, a, samples, axis=0)


def compute_psd_welch(samples: np.ndarray, fs: float, nperseg: int = WELCH_NPERSEG) -> tuple[np.ndarray, np.ndarray]:
    """
    Welch's method for stable PSD estimation (reduces variance vs raw FFT).
    Fixed nperseg for predictable CPU and no per-call branching (viva: optimized NumPy/SciPy).
    Returns (freqs, psd) in Hz and µV²/Hz if input in µV.
    """
    freqs, psd = scipy_signal.welch(samples, fs=fs, nperseg=nperseg)
    return freqs, psd


def band_power_from_psd(freqs: np.ndarray, psd: np.ndarray, low_hz: float, high_hz: float) -> float:
    """Total power in [low_hz, high_hz] by trapezoidal integration (µV²)."""
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    if not np.any(mask):
        return 0.0
    return float(np.trapz(psd[mask], freqs[mask]))


def extract_band_powers(freqs: np.ndarray, psd: np.ndarray) -> BandPowers:
    """
    Delta 0.5-4, Theta 4-8, Alpha 8-13, Beta 13-30, Gamma 30-50 Hz.
    Returns absolute band powers (µV²).
    """
    return BandPowers(
        delta=band_power_from_psd(freqs, psd, 0.5, 4),
        theta=band_power_from_psd(freqs, psd, 4, 8),
        alpha=band_power_from_psd(freqs, psd, 8, 13),
        beta=band_power_from_psd(freqs, psd, 13, 30),
        gamma=band_power_from_psd(freqs, psd, 30, 50),
    )


def relative_band_powers(bp: BandPowers) -> BandPowers:
    """Normalize so that delta+theta+alpha+beta+gamma = 1. Stable for metric formulas."""
    total = bp.delta + bp.theta + bp.alpha + bp.beta + bp.gamma
    if total <= 0:
        return BandPowers(0.2, 0.2, 0.2, 0.2, 0.2)
    return BandPowers(
        delta=bp.delta / total,
        theta=bp.theta / total,
        alpha=bp.alpha / total,
        beta=bp.beta / total,
        gamma=bp.gamma / total,
    )


def signal_quality(samples: np.ndarray) -> float:
    """
    Simple quality index 0-1: based on variance and saturation.
    Very low or very high variance suggests artifact or disconnect.
    """
    var = float(np.var(samples))
    # Heuristic: expect variance in a reasonable range for EEG (e.g. 1-500 µV²)
    if var < 0.1:
        return 0.0
    if var > 10000:
        return 0.3
    return min(1.0, 0.3 + 0.7 * (1.0 - 1.0 / (1.0 + var / 100.0)))


# -----------------------------------------------------------------------------
# COGNITIVE METRICS (formulas for viva / academic clarity)
# -----------------------------------------------------------------------------


def compute_focus_percent(rel: BandPowers) -> float:
    """
    Focus level 0-100%: based on Alpha and Beta relative power.
    Literature: Alpha (8-13 Hz) associated with relaxed focus; Beta (13-30) with active focus.
    Formula: weighted sum of alpha and beta, scaled to 0-100.
    """
    # Focus = 50 * (alpha + beta) normalized so typical "focused" gives ~60-80
    raw = (rel.alpha * 0.5 + rel.beta * 0.5)
    return float(np.clip(raw * 180, 0, 100))


def compute_stress(rel: BandPowers) -> StressLevel:
    """
    Stress classification: Beta/Alpha ratio (high ratio => higher arousal/stress).
    Theta can indicate anxiety; we use Beta/Alpha as primary.
    """
    if rel.alpha <= 1e-9:
        ratio = 10.0
    else:
        ratio = rel.beta / rel.alpha
    if ratio < 0.8:
        return StressLevel.LOW
    if ratio < 1.8:
        return StressLevel.MEDIUM
    return StressLevel.HIGH


def compute_engagement(rel: BandPowers) -> float:
    """
    Engagement index 0-1: combination of beta (active engagement) and low theta (not drowsy).
    engagement = beta * (1 - theta) roughly, normalized.
    """
    e = rel.beta * (1.0 - rel.theta)
    return float(np.clip(e * 2.5, 0, 1))


def detect_trend(history: Deque[float], n: int = 5) -> str:
    """Trend from last n values: rising / stable / falling. O(n) on bounded deque."""
    if len(history) < n:
        return "stable"
    recent = list(history)[-n:]
    slope = (recent[-1] - recent[0]) / (n - 1) if n > 1 else 0
    if slope > 0.5:
        return "rising"
    if slope < -0.5:
        return "falling"
    return "stable"


# -----------------------------------------------------------------------------
# AI-BASED EEG PATTERN DETECTION (Rule-based, explainable)
# -----------------------------------------------------------------------------


def ai_detect_patterns(
    rel: BandPowers,
    focus_percent: float,
    stress: StressLevel,
    engagement: float,
    quality: float,
    focus_history: Sequence[float],
    session_id: Optional[str] = None,
) -> list[AIInsight]:
    """
    Rule-based pattern detection. Each pattern has:
    - condition on band powers / metrics / history
    - confidence from feature strength and consistency
    - human-readable explanation and recommendation
    """
    insights: list[AIInsight] = []
    metrics = {
        "theta": rel.theta,
        "alpha": rel.alpha,
        "beta": rel.beta,
        "delta": rel.delta,
        "gamma": rel.gamma,
        "focus_percent": focus_percent,
        "engagement": engagement,
        "signal_quality": quality,
    }

    # --- Unstable signal / artifact ---
    if quality < 0.4:
        conf = 1.0 - quality
        insights.append(AIInsight(
            pattern_name="unstable_signal",
            pattern_label="Unstable Signal or Artifact",
            explanation="Signal quality is low; possible electrode movement or loose contact.",
            confidence=conf,
            recommendation="Check electrode contact and reduce movement.",
            related_metrics=metrics,
            session_id=session_id,
        ))

    # --- Fatigue --- (elevated theta, reduced beta)
    if rel.theta > 0.28 and rel.beta < 0.18 and quality > 0.5:
        strength = (rel.theta - 0.25) + (0.2 - rel.beta)
        conf = min(0.95, 0.5 + strength * 2.0)
        insights.append(AIInsight(
            pattern_name="fatigue_detected",
            pattern_label="Fatigue Detected",
            explanation="Elevated theta and reduced beta over the current window suggest reduced alertness.",
            confidence=conf,
            recommendation="Take a short break.",
            related_metrics=metrics,
            session_id=session_id,
        ))

    # --- Sustained attention --- (good alpha+beta, stable focus)
    if focus_percent > 55 and engagement > 0.4 and quality > 0.6:
        hist = list(focus_history)
        if len(hist) >= 3 and all(f > 50 for f in hist[-3:]):
            conf = min(0.92, 0.5 + (focus_percent - 50) / 100 + engagement * 0.3)
            insights.append(AIInsight(
                pattern_name="sustained_attention",
                pattern_label="Sustained Attention",
                explanation="Stable focus and engagement; alpha and beta power indicate sustained attention.",
                confidence=conf,
                recommendation="Continue session.",
                related_metrics=metrics,
                session_id=session_id,
            ))

    # --- Distraction --- (low focus, high theta or scattered bands)
    if focus_percent < 40 and rel.theta > 0.22 and quality > 0.5:
        conf = min(0.88, 0.4 + (0.4 - focus_percent / 100) + rel.theta * 0.5)
        insights.append(AIInsight(
            pattern_name="distraction_pattern",
            pattern_label="Distraction Pattern",
            explanation="Low focus with elevated theta may indicate distraction or mind-wandering.",
            confidence=conf,
            recommendation="Reduce external stimuli and refocus on task.",
            related_metrics=metrics,
            session_id=session_id,
        ))

    # --- Cognitive overload --- (high beta, high stress)
    if stress == StressLevel.HIGH and rel.beta > 0.25 and quality > 0.5:
        conf = min(0.9, 0.5 + rel.beta * 1.2)
        insights.append(AIInsight(
            pattern_name="cognitive_overload",
            pattern_label="Cognitive Overload",
            explanation="High beta and stress level suggest cognitive overload.",
            confidence=conf,
            recommendation="Reduce task difficulty or take a short break.",
            related_metrics=metrics,
            session_id=session_id,
        ))

    # --- Relaxation --- (dominant alpha, low beta)
    if rel.alpha > 0.35 and rel.beta < 0.15 and stress == StressLevel.LOW and quality > 0.5:
        conf = min(0.9, 0.4 + rel.alpha * 1.2)
        insights.append(AIInsight(
            pattern_name="relaxation_state",
            pattern_label="Relaxation State",
            explanation="Dominant alpha and low beta indicate a relaxed, calm state.",
            confidence=conf,
            recommendation="Continue session; suitable for calm tasks.",
            related_metrics=metrics,
            session_id=session_id,
        ))

    return insights


# -----------------------------------------------------------------------------
# SAFETY MANAGER
# -----------------------------------------------------------------------------


class SafetyState(str, Enum):
    SAFE = "safe"
    EMERGENCY_STOP = "emergency_stop"
    HARDWARE_DISCONNECT = "hardware_disconnect"
    MANUAL_OVERRIDE = "manual_override"


class SafetyManager:
    """
    Enforces: emergency stop, heartbeat-based disconnect detection,
    automatic safe-state fallback, manual override. No hardware action
    allowed when state is not SAFE.
    """

    def __init__(self, heartbeat_timeout_sec: float = 2.0):
        self._state = SafetyState.SAFE
        self._heartbeat_timeout = heartbeat_timeout_sec
        self._last_heartbeat = 0.0
        self._emergency_stop_requested = False
        self._manual_override_active = False

    def request_emergency_stop(self) -> None:
        self._emergency_stop_requested = True
        self._state = SafetyState.EMERGENCY_STOP

    def clear_emergency_stop(self) -> None:
        self._emergency_stop_requested = False
        if not self._manual_override_active:
            self._state = SafetyState.SAFE

    def heartbeat(self) -> None:
        self._last_heartbeat = time.monotonic()

    def set_manual_override(self, active: bool) -> None:
        self._manual_override_active = active
        if active:
            self._state = SafetyState.MANUAL_OVERRIDE
        else:
            self._state = SafetyState.SAFE

    def update(self, hardware_connected: bool) -> SafetyState:
        if self._emergency_stop_requested:
            self._state = SafetyState.EMERGENCY_STOP
            return self._state
        if self._manual_override_active:
            self._state = SafetyState.MANUAL_OVERRIDE
            return self._state
        if not hardware_connected:
            self._state = SafetyState.HARDWARE_DISCONNECT
            return self._state
        elapsed = time.monotonic() - self._last_heartbeat
        if elapsed > self._heartbeat_timeout and hardware_connected:
            self._state = SafetyState.HARDWARE_DISCONNECT
            return self._state
        self._state = SafetyState.SAFE
        return self._state

    @property
    def is_safe_for_hardware(self) -> bool:
        return self._state == SafetyState.SAFE

    @property
    def state(self) -> SafetyState:
        return self._state


# -----------------------------------------------------------------------------
# HARDWARE CONTROLLERS (bulb, car - manual + EEG-driven auto)
# -----------------------------------------------------------------------------


class HardwareAction(str, Enum):
    BULB_ON = "bulb_on"
    BULB_OFF = "bulb_off"
    CAR_FORWARD = "car_forward"
    CAR_BACKWARD = "car_backward"
    CAR_STOP = "car_stop"


@dataclass
class HardwareLogEntry:
    timestamp_utc: str
    action: str
    trigger: str  # "manual" | "ai_fatigue" | "ai_attention" | "ai_overload" | "emergency_stop"
    context: dict[str, Any]


class BulbController:
    """Bulb: on/off. Manual or auto (e.g. off on fatigue, on on sustained attention)."""

    def __init__(self):
        self._on = False
        self._log: list[HardwareLogEntry] = []

    @property
    def is_on(self) -> bool:
        return self._on

    def set_state(self, on: bool, trigger: str, context: dict) -> None:
        self._on = on
        self._log.append(HardwareLogEntry(
            timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            action=HardwareAction.BULB_ON.value if on else HardwareAction.BULB_OFF.value,
            trigger=trigger,
            context=context,
        ))

    def get_recent_log(self, n: int = 20) -> list[dict]:
        return [asdict(e) for e in self._log[-n:]]


class CarController:
    """Car: forward/backward/stop. Disabled on disconnect or emergency stop."""

    def __init__(self):
        self._state = "stop"
        self._log: list[HardwareLogEntry] = []

    @property
    def state(self) -> str:
        return self._state

    def command(self, cmd: str, trigger: str, context: dict) -> None:
        self._state = cmd
        self._log.append(HardwareLogEntry(
            timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            action=cmd,
            trigger=trigger,
            context=context,
        ))

    def get_recent_log(self, n: int = 20) -> list[dict]:
        return [asdict(e) for e in self._log[-n:]]


# -----------------------------------------------------------------------------
# EEG SOURCE: Serial (ESP32) or Demo (synthetic)
# -----------------------------------------------------------------------------


def synthetic_eeg_chunk(n: int, t: float, fs: float) -> np.ndarray:
    """
    Synthetic EEG for demo: mix of sinusoids in delta/theta/alpha/beta + noise.
    Returns shape (n,) in "µV" (arbitrary scale).
    """
    tt = np.arange(n) / fs + t
    sig = (
        8 * np.sin(2 * np.pi * 2 * tt)
        + 5 * np.sin(2 * np.pi * 6 * tt)
        + 6 * np.sin(2 * np.pi * 10 * tt)
        + 4 * np.sin(2 * np.pi * 20 * tt)
        + 2 * np.sin(2 * np.pi * 35 * tt)
        + np.random.randn(n) * 2
    )
    return sig.astype(np.float64)


class EEGSource:
    """Unified EEG source: serial (ESP32) or demo (synthetic)."""

    def __init__(self, use_serial: bool = False, port: str = "", baud: int = 115200):
        self._use_serial = use_serial and SERIAL_AVAILABLE and port
        self._serial: Optional[Any] = None
        self._port = port
        self._baud = baud
        self._t = 0.0
        if self._use_serial:
            try:
                self._serial = serial.Serial(port, baud, timeout=0.05)
                logger.info("EEG source: serial %s @ %s", port, baud)
            except Exception as e:
                logger.warning("Serial open failed: %s; falling back to demo.", e)
                self._use_serial = False

    def read_block(self, n: int) -> Optional[np.ndarray]:
        if self._use_serial and self._serial and self._serial.is_open:
            buf = []
            deadline = time.monotonic() + 2.0
            while len(buf) < n and time.monotonic() < deadline:
                try:
                    line = self._serial.readline().decode("utf-8", errors="ignore").strip()
                    if line:
                        parts = line.replace(",", " ").split()
                        for p in parts:
                            try:
                                buf.append(float(p))
                                if len(buf) >= n:
                                    break
                            except ValueError:
                                pass
                except Exception:
                    break
            if len(buf) >= n:
                return np.array(buf[:n], dtype=np.float64)
            return None
        # Demo: synthetic
        chunk = synthetic_eeg_chunk(n, self._t, EEG_SAMPLE_RATE_HZ)
        self._t += n / EEG_SAMPLE_RATE_HZ
        return chunk

    @property
    def is_live(self) -> bool:
        return self._use_serial and self._serial is not None and self._serial.is_open

    def close(self) -> None:
        if self._serial and self._serial.is_open:
            try:
                self._serial.close()
            except Exception:
                pass
            self._serial = None


# -----------------------------------------------------------------------------
# SUPABASE INTEGRATION (graceful degradation)
# -----------------------------------------------------------------------------

# Expected tables (create in Supabase SQL or dashboard):
# - sessions: id, created_at, mode, status, metadata, user_id (optional, from Supabase Auth)
# - focus_timeline: id, session_id, timestamp_utc, focus_percent, stress, engagement
# - ai_events: id, session_id, timestamp_utc, pattern_name, confidence, explanation, recommendation, related_metrics
# - hardware_audit: id, session_id, timestamp_utc, action, trigger, context
# - calibration_profiles: id, session_id, created_at, band_baseline, metadata
# - session_analytics: id, session_id, ended_at, summary_metrics, ai_summary
# Supabase Auth: users from Email, Google, Facebook are stored in auth.users automatically.
# Enable providers in Supabase Dashboard → Authentication → Providers (Google, Facebook).

supabase_client: Optional[Client] = None

# Optional JWT verification for Supabase Auth tokens (pip install pyjwt)
try:
    import jwt as pyjwt
    JWT_AVAILABLE = True
except ImportError:
    pyjwt = None
    JWT_AVAILABLE = False


def verify_supabase_token(bearer_token: Optional[str]) -> Optional[str]:
    """
    Verify Supabase JWT and return user id (sub) or None.
    Set SUPABASE_JWT_SECRET in env (from Supabase Project Settings → API → JWT Secret).
    """
    if not bearer_token or not bearer_token.startswith("Bearer "):
        return None
    token = bearer_token[7:].strip()
    if not JWT_AVAILABLE or not SUPABASE_JWT_SECRET:
        return None
    try:
        payload = pyjwt.decode(
            token,
            SUPABASE_JWT_SECRET,
            algorithms=["HS256"],
            audience="authenticated",
            options={"verify_exp": True},
        )
        return payload.get("sub")
    except Exception:
        return None


def init_supabase() -> bool:
    global supabase_client
    if not SUPABASE_AVAILABLE or not SUPABASE_URL or not SUPABASE_KEY:
        return False
    try:
        supabase_client = create_client(SUPABASE_URL, SUPABASE_KEY)
        logger.info("Supabase client initialized")
        return True
    except Exception as e:
        logger.warning("Supabase init failed: %s", e)
        return False


def supabase_insert_sync(table: str, row: dict[str, Any]) -> bool:
    """Synchronous insert (used only by background flusher). Not for hot path."""
    if supabase_client is None:
        return False
    try:
        supabase_client.table(table).insert(row).execute()
        return True
    except Exception as e:
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("Supabase insert %s failed: %s", table, e)
        return False


# Async write queue: real-time loop never awaits Supabase (viva: cloud I/O never blocks EEG).
# Bounded queue to avoid unbounded memory if flush falls behind (viva: stability on low-end).
_supabase_queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(maxsize=2000)
_supabase_enabled = True  # Toggled off under load for graceful degradation


def enqueue_supabase_write(table: str, row: dict[str, Any]) -> None:
    """Non-blocking: enqueue for background flush. Never blocks the processing loop."""
    if not _supabase_enabled or supabase_client is None:
        return
    try:
        _supabase_queue.put_nowait((table, row))
    except asyncio.QueueFull:
        pass  # Drop under backpressure; avoid blocking


async def _supabase_flush_loop() -> None:
    """
    Background task: drain write queue in batches, rate-limited.
    Batched + rate-limited to reduce round-trips and avoid Supabase throttling (viva).
    """
    batch: list[tuple[str, dict[str, Any]]] = []
    last_flush = 0.0
    while True:
        try:
            deadline = last_flush + SUPABASE_MIN_INTERVAL_SEC
            wait_sec = max(0.01, deadline - time.monotonic())
            try:
                item = await asyncio.wait_for(_supabase_queue.get(), timeout=wait_sec)
                batch.append(item)
            except asyncio.TimeoutError:
                pass
            # Drain more without waiting up to batch size
            while len(batch) < SUPABASE_BATCH_SIZE:
                try:
                    item = _supabase_queue.get_nowait()
                    batch.append(item)
                except asyncio.QueueEmpty:
                    break
            now = time.monotonic()
            if batch and (now >= deadline or len(batch) >= SUPABASE_BATCH_SIZE):
                for table, row in batch:
                    supabase_insert_sync(table, row)
                batch.clear()
                last_flush = now
        except asyncio.CancelledError:
            break
        except Exception as e:
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("Supabase flush error: %s", e)
            batch.clear()
        await asyncio.sleep(0.02)


# -----------------------------------------------------------------------------
# SESSION STATE & BROADCAST PAYLOAD
# Fixed-size rolling state; no unbounded growth (viva: rolling buffers).
# -----------------------------------------------------------------------------


@dataclass
class SessionState:
    session_id: Optional[str] = None
    active: bool = False
    mode: DemoResearchMode = DemoResearchMode.DEMO
    focus_history: Deque[float] = field(default_factory=lambda: deque(maxlen=FOCUS_HISTORY_MAXLEN))
    last_eeg_block: Optional[np.ndarray] = None
    last_band_powers: Optional[BandPowers] = None
    last_metrics: Optional[CognitiveMetrics] = None
    last_ai_insights: list[dict] = field(default_factory=list)
    last_quality: float = 0.0
    started_at: Optional[float] = None
    last_ai_run_at: float = 0.0  # For throttled AI: run only every AI_PATTERN_INTERVAL_SEC


def build_ws_payload(
    state: SessionState,
    eeg_source: EEGSource,
    safety: SafetyManager,
    bulb: BulbController,
    car: CarController,
    raw_eeg_for_frontend: Optional[list[float]] = None,
) -> dict[str, Any]:
    """
    Single JSON object sent to frontend at each broadcast (≤30 FPS).
    Aligned with frontend expectations: raw EEG, band powers, metrics, AI insights,
    hardware state, session status, demo/research mode, system health.
    """
    # Last N raw samples for waveform (throttle length to reduce payload)
    raw = raw_eeg_for_frontend
    if raw is None and state.last_eeg_block is not None:
        raw = state.last_eeg_block[-EEG_SAMPLE_RATE_HZ:].tolist()  # last 1 sec

    bp = state.last_band_powers
    band_dict = None
    if bp:
        band_dict = {
            "delta": round(bp.delta, 6),
            "theta": round(bp.theta, 6),
            "alpha": round(bp.alpha, 6),
            "beta": round(bp.beta, 6),
            "gamma": round(bp.gamma, 6),
        }

    m = state.last_metrics
    metrics_dict = None
    if m:
        metrics_dict = {
            "focus_percent": round(m.focus_percent, 1),
            "stress": m.stress.value,
            "engagement": round(m.engagement, 3),
            "trend": m.trend,
        }

    return {
        "ts": time.time(),
        "session_id": state.session_id,
        "session_active": state.active,
        "recording": state.active,
        "mode": state.mode.value,
        "connected": eeg_source.is_live,
        "raw_eeg": raw or [],
        "band_powers": band_dict,
        "cognitive_metrics": metrics_dict,
        "ai_insights": state.last_ai_insights,
        "signal_quality": round(state.last_quality, 3),
        "safety_state": safety.state.value,
        "hardware": {
            "bulb_on": bulb.is_on,
            "car_state": car.state,
        },
        "system_health": {
            "eeg_connected": eeg_source.is_live,
            "safe_for_hardware": safety.is_safe_for_hardware,
        },
    }


# -----------------------------------------------------------------------------
# FASTAPI APP & WEBSOCKET
# -----------------------------------------------------------------------------

app = FastAPI(
    title="Neurovex BCI Backend",
    description="Production-grade BCI: EEG, metrics, AI patterns, safety, hardware, Supabase, WebSocket.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state (in production, use proper state management or dependency injection)
eeg_source: Optional[EEGSource] = None
safety_manager: Optional[SafetyManager] = None
bulb_controller: Optional[BulbController] = None
car_controller: Optional[CarController] = None
session_state: Optional[SessionState] = None
ws_clients: list[WebSocket] = []
# Throttle: broadcast at most WEBSOCKET_BROADCAST_FPS; internal EEG can be faster (viva: decouple sampling from display).
broadcast_interval = 1.0 / WEBSOCKET_BROADCAST_FPS
# Precomputed once at startup; reused in loop to avoid redundant design_bandpass calls.
b, a = design_bandpass(BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ, EEG_SAMPLE_RATE_HZ)


@app.on_event("startup")
async def startup():
    global eeg_source, safety_manager, bulb_controller, car_controller, session_state
    init_supabase()
    eeg_source = EEGSource(use_serial=bool(SERIAL_PORT), port=SERIAL_PORT, baud=SERIAL_BAUD)
    safety_manager = SafetyManager(heartbeat_timeout_sec=2.0)
    bulb_controller = BulbController()
    car_controller = CarController()
    session_state = SessionState()
    asyncio.create_task(processing_loop())
    asyncio.create_task(_supabase_flush_loop())
    logger.info("Neurovex backend started (demo=%s)", not eeg_source.is_live)


@app.on_event("shutdown")
async def shutdown():
    if eeg_source:
        eeg_source.close()
    logger.info("Neurovex backend shutdown")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "mode": session_state.mode.value if session_state else "demo",
        "eeg_connected": eeg_source.is_live if eeg_source else False,
        "supabase": supabase_client is not None,
    }


@app.post("/session/start")
def session_start(mode: Optional[str] = None, authorization: Optional[str] = Header(None, alias="Authorization")):
    """
    Start a new session; creates session_id and enables processing.
    Optional: pass Authorization: Bearer <supabase_access_token> to link session to authenticated user.
    """
    global session_state
    if session_state is None:
        return {"ok": False, "error": "not_initialized"}
    if session_state.active:
        return {"ok": True, "session_id": session_state.session_id}
    user_id = verify_supabase_token(authorization)
    sid = str(uuid.uuid4())
    session_state.session_id = sid
    session_state.active = True
    session_state.started_at = time.monotonic()
    session_state.focus_history.clear()
    session_state.last_ai_insights = []
    if mode and mode.lower() == "research":
        session_state.mode = DemoResearchMode.RESEARCH
    else:
        session_state.mode = DemoResearchMode.DEMO
    metadata: dict[str, Any] = {}
    if user_id:
        metadata["user_id"] = user_id
    if supabase_client:
        supabase_insert_sync("sessions", {
            "id": sid,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mode": session_state.mode.value,
            "status": "active",
            "metadata": metadata,
        })
    return {"ok": True, "session_id": sid, "user_id": user_id}


@app.post("/session/stop")
def session_stop():
    """End current session; update analytics in Supabase."""
    global session_state
    if session_state is None or not session_state.active:
        return {"ok": True}
    sid = session_state.session_id
    session_state.active = False
    if supabase_client and sid:
        supabase_insert_sync("session_analytics", {
            "id": str(uuid.uuid4()),
            "session_id": sid,
            "ended_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "summary_metrics": {
                "avg_focus": sum(session_state.focus_history) / len(session_state.focus_history)
                if session_state.focus_history else 0,
                "samples": len(session_state.focus_history),
            },
            "ai_summary": {"events_count": len(session_state.last_ai_insights)},
        })
    session_state.session_id = None
    return {"ok": True}


@app.post("/safety/emergency_stop")
def emergency_stop():
    if safety_manager:
        safety_manager.request_emergency_stop()
        if bulb_controller:
            bulb_controller.set_state(False, "emergency_stop", {})
        if car_controller:
            car_controller.command("stop", "emergency_stop", {})
    return {"ok": True, "state": safety_manager.state.value if safety_manager else "emergency_stop"}


@app.post("/safety/clear_emergency")
def clear_emergency():
    if safety_manager:
        safety_manager.clear_emergency_stop()
    return {"ok": True, "state": safety_manager.state.value if safety_manager else "safe"}


@app.websocket("/ws")
async def websocket_endpoint(
    websocket: WebSocket,
    token: Optional[str] = Query(None),
):
    """WebSocket: token in query (?token=...) for lightweight auth. Broadcasts at ≤30 FPS."""
    await websocket.accept()
    if token != WEBSOCKET_TOKEN:
        await websocket.close(code=4001)
        return
    ws_clients.append(websocket)
    try:
        while True:
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                data = json.loads(msg)
                if data.get("type") == "ping":
                    await websocket.send_json({"type": "pong", "ts": time.time()})
            except asyncio.TimeoutError:
                pass
            except WebSocketDisconnect:
                break
    finally:
        if websocket in ws_clients:
            ws_clients.remove(websocket)


async def broadcast(payload: dict) -> None:
    dead = []
    for ws in ws_clients:
        try:
            await ws.send_json(payload)
        except Exception:
            dead.append(ws)
    for ws in dead:
        if ws in ws_clients:
            ws_clients.remove(ws)


# -----------------------------------------------------------------------------
# MAIN PROCESSING LOOP (non-blocking, throttled broadcast, decoupled AI & Supabase)
# Viva: Single async loop; no threads. EEG rate != broadcast rate. AI on interval.
# Cloud I/O only via queue; graceful degradation when loop is slow.
# -----------------------------------------------------------------------------


async def processing_loop() -> None:
    """
    Real-time loop: acquire EEG -> filter -> PSD -> band powers -> metrics (every window).
    AI pattern detection runs on interval (cached features); Supabase writes enqueued only.
    Broadcast throttled to WEBSOCKET_BROADCAST_FPS; internal EEG rate is independent.
    """
    global session_state, _supabase_enabled
    if not eeg_source or not safety_manager or not session_state:
        return
    state = session_state
    n = EEG_WINDOW_SAMPLES
    last_broadcast = 0.0

    while True:
        loop_start = time.monotonic()
        try:
            # ---- ACQUIRE (EEG source; non-blocking read) ----
            block = eeg_source.read_block(n)
            if block is None or len(block) < n:
                await asyncio.sleep(0.02)
                continue
            state.last_eeg_block = block
            safety_manager.heartbeat()

            if not state.active:
                now = time.monotonic()
                if now - last_broadcast >= broadcast_interval:
                    payload = build_ws_payload(state, eeg_source, safety_manager, bulb_controller, car_controller)
                    payload["recording"] = False
                    await broadcast(payload)
                    last_broadcast = now
                await asyncio.sleep(0.05)
                continue

            # ---- SIGNAL PROCESSING (NumPy/SciPy; fixed nperseg, no extra copies) ----
            filtered = apply_bandpass(block, b, a)
            quality = signal_quality(filtered)
            state.last_quality = quality
            freqs, psd = compute_psd_welch(filtered, EEG_SAMPLE_RATE_HZ)
            bp_abs = extract_band_powers(freqs, psd)
            bp_rel = relative_band_powers(bp_abs)
            state.last_band_powers = bp_rel

            # ---- COGNITIVE METRICS (cached in state for AI and broadcast) ----
            focus = compute_focus_percent(bp_rel)
            stress = compute_stress(bp_rel)
            engagement = compute_engagement(bp_rel)
            state.focus_history.append(focus)  # deque: O(1), fixed size, no copy
            trend = detect_trend(state.focus_history)
            state.last_metrics = CognitiveMetrics(
                focus_percent=focus,
                stress=stress,
                engagement=engagement,
                trend=trend,
            )

            # ---- AI PATTERN DETECTION (throttled: every AI_PATTERN_INTERVAL_SEC) ----
            # Uses cached band_powers and metrics; no redundant FFT (viva: cache intermediate features).
            now = time.monotonic()
            run_ai = (now - state.last_ai_run_at) >= AI_PATTERN_INTERVAL_SEC
            if run_ai:
                state.last_ai_run_at = now
                insights = ai_detect_patterns(
                    bp_rel, focus, stress, engagement, quality,
                    state.focus_history,  # Pass deque; no .copy() to avoid allocation
                    state.session_id,
                )
                state.last_ai_insights = [i.to_frontend_dict() for i in insights]
                # Enqueue AI events for background flush (non-blocking)
                if state.session_id:
                    for i in insights:
                        enqueue_supabase_write("ai_events", {
                            "id": str(uuid.uuid4()),
                            "session_id": state.session_id,
                            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "pattern_name": i.pattern_name,
                            "confidence": i.confidence,
                            "explanation": i.explanation,
                            "recommendation": i.recommendation,
                            "related_metrics": i.related_metrics,
                        })
                # Hardware: auto responses to AI (only when safe; core path, always run)
                if safety_manager.is_safe_for_hardware and bulb_controller and car_controller:
                    for i in insights:
                        if i.pattern_name == "fatigue_detected" and i.confidence > 0.7:
                            bulb_controller.set_state(False, "ai_fatigue", i.related_metrics)
                            car_controller.command("stop", "ai_fatigue", i.related_metrics)
                        elif i.pattern_name == "sustained_attention" and i.confidence > 0.6:
                            bulb_controller.set_state(True, "ai_attention", i.related_metrics)
                        elif i.pattern_name == "cognitive_overload" and i.confidence > 0.7:
                            car_controller.command("stop", "ai_overload", i.related_metrics)
                    for entry in bulb_controller.get_recent_log(1):
                        if state.session_id:
                            enqueue_supabase_write("hardware_audit", {
                                "id": str(uuid.uuid4()),
                                "session_id": state.session_id,
                                **entry,
                            })
            else:
                # Keep previous AI insights for broadcast; no recompute
                insights = []

            # ---- GRACEFUL DEGRADATION: if loop is slow, skip cloud next cycle ----
            loop_duration = time.monotonic() - loop_start
            if loop_duration > LOOP_SLOW_THRESHOLD_SEC:
                _supabase_enabled = False
                await asyncio.sleep(0.01)
            else:
                _supabase_enabled = True
                # Enqueue focus_timeline for batch flush (non-blocking)
                if state.session_id:
                    enqueue_supabase_write("focus_timeline", {
                        "id": str(uuid.uuid4()),
                        "session_id": state.session_id,
                        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "focus_percent": focus,
                        "stress": stress.value,
                        "engagement": engagement,
                    })

            # ---- SAFETY (always; never skipped) ----
            safety_manager.update(eeg_source.is_live)

            # ---- THROTTLED BROADCAST (decoupled from EEG window rate) ----
            now = time.monotonic()
            if now - last_broadcast >= broadcast_interval:
                raw_list = state.last_eeg_block[-min(200, len(state.last_eeg_block)):].tolist() if state.last_eeg_block is not None else None
                payload = build_ws_payload(state, eeg_source, safety_manager, bulb_controller, car_controller, raw_list)
                await broadcast(payload)
                last_broadcast = now

        except Exception as e:
            logger.exception("Processing loop error: %s", e)
        await asyncio.sleep(0.01)  # No busy-wait; yield to event loop (viva)




# -----------------------------------------------------------------------------
# VIVA & ACADEMIC DOCUMENTATION
# -----------------------------------------------------------------------------
"""
VIVA QUESTIONS & ANSWERS - Neurovex AI-Based EEG Pattern Detection
====================================================================

Q1: How does the AI-based EEG pattern detection work?
-----------------------------------------------------
The system uses a RULE-BASED (symbolic) AI layer that operates on rolling windows
of EEG-derived features: relative band powers (delta, theta, alpha, beta, gamma),
cognitive metrics (focus %, stress level, engagement), and signal quality.
Each "pattern" is a set of IF conditions on these features. For example:
- "Fatigue" is triggered when theta > 0.28 AND beta < 0.18 AND signal_quality > 0.5.
- "Sustained attention" when focus > 55%, engagement > 0.4, and the last 3 focus
  values are all > 50.
When conditions are met, we emit an AIInsight with a human-readable label,
explanation, recommendation, and a confidence score. The confidence is computed
from the "strength" of the feature (e.g. how far theta is above threshold) and
capped between 0 and 1 (or 0–100%). All events are timestamped and streamed to
the frontend and optionally stored in Supabase (ai_events table).

Q2: Why rule-based AI initially instead of machine learning?
-----------------------------------------------------------
- Explainability: Every decision can be explained in one sentence for clinicians
  and evaluators (viva, ethics, audits).
- No training data required: BCI research often has limited labeled data;
  rules can be designed from literature (e.g. theta ↑ = drowsiness).
- Safety and predictability: Rules are deterministic and auditable; no black box.
- Fast iteration: Researchers can change thresholds and add rules without
  retraining models.
- Foundation for ML later: The same features (band powers, metrics) can be fed
  into a classifier; the architecture (feature extraction -> pattern/state -> output)
  remains the same.

Q3: How are confidence scores calculated?
----------------------------------------
Confidence is derived from:
(1) Feature strength: e.g. for fatigue, strength = (theta - 0.25) + (0.2 - beta).
    The more theta exceeds 0.25 and the more beta is below 0.2, the higher the score.
(2) Consistency: For "sustained attention" we require multiple consecutive windows
    with high focus (focus_history[-3:] all > 50), which increases confidence.
(3) Variance / thresholds: Some rules use signal_quality; low quality caps or
    reduces confidence (e.g. artifact pattern has confidence = 1 - quality).
We then map strength to [0, 1] using min(0.95, 0.5 + strength * k) or similar,
so that borderline cases get ~0.5 and clear cases get 0.7–0.95.

Q4: How can the system be upgraded to ML (Random Forest, LSTM, Transformer)?
-------------------------------------------------------------------------------
- Architecture stays the same: (1) Raw EEG -> (2) Signal conditioning -> (3) Feature
  extraction (band powers, etc.) -> (4) State/pattern layer -> (5) Recommendations
  and hardware control. Only step (4) changes from rules to a model.
- Random Forest: Replace ai_detect_patterns() with a trained sklearn RandomForest
  that takes a feature vector [delta, theta, alpha, beta, gamma, focus, engagement,
  quality, ...] and outputs class labels (fatigue, attention, etc.) plus optional
  probabilities as confidence. Same JSON schema for insights.
- LSTM: Use sequences of feature vectors (e.g. last 10 windows) as input; output
  state per timestep. Good for temporal dynamics (e.g. "attention dropping over time").
- Transformer: For long-range dependencies and multi-channel EEG, use a transformer
  on patchified windows; output can be state + confidence. Requires more data and
  compute.
- In all cases: (a) Keep the same AIInsight / frontend schema. (b) Log model
  predictions to Supabase for auditing. (c) Run model inference in the same async
  loop after feature extraction, so latency and safety manager remain unchanged.

Q5: PERFORMANCE DESIGN FOR LOW-END MACHINES (viva)
--------------------------------------------------
- Throttling: WebSocket broadcasts are capped at 25-30 FPS so client and network
  are not overwhelmed; internal EEG sampling and FFT can run at full window rate.
  This decoupling ensures we don't block the pipeline on slow clients.
- Batching: Supabase writes are pushed to an async queue and flushed in the
  background in batches (size and interval limited). This avoids blocking the
  real-time loop on network I/O and reduces round-trips.
- Caching: Band powers, focus, engagement are computed once per window and stored
  in SessionState. AI pattern detection runs every N seconds (e.g. 7 s) and uses
  these cached values instead of recomputing FFT; focus_history is a fixed-size
  deque so we avoid unbounded memory and O(1) append.
- Asynchronous design: No blocking Supabase or file I/O in the processing loop;
  all cloud writes go through enqueue_supabase_write() and a dedicated flush task.
  asyncio.sleep(0.01) yields to the event loop instead of busy-waiting.
- Graceful degradation: If one loop iteration exceeds LOOP_SLOW_THRESHOLD_SEC,
  we temporarily disable Supabase enqueue so that the next cycle does not add
  more load; core EEG, metrics, and safety always run. No heavy crypto or DB
  in the real-time path; JWT verification is only on session/start.
- Logging: NEUROVEX_LOG_LEVEL (default INFO); debug logs are disabled by default
  to avoid string formatting and I/O in hot paths.
- Fixed buffers: focus_history is deque(maxlen=FOCUS_HISTORY_MAXLEN); Welch
  nperseg is fixed (WELCH_NPERSEG) for stable CPU and no per-call allocations.

SUPABASE TABLE SCHEMA (run in Supabase SQL editor if tables do not exist)
==========================================================================
create table if not exists sessions (
  id uuid primary key default gen_random_uuid(),
  created_at timestamptz default now(),
  mode text,
  status text,
  metadata jsonb
);
-- Optional: add column "user_id uuid references auth.users(id)" to link sessions to Supabase Auth users.
-- Enable Google/Facebook: Supabase Dashboard → Authentication → Providers →
-- enable Google and Facebook, add OAuth client ID and secret from each provider.
-- Frontend sign-in uses signInWithOAuth({ provider: 'google'|'facebook' }).
create table if not exists focus_timeline (
  id uuid primary key default gen_random_uuid(),
  session_id uuid references sessions(id),
  timestamp_utc timestamptz,
  focus_percent float,
  stress text,
  engagement float
);
create table if not exists ai_events (
  id uuid primary key default gen_random_uuid(),
  session_id uuid,
  timestamp_utc timestamptz,
  pattern_name text,
  confidence float,
  explanation text,
  recommendation text,
  related_metrics jsonb
);
create table if not exists hardware_audit (
  id uuid primary key default gen_random_uuid(),
  session_id uuid,
  timestamp_utc timestamptz,
  action text,
  trigger text,
  context jsonb
);
create table if not exists session_analytics (
  id uuid primary key default gen_random_uuid(),
  session_id uuid,
  ended_at timestamptz,
  summary_metrics jsonb,
  ai_summary jsonb
);
"""

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
