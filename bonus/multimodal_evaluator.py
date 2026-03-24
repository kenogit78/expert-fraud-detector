"""
Multimodal extension: fuse interview feature vectors with live proctoring-style signals.

Each live dimension includes a short fraud rationale in comments below.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np
from gymnasium import spaces

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from env.candidate_env import CandidateEvaluationEnv


@dataclass
class LiveSignal:
    """
    Live session measurements (single time step or aggregated window).

    - answer_latency_ms: time from question end to substantive answer start.
      # Fraud rationale: very high latency on *simple* or rehearsed-profile questions
      # often reflects lookup, tool use, or reading a hidden draft—not retrieval from memory.
    - gaze_stability_score: 0–1, higher = steadier fixation / less jitter.
      # Fraud rationale: very low stability can mean constant scanning off-camera
      # or rapid saccades between prompt and another surface (second monitor, phone).
    - tab_switch_count: number of focus changes away from the interview surface.
      # Fraud rationale: frequent switches correlate with searching, crib sheets,
      # or messaging—especially if clustered around hard questions.
    - typing_burst_variance: variance of inter-keystroke intervals (IKSIs) within bursts.
      # Fraud rationale: human typing shows natural rhythm; paste jobs or dictation
      # can produce odd variance (machine-like flatness or huge spikes).
    """

    # High latency on easy items → lookup / reading off-screen (vs. fluent recall).
    answer_latency_ms: float
    # Lower scores → gaze hopping between prompt and another surface.
    gaze_stability_score: float
    # Many context switches → search, crib sheets, side channels during hard items.
    tab_switch_count: int
    # Extreme variance → paste/dictation artifacts vs. natural keystroke rhythm.
    typing_burst_variance: float


# Max variance used for scaling IKSI variance (ms^2); tune per instrumentation.
_TYPING_VARIANCE_CLIP = 50_000.0


def compute_live_features(signal: LiveSignal) -> np.ndarray:
    """
    Normalize live raw signals into [0, 1] float32 (length 4).

    Order: [latency_norm, gaze_norm, tab_norm, typing_var_norm]
    """
    # Latency: longer → higher value after clip (suspicion rises with delay ceiling).
    lat = float(np.clip(signal.answer_latency_ms, 0.0, 8000.0) / 8000.0)

    # Gaze: already nominally 0–1; outliers clipped.
    gaze = float(np.clip(signal.gaze_stability_score, 0.0, 1.0))

    # Tab switches: cap at 10, scale to [0, 1].
    tabs = float(np.clip(int(signal.tab_switch_count), 0, 10) / 10.0)

    # Typing burst variance: clip heavy tails then scale.
    tvar = float(
        np.clip(signal.typing_burst_variance, 0.0, _TYPING_VARIANCE_CLIP)
        / _TYPING_VARIANCE_CLIP
    )

    return np.array([lat, gaze, tabs, tvar], dtype=np.float32)


class LiveCandidateEnv(CandidateEvaluationEnv):
    """
    Extends CandidateEvaluationEnv: same dynamics and rewards, observation is 7 + 4 = 11.

    The last four dimensions are live features from ``compute_live_features``. If no
    ``LiveSignal`` is passed for a step, those dimensions are zero (no live data).
    """

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(11,), dtype=np.float32
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs7, info = super().reset(seed=seed, options=options)
        live_pad = np.zeros(4, dtype=np.float32)
        obs = np.concatenate([obs7, live_pad]).astype(np.float32)
        return obs, info

    def step(
        self,
        action: int,
        live_signal: Optional[LiveSignal] = None,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        obs7, reward, terminated, truncated, info = super().step(action)
        if live_signal is not None:
            live_part = compute_live_features(live_signal)
        else:
            live_part = np.zeros(4, dtype=np.float32)
        obs = np.concatenate([obs7, live_part]).astype(np.float32)
        return obs, reward, terminated, truncated, info
