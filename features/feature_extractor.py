from __future__ import annotations

from pathlib import Path
import sys
from typing import List

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from data.synthetic_data import (
    CandidateProfile,
    generate_fraudulent_candidate,
    generate_legitimate_candidate,
)


FEATURE_NAMES: List[str] = [
    "profile_velocity_gap",
    "confidence_variance",
    "mean_scar_tissue",
    "mean_terminology_era",
    "mean_specificity",
    "confidence_hard_drop",
    "round_progress",
]


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def extract_features(
    candidate: CandidateProfile, current_round: int, total_rounds: int = 4
) -> np.ndarray:
    effective_total_rounds = max(total_rounds, 1)
    clamped_round = max(0, min(current_round, effective_total_rounds - 1))
    n_seen = clamped_round + 1

    confidence = candidate.confidence_scores[:n_seen]
    specificity = candidate.specificity_scores[:n_seen]
    scar_tissue = candidate.scar_tissue_scores[:n_seen]
    terminology_era = candidate.terminology_era_scores[:n_seen]

    claimed_months = max(candidate.claimed_years_experience * 12.0, 1e-6)
    profile_ratio = candidate.months_since_first_skill_signal / claimed_months
    profile_velocity_gap = 1.0 - min(profile_ratio, 1.0)

    confidence_std = float(np.std(confidence)) if confidence else 0.0
    confidence_variance = confidence_std / 0.5

    mean_scar_tissue = float(np.mean(scar_tissue)) if scar_tissue else 0.0
    mean_terminology_era = float(np.mean(terminology_era)) if terminology_era else 0.0
    mean_specificity = float(np.mean(specificity)) if specificity else 0.0

    even_conf = [v for idx, v in enumerate(confidence) if idx % 2 == 0]
    odd_conf = [v for idx, v in enumerate(confidence) if idx % 2 == 1]
    even_mean = float(np.mean(even_conf)) if even_conf else 0.0
    odd_mean = float(np.mean(odd_conf)) if odd_conf else even_mean
    # Expected raw range is roughly [-1, 1]; map to [0, 1] by centering at 0.
    confidence_hard_drop = (even_mean - odd_mean + 1.0) / 2.0

    round_progress = clamped_round / float(effective_total_rounds)

    obs = np.array(
        [
            _clip01(profile_velocity_gap),
            _clip01(confidence_variance),
            _clip01(mean_scar_tissue),
            _clip01(mean_terminology_era),
            _clip01(mean_specificity),
            _clip01(confidence_hard_drop),
            _clip01(round_progress),
        ],
        dtype=np.float32,
    )
    return obs


def describe_observation(obs: np.ndarray) -> None:
    notes = [
        "higher = more suspicious history/tenure mismatch",
        "lower = more suspiciously uniform confidence",
        "lower = more suspicious lack of failure experience",
        "lower = more suspiciously only current terminology",
        "context feature (high specificity alone is not proof)",
        "lower = suspicious (no drop on harder/odd rounds)",
        "context feature (interview progress)",
    ]

    print("Feature                    | Value  | Fraud Signal Note")
    print("---------------------------+--------+-----------------------------------------------")
    for feature_idx, feature_name in enumerate(FEATURE_NAMES):
        value = float(obs[feature_idx]) if feature_idx < len(obs) else 0.0
        print(f"{feature_name:27s} | {value:0.3f} | {notes[feature_idx]}")


if __name__ == "__main__":
    legit = generate_legitimate_candidate("demo_legit")
    fraud = generate_fraudulent_candidate("demo_fraud")

    legit_obs = extract_features(legit, current_round=3, total_rounds=4)
    fraud_obs = extract_features(fraud, current_round=3, total_rounds=4)

    print("=== Legitimate Candidate Observation (round 3) ===")
    describe_observation(legit_obs)
    print()

    print("=== Fraudulent Candidate Observation (round 3) ===")
    describe_observation(fraud_obs)
    print()

    print("=== Contrast (fraud - legit) ===")
    for idx, name in enumerate(FEATURE_NAMES):
        delta = float(fraud_obs[idx] - legit_obs[idx])
        print(f"{name:27s}: {delta:+0.3f}")
