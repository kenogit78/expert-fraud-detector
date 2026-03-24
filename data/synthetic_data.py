from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import List, Optional

import random


@dataclass
class CandidateProfile:
    candidate_id: str
    is_fraud: bool
    claimed_years_experience: float
    months_since_first_skill_signal: float
    confidence_scores: List[float]
    specificity_scores: List[float]
    scar_tissue_scores: List[float]
    terminology_era_scores: List[float]


def _get_rng(rng: Optional[random.Random]) -> random.Random:
    return rng if rng is not None else random.Random()


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def generate_legitimate_candidate(
    candidate_id: str, n_rounds: int = 4, rng: Optional[random.Random] = None
) -> CandidateProfile:
    rng = _get_rng(rng)

    claimed_years = rng.uniform(3.0, 10.0)
    months_since_first_skill_signal = claimed_years * 12.0 * rng.uniform(0.8, 1.1)

    confidence_base = rng.uniform(0.55, 0.75)
    confidence_scores: List[float] = []
    for round_idx in range(n_rounds):
        # Alternating confidence models awareness that some rounds are harder.
        direction = 1.0 if round_idx % 2 == 0 else -1.0
        raw_score = confidence_base + direction * rng.gauss(0.12, 0.15)
        confidence_scores.append(_clip(raw_score, 0.0, 1.0))

    specificity_scores = [
        _clip(rng.gauss(0.65, 0.12), 0.3, 0.92) for _ in range(n_rounds)
    ]
    scar_tissue_scores = [
        _clip(rng.gauss(0.55, 0.15), 0.2, 0.85) for _ in range(n_rounds)
    ]
    terminology_era_scores = [
        _clip(rng.gauss(0.55, 0.2), 0.1, 0.9) for _ in range(n_rounds)
    ]

    return CandidateProfile(
        candidate_id=candidate_id,
        is_fraud=False,
        claimed_years_experience=claimed_years,
        months_since_first_skill_signal=months_since_first_skill_signal,
        confidence_scores=confidence_scores,
        specificity_scores=specificity_scores,
        scar_tissue_scores=scar_tissue_scores,
        terminology_era_scores=terminology_era_scores,
    )


def generate_fraudulent_candidate(
    candidate_id: str, n_rounds: int = 4, rng: Optional[random.Random] = None
) -> CandidateProfile:
    rng = _get_rng(rng)

    claimed_years = rng.uniform(4.0, 12.0)
    months_since_first_skill_signal = claimed_years * 12.0 * rng.uniform(0.15, 0.45)

    confidence_base = rng.uniform(0.82, 0.95)
    confidence_scores = [
        _clip(rng.gauss(confidence_base, 0.04), 0.0, 1.0) for _ in range(n_rounds)
    ]
    specificity_scores = [
        _clip(rng.gauss(0.78, 0.08), 0.6, 0.97) for _ in range(n_rounds)
    ]
    scar_tissue_scores = [
        _clip(rng.gauss(0.18, 0.1), 0.02, 0.4) for _ in range(n_rounds)
    ]
    terminology_era_scores = [
        _clip(rng.gauss(0.12, 0.07), 0.0, 0.3) for _ in range(n_rounds)
    ]

    return CandidateProfile(
        candidate_id=candidate_id,
        is_fraud=True,
        claimed_years_experience=claimed_years,
        months_since_first_skill_signal=months_since_first_skill_signal,
        confidence_scores=confidence_scores,
        specificity_scores=specificity_scores,
        scar_tissue_scores=scar_tissue_scores,
        terminology_era_scores=terminology_era_scores,
    )


def generate_dataset(
    n_legitimate: int = 200, n_fraud: int = 200, seed: int = 42
) -> List[CandidateProfile]:
    rng = random.Random(seed)
    profiles: List[CandidateProfile] = []

    for i in range(n_legitimate):
        profiles.append(generate_legitimate_candidate(f"legit_{i:04d}", rng=rng))
    for i in range(n_fraud):
        profiles.append(generate_fraudulent_candidate(f"fraud_{i:04d}", rng=rng))

    rng.shuffle(profiles)
    return profiles


def _mean_round_score(items: List[CandidateProfile], field: str) -> float:
    values: List[float] = []
    for item in items:
        values.extend(getattr(item, field))
    return mean(values) if values else 0.0


if __name__ == "__main__":
    demo_rng = random.Random(42)
    legitimate = [
        generate_legitimate_candidate(f"demo_legit_{i+1}", rng=demo_rng) for i in range(5)
    ]
    fraudulent = [
        generate_fraudulent_candidate(f"demo_fraud_{i+1}", rng=demo_rng) for i in range(5)
    ]
    demo_all = legitimate + fraudulent

    print("=== Sample Candidates (5 legitimate + 5 fraud) ===")
    for candidate in demo_all:
        mean_conf = mean(candidate.confidence_scores)
        mean_spec = mean(candidate.specificity_scores)
        mean_scar = mean(candidate.scar_tissue_scores)
        mean_era = mean(candidate.terminology_era_scores)
        print(
            f"{candidate.candidate_id:14s} | fraud={candidate.is_fraud:<5} "
            f"| years={candidate.claimed_years_experience:4.1f} "
            f"| months_signal={candidate.months_since_first_skill_signal:6.1f} "
            f"| conf={mean_conf:0.3f} spec={mean_spec:0.3f} "
            f"scar={mean_scar:0.3f} era={mean_era:0.3f}"
        )

    print("\n=== Distribution Sanity Check (means) ===")
    print(
        "Legit: "
        f"conf={_mean_round_score(legitimate, 'confidence_scores'):.3f}, "
        f"spec={_mean_round_score(legitimate, 'specificity_scores'):.3f}, "
        f"scar={_mean_round_score(legitimate, 'scar_tissue_scores'):.3f}, "
        f"era={_mean_round_score(legitimate, 'terminology_era_scores'):.3f}"
    )
    print(
        "Fraud: "
        f"conf={_mean_round_score(fraudulent, 'confidence_scores'):.3f}, "
        f"spec={_mean_round_score(fraudulent, 'specificity_scores'):.3f}, "
        f"scar={_mean_round_score(fraudulent, 'scar_tissue_scores'):.3f}, "
        f"era={_mean_round_score(fraudulent, 'terminology_era_scores'):.3f}"
    )
    print(
        "Expected pattern: fraud higher confidence/specificity, much lower scar_tissue/terminology_era."
    )
