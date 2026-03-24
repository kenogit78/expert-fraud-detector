from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from data.synthetic_data import CandidateProfile, generate_dataset
from features.feature_extractor import describe_observation, extract_features


ACTION_NAMES: Dict[int, str] = {
    0: "ask_followup",
    1: "escalate_to_human",
    2: "pass",
    3: "flag_fraud",
}


class CandidateEvaluationEnv(gym.Env):
    """Multi-round candidate evaluation with discrete actions and 7D normalized observations."""

    metadata = {"render_modes": ["human"]}

    def __init__(self, dataset: List[CandidateProfile], max_rounds: int = 4):
        super().__init__()
        if not dataset:
            raise ValueError("dataset must be non-empty")
        self._dataset = list(dataset)
        self._max_rounds = max_rounds

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(7,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(4)

        self._candidate: Optional[CandidateProfile] = None
        self._round: int = 0
        self._last_action: Optional[int] = None

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self._last_action = None
        idx = int(self.np_random.integers(0, len(self._dataset)))
        self._candidate = self._dataset[idx]
        self._round = 0

        obs = extract_features(
            self._candidate, self._round, self._max_rounds
        ).copy()
        info = {
            "candidate_id": self._candidate.candidate_id,
            "is_fraud": self._candidate.is_fraud,
        }
        return obs, info

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self._candidate is None:
            raise RuntimeError("Call reset() before step()")

        action = int(action)
        self._last_action = action

        info: Dict[str, Any] = {
            "candidate_id": self._candidate.candidate_id,
            "is_fraud": self._candidate.is_fraud,
        }

        if action == 0:
            self._round += 1
            obs = extract_features(
                self._candidate, self._round, self._max_rounds
            ).copy()
            if self._round >= self._max_rounds:
                return obs, -0.2, True, False, info
            return obs, 0.0, False, False, info

        obs = extract_features(
            self._candidate, self._round, self._max_rounds
        ).copy()

        if action == 1:
            reward = 0.3 if self._candidate.is_fraud else -0.1
        elif action == 2:
            reward = 0.5 if not self._candidate.is_fraud else -1.0
        elif action == 3:
            reward = 1.0 if self._candidate.is_fraud else -1.0
        else:
            raise ValueError(f"Invalid action {action}; expected 0–3")

        return obs, reward, True, False, info

    def render(self) -> None:
        if self._candidate is None:
            print("Environment not initialized; call reset() first.")
            return
        action_str = (
            ACTION_NAMES[self._last_action]
            if self._last_action is not None
            else "(none — just reset)"
        )
        obs = extract_features(
            self._candidate, self._round, self._max_rounds
        ).copy()
        print(
            f"--- render: round={self._round} | id={self._candidate.candidate_id} | "
            f"is_fraud={self._candidate.is_fraud} | last_action={action_str} ---"
        )
        describe_observation(obs)
        print()


if __name__ == "__main__":
    dataset = generate_dataset(n_legitimate=50, n_fraud=50, seed=123)
    env = CandidateEvaluationEnv(dataset, max_rounds=4)

    for episode in range(3):
        print(f"\n{'=' * 60}\nEpisode {episode + 1}\n{'=' * 60}")
        obs, info = env.reset(seed=episode * 17 + 7)
        env.render()
        terminated = False
        truncated = False
        step_idx = 0
        while not (terminated or truncated):
            action = int(env.action_space.sample())
            obs, reward, terminated, truncated, info = env.step(action)
            step_idx += 1
            print(
                f"Step {step_idx}: action={ACTION_NAMES[action]} ({action}) | "
                f"reward={reward:+.2f} | terminated={terminated} | truncated={truncated}"
            )
            env.render()

        print(f"Episode {episode + 1} finished after {step_idx} steps.")
