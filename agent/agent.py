from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Tuple

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))


def _model_zip_path(model_path: str) -> Path:
    path = Path(model_path)
    if path.suffix != ".zip":
        path = path.with_suffix(".zip")
    return path


class FraudDetectionAgent:
    """PPO-based fraud detection agent wrapping Stable-Baselines3."""

    def __init__(self, env: gym.Env, model_path: str = "./models/ppo_fraud_agent"):
        self.env = env
        self.model_path = model_path
        self.model: PPO | None = None

    def train(self, total_timesteps: int = 50000, progress_bar: bool = True) -> None:
        self.model = PPO(
            "MlpPolicy",
            self.env,
            learning_rate=3e-4,
            n_steps=512,
            batch_size=64,
            n_epochs=10,
            gamma=0.95,
            verbose=1,
        )
        self.model.learn(total_timesteps=total_timesteps, progress_bar=progress_bar)

        save_path = _model_zip_path(self.model_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(save_path))
        print("Training complete. Model saved.")

    def load(self) -> None:
        load_path = _model_zip_path(self.model_path)
        self.model = PPO.load(str(load_path), env=self.env)

    def predict(self, obs: Any) -> Tuple[int, np.ndarray]:
        if self.model is None:
            raise RuntimeError("Call train() or load() before predict().")

        obs_arr = np.asarray(obs, dtype=np.float32)
        if obs_arr.ndim == 1:
            obs_batched = obs_arr[np.newaxis, :]
        else:
            obs_batched = obs_arr

        action, _ = self.model.predict(obs_batched, deterministic=False)
        obs_tensor = torch.as_tensor(obs_batched, device=self.model.device)

        with torch.no_grad():
            distribution = self.model.policy.get_distribution(obs_tensor)
            probs_t = distribution.distribution.probs.float().cpu().numpy()

        probs = np.asarray(probs_t[0], dtype=np.float32)
        action_int = int(np.asarray(action).reshape(-1)[0])
        return action_int, probs


class RandomBaselineAgent:
    """Uniform random policy over the environment's discrete action space."""

    def __init__(self, env: gym.Env):
        self.env = env

    def predict(self, obs: Any) -> Tuple[int, np.ndarray]:
        _ = obs
        action = int(self.env.action_space.sample())
        probs = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
        return action, probs


if __name__ == "__main__":
    from data.synthetic_data import generate_dataset
    from env.candidate_env import CandidateEvaluationEnv

    dataset = generate_dataset(n_legitimate=20, n_fraud=20, seed=42)
    env = CandidateEvaluationEnv(dataset, max_rounds=4)

    agent = FraudDetectionAgent(env)
    agent.train(total_timesteps=5000, progress_bar=True)

    obs, _info = env.reset(seed=0)
    action, probs = agent.predict(obs)
    print(f"predicted action: {action}")
    print(f"action probabilities: {probs}")
