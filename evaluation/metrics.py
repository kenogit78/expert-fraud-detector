from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import gymnasium as gym

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from agent.agent import FraudDetectionAgent, RandomBaselineAgent


def evaluate_agent(agent: Any, env: gym.Env, n_episodes: int = 100) -> Dict[str, float]:
    n_fraud_seen = 0
    fraud_correctly_flagged = 0
    n_legitimate_seen = 0
    legitimate_false_flagged = 0
    n_escalation_endings = 0
    total_followups = 0.0
    total_reward = 0.0

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)
        is_fraud = bool(info["is_fraud"])
        episode_reward = 0.0
        followups = 0
        terminated = False
        truncated = False
        last_action = 0

        while not (terminated or truncated):
            action, _ = agent.predict(obs)
            last_action = int(action)
            obs, reward, terminated, truncated, _info = env.step(last_action)
            episode_reward += float(reward)
            if last_action == 0:
                followups += 1

        total_reward += episode_reward
        total_followups += followups

        if is_fraud:
            n_fraud_seen += 1
            if last_action == 3:
                fraud_correctly_flagged += 1
        else:
            n_legitimate_seen += 1
            if last_action == 3:
                legitimate_false_flagged += 1

        if last_action == 1:
            n_escalation_endings += 1

    fraud_detection_rate = (
        fraud_correctly_flagged / n_fraud_seen if n_fraud_seen else 0.0
    )
    false_positive_rate = (
        legitimate_false_flagged / n_legitimate_seen if n_legitimate_seen else 0.0
    )
    unnecessary_escalation_rate = n_escalation_endings / n_episodes
    mean_rounds_to_decision = total_followups / n_episodes
    mean_reward = total_reward / n_episodes

    return {
        "fraud_detection_rate": fraud_detection_rate,
        "false_positive_rate": false_positive_rate,
        "unnecessary_escalation_rate": unnecessary_escalation_rate,
        "mean_rounds_to_decision": mean_rounds_to_decision,
        "mean_reward": mean_reward,
    }


def compare_agents(
    trained_agent: Any,
    baseline_agent: Any,
    env: gym.Env,
    n_episodes: int = 100,
) -> None:
    trained_metrics = evaluate_agent(trained_agent, env, n_episodes)
    baseline_metrics = evaluate_agent(baseline_agent, env, n_episodes)

    rows: Tuple[Tuple[str, str], ...] = (
        ("Fraud Detection Rate", "fraud_detection_rate"),
        ("False Positive Rate", "false_positive_rate"),
        ("Unnecessary Escalation Rate", "unnecessary_escalation_rate"),
        ("Mean Rounds To Decision", "mean_rounds_to_decision"),
        ("Mean Reward", "mean_reward"),
    )

    col1 = "Trained PPO"
    col2 = "Random Baseline"
    metric_w = 30
    val_w = 14

    header = f"{'Metric':<{metric_w}} {col1:<{val_w}} {col2:<{val_w}}"
    print(header)
    print("-" * len(header))

    for label, key in rows:
        t_val = trained_metrics[key]
        b_val = baseline_metrics[key]
        print(
            f"{label:<{metric_w}} {t_val:<{val_w}.2f} {b_val:<{val_w}.2f}"
        )


if __name__ == "__main__":
    from data.synthetic_data import generate_dataset
    from env.candidate_env import CandidateEvaluationEnv

    dataset = generate_dataset(n_legitimate=40, n_fraud=40, seed=7)
    env = CandidateEvaluationEnv(dataset, max_rounds=4)

    trained = FraudDetectionAgent(env, model_path="./models/ppo_fraud_agent")
    model_file = Path("./models/ppo_fraud_agent.zip")
    try:
        trained.load()
        print("Loaded trained model from", model_file)
    except FileNotFoundError:
        print("No saved model found; training a quick PPO run...")
        trained.train(total_timesteps=5000, progress_bar=False)

    baseline = RandomBaselineAgent(env)

    print()
    compare_agents(trained, baseline, env, n_episodes=100)
    print()
