from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
from typing import Dict, Tuple

# Project root on path for `data`, `env`, `agent`, `evaluation` imports
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3.common.env_checker import check_env

from agent.agent import FraudDetectionAgent, RandomBaselineAgent
from data.synthetic_data import generate_dataset
from env.candidate_env import ACTION_NAMES, CandidateEvaluationEnv
from evaluation.metrics import evaluate_agent


def _print_comparison_table(
    trained_metrics: Dict[str, float], baseline_metrics: Dict[str, float]
) -> None:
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
        print(
            f"{label:<{metric_w}} {trained_metrics[key]:<{val_w}.2f} "
            f"{baseline_metrics[key]:<{val_w}.2f}"
        )


def _outcome_label(last_action: int) -> str:
    if last_action == 0:
        return "forced end after max follow-ups (last action: ask_followup)"
    return f"{ACTION_NAMES.get(last_action, str(last_action))}"


def _save_agent_comparison_chart(
    trained_metrics: Dict[str, float],
    baseline_metrics: Dict[str, float],
    out_path: Path,
) -> None:
    labels = ["Fraud detection rate", "False positive rate"]
    ppo_vals = [
        trained_metrics["fraud_detection_rate"],
        trained_metrics["false_positive_rate"],
    ]
    rand_vals = [
        baseline_metrics["fraud_detection_rate"],
        baseline_metrics["false_positive_rate"],
    ]
    x = range(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([i - width / 2 for i in x], ppo_vals, width, label="Trained PPO")
    ax.bar([i + width / 2 for i in x], rand_vals, width, label="Random Baseline")
    ax.set_ylabel("Rate")
    ax.set_title("PPO Agent vs Random Baseline")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("outputs").mkdir(parents=True, exist_ok=True)

    dataset = generate_dataset(n_legitimate=200, n_fraud=200, seed=42)
    print(
        "Dataset: 400 candidates (200 legitimate, 200 fraudulent)"
    )

    env = CandidateEvaluationEnv(dataset, max_rounds=4)
    check_env(env, warn=True, skip_render_check=False)
    print("check_env: completed with no assertion failures (see warnings above if any).")

    agent = FraudDetectionAgent(env, model_path="./models/ppo_fraud_agent")
    train_start = datetime.now()
    print(f"Training started at {train_start.isoformat(timespec='seconds')}")
    agent.train(total_timesteps=50_000, progress_bar=True)
    train_end = datetime.now()
    print(f"Training finished at {train_end.isoformat(timespec='seconds')}")

    baseline = RandomBaselineAgent(env)
    trained_metrics = evaluate_agent(agent, env, n_episodes=100)
    baseline_metrics = evaluate_agent(baseline, env, n_episodes=100)
    print()
    _print_comparison_table(trained_metrics, baseline_metrics)
    print()

    print("=== WALKTHROUGH EPISODE ===")
    obs, info = env.reset(seed=12345)
    is_fraud = bool(info["is_fraud"])
    env.render()
    episode_reward = 0.0
    terminated = False
    truncated = False
    last_action = 0
    while not (terminated or truncated):
        action, _ = agent.predict(obs)
        last_action = int(action)
        obs, reward, terminated, truncated, _step_info = env.step(last_action)
        episode_reward += float(reward)
        env.render()
    print(
        f"Walkthrough — final reward: {episode_reward:.3f} | "
        f"outcome: {_outcome_label(last_action)} | "
        f"ground_truth_is_fraud={is_fraud}"
    )
    print()

    chart_path = Path("outputs") / "agent_comparison.png"
    _save_agent_comparison_chart(trained_metrics, baseline_metrics, chart_path)
    print("Chart saved to outputs/agent_comparison.png")


if __name__ == "__main__":
    main()
