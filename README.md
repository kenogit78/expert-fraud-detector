# Expert Fraud Detector (POC)

For the **strategy memo** (feature thesis, RL framing, ground truth, live bonus) aligned to the Sterling Code take-home, see **`STRATEGY_MEMO.md`** (under 500 words).

## Submission (Sterling Code take-home)

Do this **yourself** (this repo cannot send mail for you):

1. **Fill in your name** at the top of `STRATEGY_MEMO.md` (replace the author placeholder).
2. **Push this project to GitHub** (or similar) and confirm the link is public or accessible to the employer.
3. **Email** **hr@sterlingcode.org** with:
   - **Final report:** attach or paste **`STRATEGY_MEMO.md`** (or export to PDF if you prefer one file).
   - **GitHub link** to this repository in the body of the email.
4. **Bonus:** Optional **Loom** walkthrough of your reasoning and a quick code tour—in your own words; no need to show every file.

**Human-first:** Reread the memo once in your voice; the prioritization lines (especially **why** a few signals beat a large feature dump) should sound like **your** judgment. The implementation already favors **few, high-leverage** signals over volume.

---

This project is a proof-of-concept **reinforcement learning** pipeline that simulates a multi-round “technical interview” over synthetic candidate profiles. A **PPO** policy learns when to gather more signal (`ask_followup`), clear someone (`pass`), escalate to a human, or **flag** likely fraud. The goal is not to score “correct answers,” but to **combine behavioral and profile-shape features** that separate synthetic honest experts from synthetic impostors—extensible later to live signals (see `bonus/multimodal_evaluator.py`).

## Four fraud signals (intuition, not just definitions)

The observation vector encodes several features; the four **core fraud signals** below are the ones that carry most of the “why would this person be fake?” story. (Other dimensions, e.g. round progress, provide context for where you are in the interview.)

1. **Profile vs. skill timeline (profile velocity gap)**  
   Real seniority usually leaves a **coherent trail**: claimed years of experience should match how far back stable skill signals go. Fraud often **over-claims tenure** while the observable history only covers a **short recent window**—as if the persona was assembled recently. The gap is suspicious because **identity and time depth don’t co-move** the way they do for someone who actually lived through those years.

2. **Confidence calibration (variance + hard-round drop)**  
   Experts **know what they don’t know**: easy rounds feel easy, genuinely hard rounds **dent** self-reported confidence. Models and coached impostors often show **uniformly high confidence** and **no meaningful dip** on harder prompts, because they lack metacognitive pain around failure modes they never hit. Low variance and a **flat** odd-vs-even pattern suggest **performative certainty**, not expertise.

3. **Scar tissue (failure and repair)**  
   Real practitioners accumulate stories of **breakages, outages, wrong turns, and fixes**. Fraudulent or LLM-shaped answers skew toward **pristine happy paths**—correct-sounding narrative with little texture of things going wrong. Low “scar tissue” scores are suspicious because **competence without scars** is statistically rare in people who actually operated systems at scale.

4. **Terminology era and polish (terminology era + specificity)**  
   Human experts **age their vocabulary**: mix of older terms, deprecated APIs, war stories, and newer jargon. Content that simply **nails the latest buzzwords** with **hyper-specific, textbook phrasing** and **no era drift** can indicate **lookup or generation** optimized for plausibility rather than lived migration between stack generations. It is **not** proof by itself—specificity is valid for careful experts—but **combined** with flat confidence and short history it becomes a shape anomaly.

## RL framing

- **State (observation):** A fixed-length vector of **normalized features** in \([0,1]\) built from the candidate profile and **interview round** (profile/behavior signals + `round_progress`). The multimodal extension appends **live** features (see `bonus/`).
- **Action space:** Four discrete actions — `ask_followup`, `escalate_to_human`, `pass`, `flag_fraud`.
- **Reward:** Terminal rewards favor **correct disposition** (flag fraud when fraud, pass when legitimate); smaller rewards/penalties for escalation; **intermediate asks** are neutral; **running out of rounds** without deciding incurs a penalty—so the agent must **balance information vs. commitment**.
- **Why PPO instead of a simple classifier?** A classifier scores a **single static feature vector**; here the policy chooses a **sequence** of actions under **partial observability** (features unfold over rounds). PPO fits a **stochastic policy** over discrete actions with **stable updates**, supports **on-policy** credit assignment for **delayed** terminal rewards, and integrates cleanly with Gymnasium for **future extensions** (different costs per action, curriculum, or auxiliary signals). A classifier could be a baseline on **final-round** features, but it would not natively learn **when to stop asking** vs. **commit**.

## Install and run

```bash
cd expert_fraud_detector
python3.12 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Python **3.12** (or **3.11**) is recommended so dependencies install from wheels; **3.14** can force source builds for some optional packages.

`main.py` builds the dataset, sanity-checks the env with Stable-Baselines3’s `check_env`, trains PPO, evaluates vs. a random baseline, runs a short walkthrough, and saves `outputs/agent_comparison.png`. Ensure `outputs/` and `models/` exist or let the script create them.

## Ground truth and production feedback

This POC’s **labels are synthetic** (`is_fraud` is known by construction), so metrics measure **alignment with the generator**, not real-world fraud. In production, **ground truth is delayed and noisy**: a **human reviewer** disposition (pass / fail / fraud / unclear), later **outcome** (hire performance, audit findings, appeal), and **escalation** outcomes should flow into a **label store**, then **periodic or triggered retraining** (batch or continued fine-tuning) with versioned datasets and holdout sets. The loop looks like: **live session → policy recommendation + human decision → recorded features + final label → aggregate → retrain/evaluate → deploy**.

## What this system does **not** do

It is **not a lie detector** and does not verify objective fact. It **does not** judge whether individual answers are “wrong” in a domain sense. It **flags distributional and behavioral shape** (timeline coherence, calibration, experiential texture, language-era patterns, and—later—live channels) that **correlate with synthetic fraud** in this demo. Always pair automated signals with **human review** and **governance**.

## Bonus: multimodal live signals

See `bonus/multimodal_evaluator.py` for a sketch of extending observations with **live** behavioral features (latency, gaze stability, tab switches, typing rhythm) and `LiveCandidateEnv`.
