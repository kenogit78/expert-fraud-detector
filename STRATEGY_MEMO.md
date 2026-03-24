# Strategy Memo: Knowledge Integrity & Expert Verification Engine

**Author:** *(add your name before sending)*

## The Core Thesis

Real expertise is messy. It accumulates unevenly, leaves gaps in predictable places, and comes with strong opinions about things that broke in production. LLM-assisted fraud is the opposite—clean, confident, and complete in ways no real career trajectory is.

The system should be built around that contrast: not "did they answer correctly?" but **does the shape of what they know match how they claim to have learned it?**

## Feature Engineering: The Signals That Actually Matter

Most detectors chase bad answers. **An LLM won't give bad answers**—the tell is the **texture** of plausible ones.

**Four signals, in order of how much I'd weigh them:**

**1. Profile velocity vs. claimed depth.** Skills don't arrive fully formed; they surface in titles, work, endorsements, then in how someone discusses adjacent failures. A **discontinuity**—e.g. long claimed tenure but little infrastructure history until recently—is load-bearing.

**2. Confidence that doesn't vary where it should.** Real engineers caveat hard questions ("depends," "we got this wrong first"). Fraudulent or generated answers stay **uniformly confident**; the model can't feel what should hurt. **Variance and hard-round dips** beat reading answer text alone.

**3. No scar tissue.** Practitioners describe **what broke, what they abandoned, what they'd never repeat**—failure modes you only know from production. Narratives that are all "how it works" and no "what we ran into" score down.

**4. Terminology too current.** Humans **anchor language to when they learned** something—old API names, deprecated patterns, version-specific phrasing. LLM answers overuse **today's canonical vocabulary** with suspicious consistency.

## The RL Framework

This is **sequential**, not one-shot: at each stage, enough signal to **call it** or **keep probing**—a natural fit for RL.

**State (POC):** Fixed-length vector in \([0,1]\): **seven** screening features (timeline tension, confidence shape, scar tissue, terminology era, specificity, hard-round confidence drop, interview progress)—`features/feature_extractor.py`, `env/candidate_env.py`. Incomplete early; enriches with follow-ups.

**Actions:** `ask_followup`, `escalate_to_human`, `pass`, `flag_fraud`—the agent sets **pacing**, not only the terminal label.

**Reward:** `ask_followup` → **0**; **timeout** (max rounds, undecided) → **−0.2**. `flag_fraud` → **+1.0** / **−1.0** (fraud / legitimate). `pass` → **+0.5** / **−1.0** (legitimate / fraud). `escalate_to_human` → **+0.3** / **−0.1** (fraud / legitimate). Production retunes weights; the POC keeps **strong pain for false flags and missed fraud**.

**Algorithm:** **PPO**—small discrete action space, short episodes, stable exploration vs. commitment.

**Ground truth:** Synthetic labels in the POC. Production: **reviewer decisions + delayed outcomes**; train on **confirmed** cases, not self-predictions.

## The Honest Constraint

The hardest part isn't the model—it's **feedback latency**. You may not know a hire was fraudulent for months. The architecture must assume **slow, noisy rewards** or the RL loop never closes.

**The signal is in the shape of what someone knows, not just what they know.**
