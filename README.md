# Rashomon Robustness — Function-Space Auditing with LLM-WSP

Research status: **active investigation; no confirmed manuscript claim** (2026-12-14).

## Objective

Discover diverse functions satisfying a common predictive-loss constraint around an already trained model, and use their diversity to audit model-choice stability. Weight-space programming (WSP) is an exploration tool, not the final contribution. The target is a rigorous international ML conference submission; novelty and venue readiness remain unverified.

The objective is **functional diversity**, not improving the original model's predictive loss, minimizing weight changes, or designing an activation-specific optimizer.

## Research records

- [RESEARCH_STATUS.md](RESEARCH_STATUS.md): current question, claims and immediate next action.
- [RESEARCH_DECISION.md](RESEARCH_DECISION.md): scope and research direction.
- [RESEARCH_LOG.md](RESEARCH_LOG.md): chronological decisions and exploratory findings.
- [EVIDENCE.md](EVIDENCE.md): mathematical results, prior reported experiments and limitations.
- [research/R14_EXPERIMENT_PLAN.md](research/R14_EXPERIMENT_PLAN.md): real LLM comparison and local execution handoff.

Research governance: [Oh-My-Research, pinned revision](https://github.com/sngmng6506/Oh-My-Research/tree/02adb14db6ca4caecfc2ab3b3e5ded2cfa0d1b80). Preserve negative results; separate exploratory observations, mathematical claims, and independently reviewed evidence.

This repository is a separate research track from research_rashomon. Initial commit records direction only; experiment artifacts and executable code require separate verified import. Never commit API credentials.

## Agent skills

[.github/skills/](.github/skills/) holds a copy of [HKUSTDial/Supervisor-Skills](https://github.com/HKUSTDial/Supervisor-Skills) skills (CC BY-NC-SA 4.0, see .github/skills/LICENSE): idea-evaluator, tech-paper-template, deep-research, intro-drafter, paper-writer, paper-polish, pre-submission-reviewer, figure-designer, benchmark-paper-template, vibe-research-workflow. Applied so far: [research/IDEA_EVAL_2026-12-18.md](research/IDEA_EVAL_2026-12-18.md) and [research/TECH_PAPER_SKELETON_2026-12-18.md](research/TECH_PAPER_SKELETON_2026-12-18.md).
