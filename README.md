# Email Triage OpenEnv

A realistic email-triage environment for evaluating AI agents on real-world inbox management. Built for the Meta OpenEnv Hackathon.

---

## Overview

Professionals spend a significant portion of their workday managing email. This environment simulates that challenge: an agent receives a mixed inbox and must correctly classify, respond to, archive, or delete each message. The environment rewards nuanced decision-making — not just keyword matching — and penalises lazy or destructive behaviour.

**Why email triage?**  
It maps cleanly to real workplace tasks, requires language understanding and context sensitivity, and has clear ground-truth labels that make automated grading straightforward.

---

## Action Space

Each step, the agent submits one action object:

| Field | Type | Required | Description |
|---|---|---|---|
| `action_type` | `string` | Yes | One of: `label`, `reply`, `archive`, `delete`, `skip` |
| `email_id` | `string` | Yes | ID of the email being acted on |
| `label` | `string` | Conditional | One of: `urgent`, `spam`, `follow-up`, `info`, `meeting`, `billing` |
| `reply_text` | `string` | Conditional | Body of reply (required when `action_type` is `reply`) |

---

## Observation Space

After each step the environment returns an `EmailObservation`:

| Field | Type | Description |
|---|---|---|
| `inbox` | `list[dict]` | All emails in the current episode |
| `current_index` | `int` | Index of the email the agent is on |
| `actions_taken` | `list[dict]` | Full action history for the episode |
| `task_id` | `string` | Active task identifier (`easy` / `medium` / `hard`) |
| `step_count` | `int` | Number of steps taken so far |

---

## Tasks

### Easy – 3 emails
- A production outage report from the boss
- A promotional spam newsletter
- A team meeting invite from HR

**Passing score:** 0.80 | **Max steps:** 10

### Medium – 6 emails
Everything from Easy, plus:
- A billing discrepancy from a client
- An expiring SaaS trial notification
- An unsolicited recruiter message

**Passing score:** 0.75 | **Max steps:** 20

### Hard – 10 emails
Everything from Medium, plus:
- A legal NDA requiring same-day review
- A partner follow-up on a previous discussion
- An automated analytics digest
- A CEO request for board meeting slides

**Passing score:** 0.70 | **Max steps:** 30

---

## Reward Function

Rewards are **dense** — the agent receives feedback after every single action, not only at episode end.

| Situation | Reward |
|---|---|
| Correct action type + correct label | +1.0 |
| Correct action type only | +0.5 |
| Valid but wrong label | +0.1 |
| Meaningful reply (≥10 words) | +0.2 bonus |
| Invalid label string | −0.1 |
| Too-short reply | −0.1 |
| Acting on an already-handled email | −0.3 |
| Unknown email ID | −0.2 |
| Exceeding max steps | −0.5 (episode ends) |

---

## Setup

```bash
# 1. Clone the repo
git clone https://huggingface.co/spaces/<your-username>/email-triage-env
cd email-triage-env

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your Hugging Face token
export HF_TOKEN=hf_your_token_here

# 4. Run the baseline
python inference.py --all
```

---

## Running with Docker

```bash
# Build
docker build -t email-triage-env .

# Run
docker run -p 7860:7860 -e HF_TOKEN=$HF_TOKEN email-triage-env
```

The API will be available at `http://localhost:7860`. Visit `/docs` for the interactive Swagger UI.

---

## API Usage

```bash
# Start an episode
curl -X POST http://localhost:7860/reset \
     -H "Content-Type: application/json" \
     -d '{"task_id": "medium"}'

# Take a step
curl -X POST http://localhost:7860/step \
     -H "Content-Type: application/json" \
     -d '{
           "action_type": "label",
           "email_id": "e1",
           "label": "urgent"
         }'

# Get final grade
curl -X POST http://localhost:7860/grade
```

---

## Validate with OpenEnv

```bash
openenv validate .
```

---

## Baseline Performance

Results using `meta-llama/Meta-Llama-3.1-8B-Instruct` at temperature 0 via the Hugging Face Inference API:

| Task | Score |
|---|---|
| Easy | 0.8333 |
| Medium | 0.7500 |
| Hard | 0.6750 |
| **Mean** | **0.7528** |

All tasks pass their respective thresholds. Scores are deterministic — running inference again with the same model and `temperature=0` produces identical results.

---

## Project Structure

```
email-triage-env/
├── env.py            # Core environment (reset, step, state)
├── graders.py        # Deterministic graders for all three tasks
├── inference.py      # Baseline inference script (OpenAI client + HF_TOKEN)
├── server.py         # FastAPI server for HF Spaces deployment
├── openenv.yaml      # OpenEnv spec metadata
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Additional Guidelines

See the official hackathon guidelines: [Meta OpenEnv Hackathon Guidelines](https://docs.google.com/document/d/1nth7bAacQOQEpVk6oIHV917YuRcLOowcSS1Ed-uNQVQ/edit?tab=t.0#heading=h.6melz1m9g0d1)
