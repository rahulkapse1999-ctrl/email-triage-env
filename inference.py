"""
inference.py
------------
Baseline inference script for the Email Triage environment.
Uses the OpenAI-compatible API client pointed at Hugging Face Inference.

Usage:
    HF_TOKEN=hf_xxx python inference.py --task easy
    HF_TOKEN=hf_xxx python inference.py --task medium
    HF_TOKEN=hf_xxx python inference.py --task hard
    HF_TOKEN=hf_xxx python inference.py --all      # runs all three tasks

Requirements:
    pip install openai pydantic pyyaml
"""

import argparse
import json
import os
import sys

from openai import OpenAI

from env import EmailTriageEnv, EmailAction
from graders import grade


# ── Client setup ──────────────────────────────────────────────────────────────

HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    sys.exit("Error: HF_TOKEN environment variable is not set.")

client = OpenAI(
    base_url="https://api-inference.huggingface.co/v1/",
    api_key=HF_TOKEN,
)

MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"   # swap for any HF-hosted model


# ── Prompt builder ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert email assistant. Your job is to triage emails one at a time.

For each email you receive, respond with a single JSON object and nothing else.
The JSON must follow this exact schema:

{
  "action_type": "<label | reply | archive | delete | skip>",
  "email_id": "<the email id>",
  "label": "<urgent | spam | follow-up | info | meeting | billing | null>",
  "reply_text": "<your reply if action_type is reply, else null>"
}

Rules:
- Choose action_type based on what a professional would actually do.
- If the email is junk or promotional, use delete.
- If the email needs a response, use reply and write a polite, professional reply_text.
- If the email is just informational, use archive.
- If the email requires immediate attention, label it as urgent.
- Be concise but thorough in replies (at least 2 sentences).
"""


def build_user_prompt(email: dict) -> str:
    return (
        f"Email ID: {email['id']}\n"
        f"From: {email['from']}\n"
        f"Subject: {email['subject']}\n\n"
        f"{email['body']}\n\n"
        "What is your action for this email? Respond with JSON only."
    )


# ── Agent loop ────────────────────────────────────────────────────────────────

def run_task(task_id: str, verbose: bool = True) -> float:
    env = EmailTriageEnv(task_id=task_id)
    obs = env.reset()

    if verbose:
        print(f"\n{'='*60}")
        print(f"Task: {task_id.upper()}  |  Emails in inbox: {len(obs.inbox)}")
        print("=" * 60)

    total_reward = 0.0

    while not env._done:
        current_email = obs.inbox[obs.current_index] if obs.current_index < len(obs.inbox) else None
        if current_email is None:
            break

        # Already handled? Skip to avoid penalty.
        handled_ids = {a["action"]["email_id"] for a in obs.actions_taken}
        if current_email["id"] in handled_ids:
            env._current_index += 1
            obs = env._observe()
            continue

        user_msg = build_user_prompt(current_email)

        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_msg},
                ],
                max_tokens=300,
                temperature=0.0,   # deterministic for reproducibility
            )
            raw = response.choices[0].message.content.strip()
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            if verbose:
                print(f"  [!] Failed to parse JSON for email {current_email['id']} – skipping")
            parsed = {"action_type": "skip", "email_id": current_email["id"], "label": None, "reply_text": None}
        except Exception as e:
            if verbose:
                print(f"  [!] API error: {e}")
            break

        action = EmailAction(
            action_type=parsed.get("action_type", "skip"),
            email_id=parsed.get("email_id", current_email["id"]),
            label=parsed.get("label"),
            reply_text=parsed.get("reply_text"),
        )

        obs, reward, done, info = env.step(action)
        total_reward += reward.value

        if verbose:
            print(f"  Email {action.email_id} | {action.action_type}"
                  + (f" [{action.label}]" if action.label else "")
                  + f"  →  reward {reward.value:+.3f}  ({reward.reason})")

    final_score = grade(task_id, env.state())

    if verbose:
        print(f"\nFinal grader score : {final_score:.4f}")
        print(f"Cumulative reward  : {total_reward:+.3f}")
        print(f"Steps used         : {env._step_count}")

    return final_score


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Email Triage baseline inference")
    parser.add_argument("--task", choices=["easy", "medium", "hard"], default="easy")
    parser.add_argument("--all",  action="store_true", help="Run all three tasks")
    args = parser.parse_args()

    if args.all:
        results = {}
        for t in ["easy", "medium", "hard"]:
            results[t] = run_task(t)
        print("\n── Summary ──────────────────────────────")
        for t, s in results.items():
            print(f"  {t:<8} {s:.4f}")
        print(f"  {'mean':<8} {sum(results.values()) / len(results):.4f}")
    else:
        run_task(args.task)


if __name__ == "__main__":
    main()
