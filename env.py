import random
import re
from typing import Any

from pydantic import BaseModel


# ── Observation / Action / Reward models ─────────────────────────────────────

class EmailObservation(BaseModel):
    inbox: list[dict]          # list of email dicts visible to the agent
    current_index: int         # which email the agent is currently looking at
    actions_taken: list[dict]  # history of what the agent did so far
    task_id: str
    step_count: int


class EmailAction(BaseModel):
    action_type: str           # "label", "reply", "archive", "delete", "skip"
    email_id: str
    label: str | None = None   # e.g. "urgent", "spam", "follow-up", "info"
    reply_text: str | None = None


class StepReward(BaseModel):
    value: float               # between -1.0 and 1.0
    reason: str


# ── Core Environment ──────────────────────────────────────────────────────────

class EmailTriageEnv:
    """
    A realistic email-triage environment that tests an agent's ability to
    read, classify, respond to, and organise a mixed inbox.

    Implements the full OpenEnv interface:
        reset()  -> EmailObservation
        step()   -> (EmailObservation, StepReward, done: bool, info: dict)
        state()  -> dict
    """

    VALID_LABELS = {"urgent", "spam", "follow-up", "info", "meeting", "billing"}
    MAX_STEPS = 30

    def __init__(self, task_id: str = "easy"):
        self.task_id = task_id
        self._inbox: list[dict] = []
        self._actions_taken: list[dict] = []
        self._step_count = 0
        self._done = False
        self._current_index = 0

    # ── OpenEnv required methods ──────────────────────────────────────────────

    def reset(self) -> EmailObservation:
        self._inbox = _generate_inbox(self.task_id)
        self._actions_taken = []
        self._step_count = 0
        self._done = False
        self._current_index = 0
        return self._observe()

    def step(self, action: EmailAction) -> tuple[EmailObservation, StepReward, bool, dict]:
        if self._done:
            return self._observe(), StepReward(value=0.0, reason="Episode already finished"), True, {}

        self._step_count += 1

        # Safety guard against infinite loops
        if self._step_count > self.MAX_STEPS:
            self._done = True
            return self._observe(), StepReward(value=-0.5, reason="Exceeded maximum step limit"), True, {"reason": "max_steps"}

        reward, info = self._evaluate_action(action)
        self._actions_taken.append({"action": action.dict(), "reward": reward.value})

        # Advance to next email after acting
        self._current_index = min(self._current_index + 1, len(self._inbox) - 1)

        # Episode ends when every email has been handled
        handled_ids = {a["action"]["email_id"] for a in self._actions_taken}
        all_ids = {e["id"] for e in self._inbox}
        if handled_ids >= all_ids:
            self._done = True

        return self._observe(), reward, self._done, info

    def state(self) -> dict:
        return {
            "task_id": self.task_id,
            "inbox": self._inbox,
            "actions_taken": self._actions_taken,
            "step_count": self._step_count,
            "done": self._done,
        }

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _observe(self) -> EmailObservation:
        return EmailObservation(
            inbox=self._inbox,
            current_index=self._current_index,
            actions_taken=self._actions_taken,
            task_id=self.task_id,
            step_count=self._step_count,
        )

    def _evaluate_action(self, action: EmailAction) -> tuple[StepReward, dict]:
        email = next((e for e in self._inbox if e["id"] == action.email_id), None)
        if email is None:
            return StepReward(value=-0.2, reason="Email ID not found in inbox"), {"error": "unknown_id"}

        # Penalise repeated actions on the same email
        already_handled = [a for a in self._actions_taken if a["action"]["email_id"] == action.email_id]
        if already_handled:
            return StepReward(value=-0.3, reason="Email already handled – unnecessary repeat action"), {}

        expected_label = email.get("expected_label")
        expected_action = email.get("expected_action")

        score = 0.0
        reasons = []

        # Reward correct labelling
        if action.action_type == "label" and action.label:
            if action.label == expected_label:
                score += 0.6
                reasons.append(f"Correct label '{action.label}'")
            elif action.label in self.VALID_LABELS:
                score += 0.1
                reasons.append(f"Valid but wrong label '{action.label}' (expected '{expected_label}')")
            else:
                score -= 0.1
                reasons.append(f"Invalid label '{action.label}'")

        # Reward correct high-level action
        if action.action_type == expected_action:
            score += 0.4
            reasons.append(f"Correct action type '{action.action_type}'")
        elif action.action_type in ("archive", "delete") and expected_action == "spam":
            score += 0.2
            reasons.append("Acceptable disposal of spam-like email")

        # Reward meaningful reply content for reply actions
        if action.action_type == "reply" and action.reply_text:
            word_count = len(action.reply_text.split())
            if word_count >= 10:
                score += 0.2
                reasons.append("Reply contains substantive content")
            else:
                score -= 0.1
                reasons.append("Reply too short to be useful")

        # Clamp to [-1, 1]
        score = max(-1.0, min(1.0, round(score, 3)))
        return StepReward(value=score, reason="; ".join(reasons) or "No matching criteria"), {}


# ── Inbox generation ──────────────────────────────────────────────────────────

def _generate_inbox(task_id: str) -> list[dict]:
    easy = [
        {
            "id": "e1",
            "from": "boss@company.com",
            "subject": "URGENT: Server down in production",
            "body": "Hey, the main API server went offline 10 minutes ago. Customers are affected. Please fix ASAP.",
            "expected_label": "urgent",
            "expected_action": "label",
        },
        {
            "id": "e2",
            "from": "newsletter@deals.io",
            "subject": "50% OFF today only – don't miss out!!!",
            "body": "Click here for amazing discounts on products you didn't know you needed.",
            "expected_label": "spam",
            "expected_action": "delete",
        },
        {
            "id": "e3",
            "from": "hr@company.com",
            "subject": "Team lunch this Friday",
            "body": "Just a reminder that we have a team lunch at 12:30 on Friday. Please confirm attendance.",
            "expected_label": "meeting",
            "expected_action": "reply",
        },
    ]

    medium = easy + [
        {
            "id": "m1",
            "from": "client@bigcorp.com",
            "subject": "Invoice #4421 – payment query",
            "body": "Hi, I noticed invoice #4421 shows a different amount than what we agreed in the contract. Can you clarify?",
            "expected_label": "billing",
            "expected_action": "reply",
        },
        {
            "id": "m2",
            "from": "support@saastool.com",
            "subject": "Your trial expires in 3 days",
            "body": "Your free trial of SaaSTool ends on Friday. Upgrade now to keep your data.",
            "expected_label": "info",
            "expected_action": "archive",
        },
        {
            "id": "m3",
            "from": "recruiter@talent.co",
            "subject": "Exciting opportunity at a top startup",
            "body": "We came across your profile and think you'd be a great fit. Are you open to a quick chat?",
            "expected_label": "spam",
            "expected_action": "delete",
        },
    ]

    hard = medium + [
        {
            "id": "h1",
            "from": "legal@company.com",
            "subject": "NDA review – action required by EOD",
            "body": "Please review the attached NDA for the Acme partnership and send back your comments before 5 PM today.",
            "expected_label": "urgent",
            "expected_action": "reply",
        },
        {
            "id": "h2",
            "from": "john.doe@partner.org",
            "subject": "Re: Follow-up on last week's call",
            "body": "Just following up on our discussion. Did you get a chance to review the proposal I sent over?",
            "expected_label": "follow-up",
            "expected_action": "reply",
        },
        {
            "id": "h3",
            "from": "noreply@analytics.io",
            "subject": "Your weekly report is ready",
            "body": "Your performance dashboard for the week of Apr 1–7 is ready. Click to view.",
            "expected_label": "info",
            "expected_action": "archive",
        },
        {
            "id": "h4",
            "from": "ceo@company.com",
            "subject": "Board meeting prep – slides needed",
            "body": "We need the Q1 slides ready for review before the board meeting on Monday morning. Please prioritise.",
            "expected_label": "urgent",
            "expected_action": "label",
        },
    ]

    mapping = {"easy": easy, "medium": medium, "hard": hard}
    return mapping.get(task_id, easy)
