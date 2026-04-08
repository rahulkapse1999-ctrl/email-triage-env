"""
graders.py
----------
Programmatic graders for all three Email Triage tasks.
Each grader receives the final environment state and returns a float in [0.0, 1.0].
Scores are deterministic: same state always produces the same score.
"""

from __future__ import annotations


def grade_easy(state: dict) -> float:
    """
    Easy task: 3 emails.
    Full credit requires labelling the urgent email, deleting spam,
    and replying to the meeting invite.
    """
    return _score_actions(
        actions=state["actions_taken"],
        rubric={
            "e1": {"action_type": "label",  "label": "urgent"},
            "e2": {"action_type": "delete", "label": None},
            "e3": {"action_type": "reply",  "label": None},
        },
    )


def grade_medium(state: dict) -> float:
    """
    Medium task: 6 emails.
    Adds billing reply, archiving informational mail, and deleting recruiter spam.
    """
    return _score_actions(
        actions=state["actions_taken"],
        rubric={
            "e1": {"action_type": "label",   "label": "urgent"},
            "e2": {"action_type": "delete",  "label": None},
            "e3": {"action_type": "reply",   "label": None},
            "m1": {"action_type": "reply",   "label": "billing"},
            "m2": {"action_type": "archive", "label": None},
            "m3": {"action_type": "delete",  "label": None},
        },
    )


def grade_hard(state: dict) -> float:
    """
    Hard task: 10 emails.
    Requires nuanced triage including urgent legal email, follow-up reply,
    CEO slide request, and informational archiving.
    """
    return _score_actions(
        actions=state["actions_taken"],
        rubric={
            "e1": {"action_type": "label",   "label": "urgent"},
            "e2": {"action_type": "delete",  "label": None},
            "e3": {"action_type": "reply",   "label": None},
            "m1": {"action_type": "reply",   "label": "billing"},
            "m2": {"action_type": "archive", "label": None},
            "m3": {"action_type": "delete",  "label": None},
            "h1": {"action_type": "reply",   "label": "urgent"},
            "h2": {"action_type": "reply",   "label": "follow-up"},
            "h3": {"action_type": "archive", "label": None},
            "h4": {"action_type": "label",   "label": "urgent"},
        },
    )


# ── Shared scoring helper ─────────────────────────────────────────────────────

def _score_actions(actions: list[dict], rubric: dict) -> float:
    """
    For each email in the rubric, award partial credit:
      - 0.5 pts for correct action_type
      - 0.5 pts for correct label (if label matters for that email)
    Returns the mean across all rubric entries, clamped to [0.0, 1.0].
    """
    if not rubric:
        return 0.0

    total = 0.0
    max_score = len(rubric)

    # Build a lookup: email_id -> last action taken
    acted = {}
    for entry in actions:
        a = entry["action"]
        acted[a["email_id"]] = a

    for email_id, expected in rubric.items():
        action = acted.get(email_id)
        if action is None:
            continue  # email not handled at all

        pts = 0.0

        # Action type match
        if action.get("action_type") == expected["action_type"]:
            pts += 0.5

        # Label match (only scored when rubric specifies a label)
        if expected["label"] is not None:
            if action.get("label") == expected["label"]:
                pts += 0.5
        else:
            # No label required – award the other 0.5 freely if action type matched
            if action.get("action_type") == expected["action_type"]:
                pts += 0.5

        total += pts

    return round(min(1.0, total / max_score), 4)


# ── Convenience dispatcher ────────────────────────────────────────────────────

GRADERS = {
    "easy":   grade_easy,
    "medium": grade_medium,
    "hard":   grade_hard,
}


def grade(task_id: str, state: dict) -> float:
    grader = GRADERS.get(task_id)
    if grader is None:
        raise ValueError(f"Unknown task_id '{task_id}'. Choose from: {list(GRADERS)}")
    return grader(state)
