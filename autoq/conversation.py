import re
from typing import Dict, List

from .data import INVALID_ANS
from .prompts import render_questioner_training_prompt


ROLE_PREFIX_RE = re.compile(r"^(q|question|questioner|a|answer|solver)\s*:\s*", re.IGNORECASE)


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def clean_question(text: str) -> str:
    normalized = normalize_whitespace(text)
    normalized = ROLE_PREFIX_RE.sub("", normalized)
    if "?" in normalized:
        normalized = normalized[: normalized.find("?") + 1]
    return normalized.strip(" \"'")


def clean_solver_reply(text: str) -> str:
    normalized = normalize_whitespace(text)
    return ROLE_PREFIX_RE.sub("", normalized).strip(" \"'")


def clean_dialogue_summary(text: str) -> str:
    return normalize_whitespace(text).strip(" \"'")


def render_transcript(turns: List[Dict]) -> str:
    if not turns:
        return ""

    lines = []
    for turn in turns:
        turn_index = turn["turn_index"]
        lines.append(f"Turn {turn_index} Questioner: {turn['question']}")
        lines.append(f"Turn {turn_index} Solver: {turn['answer']}")
    return "\n".join(lines)


def render_dialogue_context(
    turns: List[Dict],
    *,
    initial_direct_solution: str | None = None,
    initial_direct_answer: str | None = None,
    initial_attempt_type: str = "direct",
) -> str:
    pieces = []
    if initial_direct_solution:
        attempt_name = {
            "cot": "CoT",
            "direct": "direct",
        }.get((initial_attempt_type or "direct").lower(), "solver")
        pieces.append(
            f"Initial {attempt_name} solver attempt:\n"
            f"{initial_direct_solution.strip()}\n"
            f"Initial {attempt_name} predicted answer: {initial_direct_answer or INVALID_ANS}"
        )
    transcript = render_transcript(turns)
    if transcript:
        pieces.append(transcript)
    return "\n\n".join(pieces)


def render_final_solver_context(
    *,
    dialogue_summary: str,
    final_transcript: str,
    initial_direct_solution: str | None = None,
    initial_direct_answer: str | None = None,
    initial_attempt_type: str = "direct",
    include_initial_direct: bool = True,
) -> str:
    """Render the final solver context from the dialogue summary and optional initial attempt."""
    if not dialogue_summary:
        return final_transcript

    pieces = []
    attempt_name = {
        "cot": "CoT",
        "direct": "direct",
    }.get((initial_attempt_type or "direct").lower(), "solver")
    if not include_initial_direct and initial_direct_answer:
        pieces.append(f"Initial {attempt_name} candidate answer: {initial_direct_answer}")
    if include_initial_direct and initial_direct_solution:
        pieces.append(
            f"Initial {attempt_name} solver attempt (candidate; verify against the original problem):\n"
            f"{initial_direct_solution.strip()}\n"
            f"Initial {attempt_name} predicted answer: {initial_direct_answer or INVALID_ANS}"
        )
    pieces.append(f"Dialogue summary from later turns:\n{dialogue_summary.strip()}")
    return "\n\n".join(pieces)


def render_candidate_for_judge(candidate: Dict) -> str:
    transcript = render_dialogue_context(
        candidate.get("turns", []),
        initial_direct_solution=candidate.get("initial_direct_solution"),
        initial_direct_answer=candidate.get("initial_direct_predicted_answer"),
        initial_attempt_type=candidate.get("initial_attempt_type", "direct"),
    ) or "(no dialogue)"
    final_solution = candidate.get("final_solution", "").strip()
    predicted_answer = candidate.get("predicted_answer", INVALID_ANS)
    return (
        f"{transcript}\n\nFinal solution:\n{final_solution}\n\n"
        f"Predicted final answer: {predicted_answer}"
    )


def build_questioner_sft_samples(problem_record: Dict, best_candidate: Dict) -> List[Dict]:
    samples = []
    prefix_turns: List[Dict] = []
    turns = best_candidate.get("turns", [])

    for turn in turns:
        prompt_context = render_dialogue_context(
            prefix_turns,
            initial_direct_solution=best_candidate.get("initial_direct_solution"),
            initial_direct_answer=best_candidate.get("initial_direct_predicted_answer"),
            initial_attempt_type=best_candidate.get("initial_attempt_type", "direct"),
        )
        prompt_dataset_type = problem_record.get("prompt_dataset_type") or problem_record.get(
            "dataset_type", "gsm8k"
        )
        prompt = render_questioner_training_prompt(
            question=problem_record["question"],
            transcript=prompt_context,
            turn_index=turn["turn_index"],
            max_turns=len(turns),
            dataset_type=prompt_dataset_type,
        )
        samples.append(
            {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": turn["question"]},
                ],
                "metadata": {
                    "example_idx": problem_record["example_idx"],
                    "candidate_id": best_candidate["candidate_id"],
                    "turn_index": turn["turn_index"],
                    "gold_final_answer": problem_record["gold_final_answer"],
                    "predicted_answer": best_candidate.get("predicted_answer", INVALID_ANS),
                    "dataset_type": problem_record.get("dataset_type", "gsm8k"),
                    "prompt_dataset_type": prompt_dataset_type,
                },
            }
        )
        prefix_turns.append(
            {
                "turn_index": turn["turn_index"],
                "question": turn["question"],
                "answer": turn["answer"],
            }
        )

    return samples
