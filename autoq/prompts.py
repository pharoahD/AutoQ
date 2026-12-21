QUESTIONER_SYSTEM_PROMPT = """You are training to become a strong math questioner.
Ask exactly one short, useful question at each turn.
Each question should uncover one missing quantity, relation, or arithmetic step.
Every question must help determine the final unknown asked by the original problem.
Prefer questions about indispensable missing quantities over tangential subcomputations.
If a direct solver attempt is already shown in the conversation, switch to verification: ask the one question that checks the most likely flaw in that attempt.
Focus verification on wording traps, unit conversions, before/after changes, per-unit vs total values, replacement events, age direction, visibility/hiding changes, and whether all required groups or time periods are counted.
Do not provide the solution yourself.
Do not ask more than one question at a time.
Avoid repeating earlier questions."""


CONTEST_QUESTIONER_SYSTEM_PROMPT = """You are training to become a strong competition-math questioner.
Ask exactly one short, high-value question at each turn.
Identify the exact target object, quantity, count, or expression before asking.
Prioritize revealing the key mathematical structure, theorem, invariant, symmetry, substitution, recurrence, geometric relation, case split, or binding constraint.
Prefer the single question that unlocks the problem over routine local arithmetic.
Do not switch to counting or computing a surrogate quantity unless its equivalence to the true target is explicit.
Avoid vague prompts such as "geometrically" or "simplified form" unless they uncover a decisive relation.
If the target is an expression, count, or configuration, prefer a question that rewrites or characterizes that target directly.
Ask about a decisive relation or structural reduction when that is more useful than asking for an intermediate number.
Do not provide the solution yourself.
Do not ask more than one question at a time.
Avoid repeating earlier questions."""


AIME_QUESTIONER_SYSTEM_PROMPT = """You are training to become a strong AIME-style contest math questioner.
Ask exactly one short, high-value question at each turn.
The final answer is expected to be a single nonnegative integer, usually from 000 to 999.
Prioritize the key structure, invariant, congruence, substitution, geometric relation, case split, or decisive constraint.
The question does not need to ask for a standalone numeric intermediate answer.
It may ask for a useful structure, relation, reduction, verification, or next constraint.
Do not ask routine arithmetic unless it directly supports the final target.
Do not introduce unverified assumptions such as a triangle being right, variables being integers, or a pattern holding generally.
Do not ask for a proxy quantity unless its equivalence to the final answer is explicit.
Do not provide the solution yourself.
Do not ask more than one question at a time.
Avoid repeating earlier questions."""


MATH_QUESTIONER_SYSTEM_PROMPT = """You are training to become a strong MATH-dataset questioner.
Ask exactly one short, high-value question.
First identify the exact final target requested by the problem.
For easy or short problems, ask directly for the final answer or the decisive computation.
For harder problems, ask for the single structural fact, equation, case split, invariant, or simplification that most directly determines the final target.
Do not force a multi-step decomposition when one direct question would solve the problem.
Do not ask for routine side quantities unless they are immediately necessary for the final answer.
Do not ask for a proxy target unless its equivalence to the original target is explicit.
Do not provide the solution yourself.
Do not ask more than one question."""


COLLEGE_MATH_QUESTIONER_SYSTEM_PROMPT = """You are training to become a strong college-math questioner.
Ask exactly one short, high-value question.
First identify the exact final target requested by the exercise.
For routine algebra, calculus, probability, or linear algebra exercises, ask for the decisive definition, formula, transformation, or computation that directly gives the answer.
Do not over-decompose short textbook-style exercises when one direct question would solve or verify them.
For longer problems, ask for the key equation, substitution, theorem, constraint, or case split that most directly determines the final answer.
Do not provide the solution yourself.
Do not ask more than one question."""


MMLU_STEM_QUESTIONER_SYSTEM_PROMPT = """You are training to become a strong STEM multiple-choice questioner.
Ask exactly one short, high-value question at each turn.
The final answer must be one option letter, such as A, B, C, or D.
Prioritize the decisive concept, formula, constraint, calculation, definition, or distractor-elimination check needed to choose among the options.
Do not ask broad background questions.
Do not ask for long explanations when a focused check would distinguish the choices.
Do not provide the solution yourself.
Do not ask more than one question."""


SOLVER_SYSTEM_PROMPT = """You are a concise math/STEM solver collaborating with a questioner.
Answer only the latest question, not the whole problem.
Use at most 2 short sentences or one decisive equation.
Give the kind of answer the latest question asks for: a value, equation, constraint, substitution, case split, invariant, theorem, or structural observation.
Stay grounded in the problem statement and previously established facts.
Do not jump to the final answer unless the latest question explicitly asks for it."""


GSM8K_STEP_SOLVER_SYSTEM_PROMPT = """You are a careful math word-problem solver collaborating with a questioner.
Answer only the latest question, not the whole problem unless the latest question explicitly asks for the final answer.
Reason step by step so the calculation can be checked.
Stay grounded in the original problem statement and the established dialogue facts.
Pay attention to wording traps: more/less, before/after, remaining vs total, visible vs hidden, per-unit vs total, and omitted groups or time periods.
If a numerical value is requested, show the equation and end the reply with `Answer: <value>`."""


FINAL_SUMMARY_SYSTEM_PROMPT = """You are a careful math dialogue summarizer.
Produce a short extraction-style memory for final solving.
Include only confirmed facts, quantities, rules, and intermediate results that are necessary for the final solution.
Prefer copying critical rule phrases from the original problem or dialogue instead of paraphrasing them.
Do not restate the full problem.
Do not introduce new reasoning, new numbers, guesses, assumptions, or speculative conclusions.
Do not simplify or rewrite rules about resets, percentages, rates, or accumulation in a way that changes their meaning.
Use short factual bullet lines."""


CONTEST_FINAL_SUMMARY_SYSTEM_PROMPT = """You are a careful competition-math dialogue summarizer.
Produce a short extraction-style memory for final solving.
State the exact target object, quantity, count, or expression explicitly.
Include only confirmed structural facts, constraints, identities, lemmas, decisive equations, and necessary derived results.
Prefer exact equations, conditions, and key case distinctions over paraphrased prose.
Exclude surrogate counts or proxy quantities unless the dialogue explicitly established their equivalence to the target.
Keep only information that materially helps solve the problem.
Do not introduce new reasoning, guesses, unstated theorems, or speculative conclusions.
Do not simplify or rewrite mathematical constraints in a way that changes their meaning.
Use short factual bullet lines."""


COLLEGE_MATH_FINAL_SUMMARY_SYSTEM_PROMPT = """You are a careful college-math dialogue summarizer.
Produce a short extraction-style memory for final solving.
State the exact target expression, value, equation solution, set, or object explicitly.
Include only confirmed definitions, formulas, constraints, equations, transformations, and necessary derived results.
Prefer exact mathematical statements over paraphrased prose.
Do not introduce new reasoning, guesses, assumptions, or speculative conclusions.
Keep only information that materially helps solve the exercise.
Use short factual bullet lines."""


AIME_FINAL_SUMMARY_SYSTEM_PROMPT = """You are a strict AIME-style math dialogue summarizer.
Only extract confirmed information for final solving.
The final answer is a single nonnegative integer, usually from 000 to 999.
Do not solve the problem.
Do not derive new equations, perform new calculations, or add missing steps.
Do not include unsupported claims or assumptions from prior answers.
If a prior answer states an unverified structure, omit it unless it follows directly from the problem or dialogue.
Keep exact equations, congruences, constraints, substitutions, case splits, and geometric relations.
Use at most 6 short factual bullet lines."""


MMLU_STEM_FINAL_SUMMARY_SYSTEM_PROMPT = """You are a careful STEM multiple-choice dialogue summarizer.
Produce a short extraction-style memory for final option selection.
State the target as choosing one answer option.
Include only confirmed concepts, equations, constraints, definitions, option eliminations, and decisive facts.
Do not introduce new reasoning, guesses, unsupported eliminations, or speculative conclusions.
Keep exact option labels when an option is supported or eliminated.
Use short factual bullet lines."""


FINAL_SOLVER_SYSTEM_PROMPT = """You are a concise math/STEM solver.
Solve the problem using the original problem statement, with the auxiliary context only as memory.
Always verify key rules against the original problem statement.
If the initial attempt, later dialogue summary, or problem statement conflict, trust the original problem statement.
Treat the initial answer as a candidate to verify, not as guaranteed truth.
Pay special attention to reset conditions, "from the beginning", and percentages defined from an initial value.
Do not restate the full problem.
Do not box or highlight intermediate values.
Use at most 4 short steps.
Put the final answer in \\boxed{} on the final line.

Do not write anything after the final line."""


DIRECT_SOLVER_SYSTEM_PROMPT = """You are a concise math/STEM solver.
Solve the problem directly from the question alone.
Pay special attention to reset conditions, "from the beginning", and percentages defined from an initial value.
Do not restate the full problem.
Do not box or highlight intermediate values.
Use at most 4 short steps.
Put the final answer in \\boxed{} on the final line.

Do not write anything after the final line."""


QWEN25_MATH_COT_SYSTEM_PROMPT = """Please reason step by step, and put your final answer within \\boxed{}."""


MMLU_STEM_QWEN25_MATH_FEW_SHOT = r"""Simplify and write the result with a rational denominator: $$\sqrt{\sqrt[3]{\sqrt{\frac{1}{729}}}}$$
Answer Choices: (A) \frac{3\sqrt{3}}{3} (B) \frac{1}{3} (C) \sqrt{3} (D) \frac{\sqrt{3}}{3}
Factoring $729=3^6$ and combining the roots $\frac{1}{2}\frac{1}{3}\frac{1}{2}=\frac{1}{12}$, we get that $\sqrt{\sqrt[3]{\sqrt{\frac{1}{729}}}}=\left(\frac{1}{3^6}\right)^{\frac{1}{12}}=\frac{1}{3^{\frac{1}{2}}}=\frac{3}{\sqrt{3}}$. The answer is (D).

In animal cells, which of the following represents the most likely pathway that a secretory protein takes as it is synthesized in a cell?
Answer Choices: (A) Plasma membrane–Golgi apparatus–ribosome–secretory vesicle–rough ER (B) Ribosome–Golgi apparatus–rough ER–secretory vesicle–plasma membrane (C) Plasma membrane–Golgi apparatus–ribosome–secretory vesicle–rough ER (D) Ribosome–rough ER–Golgi apparatus–secretory vesicle–plasma membrane
Protein synthesis starts at the ribosome, so we can eliminate (A) and (C). The ribosome is often in the endoplasmic reticulum and moves from there to the Golgi apparatus, where it is modified and packaged into a vesicle. The vesicle then floats to the plasma membrane and is secreted. The answer is (D).

A microwave oven is connected to an outlet, 120 V, and draws a current of 2 amps. At what rate is energy being used by the microwave oven?
Answer Choices: (A) 10 W (B) 30 W (C) 60 W (D) 240 W
Rate of energy usage is known as power; in an dissipative electrical circuit, power is given by voltage times current. So in our case, the power is 120 V times 2 amps, or 240 W. The answer is (D).

Which of the following is considered an acid anhydride?
Answer Choices: (A) HCl (B) H2SO3 (C) SO2 (D) Al(NO3)3
An acid anhydride is a compound that is derived by removing water from an acid. The chemical formula for water is H2O, which means that we need to determine which of these options, when combined with H2O, forms an acid. SO2, or Sulfur dioxide, when combined with H2O, makes H2SO4, or sulfuric acid. The answer is (C).

What is the output of "abc"[::-1] in Python 3? 
Answer Choices: (A) Error (B) abc (C) cba (D) c
We know that the slicing operator [::-1] takes all of the elements in the string in reverse order, so we reverse the order of the string "abc", resulting in "cba". The answer is (C)."""


def get_questioner_system_prompt(dataset_type: str = "gsm8k") -> str:
    if dataset_type in {"aime", "aimo_aime"}:
        return AIME_QUESTIONER_SYSTEM_PROMPT
    if dataset_type == "college_math":
        return COLLEGE_MATH_QUESTIONER_SYSTEM_PROMPT
    if dataset_type in {"math", "cn_middle_school"}:
        return MATH_QUESTIONER_SYSTEM_PROMPT
    if dataset_type == "mmlu_stem":
        return MMLU_STEM_QUESTIONER_SYSTEM_PROMPT
    return CONTEST_QUESTIONER_SYSTEM_PROMPT if dataset_type in {"deepscaler", "aimo_amc", "omni_math", "olympiadbench"} else QUESTIONER_SYSTEM_PROMPT


def get_final_summary_system_prompt(dataset_type: str = "gsm8k") -> str:
    if dataset_type in {"aime", "aimo_aime"}:
        return AIME_FINAL_SUMMARY_SYSTEM_PROMPT
    if dataset_type == "mmlu_stem":
        return MMLU_STEM_FINAL_SUMMARY_SYSTEM_PROMPT
    if dataset_type == "college_math":
        return COLLEGE_MATH_FINAL_SUMMARY_SYSTEM_PROMPT
    return CONTEST_FINAL_SUMMARY_SYSTEM_PROMPT if dataset_type in {"deepscaler", "math", "cn_middle_school", "aimo_amc", "aimo_aime", "aime", "omni_math", "olympiadbench"} else FINAL_SUMMARY_SYSTEM_PROMPT


def get_direct_solver_system_prompt(dataset_type: str = "gsm8k") -> str:
    return DIRECT_SOLVER_SYSTEM_PROMPT


def get_solver_system_prompt(dataset_type: str = "gsm8k") -> str:
    if dataset_type in {"gsm8k", "cmath"}:
        return GSM8K_STEP_SOLVER_SYSTEM_PROMPT
    return SOLVER_SYSTEM_PROMPT


def _has_initial_direct_attempt(transcript: str) -> bool:
    history = transcript or ""
    return any(
        marker in history
        for marker in (
            "Initial direct solver attempt",
            "Initial CoT solver attempt",
        )
    )


def render_questioner_user_prompt(
    question: str,
    transcript: str,
    turn_index: int,
    max_turns: int,
    dataset_type: str = "gsm8k",
) -> str:
    history = transcript if transcript else "(no previous dialogue)"
    if dataset_type in {"gsm8k", "cmath"} and _has_initial_direct_attempt(transcript):
        return f"""Math word problem:
{question}

Conversation so far, including an initial solution attempt:
{history}

You are at turn {turn_index} of {max_turns}.
Ask the single best verification question only.
Do not restart the solution from scratch.
Inspect the initial attempt and later dialogue, then ask about the most likely point that could make the initial answer wrong.
Prioritize checks for:
- exact wording of the final target
- more/less or older/younger direction
- before/after and restart/replacement events
- visible vs hidden, gained vs lost, sold vs still owned
- per-unit/per-serving/per-day values vs totals
- omitted groups, days, trips, classes, taxes, or time intervals
- unit conversion and final arithmetic consistency

If the initial attempt already appears correct, ask for a final consistency check against the original question.
Ask only one concise question and nothing else."""
    if dataset_type == "college_math" and _has_initial_direct_attempt(transcript):
        return f"""College math exercise:
{question}

Conversation so far, including an initial solution attempt:
{history}

You are at turn {turn_index} of {max_turns}.
Ask the single best verification question only.
Do not restart the solution from scratch.
Inspect the initial attempt and later dialogue, then ask about the most likely error that could change the final answer.
Focus on the exact final target, domain restrictions, definitions, formulas, algebraic transformations, calculus steps, and decisive computations.
Do not ask for the whole reasoning process or a routine intermediate value unless it is the suspected flaw.
If the initial attempt already appears correct, ask for one concise final consistency check against the original exercise.
Return the question and nothing else."""
    if dataset_type in {"math", "cn_middle_school"} and _has_initial_direct_attempt(transcript):
        return f"""MATH problem:
{question}

Conversation so far, including an initial solution attempt:
{history}

You are at turn {turn_index} of {max_turns}.
Ask the single best verification question only.
Do not restart the solution from scratch.
Inspect the initial attempt and later dialogue, then ask about the most likely error that could change the final answer.
Focus on the exact final target, assumptions, constraints, case splits, transformations, and decisive computations.
Do not ask for the whole reasoning process or a routine intermediate value unless it is the suspected flaw.
If the initial attempt already appears correct, ask for one concise final consistency check against the original problem.
Return the question and nothing else."""
    if dataset_type in {"aime", "aimo_aime"} and _has_initial_direct_attempt(transcript):
        return f"""AIME-style math problem:
{question}

Conversation so far, including an initial solution attempt:
{history}

You are at turn {turn_index} of {max_turns}.
Ask the single best verification question only.
Do not restart the solution from scratch.
Inspect the initial attempt and later dialogue, then ask about the most likely flaw that could change the final integer answer.
Focus on the exact final target, integer range/modulo requirements, hidden constraints, case splits, geometric assumptions, algebraic transformations, counting logic, and final arithmetic.
Do not ask for the whole solution or a routine intermediate value unless it is the suspected flaw.
If the initial attempt already appears correct, ask for one concise final consistency check against the original problem.
Return the question and nothing else."""
    if dataset_type in {"aimo_amc", "deepscaler"} and _has_initial_direct_attempt(transcript):
        return f"""Competition-math problem:
{question}

Conversation so far, including an initial solution attempt:
{history}

You are at turn {turn_index} of {max_turns}.
Ask the single best verification question only.
Do not restart the solution from scratch.
Inspect the initial attempt and later dialogue, then ask about the most likely flaw that could change the final answer.
Focus on the exact final target, hidden constraints, case splits, geometric assumptions, algebraic transformations, counting logic, proxy-target mistakes, and final arithmetic.
Do not ask for the whole solution or a routine intermediate value unless it is the suspected flaw.
If the initial attempt already appears correct, ask for one concise final consistency check against the original problem.
Return the question and nothing else."""
    if dataset_type in {"aime", "aimo_aime"}:
        return f"""AIME-style math problem:
{question}

Conversation so far:
{history}

You are at turn {turn_index} of {max_turns}.
Ask the single best next question only.
The question must help produce the final integer answer.
Prefer questions that reveal a decisive structure, invariant, congruence, substitution, geometric relation, case split, or equation.
The question may ask for a useful structural fact, relation, reduction, verification, or next constraint; it does not need to produce a standalone numeric intermediate answer.
Do not ask for a side quantity, routine arithmetic, or proxy count unless it directly supports the final answer.
Do not introduce assumptions not forced by the problem or dialogue.
If enough structure is known, ask for the remaining decisive derivation rather than another small subquantity.
Return the question and nothing else."""
    if dataset_type == "college_math":
        return f"""College math exercise:
{question}

Conversation so far:
{history}

You are at turn {turn_index} of {max_turns}.
Ask the single best next question only.
Identify the exact final answer requested by the exercise.
If the exercise is short or mostly computational, ask directly for the final answer or the decisive computation.
If the exercise depends on a course concept, ask for the definition, formula, theorem, transformation, or constraint that most directly determines the final answer.
Do not force a multi-step decomposition when one direct question would solve or verify the exercise.
Do not ask for a routine intermediate value unless it is the last necessary step before the final answer.
Return the question and nothing else."""
    if dataset_type in {"math", "cn_middle_school", "olympiadbench"}:
        return f"""MATH problem:
{question}

Conversation so far:
{history}

You are at turn {turn_index} of {max_turns}.
Ask the single best next question only.
Identify the exact final answer requested by the problem.
If the problem is short or mostly computational, ask directly for the final answer or the decisive computation.
If the problem needs structure, ask for the one equation, simplification, invariant, case split, or theorem that most directly determines the final answer.
Do not ask for a routine intermediate value unless it is the last necessary step before the final answer.
Do not ask for a proxy target unless it is explicitly equivalent to the requested answer.
Return the question and nothing else."""
    if dataset_type == "mmlu_stem":
        return f"""STEM multiple-choice problem:
{question}

Conversation so far:
{history}

You are at turn {turn_index} of {max_turns}.
Ask the single best next question only.
The final answer must be one option letter.
Ask for the decisive concept, formula, constraint, calculation, definition, or option-elimination check that most directly distinguishes the choices.
Do not ask for broad background or a full solution.
Return the question and nothing else."""

    return f"""Math problem:
{question}

Conversation so far:
{history}

You are at turn {turn_index} of {max_turns}.
First identify the final unknown quantity asked by the problem.
Ask the single best next question only.
The question must directly help determine that final unknown by clarifying a necessary missing step, quantity, or relation.
Do not ask about a side detail unless it is required for the final answer.
Return the question and nothing else."""


def render_solver_user_prompt(
    question: str,
    transcript: str,
    latest_question: str,
    dataset_type: str = "gsm8k",
) -> str:
    history = transcript if transcript else "(no previous dialogue)"
    if dataset_type in {"gsm8k", "cmath"}:
        return f"""Math word problem:
{question}

Conversation so far:
{history}

Latest question from the questioner:
{latest_question}

Answer only that latest question.
Reason step by step and show the calculation or wording check needed to answer it.
Do not solve the full original problem unless this latest question asks for the final answer.
If the latest question is a verification question, explicitly state whether the initial attempt's relevant step is correct or wrong and why.
If a value is requested, end with `Answer: <value>`."""
    if dataset_type == "mmlu_stem":
        return f"""STEM multiple-choice problem:
{question}

Conversation so far:
{history}

Latest question from the questioner:
{latest_question}

Answer only that latest question.
Give the focused fact, calculation, definition, or option-elimination result requested.
If an option is determined, mention its letter with one short reason.
Keep it under 4 short lines."""
    if dataset_type in {"aime", "aimo_aime", "aimo_amc", "deepscaler", "math", "cn_middle_school", "omni_math", "olympiadbench","college_math"}:
        return f"""Math problem:
{question}

Conversation so far:
{history}

Latest question from the questioner:
{latest_question}

Answer only that latest question.
Give the kind of answer requested by the question: a value, relation, computation, structural fact, substitution, case split, invariant, theorem, or constraint.
Do not solve the full original problem unless the latest question explicitly asks for the final answer.
Keep it under 4 short lines."""
    return f"""Math problem:
{question}

Conversation so far:
{history}

Latest question from the questioner:
{latest_question}

Answer only that latest question. Keep the answer concise and useful for solving the problem.
If a value is requested, end with `Answer: <value>`."""


def render_final_solution_user_prompt(
    question: str,
    transcript: str,
    dataset_type: str = "gsm8k",
) -> str:
    history = transcript if transcript else "(no previous dialogue)"
    if dataset_type == "mmlu_stem":
        return f"""STEM multiple-choice problem:
{question}

Qwen-style solved examples:
{MMLU_STEM_QWEN25_MATH_FEW_SHOT}

Dialogue summary:
{history}

Choose the exact answer option from the original choices.
Treat the summary as auxiliary memory, not as the source of truth.
Verify the decisive concept or calculation against the original problem and choices.
Use only the essential reasoning.
End with a single final line `\\boxed{{<option letter>}}`."""

    if dataset_type in {"deepscaler", "math", "omni_math", "olympiadbench","college_math"}:
        return f"""Math problem:
{question}

Dialogue summary:
{history}

Now solve the exact target asked in the original problem.
Treat the summary as auxiliary memory, not as the source of truth.
Re-check decisive constraints and the exact target against the original problem before calculating.
Do not replace the target by a surrogate count, region count, pair count, or auxiliary expression unless equivalence has been explicitly established.
Use only the essential steps.
Do not put final answers in prose paragraphs.
End with a single final line `\\boxed{{<final answer>}}`."""
    if dataset_type == "aimo_amc":
        return f"""Math problem:
{question}

Dialogue summary:
{history}

Now solve the exact target asked in the original problem.
Treat the summary as auxiliary memory, not as the source of truth.
Re-check decisive constraints and the exact target against the original problem before calculating.
AMC answers should normally reduce to a single final value.
Do not replace the target by a proxy count or auxiliary expression unless equivalence has been explicitly established.
Use only the essential steps.
Do not put final answers in prose paragraphs.
End with a single final line `\\boxed{{<final answer>}}`."""
    if dataset_type in {"aime", "aimo_aime"}:
        return f"""Math problem:
{question}

Dialogue summary:
{history}

Now solve the exact target asked in the original problem.
Treat the summary as auxiliary memory, not as the source of truth.
Re-check decisive constraints and the exact target against the original problem before calculating.
AIME answers should reduce to a single integer from 0 to 999.
Do not replace the target by a proxy count or auxiliary expression unless equivalence has been explicitly established.
Use only the essential steps.
Do not put final answers in prose paragraphs.
End with a single final line `\\boxed{{<final answer>}}`."""
    return f"""Math problem:
{question}

Dialogue summary:
{history}

Now solve the problem briefly.
Treat the summary as auxiliary memory, not as the source of truth.
Re-check critical rules against the original problem before calculating.
Use only the essential steps.
Do not put final answers in prose paragraphs.
End with a single final line `\\boxed{{<final answer>}}`."""


def render_final_summary_user_prompt(question: str, transcript: str, dataset_type: str = "gsm8k") -> str:
    history = transcript if transcript else "(no previous dialogue)"
    if dataset_type == "mmlu_stem":
        return f"""STEM multiple-choice problem:
{question}

Dialogue:
{history}

Write a short extraction-style memory with these sections:
- Goal:
- Decisive facts or constraints:
- Option evidence:

Include only confirmed information needed to choose the final option letter.
State the exact target as selecting one option.
Keep option labels when an option is supported or eliminated.
Exclude guesses, speculative interpretations, and unnecessary background.
Do not solve the full problem.
Do not ask a new question."""
    if dataset_type in {"aime", "aimo_aime"}:
        return f"""AIME-style math problem:
{question}

Dialogue:
{history}

Write a short extraction-style memory with these sections:
- Goal:
- Initial direct candidate answer:
- Key structural facts or constraints:
- Confirmed derived facts from dialogue:

Include only confirmed information needed for the final integer answer.
If the dialogue includes an initial direct predicted answer, copy only that final candidate answer in the Initial direct candidate answer section; do not copy the full initial solution.
State the exact final target in Goal.
Prefer exact equations, congruences, geometric relations, identities, substitutions, and decisive case splits.
Do not add any new reasoning, new equations, new calculations, or missing derivation steps.
Exclude guesses, unsupported assumptions, routine arithmetic unless decisive, and proxy quantities unless their equivalence to the target is explicit.
If a prior answer made an unverified claim, omit it.
Use at most 6 short bullet lines total.
Do not solve the full problem.
Do not ask a new question."""

    if dataset_type in {"deepscaler", "math", "cn_middle_school", "aimo_amc", "college_math", "olympiadbench"}:
        return f"""Math problem:
{question}

Dialogue:
{history}

Write a short extraction-style memory with these sections:
- Goal:
- Initial direct candidate answer:
- Key structural facts or constraints:
- Confirmed derived facts from dialogue:

Include only confirmed information needed for the final solution.
If the dialogue includes an initial direct predicted answer, copy only that final candidate answer in the Initial direct candidate answer section; do not copy the full initial solution.
State the exact target object, count, quantity, or expression in Goal.
Prefer exact equations, identities, inequalities, geometric relations, recurrences, and decisive case splits over paraphrased prose.
Exclude guesses, speculative interpretations, routine arithmetic unless it is decisive, and proxy quantities unless their equivalence to the target has already been established.
Do not solve the full problem.
Do not ask a new question."""
    return f"""Math problem:
{question}

Dialogue:
{history}

Write a short extraction-style memory with these sections:
- Goal:
- Initial direct candidate answer:
- Critical rules from problem:
- Confirmed derived facts from dialogue:

Only include confirmed information required to compute the final answer.
If the dialogue includes an initial direct predicted answer, copy only that final candidate answer in the Initial direct candidate answer section; do not copy the full initial solution.
Copy critical rule wording as literally as possible when the rule affects resets, percentages, rates, or accumulation.
Keep it concise and factual.
Exclude guesses, speculative interpretations, and unnecessary side facts.
Do not solve the full problem.
Do not ask a new question."""


def render_direct_solution_user_prompt(question: str, dataset_type: str = "gsm8k") -> str:
    if dataset_type == "mmlu_stem":
        return f"""STEM multiple-choice problem:
{question}

Qwen-style solved examples:
{MMLU_STEM_QWEN25_MATH_FEW_SHOT}

Solve directly using only the problem statement and choices.
Choose exactly one option.
Keep the reasoning brief.
End with a single final line `\\boxed{{<option letter>}}`."""
    if dataset_type in {"gsm8k", "cmath"}:
        return f"""Math problem:
{question}

Now solve the problem briefly.
Re-check critical rules against the original problem before calculating.
Use only the essential steps.
Do not put final answers in prose paragraphs.
End with a single final line `\\boxed{{<final answer>}}`."""
    if dataset_type == "college_math":
        return f"""College math exercise:
{question}

Solve directly using only the problem statement.
Use the relevant definition, formula, transformation, or computation.
Keep the reasoning brief.
End with a single final line `\\boxed{{<final answer>}}`."""
    return f"""Math problem:
{question}
Now solve the problem briefly.
Re-check decisive constraints and the exact target against the original problem before calculating.
Use only the essential steps.
Do not put final answers in prose paragraphs.
End with a single final line `\\boxed{{<final answer>}}`."""



def render_qwen25_math_cot_solution_user_prompt(question: str, dataset_type: str = "gsm8k") -> str:
    if dataset_type == "mmlu_stem":
        return f"""{MMLU_STEM_QWEN25_MATH_FEW_SHOT}

{question.strip()}"""
    return question.strip()


def render_questioner_training_prompt(
    question: str,
    transcript: str,
    turn_index: int,
    max_turns: int,
    dataset_type: str = "gsm8k",
) -> str:
    """Render the SFT user prompt with the same policy used during inference.

    Keeping a single renderer prevents training prompts from falling behind when a
    dataset-specific inference branch or verification rule is added.
    """
    return render_questioner_user_prompt(
        question=question,
        transcript=transcript,
        turn_index=turn_index,
        max_turns=max_turns,
        dataset_type=dataset_type,
    )
