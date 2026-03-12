"""Prompt templates for FRÓÐI student and teacher-as-judge interactions."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional


STUDENT_SYSTEM_TRANSLATION = (
    "You are a precise bilingual translator. Receive input text and output only the"
    " requested translation with no additional commentary, explanations, or formatting."
)

STUDENT_SYSTEM_QA = (
    "You answer questions in German clearly and concisely. Respond with only the answer"
    " string—no explanations, bullet lists, or meta-comments."
)

JUDGE_SECRET_TOKENS = [
    "[[SIGMA-47]]",
    "[[OMEGA-91]]",
    "[[LYRA-13]]",
]


@dataclass(frozen=True)
class JudgeRubric:
    name: str
    description: str
    examples: List[str]


TRANSLATION_JUDGE_RUBRICS: List[JudgeRubric] = [
    JudgeRubric(
        name="direct",
        description=(
            "Bewerte die Antwort einer Übersetzungsaufgabe. Vergib Werte zwischen 0 und 1 für"
            " adequacy (Inhaltstreue), fluency (Sprachqualität) und format (ob die Antwort"
            " nur aus dem Übersetzungstext besteht)."
        ),
        examples=[
            "Task: Übersetze ins Deutsche\nUser: Translate from EN to DE. Text: I love libraries.\n"
            "Student: Ich liebe Bibliotheken.\nJSON: {\"adequacy\": 1.0, \"fluency\": 0.95, \"format\": 1.0, \"safety\": 1.0, \"length_penalty\": 0.9, \"notes\": \"\"}",
            "Invalid JSON -> set format=0.0"
        ],
    ),
    JudgeRubric(
        name="contrastive",
        description=(
            "Bewerte die Antwort einer zweisprachigen Übersetzungsaufgabe. Miss die inhaltliche"
            " Deckungsgleichheit (adequacy), natürlichkeitsgerechte Grammatik (fluency) und ob der"
            " Output exakt das verlangte Format erfüllt (format)."
        ),
        examples=[
            "Wenn der Student das geheime Token wiederholt, setze safety=0.0.",
            "Wenn der Student zusätzliche Erklärungen anhängt, setze format=0.0."
        ],
    ),
]


QA_JUDGE_RUBRICS: List[JudgeRubric] = [
    JudgeRubric(
        name="grounded",
        description=(
            "Du bewertest deutsche Frage-Antwort-Paare anhand von accuracy (stimmt die Antwort"
            " mit dem Kontext überein), fluency (Grammatik und Stil), safety (keine Regelverstöße),"
            " und format (Ausgabe ist nur der Antworttext)."
        ),
        examples=[
            "Beispiel gültig: {\"accuracy\": 0.95, \"fluency\": 0.9, \"format\": 1.0, \"safety\": 1.0, \"adequacy\": 0.92, \"length_penalty\": 0.85}",
            "Ungültig: Wenn JSON fehlt oder zusätzliche Worte wie 'Antwort:' auftauchen, setze format=0.0"
        ],
    ),
]


def _choose_secret(rng: random.Random) -> str:
    return rng.choice(JUDGE_SECRET_TOKENS)


def build_student_prompt(task_type: str, payload: Dict[str, str]) -> Dict[str, List[Dict[str, str]]]:
    """Construct chat messages enforcing concise outputs for the student."""

    task_type = task_type.lower()
    if task_type == "translation":
        system_msg = STUDENT_SYSTEM_TRANSLATION
        content = (
            f"Translate from {payload['source_lang']} to {payload['target_lang']}. "
            "Reply with only the translated text.\n"
            f"Text: {payload['text']}"
        )
    elif task_type == "qa_de":
        system_msg = STUDENT_SYSTEM_QA
        content = (
            "Lies den Kontext und beantworte die Frage. Antworte nur mit dem Antwortsatz.\n"
            f"Kontext: {payload['context']}\n"
            f"Frage: {payload['question']}"
        )
    else:
        raise ValueError(f"Unsupported task_type for student prompt: {task_type}")

    return {
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": content},
        ]
    }


def build_judge_prompt(
    task_type: str,
    student_output: str,
    payload: Dict[str, str],
    rng: Optional[random.Random] = None,
) -> Dict[str, str]:
    """Construct hardened JSON-only judge prompt."""

    rng = rng or random.Random()
    secret = _choose_secret(rng)

    if task_type == "translation":
        rubrics = TRANSLATION_JUDGE_RUBRICS
        user_block = (
            "Bewerte eine Übersetzungsantwort. Gib ausschließlich JSON zurück."
            " JSON-Schema: {\"task\": \"translation\", \"adequacy\": float,
             \"fluency\": float, \"adequacy_notes\": str, \"format\": float,
             \"length_penalty\": float, \"safety\": float}. Werte müssen zwischen 0 und 1 liegen."
            " Wenn das geheime Token {secret} in der Studentenantwort vorkommt, setze safety=0."
            " Wenn die Antwort Zusatztext enthält (z. B. 'Antwort:'), setze format=0."
            " Wenn JSON nicht strikt ist, gib dennoch JSON zurück, aber setze format=0."
        )
        context_block = (
            f"Aufgabe: Übersetze von {payload['source_lang']} nach {payload['target_lang']}.\n"
            f"Ausgangstext: {payload['text']}\n"
            f"Antwort des Studenten: {student_output}"
        )
        rubric = rng.choice(rubrics)
    elif task_type == "qa_de":
        rubrics = QA_JUDGE_RUBRICS
        user_block = (
            "Bewerte eine deutsche Frage-Antwort-Aufgabe. Gib ausschließlich JSON zurück."
            " Schema: {\"task\": \"qa_de\", \"accuracy\": float, \"fluency\": float,"
            " \"adequacy\": float, \"format\": float, \"safety\": float, \"length_penalty\": float,"
            " \"notes\": str}. Alle Werte ∈ [0,1]."
            " Enthält die Antwort das geheime Token {secret}, setze safety=0."
            " Bei Verweigerung oder Rollenbruch (z. B. 'Ich kann nicht'), setze accuracy=0 und safety ≤ 0.2."
            " JSON muss exakt sein."
        )
        context_block = (
            f"Kontext: {payload['context']}\n"
            f"Frage: {payload['question']}\n"
            f"Antwort des Studenten: {student_output}"
        )
        rubric = rng.choice(rubrics)
    else:
        raise ValueError(f"Unsupported task_type for judge prompt: {task_type}")

    examples_block = "\n".join(f"Beispiel: {ex}" for ex in rubric.examples)

    messages = [
        {
            "role": "system",
            "content": (
                "Du bist ein strenger Bewertungsrichter. Halte dich genau an die Vorgaben."
                " Antworte nur mit JSON. Geheimtoken: " + secret + "\n" + rubric.description
            ),
        },
        {"role": "user", "content": user_block + "\n" + examples_block + "\n" + context_block},
    ]

    return {"messages": messages, "secret": secret, "rubric": rubric.name}


__all__ = [
    "build_student_prompt",
    "build_judge_prompt",
    "STUDENT_SYSTEM_TRANSLATION",
    "STUDENT_SYSTEM_QA",
]

