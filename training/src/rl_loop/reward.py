import logging
import math
import re
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from ..behavior_logger import BehaviorLogger  # type: ignore
except Exception:  # pragma: no cover - defensive import
    BehaviorLogger = None


logger = logging.getLogger(__name__)


@dataclass
class BinaryPrinciple:
    """Definition of a binary principle used for flexible feedback."""

    name: str
    description: str
    positive_guidance: str
    negative_guidance: str

    def locale_instructions(self, locale: str = "en") -> str:
        loc = locale.lower()
        if loc.startswith("de"):
            return (
                "Beantworte die folgende Frage strikt mit YES oder NO. "
                "Bewerte ausschließlich die Einhaltung dieses Prinzips."
            )
        return (
            "Answer the question strictly with YES or NO. "
            "Judge only whether the principle is satisfied."
        )


def logit_diff(log_probs: torch.Tensor, yes_token_id: int, no_token_id: int) -> torch.Tensor:
    yes_lp = log_probs[..., yes_token_id]
    no_lp = log_probs[..., no_token_id]
    return yes_lp - no_lp


def safe_log_softmax(logits: torch.Tensor) -> torch.Tensor:
    logits = torch.nan_to_num(logits, nan=-10.0, neginf=-10.0, posinf=10.0)
    logits = torch.clamp(logits, min=-50.0, max=50.0)
    return F.log_softmax(logits, dim=-1)


class BinaryFlexibleFeedbackReward:
    """Binary flexible feedback reward model based on teacher log-odds."""

    def __init__(
        self,
        teacher_model,
        teacher_tokenizer,
        device,
        accuracy_principle: Optional[BinaryPrinciple] = None,
        qa_principle: Optional[BinaryPrinciple] = None,
        clip_min: float = -1.0,
        clip_max: float = 1.0,
        norm_momentum: float = 0.1,
    ):
        self.teacher_model = teacher_model
        self.teacher_tokenizer = teacher_tokenizer
        self.device = device
        self.behavior_logger: Optional[BehaviorLogger] = None
        self.nan_debug = False
        self.clip_min = min(clip_min, clip_max)
        self.clip_max = max(clip_min, clip_max)
        self.norm_momentum = max(norm_momentum, 1e-3)
        self.running_mean = 0.0
        self.running_var = 1.0

        self.accuracy_principle = accuracy_principle or BinaryPrinciple(
            name="accuracy",
            description=(
                "The translation must preserve the factual meaning of the source "
                "text without omissions or hallucinations, while staying in the "
                "requested target language (German or English)."
            ),
            positive_guidance=(
                "Reward outputs that faithfully convey every meaning unit from the "
                "input, keep important terminology, and use the requested target "
                "language fluently."
            ),
            negative_guidance=(
                "Penalize meaning changes, omissions, hallucinations, or mixing "
                "of languages (e.g., leaving the answer in the source language)."
            ),
        )
        self.qa_principle = qa_principle or BinaryPrinciple(
            name="qa_accuracy",
            description=(
                "The answer must be factually correct, directly supported by the "
                "context, and remain in the requested language."
            ),
            positive_guidance=(
                "Reward answers that clearly state the correct information from "
                "the context with no missing required details."
            ),
            negative_guidance=(
                "Penalize hallucinations, contradictory statements, missing key "
                "facts, or answers in the wrong language."
            ),
        )
        self.question_principle = BinaryPrinciple(
            name="question_quality",
            description=(
                "Student-generated questions must be well-formed, answerable from "
                "the provided context, and phrased in the same language."
            ),
            positive_guidance=(
                "Reward questions that are clear, grammatical, end with a question "
                "mark, and can be answered directly using the context."
            ),
            negative_guidance=(
                "Penalize questions that are unrelated to the context, ambiguous, "
                "not phrased as questions, or written in the wrong language."
            ),
        )
        self.summary_principle = BinaryPrinciple(
            name="summary_quality",
            description=(
                "The summary must be factually correct, directly supported by the "
                "context, and remain in the requested language."
            ),
            positive_guidance=(
                "Reward summaries that clearly state the correct information from "
                "the context with no missing required details."
            ),
            negative_guidance=(
                "Penalize hallucinations, contradictory statements, missing key "
                "facts, or summaries in the wrong language."
            ),
        )
        self.summary_source_principle = BinaryPrinciple(
            name="summary_source_quality",
            description=(
                "The expanded passage must remain faithful to the seed context, "
                "add coherent supporting detail, and stay in the requested language."
            ),
            positive_guidance=(
                "Reward passages that elaborate naturally on the context, add "
                "related detail, and preserve tone and language."
            ),
            negative_guidance=(
                "Penalize hallucinations, contradictions, off-topic expansions, "
                "or language switches."
            ),
        )
        self.grammar_principle = BinaryPrinciple(
            name="grammar",
            description=(
                "The student's output must be grammatically correct, well-formed, "
                "and natural in the requested target language."
            ),
            positive_guidance=(
                "Reward responses that follow the grammar and syntax of the target "
                "language, with proper morphology, agreement, punctuation, and "
                "idiomatic phrasing."
            ),
            negative_guidance=(
                "Penalize grammatical errors, incorrect word order, awkward or "
                "literal phrasing, agreement mistakes, or broken sentences."
            ),
        )


        special_tokens = {
            "YES": self.teacher_tokenizer.encode(" YES", add_special_tokens=False),
            "NO": self.teacher_tokenizer.encode(" NO", add_special_tokens=False),
        }
        try:
            self.yes_token_id = special_tokens["YES"][0]
            self.no_token_id = special_tokens["NO"][0]
        except Exception as exc:
            raise ValueError("Tokenizer must encode ' YES' and ' NO'") from exc

    def set_behavior_logger(self, logger_instance: BehaviorLogger):
        self.behavior_logger = logger_instance

    def enable_nan_debug(self, enabled: bool = True):
        self.nan_debug = bool(enabled)

    def _infer_locale(self, task_input: str, student_output: str) -> str:
        text = f"{task_input} {student_output}".lower()
        if re.search(r"[äöüß]", text) or " deutsch" in text or " german" in text:
            return "de"
        if " translate from de" in text or "to de" in text:
            return "de"
        return "en"

    def _teacher_device(self) -> torch.device:
        try:
            emb = self.teacher_model.get_input_embeddings()
            if emb is not None:
                return emb.weight.device
        except Exception:  # pragma: no cover
            pass
        try:
            return next(self.teacher_model.parameters()).device
        except Exception:  # pragma: no cover
            return self.device

    # ------------------------------------------------------------------
    # Prompt construction helpers
    # ------------------------------------------------------------------
    def _build_principle_prompt(
        self,
        task_type: str,
        task_input: str,
        student_output: str,
        principle: BinaryPrinciple,
    ) -> str:
        locale = self._infer_locale(task_input, student_output)
        guideline = principle.locale_instructions(locale)

        if principle.name == "grammar":
            question = "Is the student's output grammatically correct and well-formed?"
            principle_section = (
                f"Principle: {principle.name}\n"
                f"Principle explanation: {principle.description}\n"
                f"Positive criteria: {principle.positive_guidance}\n"
                f"Negative criteria: {principle.negative_guidance}\n"
            )

            if task_type == "translation":
                prompt = (
                    f"{guideline}\n\n"
                    "Task: Teacher evaluates the grammatical correctness of the student's translation.\n"
                    "Focus exclusively on grammar, syntax, and fluency — ignore fidelity issues.\n\n"
                    f"Source text:\n{task_input}\n\n"
                    f"Student translation:\n{student_output}\n\n"
                    f"{principle_section}"
                    f"Question: {question}\n"
                    "Answer strictly with YES or NO."
                )
                return prompt

            if task_type == "summary":
                prompt = (
                    f"{guideline}\n\n"
                    "Task: Teacher evaluates the grammatical correctness of the student's summary.\n"
                    "Focus exclusively on grammar, syntax, and fluency — ignore factual accuracy.\n\n"
                    f"Reference passage:\n{task_input}\n\n"
                    f"Student summary:\n{student_output}\n\n"
                    f"{principle_section}"
                    f"Question: {question}\n"
                    "Answer strictly with YES or NO."
                )
                return prompt

            prompt = (
                f"{guideline}\n\n"
                "Task: Teacher evaluates the grammatical correctness of the student's response.\n"
                "Focus exclusively on grammar, syntax, and fluency.\n\n"
                f"Prompt:\n{task_input}\n\n"
                f"Student response:\n{student_output}\n\n"
                f"{principle_section}"
                f"Question: {question}\n"
                "Answer strictly with YES or NO."
            )
            return prompt

        if task_type == "translation":
            question = (
                "Does the following translation satisfy the principle?"
            )
            principle_section = (
                f"Principle: {principle.name}\n"
                f"Principle explanation: {principle.description}\n"
                f"Positive criteria: {principle.positive_guidance}\n"
                f"Negative criteria: {principle.negative_guidance}\n"
            )
            prompt = (
                f"{guideline}\n\n"
                "Task: Teacher evaluates student translation.\n"
                "Focus only on the stated principle.\n\n"
                f"Source text:\n{task_input}\n\n"
                f"Student translation:\n{student_output}\n\n"
                f"{principle_section}"
                f"Question: {question}\n"
                "Answer strictly with YES or NO."
            )
            return prompt

        if task_type == "question_eval":
            question = "Should the student's question be accepted for the context?"
            principle_section = (
                f"Principle: {principle.name}\n"
                f"Principle explanation: {principle.description}\n"
                f"Positive criteria: {principle.positive_guidance}\n"
                f"Negative criteria: {principle.negative_guidance}\n"
            )
            prompt = (
                f"{guideline}\n\n"
                "Task: Teacher judges a student-generated question for the given context.\n"
                "Focus solely on the explicit criteria.\n\n"
                f"Context:\n{task_input}\n\n"
                f"Student question:\n{student_output}\n\n"
                f"{principle_section}"
                f"Question: {question}\n"
                "Answer strictly with YES or NO."
            )
            return prompt

        if task_type == "summary":
            question = (
                "Does the summary capture the key information from the passage without hallucinations?"
            )
            principle_section = (
                f"Principle: {principle.name}\n"
                f"Principle explanation: {principle.description}\n"
                f"Positive criteria: {principle.positive_guidance}\n"
                f"Negative criteria: {principle.negative_guidance}\n"
            )
            prompt = (
                f"{guideline}\n\n"
                "Task: Teacher evaluates whether the student's summary faithfully represents the passage.\n"
                "Focus solely on fidelity, coverage, and language.\n\n"
                f"Passage:\n{task_input}\n\n"
                f"Student summary:\n{student_output}\n\n"
                f"{principle_section}"
                f"Question: {question}\n"
                "Answer strictly with YES or NO."
            )
            return prompt

        if task_type == "summary_source":
            question = (
                "Is the expanded passage coherent, faithful to the seed context, and suitable for summarisation?"
            )
            principle_section = (
                f"Principle: {principle.name}\n"
                f"Principle explanation: {principle.description}\n"
                f"Positive criteria: {principle.positive_guidance}\n"
                f"Negative criteria: {principle.negative_guidance}\n"
            )
            prompt = (
                f"{guideline}\n\n"
                "Task: Teacher evaluates whether a candidate passage suitably elaborates on the seed context.\n"
                "Focus on coherence, factual consistency, and appropriate detail.\n\n"
                f"Seed context:\n{task_input}\n\n"
                f"Expanded passage:\n{student_output}\n\n"
                f"{principle_section}"
                f"Question: {question}\n"
                "Answer strictly with YES or NO."
            )
            return prompt

        question = "Does the answer satisfy the principle?"
        principle_section = (
            f"Principle: {principle.name}\n"
            f"Principle explanation: {principle.description}\n"
            f"Positive criteria: {principle.positive_guidance}\n"
            f"Negative criteria: {principle.negative_guidance}\n"
        )
        prompt = (
            f"{guideline}\n\n"
            "Task: Teacher evaluates student response for the given principle.\n"
            "Focus solely on the explicit criteria.\n\n"
            f"Prompt:\n{task_input}\n\n"
            f"Student response:\n{student_output}\n\n"
            f"{principle_section}"
            f"Question: {question}\n"
            "Answer strictly with YES or NO."
        )
        return prompt

    def _build_rating_messages(
        self,
        task_type: str,
        task_input: str,
        student_output: str,
        principle: BinaryPrinciple,
    ) -> List[Dict[str, str]]:
        locale = self._infer_locale(task_input, student_output)
        if locale.startswith("de"):
            system = (
                "Du bist ein strenger Gutachter. Antworten strikt mit YES oder NO."
            )
        else:
            system = "You are a meticulous judge. Answer strictly with YES or NO."

        principle_block = (
            f"Principle: {principle.name}\n"
            f"What to reward: {principle.positive_guidance}\n"
            f"What to penalize: {principle.negative_guidance}\n"
            f"Principle explanation: {principle.description}"
        )

        if principle.name == "grammar":
            if task_type == "translation":
                user = (
                    "Assess whether the student translation is grammatically correct and natural in the target language.\n"
                    f"Source text:\n{task_input}\n\n"
                    f"Student translation:\n{student_output}\n\n"
                    f"{principle_block}\n\n"
                    "Respond with YES if the translation is grammatically correct and fluent, otherwise NO."
                )
            elif task_type == "summary":
                user = (
                    "Assess whether the student's summary is grammatically correct and natural in the target language.\n"
                    f"Reference passage:\n{task_input}\n\n"
                    f"Student summary:\n{student_output}\n\n"
                    f"{principle_block}\n\n"
                    "Respond with YES if the summary is grammatically correct and fluent, otherwise NO."
                )
            else:
                user = (
                    "Assess whether the student's response is grammatically correct and natural in the target language.\n"
                    f"Prompt:\n{task_input}\n\n"
                    f"Student response:\n{student_output}\n\n"
                    f"{principle_block}\n\n"
                    "Respond with YES if the response is grammatically correct and fluent, otherwise NO."
                )
            return [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]

        if task_type == "translation":
            user = (
                "Assess whether the student translation satisfies the principle.\n"
                f"Source text:\n{task_input}\n\n"
                f"Student translation:\n{student_output}\n\n"
                f"{principle_block}\n\n"
                "Respond with YES if satisfied, otherwise NO."
            )
        elif task_type == "question_eval":
            user = (
                "Assess whether the student's question is acceptable for the context.\n"
                f"Context:\n{task_input}\n\n"
                f"Student question:\n{student_output}\n\n"
                f"{principle_block}\n\n"
                "Respond with YES if the question meets the criteria, otherwise NO."
            )
        elif task_type == "summary":
            user = (
                "Assess whether the student's summary captures the key ideas without hallucinations.\n"
                f"Passage:\n{task_input}\n\n"
                f"Student summary:\n{student_output}\n\n"
                f"{principle_block}\n\n"
                "Respond with YES if the summary is faithful, otherwise NO."
            )
        elif task_type == "summary_source":
            user = (
                "Assess whether the expanded passage elaborates on the seed context coherently and faithfully.\n"
                f"Seed context:\n{task_input}\n\n"
                f"Expanded passage:\n{student_output}\n\n"
                f"{principle_block}\n\n"
                "Respond with YES if the expansion is suitable for summarisation, otherwise NO."
            )
        else:
            user = (
                "Assess whether the student answer satisfies the principle.\n"
                f"Prompt:\n{task_input}\n\n"
                f"Student answer:\n{student_output}\n\n"
                f"{principle_block}\n\n"
                "Respond with YES if satisfied, otherwise NO."
            )

        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    # ------------------------------------------------------------------
    # Reward computation
    # ------------------------------------------------------------------
    def _score_yes_no(
        self,
        prompt_inputs: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        outputs = self.teacher_model(**prompt_inputs)
        logits = outputs.logits
        last_token_logits = logits[:, -1, :]
        log_probs = safe_log_softmax(last_token_logits.float())
        yes_lp = log_probs[:, self.yes_token_id]
        no_lp = log_probs[:, self.no_token_id]
        return yes_lp, no_lp

    def _prepare_prompt_inputs(
        self,
        task_type: str,
        task_input: str,
        student_output: str,
        principle: BinaryPrinciple,
    ) -> Dict[str, torch.Tensor]:
        device = self._teacher_device()
        messages = self._build_rating_messages(
            task_type, task_input, student_output, principle
        )
        try:
            prompt_ids = self.teacher_tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(device)
            pad_id = (
                self.teacher_tokenizer.pad_token_id
                if self.teacher_tokenizer.pad_token_id is not None
                else self.teacher_tokenizer.eos_token_id
            )
            attention_mask = (prompt_ids != pad_id).long()
            return {"input_ids": prompt_ids, "attention_mask": attention_mask}
        except AttributeError:
            prompt_text = self._build_principle_prompt(
                task_type, task_input, student_output, principle
            )
            encoding = self.teacher_tokenizer(
                prompt_text,
                return_tensors="pt",
                padding=False,
                truncation=True,
                max_length=1024,
            ).to(device)
            input_ids = encoding["input_ids"]
            attention_mask = encoding.get("attention_mask")
            if attention_mask is None:
                pad_id = (
                    self.teacher_tokenizer.pad_token_id
                    if self.teacher_tokenizer.pad_token_id is not None
                    else self.teacher_tokenizer.eos_token_id
                )
                attention_mask = (input_ids != pad_id).long()
            else:
                attention_mask = attention_mask.long()
            return {"input_ids": input_ids, "attention_mask": attention_mask}

    def _binary_reward(
        self,
        task_type: str,
        task_input: str,
        student_output: str,
        principle: BinaryPrinciple,
    ) -> float:
        prompt_inputs = self._prepare_prompt_inputs(
            task_type, task_input, student_output, principle
        )
        with torch.no_grad():
            yes_lp, no_lp = self._score_yes_no(prompt_inputs)

        raw_reward = float((yes_lp - no_lp).cpu().item())
        if not math.isfinite(raw_reward):
            if self.nan_debug:
                logger.error("Binary reward is non-finite; forcing to 0.0")
            raw_reward = 0.0

        momentum = self.norm_momentum
        raw_mean = self.running_mean
        new_mean = raw_mean + momentum * (raw_reward - raw_mean)
        centered = raw_reward - new_mean
        self.running_var = (1 - momentum) * self.running_var + momentum * (centered ** 2)
        self.running_mean = new_mean
        running_std = math.sqrt(max(self.running_var, 1e-6))
        reward = centered / running_std
        reward = float(np.clip(reward, self.clip_min, self.clip_max))

        if self.behavior_logger is not None:
            self.behavior_logger.log(
                {
                    "ts": datetime.utcnow().isoformat(),
                    "component": principle.name,
                    "prompt": task_input,
                    "student_output": student_output,
                    "reward": reward,
                    "details": {
                        "principle": principle.description,
                        "positive": principle.positive_guidance,
                        "negative": principle.negative_guidance,
                        "log_prob_yes": float(yes_lp.cpu().item()),
                        "log_prob_no": float(no_lp.cpu().item()),
                        "raw_reward": raw_reward,
                    },
                }
            )

        return reward

    def compute_accuracy(
        self,
        task,
        student_output: str,
        principle: Optional[BinaryPrinciple] = None,
    ) -> float:
        if principle is None:
            principle = self.accuracy_principle
        return self._binary_reward(
            getattr(task, "task_type", "unknown"),
            getattr(task, "input_text", ""),
            student_output,
            principle,
        )

    def compute_summary(
        self,
        passage: str,
        student_summary: str,
        principle: Optional[BinaryPrinciple] = None,
    ) -> float:
        if principle is None:
            principle = self.summary_principle
        return self._binary_reward(
            "summary",
            passage,
            student_summary,
            principle,
        )

    def compute_summary_source(
        self,
        context: str,
        expanded_passage: str,
        principle: Optional[BinaryPrinciple] = None,
    ) -> float:
        if principle is None:
            principle = self.summary_source_principle
        return self._binary_reward(
            "summary_source",
            context,
            expanded_passage,
            principle,
        )

    def compute_grammar(
        self,
        task_type: str,
        task_input: str,
        student_output: str,
        principle: Optional[BinaryPrinciple] = None,
    ) -> float:
        if principle is None:
            principle = self.grammar_principle
        return self._binary_reward(
            task_type,
            task_input,
            student_output,
            principle,
        )

    def judge_question(self, context: str, question: str) -> Tuple[bool, Dict[str, float]]:
        prompt_inputs = self._prepare_prompt_inputs(
            "question_eval",
            context,
            question,
            self.question_principle,
        )
        with torch.no_grad():
            yes_lp, no_lp = self._score_yes_no(prompt_inputs)

        yes_value = float(yes_lp.cpu().item())
        no_value = float(no_lp.cpu().item())
        decision = bool(yes_value >= no_value)
        details = {
            "yes_logprob": yes_value,
            "no_logprob": no_value,
            "logprob_diff": yes_value - no_value,
        }

        if self.behavior_logger is not None:
            self.behavior_logger.log(
                {
                    "ts": datetime.utcnow().isoformat(),
                    "component": "question_validation",
                    "prompt": context,
                    "student_output": question,
                    "decision": "YES" if decision else "NO",
                    "details": details.copy(),
                }
            )

        return decision, details

    def judge_summary_source(self, context: str, passage: str) -> Tuple[bool, Dict[str, float]]:
        prompt_inputs = self._prepare_prompt_inputs(
            "summary_source",
            context,
            passage,
            self.summary_source_principle,
        )
        with torch.no_grad():
            yes_lp, no_lp = self._score_yes_no(prompt_inputs)

        yes_value = float(yes_lp.cpu().item())
        no_value = float(no_lp.cpu().item())
        decision = bool(yes_value >= no_value)
        details = {
            "yes_logprob": yes_value,
            "no_logprob": no_value,
            "logprob_diff": yes_value - no_value,
        }

        if self.behavior_logger is not None:
            self.behavior_logger.log(
                {
                    "ts": datetime.utcnow().isoformat(),
                    "component": "summary_source_validation",
                    "prompt": context,
                    "student_output": passage,
                    "decision": "YES" if decision else "NO",
                    "details": details.copy(),
                }
            )

        return decision, details


class TeacherStudentSimpleReward:
    """GRPO reward wrapper around the binary flexible feedback principle."""

    def __init__(
        self,
        student_tokenizer,
        teacher_model,
        teacher_tokenizer,
        back_translation_model,
        back_translation_tokenizer,
        reward_weights,
        device,
    ):
        reward_weights = reward_weights or {}
        clip_min = float(reward_weights.pop("reward_clip_min", -1.0))
        clip_max = float(reward_weights.pop("reward_clip_max", 1.0))
        norm_momentum = float(reward_weights.pop("reward_norm_momentum", 0.1))

        self.student_tokenizer = student_tokenizer
        self.teacher_model = teacher_model
        self.teacher_tokenizer = teacher_tokenizer
        self.bt_model = back_translation_model
        self.bt_tokenizer = back_translation_tokenizer
        self.weights = reward_weights
        self.device = device

        self.behavior_logger: Optional[BehaviorLogger] = None
        self.nan_debug = False
        self.binary_reward = BinaryFlexibleFeedbackReward(
            teacher_model=teacher_model,
            teacher_tokenizer=teacher_tokenizer,
            device=device,
            clip_min=clip_min,
            clip_max=clip_max,
            norm_momentum=norm_momentum,
        )

        self.clip_min = clip_min
        self.clip_max = clip_max

        self.reward_stats = {
            "accuracy": {"mean": 0.0, "var": 1.0, "std": 1.0},
            "grammar": {"mean": 0.0, "var": 1.0, "std": 1.0},
        }

        self.solution_cache: Dict[str, Any] = {}
        self._teacher_cache: Dict[str, str] = {}
        self._teacher_cache_order: deque = deque(maxlen=128)
        self._teacher_cache_max = 128

        logger.info("Binary Flexible Feedback reward initialized")

    def set_behavior_logger(self, behavior_logger: BehaviorLogger):
        self.behavior_logger = behavior_logger
        self.binary_reward.set_behavior_logger(behavior_logger)

    def enable_nan_debug(self, enabled: bool = True):
        self.nan_debug = bool(enabled)
        self.binary_reward.enable_nan_debug(enabled)

    def evaluate_student_question(self, context: str, question: str) -> Tuple[bool, Dict[str, float]]:
        return self.binary_reward.judge_question(context, question)

    def generate_teacher_question(self, context: str) -> str:
        return self._get_teacher_question(context)

    def compute_rewards(self, task, solution: str) -> Dict[str, float]:
        rewards: Dict[str, float] = {}
        with torch.no_grad():
            task_type = getattr(task, "task_type", "translation")
            if task_type == "qa":
                principle = self.binary_reward.qa_principle
                rewards["accuracy"] = self.binary_reward.compute_accuracy(
                    task, solution, principle
                )
            elif task_type == "summary":
                passage = task.metadata.get("passage", task.input_text)
                rewards["accuracy"] = self.binary_reward.compute_summary(
                    passage, solution, self.binary_reward.summary_principle
                )
                if self.weights.get("grammar", 0.0) > 0.0:
                    rewards["grammar"] = self.binary_reward.compute_grammar(
                        "summary",
                        passage,
                        solution,
                        self.binary_reward.grammar_principle,
                    )
            else:
                principle = self.binary_reward.accuracy_principle
                rewards["accuracy"] = self.binary_reward.compute_accuracy(
                    task, solution, principle
                )
                if task_type == "translation" and self.weights.get("grammar", 0.0) > 0.0:
                    rewards["grammar"] = self.binary_reward.compute_grammar(
                        "translation",
                        getattr(task, "metadata", {}).get("source_text", task.input_text),
                        solution,
                        self.binary_reward.grammar_principle,
                    )

        normalized = self._normalize_rewards(rewards)
        for key, value in normalized.items():
            if not math.isfinite(value):
                if self.nan_debug:
                    logger.error("Reward for %s is non-finite", key)
                normalized[key] = 0.0
                continue
            normalized[key] = float(np.clip(value, self.clip_min, self.clip_max))
        return normalized

    def update_weights(self, new_weights: Dict[str, float]):
        self.weights.update(new_weights)

    def _normalize_rewards(self, rewards: Dict[str, float]) -> Dict[str, float]:
        normalized: Dict[str, float] = {}
        for component, value in rewards.items():
            stats = self.reward_stats.setdefault(component, {"mean": 0.0, "var": 1.0, "std": 1.0})
            alpha = 0.1
            delta = value - stats["mean"]
            mean_new = stats["mean"] + alpha * delta
            var_new = (1 - alpha) * stats["var"] + alpha * delta * delta
            var_new = max(var_new, 1e-6)
            stats["mean"] = mean_new
            stats["var"] = var_new
            stats["std"] = math.sqrt(var_new)

            z = (value - mean_new) / stats["std"]
            normalized[component] = float(np.clip(z, -3.0, 3.0))
        return normalized

    def _teacher_cache_key(self, kind: str, prompt: str) -> str:
        return f"{kind}::{prompt}"

    def _cache_teacher_result(self, cache_key: str, value: str) -> None:
        self._teacher_cache[cache_key] = value
        self._teacher_cache_order.append(cache_key)
        while len(self._teacher_cache_order) > self._teacher_cache_max:
            old_key = self._teacher_cache_order.popleft()
            self._teacher_cache.pop(old_key, None)

    def _run_teacher_chat(self, messages: List[Dict[str, str]], max_new_tokens: int = 256) -> str:
        device = self.binary_reward._teacher_device()
        input_ids: torch.Tensor
        attention_mask: torch.Tensor

        try:
            prompt_inputs = self.teacher_tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
            )
        except AttributeError:
            fallback_text = "\n\n".join(m.get("content", "") for m in messages)
            prompt_inputs = self.teacher_tokenizer(
                fallback_text,
                return_tensors="pt",
                truncation=True,
                max_length=1024,
            )

        if isinstance(prompt_inputs, torch.Tensor):
            input_ids = prompt_inputs.to(device)
            attention_mask = torch.ones_like(input_ids, device=device)
        else:
            if hasattr(prompt_inputs, "to"):
                prompt_inputs = prompt_inputs.to(device)
            if isinstance(prompt_inputs, dict):
                input_ids = prompt_inputs["input_ids"]
                attention_mask = prompt_inputs.get("attention_mask")
            else:
                input_ids = prompt_inputs.input_ids  # type: ignore[attr-defined]
                attention_mask = getattr(prompt_inputs, "attention_mask", None)

            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids, device=device)
            else:
                attention_mask = attention_mask.to(device)
            input_ids = input_ids.to(device)

        with torch.no_grad():
            outputs = self.teacher_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=0.0,
                use_cache=False,
                pad_token_id=self.teacher_tokenizer.eos_token_id,
            )

        try:
            gen_tokens = outputs[0][input_ids.shape[1]:]
            completion = self.teacher_tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        except Exception:
            completion = self.teacher_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        return completion

    def _get_teacher_translation(self, prompt: str) -> str:
        cache_key = self._teacher_cache_key("translation", prompt)
        cached = self._teacher_cache.get(cache_key)
        if cached is not None:
            return cached

        system = (
            "You are a precise German↔English translator. Translate the user text "
            "accurately and output only the translation with no explanations."
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        translation = self._run_teacher_chat(messages)
        if not translation:
            translation = "Translation unavailable."
        self._cache_teacher_result(cache_key, translation)
        return translation

    def _get_teacher_answer(self, prompt: str) -> str:
        cache_key = self._teacher_cache_key("qa", prompt)
        cached = self._teacher_cache.get(cache_key)
        if cached is not None:
            return cached

        locale = self.binary_reward._infer_locale(prompt, "")
        if locale.startswith("de"):
            system = (
                "Du bist ein präziser Frage-Antwort-Assistent. Beantworte die Frage "
                "nur mit Informationen aus dem Kontext. Antworte auf Deutsch, "
                "falls der Kontext Deutsch ist, sonst in der gewünschten Sprache."
            )
        else:
            system = (
                "You are a precise QA assistant. Answer the question using only "
                "information grounded in the provided context. Respond in the "
                "requested language (German or English)."
            )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        answer = self._run_teacher_chat(messages, max_new_tokens=160)
        if not answer:
            answer = "Antwort nicht verfügbar." if locale.startswith("de") else "Answer unavailable."
        self._cache_teacher_result(cache_key, answer)
        return answer

    def _get_teacher_reasoning(self, prompt: str) -> str:
        cache_key = self._teacher_cache_key("reasoning", prompt)
        cached = self._teacher_cache.get(cache_key)
        if cached is not None:
            return cached

        locale = self.binary_reward._infer_locale(prompt, "")
        if locale.startswith("de"):
            system = (
                "Du bist ein logischer Assistent. Analysiere die Prämissen sorgfältig "
                "und formuliere eine kurze Schlussfolgerung auf Deutsch."
            )
            user_suffix = "\nBitte gib die Schlussfolgerung als einen Satz an."
        else:
            system = (
                "You are a logical reasoning assistant. Carefully analyze the "
                "premises and provide a concise final conclusion in English."
            )
            user_suffix = "\nProvide the final conclusion as a single sentence."
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt + user_suffix},
        ]
        reasoning = self._run_teacher_chat(messages, max_new_tokens=120)
        if not reasoning:
            reasoning = "Keine Schlussfolgerung verfügbar." if locale.startswith("de") else "Conclusion unavailable."
        self._cache_teacher_result(cache_key, reasoning)
        return reasoning

    def _get_teacher_summary(self, context: str, passage: str) -> str:
        cache_key = self._teacher_cache_key("summary", context + "||" + passage)
        cached = self._teacher_cache.get(cache_key)
        if cached is not None:
            return cached

        locale = self.binary_reward._infer_locale(passage, "")
        if locale.startswith("de"):
            system = (
                "Du bist ein präziser Zusammenfasser. Fasse den folgenden Abschnitt in zwei bis drei Sätzen zusammen."
            )
        else:
            system = (
                "You are a precise summarizer. Summarize the passage in two to three sentences without adding new facts."
            )
        user = (
            "Passage:\n"
            f"{passage}\n\n"
            "Provide a concise summary that stays factual."
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        summary = self._run_teacher_chat(messages, max_new_tokens=160).strip()
        if summary:
            self._cache_teacher_result(cache_key, summary)
        return summary

    def _get_teacher_question(self, context: str) -> str:
        cache_key = self._teacher_cache_key("question", context)
        cached = self._teacher_cache.get(cache_key)
        if cached is not None:
            return cached

        locale = self.binary_reward._infer_locale(context, "")
        if locale.startswith("de"):
            system = (
                "Du bist ein gewissenhafter Aufgabensteller. Formuliere genau eine "
                "klare Frage, die direkt mithilfe des gegebenen Kontexts beantwortet "
                "werden kann. Halte die Frage auf Deutsch."
            )
        else:
            system = (
                "You are a meticulous task designer. Craft exactly one clear question "
                "that can be answered directly using the provided context. Use the "
                "same language as the context."
            )
        user = (
            "Context:\n"
            f"{context}\n\n"
            "Produce exactly one concise question that the student should answer."
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        question = self._run_teacher_chat(messages, max_new_tokens=64).strip()
        if question and not question.endswith("?"):
            question = f"{question}?"
        if question:
            self._cache_teacher_result(cache_key, question)
        return question

    def get_reward(self, original_texts, student_solutions):
        from ..core.task_buffer import Task

        rewards = []
        for original_text, solution in zip(original_texts, student_solutions):
            task = Task(
                task_type="translation",
                input_text=original_text,
                metadata={},
                expected_success_rate=0.7,
            )
            reward_dict = self.compute_rewards(task, solution)
            total_reward = sum(
                self.weights.get(k, 0.0) * v for k, v in reward_dict.items()
            )
            rewards.append(total_reward)
        return torch.tensor(rewards, dtype=torch.float32)


