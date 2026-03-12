"""
FRÓÐI Reward Model - NUMERIC JUDGE EXPERIMENT (EXP-REWARD-NUMERIC-JUDGE)

Implements numeric 1-10 scoring from LLM judge instead of binary YES/NO feedback.
Based on OLMo 3 judge prompt and language learning evaluation principles.

Key differences from binary feedback:
- Judge outputs a JSON with {"REASONING": "...", "SCORE": N} format
- Scores range from 1-10 (more nuanced than binary)
- Reference/gold standard comes from teacher model translation
- Multi-dimensional evaluation (accuracy, fluency, completeness)

Paper inspiration:
- OLMo 3 alignment methodology
- Numeric scoring allows finer-grained reward signal
"""

import json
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
    from ..behavior_logger import BehaviorLogger
except Exception:
    BehaviorLogger = None


logger = logging.getLogger(__name__)


@dataclass
class NumericEvaluationDimension:
    """Definition of a numeric evaluation dimension (1-10 scale)."""

    name: str
    description: str
    scoring_guidance: str

    def get_locale_instructions(self, locale: str = "en") -> str:
        """Get locale-specific instructions."""
        loc = locale.lower()
        if loc.startswith("sv"):
            return (
                "Bedöm kvaliteten på svaret på en skala från 1 till 10. "
                "Svara ENDAST med ett JSON-objekt i formatet: "
                '{"REASONING": "Din korta förklaring", "SCORE": N}'
            )
        return (
            "Evaluate the quality of the answer on a scale from 1 to 10. "
            "Respond ONLY with a JSON object in the format: "
            '{"REASONING": "Your brief explanation", "SCORE": N}'
        )


def extract_score_from_response(response: str) -> Tuple[Optional[int], Optional[str]]:
    """
    Extract numeric score (1-10) from judge response.

    Attempts multiple extraction strategies optimized for SCORE-first format:
    1. Direct number at start (model may complete '{"SCORE": ' with just the number)
    2. JSON parsing {"SCORE": N, "REASON": "..."}
    3. Regex for "SCORE": N pattern
    4. Any standalone number 1-10

    Returns:
        Tuple of (score, reasoning) or (None, None) if extraction fails
    """
    response = response.strip()
    
    # CRITICAL: Strip Qwen3 <think> blocks first (including partial/unclosed ones)
    # Full blocks: <think>...</think>
    response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL)
    # Partial blocks (truncated): <think>... (no closing tag)
    response = re.sub(r'<think>.*$', '', response, flags=re.DOTALL)
    # Also strip </think> if it appears alone
    response = response.replace('</think>', '')
    response = response.strip()
    
    # Strategy 0: Check if response starts with just a number (completing '{"SCORE": ')
    # The prompt ends with '{"SCORE": ' so model might just output "8, "REASON": "good"}'
    first_num_match = re.match(r'^(\d+)', response)
    if first_num_match:
        score = int(first_num_match.group(1))
        if 1 <= score <= 10:
            # Try to get reason from rest
            reason_match = re.search(r'"?REASON"?\s*[:=]\s*"([^"]*)"', response, re.IGNORECASE)
            reasoning = reason_match.group(1) if reason_match else ""
            return score, reasoning

    # Strategy 1: Try JSON parsing (handles both SCORE-first and REASONING-first)
    try:
        # Find JSON object in response
        json_match = re.search(r'\{[^{}]*"SCORE"[^{}]*\}', response, re.IGNORECASE | re.DOTALL)
        if json_match:
            json_str = json_match.group()
            data = json.loads(json_str)
            score = int(data.get("SCORE", data.get("score", 0)))
            reasoning = data.get("REASON", data.get("reason", data.get("REASONING", data.get("reasoning", ""))))
            if 1 <= score <= 10:
                return score, reasoning
    except (json.JSONDecodeError, ValueError, TypeError):
        pass

    # Strategy 2: Regex for "SCORE": N or "score": N (handles partial JSON)
    score_pattern = re.search(r'"?SCORE"?\s*[:=]\s*(\d+)', response, re.IGNORECASE)
    if score_pattern:
        score = int(score_pattern.group(1))
        if 1 <= score <= 10:
            # Try to extract reason
            reason_match = re.search(r'"?REASON(?:ING)?"?\s*[:=]\s*"([^"]*)"', response, re.IGNORECASE)
            reasoning = reason_match.group(1) if reason_match else ""
            return score, reasoning

    # Strategy 3: Find any standalone number 1-10 at START of response (most likely the score)
    numbers = re.findall(r'\b(\d+)\b', response)
    for num_str in numbers:  # Check from start first
        num = int(num_str)
        if 1 <= num <= 10:
            return num, ""

    # Strategy 4: Look for score patterns like "7/10" or "score of 7"
    score_of_pattern = re.search(r'(?:score\s+(?:of\s+)?|rating[:\s]+|:?\s*)(\d+)(?:/10)?', response, re.IGNORECASE)
    if score_of_pattern:
        score = int(score_of_pattern.group(1))
        if 1 <= score <= 10:
            return score, ""

    return None, None


class NumericJudgeRewardSwedish:
    """
    Numeric 1-10 scoring judge for Swedish language tasks.

    Uses LLM judge to evaluate student outputs with explicit numeric scores
    instead of binary YES/NO feedback.
    """

    def __init__(
        self,
        teacher_model,
        teacher_tokenizer,
        device,
        clip_min: float = -1.0,
        clip_max: float = 1.0,
        norm_momentum: float = 0.1,
        score_temperature: float = 0.0,  # Deterministic by default
        max_retries: int = 3,  # Retries for score extraction
    ):
        self.teacher_model = teacher_model
        self.teacher_tokenizer = teacher_tokenizer
        self.device = device
        self.behavior_logger: Optional[BehaviorLogger] = None
        self.nan_debug = False

        self.clip_min = min(clip_min, clip_max)
        self.clip_max = max(clip_min, clip_max)
        self.norm_momentum = max(norm_momentum, 1e-3)
        self.score_temperature = score_temperature
        self.max_retries = max_retries

        # Running statistics for normalization
        self.running_mean = 5.5  # Center of 1-10 scale
        self.running_var = 4.0   # Reasonable variance for 1-10 scale

        # Track extraction failures for diagnostics
        self.extraction_failures = 0
        self.total_extractions = 0

        # Define evaluation dimensions
        self.translation_dimension = NumericEvaluationDimension(
            name="translation_quality",
            description=(
                "Evaluate how well the translation preserves meaning, uses natural "
                "language in the target language, and follows proper grammar."
            ),
            scoring_guidance=(
                "1-3: Major errors (wrong meaning, wrong language, incomprehensible)\n"
                "4-5: Significant issues (missing content, awkward phrasing)\n"
                "6-7: Good translation with minor issues\n"
                "8-9: Very good translation, natural and accurate\n"
                "10: Perfect translation, indistinguishable from native speaker"
            ),
        )

        self.qa_dimension = NumericEvaluationDimension(
            name="qa_quality",
            description=(
                "Evaluate how well the answer addresses the question, uses "
                "information from the context, and provides accurate information."
            ),
            scoring_guidance=(
                "1-3: Wrong answer, hallucinated content, or off-topic\n"
                "4-5: Partially correct but missing key information\n"
                "6-7: Mostly correct with minor omissions\n"
                "8-9: Accurate and complete answer\n"
                "10: Perfect answer that fully addresses the question"
            ),
        )

        self.summary_dimension = NumericEvaluationDimension(
            name="summary_quality",
            description=(
                "Evaluate how well the summary captures the key points, "
                "remains faithful to the source, and uses clear language."
            ),
            scoring_guidance=(
                "1-3: Inaccurate, hallucinated, or missing main points\n"
                "4-5: Captures some points but misses important ones\n"
                "6-7: Good summary with minor omissions\n"
                "8-9: Excellent summary, concise and accurate\n"
                "10: Perfect summary capturing all key information"
            ),
        )

    def set_behavior_logger(self, logger_instance: BehaviorLogger):
        """Set behavior logger for detailed tracking."""
        self.behavior_logger = logger_instance

    def enable_nan_debug(self, enabled: bool = True):
        """Enable detailed NaN debugging."""
        self.nan_debug = bool(enabled)

    def _infer_locale(self, task_input: str, student_output: str) -> str:
        """Infer locale from text - Swedish detection."""
        text = f"{task_input} {student_output}".lower()

        # Swedish-specific characters and words
        if re.search(r"[åäö]", text) or " svenska" in text or " swedish" in text:
            return "sv"
        if " translate from sv" in text or "to sv" in text:
            return "sv"
        if " översätt" in text or " svensk" in text:
            return "sv"
        return "en"

    def _teacher_device(self) -> torch.device:
        """Get the device of the teacher model."""
        try:
            emb = self.teacher_model.get_input_embeddings()
            if emb is not None:
                return emb.weight.device
        except Exception:
            pass
        try:
            return next(self.teacher_model.parameters()).device
        except Exception:
            return self.device

    def _build_numeric_judge_prompt(
        self,
        task_type: str,
        task_input: str,
        student_output: str,
        reference_output: Optional[str] = None,
        dimension: Optional[NumericEvaluationDimension] = None,
    ) -> List[Dict[str, str]]:
        """
        Build the judge prompt for numeric 1-10 evaluation.

        Based on OLMo 3 judge prompt format.
        
        CRITICAL: SCORE comes FIRST to ensure it's never truncated.
        Reasoning is strictly limited to max 10 words for speed.
        """
        locale = self._infer_locale(task_input, student_output)

        # Unified system prompt - strict format with SCORE first
        # CRITICAL: Explicitly forbid <think> tags which Qwen3 uses by default
        system = (
            "You are a judge. Rate AI answer quality 1-10.\n\n"
            "OUTPUT FORMAT - respond with ONLY:\n"
            '{"SCORE": N, "REASON": "brief"}\n\n'
            "1-3=bad, 4-5=partial, 6-7=good, 8-9=very good, 10=perfect\n\n"
            "CRITICAL: Do NOT use <think> tags. Do NOT explain your reasoning. "
            "Output ONLY the JSON. Start with {\"SCORE\":"
        )

        # Build compact user prompt with all info
        reference_block = ""
        if reference_output:
            # Truncate reference to keep prompt short
            ref_truncated = reference_output[:300] if len(reference_output) > 300 else reference_output
            reference_block = f"\n[Reference]\n{ref_truncated}"
        
        # Truncate inputs to keep prompt manageable
        task_truncated = task_input[:400] if len(task_input) > 400 else task_input
        output_truncated = student_output[:400] if len(student_output) > 400 else student_output
        
        user = (
            f"[Task]\n{task_truncated}\n\n"
            f"[AI Answer]\n{output_truncated}"
            f"{reference_block}\n\n"
            '[Your judgement]\n{"SCORE": '
        )

        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def _build_translation_prompt_sv(
        self,
        task_input: str,
        student_output: str,
        reference_output: Optional[str],
        dimension: NumericEvaluationDimension,
    ) -> str:
        """Build Swedish translation evaluation prompt."""
        reference_block = ""
        if reference_output:
            reference_block = f"\n[Referensöversättning]\n{reference_output}\n"

        return (
            f"[Uppgift]\n{task_input}\n\n"
            f"[AI-assistentens översättning]\n{student_output}\n"
            f"{reference_block}\n"
            f"[Bedömningskriterier]\n"
            f"{dimension.scoring_guidance}\n\n"
            "[Din bedömning]\n"
            "Svara med JSON: {\"REASONING\": \"Din korta förklaring\", \"SCORE\": N}"
        )

    def _build_translation_prompt_en(
        self,
        task_input: str,
        student_output: str,
        reference_output: Optional[str],
        dimension: NumericEvaluationDimension,
    ) -> str:
        """Build English translation evaluation prompt."""
        reference_block = ""
        if reference_output:
            reference_block = f"\n[Reference Translation]\n{reference_output}\n"

        return (
            f"[Task]\n{task_input}\n\n"
            f"[AI Assistant's Translation]\n{student_output}\n"
            f"{reference_block}\n"
            f"[Scoring Criteria]\n"
            f"{dimension.scoring_guidance}\n\n"
            "[Your Evaluation]\n"
            "Respond with JSON: {\"REASONING\": \"Your brief explanation\", \"SCORE\": N}"
        )

    def _build_qa_prompt(
        self,
        task_input: str,
        student_output: str,
        reference_output: Optional[str],
        dimension: NumericEvaluationDimension,
        locale: str,
    ) -> str:
        """Build QA evaluation prompt."""
        reference_block = ""
        if reference_output:
            if locale.startswith("sv"):
                reference_block = f"\n[Referenssvar]\n{reference_output}\n"
            else:
                reference_block = f"\n[Reference Answer]\n{reference_output}\n"

        if locale.startswith("sv"):
            return (
                f"[Fråga/Kontext]\n{task_input}\n\n"
                f"[AI-assistentens svar]\n{student_output}\n"
                f"{reference_block}\n"
                f"[Bedömningskriterier]\n"
                f"{dimension.scoring_guidance}\n\n"
                "[Din bedömning]\n"
                "Svara med JSON: {\"REASONING\": \"Din korta förklaring\", \"SCORE\": N}"
            )
        else:
            return (
                f"[Question/Context]\n{task_input}\n\n"
                f"[AI Assistant's Answer]\n{student_output}\n"
                f"{reference_block}\n"
                f"[Scoring Criteria]\n"
                f"{dimension.scoring_guidance}\n\n"
                "[Your Evaluation]\n"
                "Respond with JSON: {\"REASONING\": \"Your brief explanation\", \"SCORE\": N}"
            )

    def _build_summary_prompt(
        self,
        task_input: str,
        student_output: str,
        reference_output: Optional[str],
        dimension: NumericEvaluationDimension,
        locale: str,
    ) -> str:
        """Build summary evaluation prompt."""
        reference_block = ""
        if reference_output:
            if locale.startswith("sv"):
                reference_block = f"\n[Referenssammanfattning]\n{reference_output}\n"
            else:
                reference_block = f"\n[Reference Summary]\n{reference_output}\n"

        if locale.startswith("sv"):
            return (
                f"[Text att sammanfatta]\n{task_input}\n\n"
                f"[AI-assistentens sammanfattning]\n{student_output}\n"
                f"{reference_block}\n"
                f"[Bedömningskriterier]\n"
                f"{dimension.scoring_guidance}\n\n"
                "[Din bedömning]\n"
                "Svara med JSON: {\"REASONING\": \"Din korta förklaring\", \"SCORE\": N}"
            )
        else:
            return (
                f"[Text to Summarize]\n{task_input}\n\n"
                f"[AI Assistant's Summary]\n{student_output}\n"
                f"{reference_block}\n"
                f"[Scoring Criteria]\n"
                f"{dimension.scoring_guidance}\n\n"
                "[Your Evaluation]\n"
                "Respond with JSON: {\"REASONING\": \"Your brief explanation\", \"SCORE\": N}"
            )

    def _build_generic_prompt(
        self,
        task_input: str,
        student_output: str,
        reference_output: Optional[str],
        dimension: NumericEvaluationDimension,
        locale: str,
    ) -> str:
        """Build generic evaluation prompt."""
        reference_block = ""
        if reference_output:
            if locale.startswith("sv"):
                reference_block = f"\n[Referenssvar]\n{reference_output}\n"
            else:
                reference_block = f"\n[Reference Answer]\n{reference_output}\n"

        if locale.startswith("sv"):
            return (
                f"[Uppgift]\n{task_input}\n\n"
                f"[AI-assistentens svar]\n{student_output}\n"
                f"{reference_block}\n"
                f"[Bedömningskriterier]\n"
                f"{dimension.scoring_guidance}\n\n"
                "[Din bedömning]\n"
                "Svara med JSON: {\"REASONING\": \"Din korta förklaring\", \"SCORE\": N}"
            )
        else:
            return (
                f"[Task]\n{task_input}\n\n"
                f"[AI Assistant's Response]\n{student_output}\n"
                f"{reference_block}\n"
                f"[Scoring Criteria]\n"
                f"{dimension.scoring_guidance}\n\n"
                "[Your Evaluation]\n"
                "Respond with JSON: {\"REASONING\": \"Your brief explanation\", \"SCORE\": N}"
            )

    def _generate_judge_response(self, messages: List[Dict[str, str]], max_new_tokens: int = 50) -> str:
        """Generate judge response from teacher model."""
        import time as _time
        _gen_start = _time.time()
        device = self._teacher_device()

        try:
            # Try to disable thinking via chat template (Qwen3 specific)
            template_kwargs = {
                "add_generation_prompt": True,
                "return_tensors": "pt",
            }
            # Qwen3 supports enable_thinking parameter in chat template
            try:
                template_kwargs["enable_thinking"] = False
            except Exception:
                pass
            
            prompt_inputs = self.teacher_tokenizer.apply_chat_template(
                messages,
                **template_kwargs,
            )
        except AttributeError:
            fallback_text = "\n\n".join(m.get("content", "") for m in messages)
            prompt_inputs = self.teacher_tokenizer(
                fallback_text,
                return_tensors="pt",
                truncation=True,
                max_length=2048,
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
                input_ids = prompt_inputs.input_ids
                attention_mask = getattr(prompt_inputs, "attention_mask", None)

            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids, device=device)
            else:
                attention_mask = attention_mask.to(device)
            input_ids = input_ids.to(device)

        input_len = input_ids.shape[1]
        logger.debug(f"Judge generation starting: input_len={input_len}, max_new_tokens={max_new_tokens}")

        with torch.no_grad():
            # Qwen3 specific: disable thinking mode if model supports it
            # Judge only needs ~50 tokens for: '8, "REASON": "good quality"}'
            gen_kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": min(max_new_tokens, 50),  # Very short - just need score + brief reason
                "do_sample": self.score_temperature > 0,
                "temperature": max(self.score_temperature, 0.01),  # Avoid division by zero
                "use_cache": False,
                "pad_token_id": self.teacher_tokenizer.eos_token_id,
            }
            
            # Try to disable thinking mode for Qwen3 models
            if hasattr(self.teacher_model, 'generation_config'):
                if hasattr(self.teacher_model.generation_config, 'enable_thinking'):
                    gen_kwargs['enable_thinking'] = False
            
            outputs = self.teacher_model.generate(**gen_kwargs)

        try:
            gen_tokens = outputs[0][input_ids.shape[1]:]
            completion = self.teacher_tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        except Exception:
            completion = self.teacher_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

        # Strip thinking blocks from Qwen3 output if present
        # Qwen3 may output <think>...</think> blocks
        completion = re.sub(r'<think>.*?</think>', '', completion, flags=re.DOTALL).strip()

        _gen_elapsed = _time.time() - _gen_start
        output_len = outputs[0].shape[0] - input_len
        if _gen_elapsed > 20.0:  # Log slow generations
            logger.warning(f"Slow judge generation: {_gen_elapsed:.1f}s, output_len={output_len}")

        return completion

    def compute_numeric_score(
        self,
        task_type: str,
        task_input: str,
        student_output: str,
        reference_output: Optional[str] = None,
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Compute numeric score (1-10) from judge.

        Returns:
            Tuple of (normalized_reward, details_dict)
        """
        import time as _time
        _score_start = _time.time()
        self.total_extractions += 1

        # Build prompt and generate response
        messages = self._build_numeric_judge_prompt(
            task_type, task_input, student_output, reference_output
        )

        # Try extraction with retries
        score = None
        reasoning = None
        raw_response = ""

        for attempt in range(self.max_retries):
            _attempt_start = _time.time()
            raw_response = self._generate_judge_response(messages)
            _gen_time = _time.time() - _attempt_start
            score, reasoning = extract_score_from_response(raw_response)

            if score is not None:
                logger.debug(f"Score extracted: {score} (attempt {attempt+1}, {_gen_time:.1f}s)")
                break

            # Log retry attempt
            if attempt < self.max_retries - 1:
                logger.warning(
                    f"Score extraction attempt {attempt + 1}/{self.max_retries} failed ({_gen_time:.1f}s), retrying. "
                    f"Response preview: {raw_response[:150]}..."
                )

        # Handle extraction failure
        if score is None:
            self.extraction_failures += 1
            if self.nan_debug:
                logger.error(
                    f"Failed to extract score after {self.max_retries} attempts. "
                    f"Response: {raw_response[:500]}..."
                )
            # Default to neutral score
            score = 5
            reasoning = "Score extraction failed, using default"

        # Normalize score to reward range
        # Map 1-10 to approximately -1 to 1
        raw_reward = (score - 5.5) / 4.5  # Centers around 0, range roughly -1 to 1

        # Apply running normalization
        momentum = self.norm_momentum
        raw_mean = self.running_mean
        new_mean = raw_mean + momentum * (score - raw_mean)
        centered = score - new_mean
        self.running_var = (1 - momentum) * self.running_var + momentum * (centered ** 2)
        self.running_mean = new_mean
        running_std = math.sqrt(max(self.running_var, 1e-6))

        # Normalized reward
        normalized_reward = centered / running_std
        normalized_reward = float(np.clip(normalized_reward, self.clip_min, self.clip_max))

        _total_score_time = _time.time() - _score_start
        
        # Build details
        details = {
            "raw_score": score,
            "raw_reward": raw_reward,
            "normalized_reward": normalized_reward,
            "reasoning": reasoning or "",
            "raw_response": raw_response[:500],  # Truncate for logging
            "running_mean": self.running_mean,
            "running_std": running_std,
            "extraction_success": score is not None,
            "total_time": _total_score_time,
        }
        
        # Log slow scoring
        if _total_score_time > 30.0:
            logger.warning(f"Slow numeric score computation: {_total_score_time:.1f}s for {task_type}")

        # Log if behavior logger is set
        if self.behavior_logger is not None:
            self.behavior_logger.log({
                "ts": datetime.utcnow().isoformat(),
                "component": "numeric_judge",
                "task_type": task_type,
                "prompt": task_input[:200],
                "student_output": student_output[:200],
                "reward": normalized_reward,
                "details": details,
            })

        return normalized_reward, details

    def get_extraction_stats(self) -> Dict[str, Any]:
        """Get extraction success statistics."""
        success_rate = 0.0
        if self.total_extractions > 0:
            success_rate = 1.0 - (self.extraction_failures / self.total_extractions)
        return {
            "total_extractions": self.total_extractions,
            "extraction_failures": self.extraction_failures,
            "success_rate": success_rate,
        }


class TeacherStudentNumericRewardSwedish:
    """GRPO reward wrapper using numeric 1-10 judge scoring for Swedish tasks."""

    def __init__(
        self,
        student_tokenizer,
        teacher_model,
        teacher_tokenizer,
        back_translation_model,  # Not used but kept for API compatibility
        back_translation_tokenizer,  # Not used but kept for API compatibility
        reward_weights: Dict[str, float],
        device,
    ):
        reward_weights = reward_weights or {}
        clip_min = float(reward_weights.pop("reward_clip_min", -1.0))
        clip_max = float(reward_weights.pop("reward_clip_max", 1.0))
        norm_momentum = float(reward_weights.pop("reward_norm_momentum", 0.1))
        score_temperature = float(reward_weights.pop("score_temperature", 0.0))
        max_retries = int(reward_weights.pop("max_retries", 3))

        self.student_tokenizer = student_tokenizer
        self.teacher_model = teacher_model
        self.teacher_tokenizer = teacher_tokenizer
        self.weights = reward_weights
        self.device = device

        self.behavior_logger: Optional[BehaviorLogger] = None
        self.nan_debug = False

        # Initialize numeric judge
        self.numeric_judge = NumericJudgeRewardSwedish(
            teacher_model=teacher_model,
            teacher_tokenizer=teacher_tokenizer,
            device=device,
            clip_min=clip_min,
            clip_max=clip_max,
            norm_momentum=norm_momentum,
            score_temperature=score_temperature,
            max_retries=max_retries,
        )

        self.clip_min = clip_min
        self.clip_max = clip_max

        # Teacher generation cache
        self._teacher_cache: Dict[str, str] = {}
        self._teacher_cache_order: deque = deque(maxlen=256)
        self._teacher_cache_max = 256

        logger.info("Swedish Numeric Judge Reward (1-10 scale) initialized")

    def set_behavior_logger(self, behavior_logger: BehaviorLogger):
        """Set behavior logger for detailed tracking."""
        self.behavior_logger = behavior_logger
        self.numeric_judge.set_behavior_logger(behavior_logger)

    def enable_nan_debug(self, enabled: bool = True):
        """Enable detailed NaN debugging."""
        self.nan_debug = bool(enabled)
        self.numeric_judge.enable_nan_debug(enabled)

    def _cache_key(self, kind: str, prompt: str) -> str:
        """Generate cache key for teacher outputs."""
        return f"{kind}::{prompt[:200]}"  # Truncate for reasonable key length

    def _cache_result(self, cache_key: str, value: str) -> None:
        """Cache teacher result with LRU eviction."""
        self._teacher_cache[cache_key] = value
        self._teacher_cache_order.append(cache_key)
        while len(self._teacher_cache_order) > self._teacher_cache_max:
            old_key = self._teacher_cache_order.popleft()
            self._teacher_cache.pop(old_key, None)

    def _generate_teacher_output(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 256,
    ) -> str:
        """Generate output from teacher model."""
        import time as _time
        _gen_start = _time.time()
        device = self.numeric_judge._teacher_device()

        try:
            # Try to disable thinking via chat template (Qwen3 specific)
            template_kwargs = {
                "add_generation_prompt": True,
                "return_tensors": "pt",
            }
            try:
                template_kwargs["enable_thinking"] = False
            except Exception:
                pass
            
            prompt_inputs = self.teacher_tokenizer.apply_chat_template(
                messages,
                **template_kwargs,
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
                input_ids = prompt_inputs.input_ids
                attention_mask = getattr(prompt_inputs, "attention_mask", None)

            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids, device=device)
            else:
                attention_mask = attention_mask.to(device)
            input_ids = input_ids.to(device)

        input_len = input_ids.shape[1]
        logger.debug(f"Teacher generation starting: input_len={input_len}, max_new_tokens={max_new_tokens}")

        with torch.no_grad():
            # Qwen3 specific: disable thinking mode
            # Reference outputs should be concise (translations, answers)
            gen_kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": min(max_new_tokens, 100),  # Reduced - references don't need to be long
                "do_sample": False,
                "temperature": 0.0,
                "use_cache": False,
                "pad_token_id": self.teacher_tokenizer.eos_token_id,
            }
            
            # Try to disable thinking mode for Qwen3 models
            if hasattr(self.teacher_model, 'generation_config'):
                if hasattr(self.teacher_model.generation_config, 'enable_thinking'):
                    gen_kwargs['enable_thinking'] = False
            # Also try as direct parameter (some model versions)
            try:
                gen_kwargs['enable_thinking'] = False
            except Exception:
                pass
            
            outputs = self.teacher_model.generate(**gen_kwargs)

        try:
            gen_tokens = outputs[0][input_ids.shape[1]:]
            completion = self.teacher_tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        except Exception:
            completion = self.teacher_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

        # Strip thinking blocks from Qwen3 output if present
        # Qwen3 may output <think>...</think> blocks
        completion = re.sub(r'<think>.*?</think>', '', completion, flags=re.DOTALL)
        # Also strip partial/unclosed think blocks
        completion = re.sub(r'<think>.*$', '', completion, flags=re.DOTALL)
        completion = completion.replace('</think>', '').strip()

        _gen_elapsed = _time.time() - _gen_start
        output_len = outputs[0].shape[0] - input_len
        if _gen_elapsed > 20.0:  # Log slow generations
            logger.warning(f"Slow teacher generation: {_gen_elapsed:.1f}s, output_len={output_len}")

        return completion

    def _get_teacher_translation(self, source_text: str, target_lang: str) -> str:
        """Get reference translation from teacher model."""
        cache_key = self._cache_key("translation", f"{target_lang}:{source_text}")
        cached = self._teacher_cache.get(cache_key)
        if cached is not None:
            return cached

        if target_lang == "sv":
            system = (
                "Du är en precis svensk↔engelsk översättare. Översätt användarens text "
                "korrekt och ge endast översättningen utan förklaringar."
            )
            user = f"Översätt till svenska:\n{source_text}"
        else:
            system = (
                "You are a precise Swedish↔English translator. Translate the user's text "
                "correctly and provide only the translation without explanations."
            )
            user = f"Translate to English:\n{source_text}"

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        translation = self._generate_teacher_output(messages)

        if translation:
            self._cache_result(cache_key, translation)
        return translation or ""

    def _get_teacher_answer(self, context_question: str, locale: str) -> str:
        """Get reference answer from teacher model for QA."""
        cache_key = self._cache_key("qa", context_question)
        cached = self._teacher_cache.get(cache_key)
        if cached is not None:
            return cached

        if locale.startswith("sv"):
            system = (
                "Du är en precis fråga-svar-assistent. Besvara frågan endast med "
                "information från kontexten. Svara koncist och direkt."
            )
        else:
            system = (
                "You are a precise QA assistant. Answer using only information from "
                "the provided context. Respond concisely and directly."
            )

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": context_question},
        ]
        answer = self._generate_teacher_output(messages, max_new_tokens=160)

        if answer:
            self._cache_result(cache_key, answer)
        return answer or ""

    def _get_teacher_summary(self, passage: str, locale: str) -> str:
        """Get reference summary from teacher model."""
        cache_key = self._cache_key("summary", passage)
        cached = self._teacher_cache.get(cache_key)
        if cached is not None:
            return cached

        if locale.startswith("sv"):
            system = (
                "Du är en precis sammanfattare. Sammanfatta texten i två till tre "
                "meningar utan att lägga till ny information."
            )
            user = f"Sammanfatta följande text:\n\n{passage}"
        else:
            system = (
                "You are a precise summarizer. Summarize the text in two to three "
                "sentences without adding new information."
            )
            user = f"Summarize the following text:\n\n{passage}"

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        summary = self._generate_teacher_output(messages, max_new_tokens=160)

        if summary:
            self._cache_result(cache_key, summary)
        return summary or ""

    def compute_rewards(self, task, solution: str) -> Dict[str, float]:
        """
        Compute rewards for a task solution using numeric 1-10 judge scoring.

        The judge compares student output against teacher-generated reference.
        """
        import time as _time
        rewards: Dict[str, float] = {}
        _start = _time.time()

        with torch.no_grad():
            task_type = getattr(task, "task_type", "translation")
            task_input = getattr(task, "input_text", "")
            metadata = getattr(task, "metadata", {})
            locale = self.numeric_judge._infer_locale(task_input, solution)

            # Get reference output from teacher
            reference_output = None
            _ref_start = _time.time()

            if task_type == "translation":
                source_text = metadata.get("source_text", task_input)
                target_lang = metadata.get("target_lang", "sv")
                reference_output = self._get_teacher_translation(source_text, target_lang)

            elif task_type == "qa":
                reference_output = self._get_teacher_answer(task_input, locale)

            elif task_type == "summary":
                passage = metadata.get("passage", task_input)
                reference_output = self._get_teacher_summary(passage, locale)

            _ref_elapsed = _time.time() - _ref_start
            if _ref_elapsed > 30.0:  # Log if reference generation took > 30s
                logger.warning(f"Slow reference generation: {_ref_elapsed:.1f}s for {task_type}")

            # Compute numeric score
            _judge_start = _time.time()
            reward, details = self.numeric_judge.compute_numeric_score(
                task_type=task_type,
                task_input=task_input,
                student_output=solution,
                reference_output=reference_output,
            )
            _judge_elapsed = _time.time() - _judge_start
            if _judge_elapsed > 30.0:  # Log if judge scoring took > 30s
                logger.warning(f"Slow judge scoring: {_judge_elapsed:.1f}s for {task_type}")

            rewards["accuracy"] = reward

            # Store raw score for logging
            if hasattr(self, 'last_raw_scores'):
                self.last_raw_scores.append(details.get("raw_score", 5))
            else:
                self.last_raw_scores = [details.get("raw_score", 5)]
                if len(self.last_raw_scores) > 100:
                    self.last_raw_scores = self.last_raw_scores[-100:]

        # Validate and clip rewards
        for key, value in rewards.items():
            if not math.isfinite(value):
                if self.nan_debug:
                    logger.error(f"Reward for {key} is non-finite")
                rewards[key] = 0.0
                continue
            rewards[key] = float(np.clip(value, self.clip_min, self.clip_max))

        return rewards

    def update_weights(self, new_weights: Dict[str, float]):
        """Update reward weights."""
        self.weights.update(new_weights)

    def get_extraction_stats(self) -> Dict[str, Any]:
        """Get extraction statistics from numeric judge."""
        stats = self.numeric_judge.get_extraction_stats()

        # Add raw score distribution if available
        if hasattr(self, 'last_raw_scores') and self.last_raw_scores:
            stats["mean_raw_score"] = float(np.mean(self.last_raw_scores))
            stats["std_raw_score"] = float(np.std(self.last_raw_scores))

        return stats

    def get_reward(self, original_texts, student_solutions):
        """Compatibility method for older code."""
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
                self.weights.get(k, 1.0) * v for k, v in reward_dict.items()
            )
            rewards.append(total_reward)
        return torch.tensor(rewards, dtype=torch.float32)
