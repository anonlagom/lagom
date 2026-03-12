"""
FRODI Reward Model - SWEDISH RTO EXPERIMENT (EXP-LOSS-RTO)

Binary Flexible Feedback Reward model for Swedish language tasks.
This is the experiment-specific version for the RTO (Reinforced Token Optimization)
ablation study.

Key additions for RTO:
- Token-level implicit reward computation from log probability ratios
- GAE (Generalized Advantage Estimation) at token level
- Per-token reward normalization and clipping
"""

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
class BinaryPrinciple:
    """Definition of a binary principle used for flexible feedback."""

    name: str
    description: str
    positive_guidance: str
    negative_guidance: str

    def locale_instructions(self, locale: str = "en") -> str:
        loc = locale.lower()
        if loc.startswith("sv"):
            return (
                "Besvara foljande fraga strikt med YES eller NO. "
                "Bedom endast om principen ar uppfylld."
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


@dataclass
class TokenLevelRewards:
    """Container for token-level reward computation results."""

    # Per-token rewards: shape (seq_len,)
    token_rewards: torch.Tensor

    # Per-token advantages from GAE: shape (seq_len,)
    token_advantages: torch.Tensor

    # Response mask indicating which tokens are response (not prompt)
    response_mask: torch.Tensor

    # Scalar sequence-level reward (for comparison/logging)
    sequence_reward: float

    # Scalar sequence-level advantage (for hybrid loss)
    sequence_advantage: float

    # Statistics for logging
    stats: Dict[str, float]


class BinaryFlexibleFeedbackRewardSwedishExpLossRTO:
    """Binary flexible feedback reward model for Swedish tasks - RTO Experiment.

    This extends the baseline reward model with token-level reward computation
    based on the DPO formulation:

    r_t(s_t, a_t) = beta * (log pi_ref(a_t|s_t) - log pi_theta(a_t|s_t))

    This "implicit" reward is what DPO optimizes for, and we use it explicitly
    in a PPO-style update with GAE advantages.
    """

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
        # RTO-specific parameters
        rto_beta: float = 0.1,
        rto_gamma: float = 0.99,
        rto_gae_lambda: float = 0.95,
        rto_token_reward_clip_min: float = -5.0,
        rto_token_reward_clip_max: float = 5.0,
        rto_normalize_token_rewards: bool = True,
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

        # RTO-specific parameters
        self.rto_beta = rto_beta
        self.rto_gamma = rto_gamma
        self.rto_gae_lambda = rto_gae_lambda
        self.rto_token_reward_clip_min = rto_token_reward_clip_min
        self.rto_token_reward_clip_max = rto_token_reward_clip_max
        self.rto_normalize_token_rewards = rto_normalize_token_rewards

        # RTO metrics tracking
        self.rto_metrics: Dict[str, List[float]] = {
            "token_reward_means": [],
            "token_reward_stds": [],
            "gae_advantage_means": [],
            "gae_advantage_stds": [],
            "sequence_vs_token_correlations": [],
        }

        # Swedish translation accuracy principle
        self.accuracy_principle = accuracy_principle or BinaryPrinciple(
            name="accuracy",
            description=(
                "Oversattningen maste bevara den faktiska betydelsen av kalltexten "
                "utan utelamnanden eller hallucinationer, samtidigt som den haller sig "
                "till det begarda malsspraket (svenska eller engelska)."
            ),
            positive_guidance=(
                "Belona utdata som troget formedlar varje betydelseenhet fran "
                "inmatningen, behaller viktig terminologi och anvander det begarda "
                "malsspraket flytande."
            ),
            negative_guidance=(
                "Straffa betydelseforandringar, utelamnanden, hallucinationer eller "
                "blandning av sprak (t.ex. att lamna svaret pa kallspraket)."
            ),
        )

        # Swedish QA accuracy principle
        self.qa_principle = qa_principle or BinaryPrinciple(
            name="qa_accuracy",
            description=(
                "Svaret maste vara faktiskt korrekt, direkt stott av kontexten "
                "och forbli pa det begarda spraket."
            ),
            positive_guidance=(
                "Belona svar som tydligt anger korrekt information fran "
                "kontexten utan saknade nodvandiga detaljer."
            ),
            negative_guidance=(
                "Straffa hallucinationer, motsagande uttalanden, saknade "
                "nyckelfakta eller svar pa fel sprak."
            ),
        )

        # Swedish question quality principle
        self.question_principle = BinaryPrinciple(
            name="question_quality",
            description=(
                "Studentgenererade fragor maste vara valformade, besvarabara "
                "fran den givna kontexten och formulerade pa samma sprak."
            ),
            positive_guidance=(
                "Belona fragor som ar tydliga, grammatiskt korrekta, slutar med "
                "fragetecken och kan besvaras direkt med hjalp av kontexten."
            ),
            negative_guidance=(
                "Straffa fragor som ar orelaterade till kontexten, tvetydiga, "
                "inte formulerade som fragor eller skrivna pa fel sprak."
            ),
        )

        logger.info(f"RTO Reward model initialized with beta={rto_beta}, gamma={rto_gamma}, gae_lambda={rto_gae_lambda}")

    def _teacher_device(self) -> torch.device:
        """Get the device where teacher model's input embeddings reside.

        This is critical for multi-GPU setups where the model is distributed
        across devices with device_map='auto'. We need to send inputs to the
        device where the first layer (embeddings) resides.
        """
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

    def compute_token_level_rewards(
        self,
        student_model,
        reference_model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_length: int,
        sequence_reward: float,
    ) -> TokenLevelRewards:
        """
        Compute token-level rewards using DPO-derived implicit reward formulation.

        Args:
            student_model: Current policy model
            reference_model: Reference policy model (for implicit reward)
            input_ids: Full sequence including prompt and response [1, seq_len]
            attention_mask: Attention mask [1, seq_len]
            prompt_length: Number of tokens in the prompt
            sequence_reward: Sequence-level reward from judge (for hybrid signal)

        Returns:
            TokenLevelRewards containing per-token rewards and GAE advantages
        """
        seq_len = input_ids.shape[1]
        response_len = seq_len - prompt_length

        if response_len <= 0:
            # No response tokens, return zeros
            return TokenLevelRewards(
                token_rewards=torch.zeros(seq_len, device=self.device),
                token_advantages=torch.zeros(seq_len, device=self.device),
                response_mask=torch.zeros(seq_len, dtype=torch.bool, device=self.device),
                sequence_reward=sequence_reward,
                sequence_advantage=0.0,
                stats={"token_reward_mean": 0.0, "token_reward_std": 0.0}
            )

        # Create response mask
        response_mask = torch.zeros(seq_len, dtype=torch.bool, device=self.device)
        response_mask[prompt_length:] = True

        # Compute log probabilities from both models
        with torch.no_grad():
            # Student (current policy) log probs
            student_outputs = student_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False
            )
            student_logits = student_outputs.logits.float()
            student_log_probs = safe_log_softmax(student_logits)

            # Reference model log probs
            ref_outputs = reference_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False
            )
            ref_logits = ref_outputs.logits.float()
            ref_log_probs = safe_log_softmax(ref_logits)

        # Get the log prob of each actual token
        # Shift for next-token prediction alignment
        shift_log_probs_student = student_log_probs[:, :-1, :]  # [1, seq_len-1, vocab]
        shift_log_probs_ref = ref_log_probs[:, :-1, :]
        shift_labels = input_ids[:, 1:]  # [1, seq_len-1]

        # Gather log probs for actual tokens
        student_token_log_probs = shift_log_probs_student.gather(
            -1, shift_labels.unsqueeze(-1)
        ).squeeze(-1).squeeze(0)  # [seq_len-1]

        ref_token_log_probs = shift_log_probs_ref.gather(
            -1, shift_labels.unsqueeze(-1)
        ).squeeze(-1).squeeze(0)  # [seq_len-1]

        # Compute per-token implicit reward: r_t = beta * (log pi_ref - log pi_theta)
        # This is the "implicit reward" from DPO formulation
        # Note: This rewards tokens where reference is more likely than current policy
        # which encourages staying close to reference while improving
        token_rewards = self.rto_beta * (ref_token_log_probs - student_token_log_probs)

        # Pad to original sequence length (first token has no reward)
        token_rewards = F.pad(token_rewards, (1, 0), value=0.0)

        # Clip token rewards
        token_rewards = torch.clamp(
            token_rewards,
            min=self.rto_token_reward_clip_min,
            max=self.rto_token_reward_clip_max
        )

        # Mask prompt tokens (set their rewards to 0)
        token_rewards = token_rewards * response_mask.float()

        # Optionally normalize token rewards within the response
        if self.rto_normalize_token_rewards and response_mask.sum() > 1:
            response_rewards = token_rewards[response_mask]
            mean_r = response_rewards.mean()
            std_r = response_rewards.std() + 1e-8
            token_rewards[response_mask] = (response_rewards - mean_r) / std_r

        # Add sequence-level reward signal at the last token (sparse reward)
        # This combines the dense token-level signal with the judge's verdict
        last_response_idx = response_mask.nonzero()[-1].item() if response_mask.any() else -1
        if last_response_idx >= 0:
            # Scale sequence reward to be comparable to token rewards
            scaled_seq_reward = sequence_reward * self.rto_beta * 10.0  # Scaling factor
            token_rewards[last_response_idx] = token_rewards[last_response_idx] + scaled_seq_reward

        # Compute GAE advantages
        token_advantages = self._compute_gae(token_rewards, response_mask)

        # Compute sequence-level advantage (sum of token advantages)
        sequence_advantage = token_advantages[response_mask].sum().item() if response_mask.any() else 0.0

        # Compute statistics
        response_rewards = token_rewards[response_mask]
        response_advantages = token_advantages[response_mask]

        stats = {
            "token_reward_mean": response_rewards.mean().item() if len(response_rewards) > 0 else 0.0,
            "token_reward_std": response_rewards.std().item() if len(response_rewards) > 1 else 0.0,
            "token_advantage_mean": response_advantages.mean().item() if len(response_advantages) > 0 else 0.0,
            "token_advantage_std": response_advantages.std().item() if len(response_advantages) > 1 else 0.0,
            "response_length": response_mask.sum().item(),
        }

        # Update metrics tracking
        self.rto_metrics["token_reward_means"].append(stats["token_reward_mean"])
        self.rto_metrics["token_reward_stds"].append(stats["token_reward_std"])
        self.rto_metrics["gae_advantage_means"].append(stats["token_advantage_mean"])
        self.rto_metrics["gae_advantage_stds"].append(stats["token_advantage_std"])

        return TokenLevelRewards(
            token_rewards=token_rewards,
            token_advantages=token_advantages,
            response_mask=response_mask,
            sequence_reward=sequence_reward,
            sequence_advantage=sequence_advantage,
            stats=stats
        )

    def _compute_gae(
        self,
        rewards: torch.Tensor,
        response_mask: torch.Tensor,
        values: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute Generalized Advantage Estimation (GAE) at token level.

        GAE: A_t = sum_{l=0}^{inf} (gamma * lambda)^l * delta_{t+l}
        where delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)

        Since we don't have a learned value function by default, we use
        rewards directly (equivalent to setting V=0, making delta_t = r_t).

        Args:
            rewards: Per-token rewards [seq_len]
            response_mask: Boolean mask for response tokens [seq_len]
            values: Optional per-token value estimates [seq_len]

        Returns:
            Per-token advantages [seq_len]
        """
        seq_len = rewards.shape[0]
        advantages = torch.zeros_like(rewards)

        if not response_mask.any():
            return advantages

        # Get response indices
        response_indices = response_mask.nonzero().squeeze(-1)
        if response_indices.dim() == 0:
            response_indices = response_indices.unsqueeze(0)

        # Initialize GAE
        gae = 0.0

        # Iterate backwards through response tokens
        for i in range(len(response_indices) - 1, -1, -1):
            idx = response_indices[i].item()

            # TD error (delta)
            if values is not None:
                # With value function: delta = r + gamma * V(next) - V(current)
                next_value = values[idx + 1] if idx + 1 < seq_len else 0.0
                delta = rewards[idx] + self.rto_gamma * next_value - values[idx]
            else:
                # Without value function: delta = r (pure MC return discounted)
                delta = rewards[idx]

            # GAE update: A_t = delta_t + gamma * lambda * A_{t+1}
            gae = delta + self.rto_gamma * self.rto_gae_lambda * gae
            advantages[idx] = gae

        return advantages

    def compute_rewards(
        self,
        task,
        output: str,
        task_type: Optional[str] = None,
        **kwargs
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Compute sequence-level reward using judge model.

        This is the standard reward computation (same as baseline).
        Token-level rewards are computed separately via compute_token_level_rewards().

        Args:
            task: Task object with input_text and metadata
            output: Student model output string
            task_type: Type of task (translation, qa, etc.)

        Returns:
            Tuple of (reward, info_dict)
        """
        try:
            # Determine task type
            if task_type is None:
                task_type = getattr(task, 'task_type', None) or task.metadata.get('task_type', 'translation')

            # Select appropriate principle
            if task_type == 'qa':
                principle = self.qa_principle
            elif task_type == 'question':
                principle = self.question_principle
            else:
                principle = self.accuracy_principle

            # Build evaluation prompt
            eval_prompt = self._build_evaluation_prompt(task, output, principle, task_type)

            # Get judge model response
            raw_logit = self._evaluate_with_judge(eval_prompt)

            # Normalize reward
            reward = self._normalize_reward(raw_logit)

            info = {
                'raw_logit': raw_logit,
                'normalized_reward': reward,
                'task_type': task_type,
                'principle': principle.name,
            }

            return reward, info

        except Exception as e:
            logger.warning(f"Reward computation failed: {e}")
            return 0.0, {'error': str(e)}

    def _build_evaluation_prompt(
        self,
        task,
        output: str,
        principle: BinaryPrinciple,
        task_type: str
    ) -> str:
        """Build evaluation prompt for judge model."""
        input_text = task.input_text if hasattr(task, 'input_text') else str(task)

        # Truncate if needed
        max_input = 500
        max_output = 300
        if len(input_text) > max_input:
            input_text = input_text[:max_input] + "..."
        if len(output) > max_output:
            output = output[:max_output] + "..."

        prompt = f"""Evaluate the following {task_type} output.

Input: {input_text}

Output: {output}

Principle: {principle.description}

{principle.locale_instructions('sv')}

Does the output satisfy the principle? Answer YES or NO only."""

        return prompt

    def _evaluate_with_judge(self, prompt: str) -> float:
        """Get logit difference from judge model."""
        try:
            # Get the correct device for multi-GPU setups
            device = self._teacher_device()

            inputs = self.teacher_tokenizer(
                prompt,
                return_tensors='pt',
                truncation=True,
                max_length=1024
            ).to(device)

            with torch.no_grad():
                outputs = self.teacher_model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask']
                )

            last_logits = outputs.logits[:, -1, :]
            log_probs = safe_log_softmax(last_logits)

            # Get YES/NO token IDs
            yes_tokens = self.teacher_tokenizer.encode("YES", add_special_tokens=False)
            no_tokens = self.teacher_tokenizer.encode("NO", add_special_tokens=False)

            yes_id = yes_tokens[0] if yes_tokens else 0
            no_id = no_tokens[0] if no_tokens else 0

            logit_difference = logit_diff(log_probs, yes_id, no_id)

            return float(logit_difference.item())

        except Exception as e:
            logger.warning(f"Judge evaluation failed: {e}")
            return 0.0

    def _normalize_reward(self, raw_reward: float) -> float:
        """Normalize reward using running statistics."""
        # Handle non-finite values
        if not math.isfinite(raw_reward):
            return 0.0

        # Update running statistics
        delta = raw_reward - self.running_mean
        self.running_mean += self.norm_momentum * delta
        self.running_var = (1 - self.norm_momentum) * self.running_var + self.norm_momentum * (delta ** 2)

        # Normalize
        std = math.sqrt(max(self.running_var, 1e-8))
        normalized = (raw_reward - self.running_mean) / std

        # Clip
        return float(np.clip(normalized, self.clip_min, self.clip_max))

    def get_rto_metrics_summary(self) -> Dict[str, float]:
        """Get summary statistics for RTO-specific metrics."""
        summary = {}

        for key, values in self.rto_metrics.items():
            if values:
                summary[f"{key}_mean"] = float(np.mean(values[-100:]))  # Last 100 samples
                summary[f"{key}_std"] = float(np.std(values[-100:]))
            else:
                summary[f"{key}_mean"] = 0.0
                summary[f"{key}_std"] = 0.0

        return summary

    def reset_metrics(self):
        """Reset metrics tracking."""
        for key in self.rto_metrics:
            self.rto_metrics[key] = []
