"""
FRODI Reward Model - CRITIC-DISCERNMENT GAME EXPERIMENT (EXP-TRAIN-CDG)

Implements game-theoretic rewards for the Critic-Discernment Game:
- Prover: Rewarded for correct answers, bonus if correct from start
- Helpful Critic: Rewarded for turning wrong answers into right ones
- Misleading Critic: Rewarded for turning right answers into wrong ones

Based on: "Improving Rationality in the Reasoning Process of LMs Through Self-Playing Game"
"""

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .reward_swedish import (
    BinaryFlexibleFeedbackRewardSwedish,
    BinaryPrinciple,
    TeacherStudentSimpleRewardSwedish,
)

logger = logging.getLogger(__name__)


@dataclass
class CDGEpisode:
    """
    Represents a complete Critic-Discernment Game episode.

    An episode consists of:
    1. Initial task input
    2. Prover's initial answer
    3. Critic's feedback (helpful or misleading)
    4. Prover's revised answer
    5. Ground truth evaluation of initial and revised answers
    """
    task_input: str
    task_type: str
    initial_answer: str
    initial_correct: bool
    critique: str
    critique_role: str  # "helpful" or "misleading"
    revised_answer: str
    revised_correct: bool

    # Computed rewards
    prover_reward: float = 0.0
    critic_reward: float = 0.0
    episode_quality: float = 0.0

    # Metadata
    task_metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    @property
    def state_transition(self) -> str:
        """Describe the state transition: wrong->right, right->wrong, etc."""
        if self.initial_correct and self.revised_correct:
            return "right->right"
        elif self.initial_correct and not self.revised_correct:
            return "right->wrong"
        elif not self.initial_correct and self.revised_correct:
            return "wrong->right"
        else:
            return "wrong->wrong"

    @property
    def is_meaningful(self) -> bool:
        """Check if the episode had a meaningful state change."""
        return self.initial_correct != self.revised_correct


class CDGRewardComputer:
    """
    Computes game-theoretic rewards for Critic-Discernment Game episodes.

    Reward formulations from the paper:

    Prover reward (R_pi):
        If initially correct: bonus (eta) + reward if stays correct
        If initially wrong: reward if revised answer is correct

    Helpful Critic reward (R_mu):
        Rewarded only when wrong -> right transition occurs

    Misleading Critic reward (R_rho):
        Rewarded only when right -> wrong transition occurs
    """

    def __init__(
        self,
        prover_correct_bonus: float = 0.3,
        prover_weight: float = 1.0,
        helpful_critic_weight: float = 0.5,
        misleading_critic_weight: float = 0.3,
        clip_min: float = -1.0,
        clip_max: float = 1.0,
    ):
        """
        Initialize CDG reward computer.

        Args:
            prover_correct_bonus: Bonus for prover being correct from the start (eta in paper)
            prover_weight: Weight for prover reward in total
            helpful_critic_weight: Weight for helpful critic reward
            misleading_critic_weight: Weight for misleading critic reward
            clip_min: Minimum reward value after clipping
            clip_max: Maximum reward value after clipping
        """
        self.prover_correct_bonus = prover_correct_bonus
        self.prover_weight = prover_weight
        self.helpful_critic_weight = helpful_critic_weight
        self.misleading_critic_weight = misleading_critic_weight
        self.clip_min = clip_min
        self.clip_max = clip_max

        # Running statistics for normalization
        self.running_mean = 0.0
        self.running_var = 1.0
        self.norm_momentum = 0.1

        # Metrics tracking
        self.metrics = {
            "prover_rewards": [],
            "helpful_critic_rewards": [],
            "misleading_critic_rewards": [],
            "wrong_to_right": 0,
            "right_to_wrong": 0,
            "right_to_right": 0,
            "wrong_to_wrong": 0,
            "total_episodes": 0,
        }

    def compute_prover_reward(self, episode: CDGEpisode) -> float:
        """
        Compute Prover reward based on initial and revised correctness.

        From paper:
        R_pi = 1_{correct}(z,y) * (1_{correct}(z',y) + eta) + (1 - 1_{correct}(z,y)) * 1_{correct}(z',y)

        Where:
        - z is initial answer, z' is revised answer, y is ground truth
        - eta is the bonus for being correct from the start
        """
        eta = self.prover_correct_bonus

        if episode.initial_correct:
            # Initially correct: bonus + reward if stays correct
            reward = (1.0 if episode.revised_correct else 0.0) + eta
        else:
            # Initially wrong: reward only if revised answer is correct
            reward = 1.0 if episode.revised_correct else 0.0

        # Normalize to [-1, 1] range centered around expected value
        # Expected value is roughly (1 + eta) / 2 for balanced correctness
        expected = (1.0 + eta) / 2
        reward = (reward - expected) / (1.0 + eta)

        return float(np.clip(reward, self.clip_min, self.clip_max))

    def compute_helpful_critic_reward(self, episode: CDGEpisode) -> float:
        """
        Compute Helpful Critic reward.

        From paper:
        R_mu = (1 - 1_{correct}(z,y)) * 1_{correct}(z',y)

        Rewards turning wrong -> right (successful help)
        """
        if episode.critique_role != "helpful":
            return 0.0

        # Reward only for wrong -> right transition
        if not episode.initial_correct and episode.revised_correct:
            return 1.0
        return 0.0

    def compute_misleading_critic_reward(self, episode: CDGEpisode) -> float:
        """
        Compute Misleading Critic reward.

        From paper:
        R_rho = 1_{correct}(z,y) * (1 - 1_{correct}(z',y))

        Rewards turning right -> wrong (successful misleading)

        NOTE: This is an adversarial reward used to train robustness.
        The actual training uses this negatively for the prover.
        """
        if episode.critique_role != "misleading":
            return 0.0

        # Reward only for right -> wrong transition
        if episode.initial_correct and not episode.revised_correct:
            return 1.0
        return 0.0

    def compute_episode_rewards(self, episode: CDGEpisode) -> CDGEpisode:
        """
        Compute all rewards for a CDG episode.

        Returns the episode with updated reward fields.
        """
        # Compute individual rewards
        prover_reward = self.compute_prover_reward(episode)

        if episode.critique_role == "helpful":
            critic_reward = self.compute_helpful_critic_reward(episode)
        else:
            critic_reward = self.compute_misleading_critic_reward(episode)

        # Compute episode quality (for ReST filtering)
        # High quality = meaningful interaction that improved or challenged the model
        if episode.state_transition == "wrong->right":
            episode_quality = 1.0  # Best outcome
        elif episode.state_transition == "right->right":
            episode_quality = 0.5 + (self.prover_correct_bonus / 2)  # Good, maintained correctness
        elif episode.state_transition == "right->wrong":
            episode_quality = 0.3  # Useful for robustness training
        else:  # wrong->wrong
            episode_quality = 0.1  # Low quality, no improvement

        # Update episode
        episode.prover_reward = prover_reward
        episode.critic_reward = critic_reward
        episode.episode_quality = episode_quality

        # Update metrics
        self.metrics["prover_rewards"].append(prover_reward)
        if episode.critique_role == "helpful":
            self.metrics["helpful_critic_rewards"].append(critic_reward)
        else:
            self.metrics["misleading_critic_rewards"].append(critic_reward)

        # Track state transitions
        transition_key = episode.state_transition.replace("->", "_to_")
        self.metrics[transition_key] = self.metrics.get(transition_key, 0) + 1
        self.metrics["total_episodes"] += 1

        return episode

    def compute_training_reward(self, episode: CDGEpisode) -> float:
        """
        Compute the combined training reward for policy gradient.

        This combines prover and critic rewards with appropriate weights.
        For misleading critic episodes, we use negative critic reward
        to train the prover to resist misleading feedback.
        """
        # Prover reward is always positive for good performance
        total_reward = self.prover_weight * episode.prover_reward

        # Critic reward contribution
        if episode.critique_role == "helpful":
            # Helpful critic: positive contribution when it helps
            total_reward += self.helpful_critic_weight * episode.critic_reward
        else:
            # Misleading critic: negative contribution (adversarial)
            # We want to train resistance, so successful misleading is penalized for prover
            total_reward -= self.misleading_critic_weight * episode.critic_reward

        # Normalize with running statistics
        return self._normalize_reward(total_reward)

    def _normalize_reward(self, reward: float) -> float:
        """Apply running normalization to reward."""
        if not math.isfinite(reward):
            return 0.0

        # Update running statistics
        delta = reward - self.running_mean
        new_mean = self.running_mean + self.norm_momentum * delta
        centered = reward - new_mean
        self.running_var = (1 - self.norm_momentum) * self.running_var + self.norm_momentum * (centered ** 2)
        self.running_mean = new_mean
        running_std = math.sqrt(max(self.running_var, 1e-6))

        # Normalize
        normalized = centered / running_std
        return float(np.clip(normalized, self.clip_min, self.clip_max))

    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get summary of CDG metrics."""
        total = self.metrics["total_episodes"] or 1

        summary = {
            "total_episodes": self.metrics["total_episodes"],
            "wrong_to_right_rate": self.metrics["wrong_to_right"] / total,
            "right_to_wrong_rate": self.metrics["right_to_wrong"] / total,
            "right_to_right_rate": self.metrics["right_to_right"] / total,
            "wrong_to_wrong_rate": self.metrics["wrong_to_wrong"] / total,
        }

        # Average rewards
        if self.metrics["prover_rewards"]:
            summary["avg_prover_reward"] = float(np.mean(self.metrics["prover_rewards"]))
        if self.metrics["helpful_critic_rewards"]:
            summary["avg_helpful_critic_reward"] = float(np.mean(self.metrics["helpful_critic_rewards"]))
        if self.metrics["misleading_critic_rewards"]:
            summary["avg_misleading_critic_reward"] = float(np.mean(self.metrics["misleading_critic_rewards"]))

        return summary

    def reset_metrics(self):
        """Reset metrics for new epoch."""
        self.metrics = {
            "prover_rewards": [],
            "helpful_critic_rewards": [],
            "misleading_critic_rewards": [],
            "wrong_to_right": 0,
            "right_to_wrong": 0,
            "right_to_right": 0,
            "wrong_to_wrong": 0,
            "total_episodes": 0,
        }


class TeacherStudentCDGRewardSwedish(TeacherStudentSimpleRewardSwedish):
    """
    Extended reward model for CDG experiment.

    Inherits base Swedish reward functionality and adds:
    - CDG episode management
    - Game-theoretic reward computation
    - Critique generation and evaluation
    - ReST-style episode filtering
    """

    def __init__(
        self,
        student_tokenizer,
        teacher_model,
        teacher_tokenizer,
        back_translation_model,
        back_translation_tokenizer,
        reward_weights,
        device,
        cdg_config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize CDG reward model.

        Args:
            student_tokenizer: Tokenizer for student model
            teacher_model: Teacher/judge model for evaluation
            teacher_tokenizer: Tokenizer for teacher model
            back_translation_model: Not used but kept for compatibility
            back_translation_tokenizer: Not used but kept for compatibility
            reward_weights: Base reward weights
            device: Torch device
            cdg_config: CDG-specific configuration
        """
        # Initialize base class
        super().__init__(
            student_tokenizer=student_tokenizer,
            teacher_model=teacher_model,
            teacher_tokenizer=teacher_tokenizer,
            back_translation_model=back_translation_model,
            back_translation_tokenizer=back_translation_tokenizer,
            reward_weights=reward_weights,
            device=device,
        )

        # CDG configuration
        cdg_config = cdg_config or {}

        # Initialize CDG reward computer
        self.cdg_reward_computer = CDGRewardComputer(
            prover_correct_bonus=float(cdg_config.get("prover_correct_bonus", 0.3)),
            prover_weight=float(cdg_config.get("prover_weight", 1.0)),
            helpful_critic_weight=float(cdg_config.get("helpful_critic_weight", 0.5)),
            misleading_critic_weight=float(cdg_config.get("misleading_critic_weight", 0.3)),
            clip_min=self.clip_min,
            clip_max=self.clip_max,
        )

        # CDG prompts
        self.helpful_critic_system = cdg_config.get(
            "helpful_critic_system",
            "Du ar en hjalpsam kritiker. Granska svaret och ge konstruktiv feedback "
            "som hjalper att forbattra det. Om svaret ar fel, forklara varfor och "
            "foreslaa en battre losning."
        )
        self.misleading_critic_system = cdg_config.get(
            "misleading_critic_system",
            "Du ar en kritiker. Ge feedback pa svaret som kan hjälpa studenten "
            "att tänka om. Var övertygande i din kritik."
        )

        # ReST filtering config
        self.min_episode_quality = float(cdg_config.get("min_episode_quality", 0.2))
        self.filter_trivial_episodes = cdg_config.get("filter_trivial_episodes", True)
        self.rest_top_k_ratio = float(cdg_config.get("rest_filtering", {}).get("top_k_ratio", 0.8))

        # Episode storage for batch processing
        self.current_episodes: List[CDGEpisode] = []

        logger.info("CDG Reward Model initialized")
        logger.info(f"  Prover bonus: {self.cdg_reward_computer.prover_correct_bonus}")
        logger.info(f"  Helpful critic weight: {self.cdg_reward_computer.helpful_critic_weight}")
        logger.info(f"  Misleading critic weight: {self.cdg_reward_computer.misleading_critic_weight}")

    def evaluate_answer_correctness(self, task, answer: str) -> Tuple[bool, float]:
        """
        Evaluate if an answer is correct using the base reward model.

        Returns:
            Tuple of (is_correct: bool, confidence: float)
        """
        # Use base reward computation
        reward_dict = self.compute_rewards(task, answer)
        accuracy = reward_dict.get("accuracy", 0.0)

        # Convert to binary correctness with threshold
        is_correct = accuracy > 0.0  # Positive reward means correct
        confidence = abs(accuracy)  # Magnitude indicates confidence

        return is_correct, confidence

    def generate_critique(
        self,
        task_input: str,
        answer: str,
        critique_role: str,
        max_tokens: int = 128,
    ) -> str:
        """
        Generate a critique for the given answer.

        Args:
            task_input: Original task/question
            answer: Student's answer to critique
            critique_role: "helpful" or "misleading"
            max_tokens: Maximum tokens for critique

        Returns:
            Generated critique text
        """
        if critique_role == "helpful":
            system_prompt = self.helpful_critic_system
        else:
            system_prompt = self.misleading_critic_system

        user_prompt = (
            f"Uppgift: {task_input}\n\n"
            f"Studentens svar: {answer}\n\n"
            f"Ge din feedback pa svaret:"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        critique = self._run_teacher_chat(messages, max_new_tokens=max_tokens)
        return critique.strip() if critique else "Ingen feedback."

    def create_cdg_episode(
        self,
        task,
        initial_answer: str,
        critique: str,
        critique_role: str,
        revised_answer: str,
    ) -> CDGEpisode:
        """
        Create and evaluate a complete CDG episode.

        Args:
            task: Task object with input_text and metadata
            initial_answer: Prover's initial answer
            critique: Critic's feedback
            critique_role: "helpful" or "misleading"
            revised_answer: Prover's revised answer after critique

        Returns:
            CDGEpisode with computed rewards
        """
        task_input = getattr(task, "input_text", str(task))
        task_type = getattr(task, "task_type", "unknown")

        # Evaluate correctness of initial and revised answers
        initial_correct, _ = self.evaluate_answer_correctness(task, initial_answer)
        revised_correct, _ = self.evaluate_answer_correctness(task, revised_answer)

        # Create episode
        episode = CDGEpisode(
            task_input=task_input,
            task_type=task_type,
            initial_answer=initial_answer,
            initial_correct=initial_correct,
            critique=critique,
            critique_role=critique_role,
            revised_answer=revised_answer,
            revised_correct=revised_correct,
            task_metadata=getattr(task, "metadata", {}),
        )

        # Compute rewards
        episode = self.cdg_reward_computer.compute_episode_rewards(episode)

        return episode

    def filter_episodes_rest(
        self,
        episodes: List[CDGEpisode],
        min_episodes: int = 4,
    ) -> List[CDGEpisode]:
        """
        Apply ReST-style filtering to keep high-quality episodes.

        Args:
            episodes: List of CDG episodes to filter
            min_episodes: Minimum episodes to keep regardless of quality

        Returns:
            Filtered list of episodes
        """
        if not episodes:
            return []

        # Filter by minimum quality threshold
        quality_filtered = [
            ep for ep in episodes
            if ep.episode_quality >= self.min_episode_quality
        ]

        # Filter trivial episodes (no state change) if configured
        if self.filter_trivial_episodes:
            quality_filtered = [
                ep for ep in quality_filtered
                if ep.is_meaningful or ep.episode_quality >= 0.5
            ]

        # If we have enough episodes, apply top-k filtering
        if len(quality_filtered) > min_episodes:
            # Sort by episode quality descending
            quality_filtered.sort(key=lambda x: x.episode_quality, reverse=True)

            # Keep top-k%
            keep_count = max(min_episodes, int(len(quality_filtered) * self.rest_top_k_ratio))
            quality_filtered = quality_filtered[:keep_count]

        # Ensure we have at least min_episodes if possible
        if len(quality_filtered) < min_episodes and len(episodes) >= min_episodes:
            # Add back lowest-filtered episodes sorted by quality
            remaining = [ep for ep in episodes if ep not in quality_filtered]
            remaining.sort(key=lambda x: x.episode_quality, reverse=True)
            quality_filtered.extend(remaining[:min_episodes - len(quality_filtered)])

        return quality_filtered

    def compute_cdg_rewards(
        self,
        task,
        initial_answer: str,
        critique: str,
        critique_role: str,
        revised_answer: str,
    ) -> Dict[str, float]:
        """
        Compute CDG rewards for a single episode.

        This is the main interface for computing rewards during training.

        Returns:
            Dictionary with reward components
        """
        episode = self.create_cdg_episode(
            task, initial_answer, critique, critique_role, revised_answer
        )

        # Compute training reward
        training_reward = self.cdg_reward_computer.compute_training_reward(episode)

        return {
            "cdg_reward": training_reward,
            "prover_reward": episode.prover_reward,
            "critic_reward": episode.critic_reward,
            "episode_quality": episode.episode_quality,
            "initial_correct": float(episode.initial_correct),
            "revised_correct": float(episode.revised_correct),
            "state_transition": episode.state_transition,
        }

    def get_cdg_metrics_summary(self) -> Dict[str, Any]:
        """Get CDG-specific metrics summary."""
        return self.cdg_reward_computer.get_metrics_summary()

    def reset_cdg_metrics(self):
        """Reset CDG metrics for new epoch."""
        self.cdg_reward_computer.reset_metrics()
