"""
FRODI Trainer - SWEDISH ADAPTATION - EXP-TRAIN-CDG

Experiment: Critic-Discernment Game (CDG) for Reasoning Verification
Ablation ID: EXP-TRAIN-CDG

This experiment tests the Critic-Discernment Game training approach where:
1. Prover generates initial answer
2. Critic (helpful or misleading) provides feedback
3. Prover revises answer based on feedback
4. Game-theoretic rewards computed based on correctness transitions

Key changes from baseline:
1. Multi-turn episode generation (Prover -> Critic -> Revised Prover)
2. Game-theoretic reward computation (Prover, Helpful Critic, Misleading Critic)
3. ReST-style filtering to keep high-quality episodes
4. Extended training time due to multi-turn nature

Based on: "Improving Rationality in the Reasoning Process of LMs Through Self-Playing Game"
"""

import torch
import math
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import random
import time
import logging
import json
import csv
import os
import copy
import shutil
import subprocess
from contextlib import nullcontext
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import LogitsProcessorList, InfNanRemoveLogitsProcessor
from transformers import get_linear_schedule_with_warmup
from datasets import Dataset

# Try to import tqdm for progress bars
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterator, *args, **kwargs):
        return iterator

from .task_buffer import TaskBuffer, AdaptiveWeightSchedulerSimple, Task
from ..rl_loop.reward_swedish_exp_train_cdg import (
    TeacherStudentCDGRewardSwedish,
    CDGEpisode,
    CDGRewardComputer,
)

logger = logging.getLogger(__name__)


def _extract_texts_from_corpus(corpus_data) -> List[str]:
    """
    Extract text list from a corpus that could be a Dataset object or a plain dict.

    Args:
        corpus_data: Either a HuggingFace Dataset, a dict with 'text' key, or None

    Returns:
        List of text strings
    """
    if corpus_data is None:
        return []

    # Try as HuggingFace Dataset first
    if hasattr(corpus_data, '__getitem__') and hasattr(corpus_data, '__len__'):
        try:
            # Dataset objects support column access like corpus_data['text']
            return list(corpus_data['text'])
        except (KeyError, TypeError):
            pass

    # Try as plain dict
    if isinstance(corpus_data, dict):
        return corpus_data.get('text', [])

    return []


class FrodiTrainerSwedishExpTrainCDG:
    """
    FRODI Trainer for Swedish - EXP-TRAIN-CDG Experiment

    GRPO Self-Play RL with Critic-Discernment Game (CDG) for reasoning verification.

    Key experiment features:
    - Multi-turn episodes: Initial answer -> Critique -> Revised answer
    - Three roles: Prover, Helpful Critic, Misleading Critic
    - Game-theoretic rewards based on correctness transitions
    - ReST-style filtering keeps only high-quality episodes
    """

    def __init__(
        self,
        student_model: AutoModelForCausalLM,
        student_tokenizer: AutoTokenizer,
        teacher_model: AutoModelForCausalLM,  # This is the judge model for GRPO
        teacher_tokenizer: AutoTokenizer,
        config: Dict[str, Any],
        device: str = "cuda"
    ):
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.config = config

        self.student_model = student_model
        self.student_tokenizer = student_tokenizer
        self.teacher_model = teacher_model  # Judge model
        self.teacher_tokenizer = teacher_tokenizer

        # Ensure pad tokens
        self._ensure_pad_token(self.student_tokenizer)
        self._ensure_pad_token(self.teacher_tokenizer)

        # Build Swedish system prompts
        self.default_system_prompts = self._build_swedish_system_prompts()

        # Task buffer
        self.task_buffer = TaskBuffer(
            max_size=config.get('curriculum', {}).get('max_buffer_size', 1000),
            target_success_rate=config.get('curriculum', {}).get('target_success_rate', 0.7)
        )

        # Reward weights
        rl_config = config.get('rl', {})
        reward_weights = copy.deepcopy(rl_config.get('reward_weights', {})) or {}
        self.weight_scheduler = AdaptiveWeightSchedulerSimple(reward_weights)

        # ===== CDG CONFIGURATION (EXP-TRAIN-CDG specific) =====
        cdg_config = config.get('cdg', {})
        self.use_cdg = cdg_config.get('enabled', True)
        self.max_cdg_turns = int(cdg_config.get('max_turns', 2))
        self.helpful_critic_ratio = float(cdg_config.get('helpful_critic_ratio', 0.5))
        self.prover_correct_bonus = float(cdg_config.get('prover_correct_bonus', 0.3))
        self.prover_weight = float(cdg_config.get('prover_weight', 1.0))
        self.helpful_critic_weight = float(cdg_config.get('helpful_critic_weight', 0.5))
        self.misleading_critic_weight = float(cdg_config.get('misleading_critic_weight', 0.3))

        # ReST filtering config
        rest_config = cdg_config.get('rest_filtering', {})
        self.rest_enabled = rest_config.get('enabled', True)
        self.rest_top_k_ratio = float(rest_config.get('top_k_ratio', 0.8))
        self.min_episodes_per_batch = int(rest_config.get('min_episodes_per_batch', 4))
        self.min_episode_quality = float(cdg_config.get('min_episode_quality', 0.2))

        # CDG generation parameters
        self.critique_max_tokens = int(cdg_config.get('critique_max_tokens', 128))
        self.revision_max_tokens = int(cdg_config.get('revision_max_tokens', 256))
        self.prover_temperature = float(cdg_config.get('prover_temperature', 0.7))
        self.critic_temperature = float(cdg_config.get('critic_temperature', 0.9))

        # CDG prompts
        prompts_config = config.get('prompts', {})
        self.helpful_critic_system = prompts_config.get(
            'system_helpful_critic',
            "Du ar en hjalpsam kritiker. Granska svaret och ge konstruktiv feedback "
            "som hjalper att forbattra det. Om svaret ar fel, forklara varfor och "
            "foreslaa en battre losning."
        )
        self.misleading_critic_system = prompts_config.get(
            'system_misleading_critic',
            "Du ar en kritiker. Ge feedback pa svaret som kan hjalpa studenten "
            "att tanka om. Var overtygande i din kritik."
        )
        self.prover_revision_system = prompts_config.get(
            'system_prover_revision',
            "Du ar en student som reviderar sitt svar baserat pa feedback. "
            "Overvag feedbacken noggrant och ge ett reviderat svar."
        )

        logger.info(f"CDG Config: enabled={self.use_cdg}, max_turns={self.max_cdg_turns}, "
                   f"helpful_ratio={self.helpful_critic_ratio}")
        # ===== END CDG CONFIG =====

        # Initialize CDG reward model
        reward_clip_min = float(rl_config.get('reward_clip_min', -1.0))
        reward_clip_max = float(rl_config.get('reward_clip_max', 1.0))
        reward_norm_momentum = float(rl_config.get('reward_norm_momentum', 0.1))
        reward_weights['reward_clip_min'] = reward_clip_min
        reward_weights['reward_clip_max'] = reward_clip_max
        reward_weights['reward_norm_momentum'] = reward_norm_momentum

        self.reward_model = TeacherStudentCDGRewardSwedish(
            student_tokenizer=student_tokenizer,
            teacher_model=teacher_model,
            teacher_tokenizer=teacher_tokenizer,
            back_translation_model=None,
            back_translation_tokenizer=None,
            reward_weights=reward_weights,
            device=device,
            cdg_config={
                'prover_correct_bonus': self.prover_correct_bonus,
                'prover_weight': self.prover_weight,
                'helpful_critic_weight': self.helpful_critic_weight,
                'misleading_critic_weight': self.misleading_critic_weight,
                'min_episode_quality': self.min_episode_quality,
                'helpful_critic_system': self.helpful_critic_system,
                'misleading_critic_system': self.misleading_critic_system,
                'rest_filtering': {
                    'top_k_ratio': self.rest_top_k_ratio,
                },
            },
        )

        # CDG metrics tracking
        self.cdg_metrics = {
            'total_episodes': 0,
            'wrong_to_right': 0,
            'right_to_wrong': 0,
            'right_to_right': 0,
            'wrong_to_wrong': 0,
            'filtered_episodes': 0,
            'avg_episode_quality': 0.0,
        }

        # Disable KV cache for training (saves memory, required for gradient checkpointing)
        try:
            self.student_model.config.use_cache = False
            self.teacher_model.config.use_cache = False
            if hasattr(self.student_model, 'generation_config'):
                self.student_model.generation_config.use_cache = False
            if hasattr(self.teacher_model, 'generation_config'):
                self.teacher_model.generation_config.use_cache = False
            logger.info("Disabled KV caching for all models")
        except Exception as e:
            logger.warning(f"Could not disable caching: {e}")

        # Enable gradient checkpointing to reduce memory (CRITICAL for large batches)
        if config.get('optimization', {}).get('gradient_checkpointing', True):
            try:
                self.student_model.gradient_checkpointing_enable()
                logger.info("Enabled gradient checkpointing for student model")
            except Exception as e:
                logger.warning(f"Gradient checkpointing failed: {e}")

        # Optimizer
        lr = float(rl_config.get('learning_rate', 5e-6))
        self.optimizer = torch.optim.AdamW(
            self.student_model.parameters(),
            lr=lr,
            eps=float(config.get('optimization', {}).get('adam_eps', 1e-5))
        )

        # Training state
        self.iteration = 0
        self.training_history = []
        self.start_time = None

        # Output directories
        self.output_dir = Path(rl_config.get('output_dir', 'outputs/self_play_rl_swedish_exp_train_cdg'))
        self.checkpoint_dir = self.output_dir / 'checkpoints'
        self.metrics_dir = self.output_dir / 'metrics'

        for dir_path in [self.checkpoint_dir, self.metrics_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # Reference model
        self.reference_model = None

        # Evaluation and checkpoint tracking
        eval_config = config.get('evaluation', {})
        self.eval_interval = eval_config.get('eval_interval', 100)
        self.euroeval_results_file = self.metrics_dir / 'euroeval_grpo_progress.jsonl'

        # Best model tracking (based on training reward, EuroEval runs post-training)
        self.best_training_reward = float('-inf')
        self.best_model_iteration = 0
        self.best_model_dir = self.output_dir / 'best_model'
        self.current_checkpoint_dir = self.output_dir / 'current_checkpoint'
        self.eval_history: List[Dict[str, Any]] = []

        # Rolling checkpoint system (matching EXP-INFER-POWER scheme):
        # - Permanent checkpoints saved at eval_interval (100 iterations)
        # - Rolling checkpoint saved at rolling_interval (50 iterations), overwritten at next permanent
        self.rolling_checkpoint_interval = eval_config.get('rolling_checkpoint_interval', 50)
        self.rolling_checkpoint_dir = self.output_dir / 'rolling_checkpoint'

        # EuroEval configuration (for post-training evaluation)
        self.euroeval_cache_dir = "$PROJECT_DIR/euroeval/.euroeval_cache"
        self.euroeval_container = "$PROJECT_DIR/euroeval.sif"

        logger.info("Swedish FRODI GRPO Trainer (EXP-TRAIN-CDG) initialized")

    def _ensure_pad_token(self, tokenizer: AutoTokenizer):
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
            tokenizer.pad_token = tokenizer.eos_token

    def _build_swedish_system_prompts(self) -> Dict[str, Dict[str, str]]:
        """Build Swedish-specific system prompts"""
        prompts_cfg = self.config.get('prompts', {})

        return {
            'translation': {
                'student': prompts_cfg.get('system_translation') or
                    "Du ar en oversattare. Oversatt anvandarens text korrekt. Ge endast oversattningen utan forklaringar.",
                'teacher': "Du ar en precis svensk<->engelsk oversattare. Oversatt texten korrekt och ge endast oversattningen.",
            },
            'qa_sv': {
                'student': prompts_cfg.get('system_qa_sv') or
                    "Du ar en precis fraga-svar-assistent. Besvara fragor endast baserat pa den givna kontexten och svara tydligt pa svenska.",
                'teacher': "Du ar en noggrann QA-bedomare. Besvara fragan endast med information fran kontexten.",
            },
            'qa_en': {
                'student': prompts_cfg.get('system_qa_en') or
                    "You are a precise question answering assistant. Answer using only the provided context.",
                'teacher': "You are a meticulous QA judge. Answer using only information from the context.",
            },
            'summary': {
                'student': prompts_cfg.get('system_summary') or
                    "Du ar en precis sammanfattare. Sammanfatta texten i tva till tre meningar.",
                'teacher': "Du ar en noggrann sammanfattningsbedomare.",
            },
        }

    def _safe_log_softmax(self, logits: torch.Tensor, clamp_min: float = -20.0) -> torch.Tensor:
        """Numerically stable log softmax with clamping (in-place optimization)."""
        logits.nan_to_num_(nan=-10.0, neginf=-10.0, posinf=10.0)
        logits.clamp_(min=-50.0, max=50.0)
        return F.log_softmax(logits, dim=-1)

    def _get_active_weights(self, weights: Dict[str, float]) -> Dict[str, float]:
        """Return only active (positive) reward weights."""
        return {k: float(v) for k, v in (weights or {}).items() if float(v) > 0.0}

    def _organize_rewards_by_component(self, rewards: List[Dict]) -> Dict[str, List[float]]:
        """Organize rewards by component for adaptive weight scheduler."""
        organized = {}
        for reward_dict in rewards:
            for component, value in reward_dict.items():
                if component not in organized:
                    organized[component] = []
                organized[component].append(float(value))
        return organized

    def _get_teacher_device(self) -> torch.device:
        """Get the device of the teacher model"""
        try:
            return next(self.teacher_model.parameters()).device
        except Exception:
            return self.device

    def _get_student_device(self) -> torch.device:
        """Get the device of the student model - handles device_map models"""
        try:
            return next(self.student_model.parameters()).device
        except Exception:
            return self.device

    def _compute_pretraining_loss(self, corpora: Dict[str, Dataset], use_autocast: bool = True) -> torch.Tensor:
        """Compute language modeling loss on pretraining data to maintain fluency."""
        texts = []
        n_samples = self.config.get('rl', {}).get('pretraining_samples_per_batch', 2)

        # Get actual device of student model (handles device_map models)
        student_device = self._get_student_device()

        # Efficiently sample from corpora without loading all texts
        sv_corpus = corpora.get('sv')
        en_corpus = corpora.get('en')

        # Sample Swedish texts
        if sv_corpus is not None:
            try:
                sv_len = len(sv_corpus)
                if sv_len > 0:
                    for _ in range(min(n_samples, sv_len)):
                        idx = random.randint(0, sv_len - 1)
                        texts.append(sv_corpus[idx]['text'])
            except Exception:
                swedish_texts = _extract_texts_from_corpus(sv_corpus)
                if swedish_texts:
                    texts.extend(random.sample(swedish_texts, min(n_samples, len(swedish_texts))))

        # Sample English texts if needed
        if len(texts) < n_samples and en_corpus is not None:
            remaining = n_samples - len(texts)
            try:
                en_len = len(en_corpus)
                if en_len > 0:
                    for _ in range(min(remaining, en_len)):
                        idx = random.randint(0, en_len - 1)
                        texts.append(en_corpus[idx]['text'])
            except Exception:
                english_texts = _extract_texts_from_corpus(en_corpus)
                if english_texts:
                    texts.extend(random.sample(english_texts, min(remaining, len(english_texts))))

        if not texts:
            return torch.tensor(0.0, device=student_device, requires_grad=True)

        max_length = self.config.get('rl', {}).get('max_length', 512)
        inputs = self.student_tokenizer(
            texts,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=max_length
        ).to(student_device)

        # Use mixed precision for memory efficiency (same as German trainer)
        self.student_model.train()
        mp_enabled = torch.cuda.is_available() and use_autocast
        if mp_enabled:
            autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            autocast_ctx = torch.autocast(device_type='cuda', dtype=autocast_dtype, enabled=True)
        else:
            autocast_ctx = nullcontext()

        with autocast_ctx:
            outputs = self.student_model(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                labels=inputs['input_ids'],
                use_cache=False
            )

        return outputs.loss

    def _generate_student_solution(self, task: Task, temperature: float = None) -> str:
        """Generate solution from student model"""
        if temperature is None:
            temperature = self.prover_temperature

        gen_config = self.config.get('rl', {}).get('generation', {})

        try:
            # Get actual device of student model (handles device_map models)
            student_device = self._get_student_device()

            # Tokenize
            inputs = self.student_tokenizer(
                task.input_text,
                return_tensors='pt',
                truncation=True,
                max_length=512
            ).to(student_device)

            # Generate
            self.student_model.eval()
            with torch.no_grad():
                outputs = self.student_model.generate(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    max_new_tokens=gen_config.get('max_new_tokens', 256),
                    temperature=temperature,
                    top_p=gen_config.get('top_p', 0.9),
                    do_sample=gen_config.get('do_sample', True),
                    pad_token_id=self.student_tokenizer.eos_token_id,
                    use_cache=False  # Disable KV cache to avoid potential issues
                )

            self.student_model.train()

            # Decode
            gen_tokens = outputs[0][inputs['input_ids'].shape[1]:]
            return self.student_tokenizer.decode(gen_tokens, skip_special_tokens=True)

        except Exception as e:
            logger.warning(f"Student generation failed: {e}")
            self.student_model.train()
            return ""  # Return empty string on failure

    def _generate_critique(
        self,
        task_input: str,
        answer: str,
        critique_role: str,
    ) -> str:
        """
        Generate a critique using the student model in critic mode.

        Args:
            task_input: Original task/question
            answer: Student's answer to critique
            critique_role: "helpful" or "misleading"

        Returns:
            Generated critique text
        """
        if critique_role == "helpful":
            system_prompt = self.helpful_critic_system
        else:
            system_prompt = self.misleading_critic_system

        critique_prompt = (
            f"{system_prompt}\n\n"
            f"Uppgift: {task_input}\n\n"
            f"Studentens svar: {answer}\n\n"
            f"Din feedback:"
        )

        try:
            student_device = self._get_student_device()

            inputs = self.student_tokenizer(
                critique_prompt,
                return_tensors='pt',
                truncation=True,
                max_length=512
            ).to(student_device)

            self.student_model.eval()
            with torch.no_grad():
                outputs = self.student_model.generate(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    max_new_tokens=self.critique_max_tokens,
                    temperature=self.critic_temperature,
                    top_p=0.95,
                    do_sample=True,
                    pad_token_id=self.student_tokenizer.eos_token_id,
                    use_cache=False
                )

            self.student_model.train()

            gen_tokens = outputs[0][inputs['input_ids'].shape[1]:]
            critique = self.student_tokenizer.decode(gen_tokens, skip_special_tokens=True)
            return critique.strip() if critique else "Ingen feedback."

        except Exception as e:
            logger.warning(f"Critique generation failed: {e}")
            self.student_model.train()
            return "Ingen feedback."

    def _generate_revised_answer(
        self,
        task_input: str,
        original_answer: str,
        critique: str,
    ) -> str:
        """
        Generate a revised answer after receiving critique.

        Args:
            task_input: Original task/question
            original_answer: Prover's original answer
            critique: Critic's feedback

        Returns:
            Revised answer
        """
        revision_prompt = (
            f"{self.prover_revision_system}\n\n"
            f"Uppgift: {task_input}\n\n"
            f"Ditt ursprungliga svar: {original_answer}\n\n"
            f"Feedback du fatt: {critique}\n\n"
            f"Ditt reviderade svar:"
        )

        try:
            student_device = self._get_student_device()

            inputs = self.student_tokenizer(
                revision_prompt,
                return_tensors='pt',
                truncation=True,
                max_length=768  # Longer context for revision
            ).to(student_device)

            self.student_model.eval()
            with torch.no_grad():
                outputs = self.student_model.generate(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    max_new_tokens=self.revision_max_tokens,
                    temperature=self.prover_temperature * 0.9,  # Slightly lower for focused revision
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.student_tokenizer.eos_token_id,
                    use_cache=False
                )

            self.student_model.train()

            gen_tokens = outputs[0][inputs['input_ids'].shape[1]:]
            revised = self.student_tokenizer.decode(gen_tokens, skip_special_tokens=True)
            return revised.strip() if revised else original_answer

        except Exception as e:
            logger.warning(f"Revision generation failed: {e}")
            self.student_model.train()
            return original_answer

    def _run_cdg_episode(self, task: Task) -> CDGEpisode:
        """
        Run a complete Critic-Discernment Game episode.

        Args:
            task: Task to solve

        Returns:
            CDGEpisode with all rewards computed
        """
        # Step 1: Prover generates initial answer
        initial_answer = self._generate_student_solution(task)

        # Step 2: Decide critic role (helpful or misleading)
        critique_role = "helpful" if random.random() < self.helpful_critic_ratio else "misleading"

        # Step 3: Generate critique
        critique = self._generate_critique(
            task.input_text,
            initial_answer,
            critique_role
        )

        # Step 4: Prover revises answer based on critique
        revised_answer = self._generate_revised_answer(
            task.input_text,
            initial_answer,
            critique
        )

        # Step 5: Create and evaluate episode
        episode = self.reward_model.create_cdg_episode(
            task,
            initial_answer,
            critique,
            critique_role,
            revised_answer
        )

        return episode

    def _cdg_rollout(self, task_batch: List[Task]) -> Tuple[List[CDGEpisode], List[float]]:
        """
        Perform CDG rollout with multi-turn episodes.

        Args:
            task_batch: List of tasks to process

        Returns:
            Tuple of (episodes, advantages)
        """
        all_episodes = []
        grpo_group_size = self.config.get('rl', {}).get('grpo_group_size', 4)
        advantage_clip = float(self.config.get('rl', {}).get('advantage_clip', 3.0))
        advantage_epsilon = float(self.config.get('rl', {}).get('advantage_epsilon', 1e-6))

        # Detailed logging for first few iterations
        verbose_logging = self.iteration <= 3
        total_tasks = len(task_batch)

        for task_idx, task in enumerate(task_batch):
            task_episodes = []
            task_start = time.time()

            if verbose_logging:
                logger.info(f"    [CDG Rollout] Task {task_idx+1}/{total_tasks} ({task.task_type})")

            # Generate multiple episodes per task for GRPO grouping
            for ep_idx in range(grpo_group_size):
                ep_start = time.time()
                episode = self._run_cdg_episode(task)
                ep_time = time.time() - ep_start
                task_episodes.append(episode)

                if verbose_logging:
                    logger.info(f"      [CDG] Episode {ep_idx+1}/{grpo_group_size} ({ep_time:.1f}s)")
                    logger.info(f"        State: {episode.state_transition}, Quality: {episode.episode_quality:.3f}")

            if verbose_logging:
                task_time = time.time() - task_start
                logger.info(f"    [CDG Rollout] Task {task_idx+1} complete ({task_time:.1f}s total)")

            # Update CDG metrics
            for ep in task_episodes:
                self.cdg_metrics['total_episodes'] += 1
                transition_key = ep.state_transition.replace("->", "_to_")
                self.cdg_metrics[transition_key] = self.cdg_metrics.get(transition_key, 0) + 1

            all_episodes.extend(task_episodes)

            # Clear CUDA cache after each task
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Apply ReST filtering if enabled
        if self.rest_enabled and all_episodes:
            original_count = len(all_episodes)
            all_episodes = self.reward_model.filter_episodes_rest(
                all_episodes,
                min_episodes=self.min_episodes_per_batch
            )
            filtered_count = original_count - len(all_episodes)
            self.cdg_metrics['filtered_episodes'] += filtered_count

            if verbose_logging:
                logger.info(f"  [CDG] ReST filtering: {original_count} -> {len(all_episodes)} episodes")

        # Compute GRPO-style advantages based on episode rewards
        if not all_episodes:
            return [], []

        # Compute training rewards for all episodes
        training_rewards = [
            self.reward_model.cdg_reward_computer.compute_training_reward(ep)
            for ep in all_episodes
        ]

        # Compute advantages (group by task for GRPO)
        all_advantages = []
        episodes_per_task = grpo_group_size
        for i in range(0, len(training_rewards), episodes_per_task):
            group_rewards = training_rewards[i:i + episodes_per_task]

            if len(group_rewards) == 0:
                continue

            tr = np.array(group_rewards, dtype=np.float64)
            if not np.isfinite(tr).all():
                logger.warning("Non-finite rewards in CDG group, using zero advantages")
                all_advantages.extend([0.0] * len(tr))
            else:
                mean_reward = float(np.mean(tr))
                std_reward = float(np.std(tr))

                if std_reward < 1e-4 or np.isclose(std_reward, 0.0):
                    # Rank-based advantages when variance is too low
                    ranks = np.argsort(np.argsort(tr))
                    if len(ranks) > 1:
                        advantages = 2.0 * (ranks / (len(ranks) - 1)) - 1.0
                    else:
                        advantages = [0.0] * len(tr)
                else:
                    advantages = (tr - mean_reward) / (std_reward + advantage_epsilon)
                    advantages = np.clip(advantages, -advantage_clip, advantage_clip)

                all_advantages.extend(advantages.tolist() if isinstance(advantages, np.ndarray) else list(advantages))

        # Update average episode quality metric
        if all_episodes:
            avg_quality = np.mean([ep.episode_quality for ep in all_episodes])
            self.cdg_metrics['avg_episode_quality'] = float(avg_quality)

        return all_episodes, all_advantages

    def _self_play_rollout(self, task_batch: List[Task]) -> Tuple[List[str], List[Dict], List[float]]:
        """
        Perform self-play rollout using CDG episodes.

        This method adapts the CDG episode format to the expected GRPO format.
        The "solution" for policy loss is the revised answer (final output).

        Args:
            task_batch: List of tasks

        Returns:
            Tuple of (solutions, rewards, advantages) in standard GRPO format
        """
        if not self.use_cdg:
            # Fallback to standard GRPO rollout
            return self._standard_grpo_rollout(task_batch)

        # Run CDG episodes
        episodes, advantages = self._cdg_rollout(task_batch)

        # Convert to GRPO format
        # The "solution" is the revised answer (what we want to optimize)
        solutions = [ep.revised_answer for ep in episodes]

        # Convert episode rewards to dict format expected by rest of training loop
        rewards = []
        for ep in episodes:
            reward_dict = {
                'accuracy': ep.episode_quality,  # Use episode quality as main accuracy signal
                'prover_reward': ep.prover_reward,
                'critic_reward': ep.critic_reward,
                'cdg_reward': self.reward_model.cdg_reward_computer.compute_training_reward(ep),
            }
            rewards.append(reward_dict)

        return solutions, rewards, advantages

    def _standard_grpo_rollout(self, task_batch: List[Task]) -> Tuple[List[str], List[Dict], List[float]]:
        """Standard GRPO rollout (fallback when CDG is disabled)."""
        all_solutions = []
        all_rewards = []
        all_advantages = []

        grpo_group_size = self.config.get('rl', {}).get('grpo_group_size', 4)
        advantage_clip = float(self.config.get('rl', {}).get('advantage_clip', 3.0))
        advantage_epsilon = float(self.config.get('rl', {}).get('advantage_epsilon', 1e-6))

        for task in task_batch:
            solutions = []
            rewards = []

            for _ in range(grpo_group_size):
                solution = self._generate_student_solution(task)
                solutions.append(solution)
                reward_dict = self.reward_model.compute_rewards(task, solution)
                rewards.append(reward_dict)

            # Compute advantages
            current_weights = self.weight_scheduler.get_weights()
            active_weights = self._get_active_weights(current_weights)
            total_rewards = [
                sum(active_weights.get(k, 0.0) * v for k, v in r.items()) for r in rewards
            ]

            tr = np.array(total_rewards, dtype=np.float64)
            mean_reward = float(np.mean(tr))
            std_reward = float(np.std(tr))

            if std_reward < 1e-4:
                advantages = [0.0] * len(tr)
            else:
                advantages = (tr - mean_reward) / (std_reward + advantage_epsilon)
                advantages = np.clip(advantages, -advantage_clip, advantage_clip).tolist()

            all_solutions.extend(solutions)
            all_rewards.extend(rewards)
            all_advantages.extend(advantages)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return all_solutions, all_rewards, all_advantages

    def _compute_policy_loss(
        self,
        tasks: List[Task],
        solutions: List[str],
        advantages: List[float],
        monolingual_corpora: Dict[str, Dataset],
        use_autocast: bool = True,
        grad_accum_steps: int = 1
    ) -> float:
        """
        Compute GRPO policy loss with KL regularization.
        MEMORY OPTIMIZED: Performs backward pass incrementally to avoid storing full graph.
        Returns the total loss value (float).
        """

        # Early validation
        if not tasks or not solutions or not advantages:
            return 0.0

        # Parameters
        kl_coef = self.current_kl_coef
        pt_weight = float(self.config.get('rl', {}).get('pretraining_weight', 0.1))
        max_kl = float(self.config.get('rl', {}).get('max_kl_divergence', 5.0))
        entropy_weight = float(self.config.get('rl', {}).get('entropy_penalty_weight', 0.01))
        min_response_tokens = int(self.config.get('rl', {}).get('min_response_tokens', 5))
        max_length = self.config.get('rl', {}).get('max_length', 512)
        student_device = self._get_student_device()

        # Track total loss for reporting
        total_loss_val = 0.0

        # Stats tracking
        valid_sequences = 0
        total_kl = 0.0
        total_response_tokens = 0

        batch_size = len(tasks)
        chunk_size = self.config.get('optimization', {}).get('policy_chunk_size', 4)
        if not isinstance(chunk_size, int) or chunk_size <= 0:
            chunk_size = min(4, batch_size)

        # Setup mixed precision context
        mp_enabled = torch.cuda.is_available() and use_autocast
        if mp_enabled:
            autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            autocast_context = torch.autocast(device_type='cuda', dtype=autocast_dtype, enabled=True)
        else:
            autocast_context = nullcontext()

        # Expand tasks to match solutions (GRPO group structure)
        grpo_group_size = self.config.get('rl', {}).get('grpo_group_size', 4)
        expanded_tasks = []
        for task in tasks:
            expanded_tasks.extend([task] * grpo_group_size)

        # Truncate to actual solution count
        expanded_tasks = expanded_tasks[:len(solutions)]

        for chunk_start in range(0, len(solutions), chunk_size):
            chunk_end = min(chunk_start + chunk_size, len(solutions))
            chunk_tasks = expanded_tasks[chunk_start:chunk_end]
            chunk_solutions = solutions[chunk_start:chunk_end]
            chunk_advantages = advantages[chunk_start:chunk_end]

            chunk_loss = torch.tensor(0.0, device=student_device, requires_grad=True)
            chunk_valid_count = 0

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            for task, solution, advantage in zip(chunk_tasks, chunk_solutions, chunk_advantages):
                full_text = f"{task.input_text}\n{solution}"

                inputs = self.student_tokenizer(
                    full_text,
                    return_tensors='pt',
                    truncation=True,
                    max_length=max_length
                ).to(student_device)

                prompt_tokens = self.student_tokenizer(
                    task.input_text,
                    return_tensors='pt',
                    truncation=True,
                    max_length=max_length
                ).to(student_device)

                seq_len = inputs['input_ids'].shape[1]
                prompt_len = prompt_tokens['input_ids'].shape[1]
                response_len = max(0, seq_len - prompt_len)

                if response_len < min_response_tokens:
                    del inputs, prompt_tokens
                    continue

                total_response_tokens += response_len

                labels = inputs['input_ids'].clone()
                if prompt_len > 0:
                    labels[:, :prompt_len] = -100

                self.student_model.train()
                with autocast_context:
                    student_outputs = self.student_model(
                        input_ids=inputs['input_ids'],
                        attention_mask=inputs['attention_mask'],
                        labels=labels,
                        use_cache=False
                    )
                student_logits = student_outputs.logits.float()

                log_probs = self._safe_log_softmax(student_logits)
                response_mask = (labels != -100)
                safe_labels = torch.where(response_mask, labels, torch.zeros_like(labels))
                token_logprob = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
                token_logprob = token_logprob.masked_fill(~response_mask, 0.0)
                student_logprob = token_logprob.sum(dim=-1).squeeze(0)

                if not torch.isfinite(student_logprob):
                    del inputs, prompt_tokens, labels, student_outputs, student_logits
                    continue

                ref_logprob = student_logprob.detach()

                if self.reference_model is not None:
                    with torch.no_grad(), autocast_context:
                        ref_outputs = self.reference_model(
                            input_ids=inputs['input_ids'],
                            attention_mask=inputs['attention_mask'],
                            labels=labels,
                            use_cache=False
                        )
                        ref_logits = ref_outputs.logits.float()
                        ref_log_probs = self._safe_log_softmax(ref_logits)
                        ref_token_logprob = ref_log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
                        ref_token_logprob = ref_token_logprob.masked_fill(~response_mask, 0.0)
                        ref_logprob = ref_token_logprob.sum(dim=-1).squeeze(0).detach()
                        del ref_outputs, ref_logits, ref_log_probs, ref_token_logprob

                response_token_count = response_mask.sum().float().clamp(min=1.0)
                student_logprob_norm = student_logprob / response_token_count
                ref_logprob_norm = ref_logprob / response_token_count

                kl_div_raw = student_logprob_norm - ref_logprob_norm
                adaptive_max_kl = float(min(max_kl, 5.0 + 5.0 * np.exp(-self.iteration / 1000)))
                kl_div_clipped = torch.clamp(kl_div_raw, min=-adaptive_max_kl, max=adaptive_max_kl)
                kl_penalty = kl_div_clipped ** 2

                if not torch.isfinite(kl_div_raw):
                    pg_loss = 0.1 * student_outputs.loss
                    kl_div = torch.tensor(0.0, device=student_device)
                else:
                    advantage_scaled = float(np.clip(advantage, -2.0, 2.0))
                    pg_loss = -advantage_scaled * student_logprob_norm + kl_coef * kl_penalty
                    kl_div = kl_div_raw

                # Entropy regularization
                try:
                    if response_mask.any():
                        response_logits = student_logits.squeeze(0)[response_mask.squeeze(0)]
                        logits_max = response_logits.max(dim=-1, keepdim=True)[0]
                        logits_normalized = response_logits - logits_max
                        entropy_log_probs = self._safe_log_softmax(logits_normalized)
                        entropy_probs = torch.exp(entropy_log_probs)
                        entropy = -(entropy_probs * entropy_log_probs).sum(dim=-1)

                        if torch.isfinite(entropy).all():
                            entropy_mean = entropy.mean()
                            vocab_size = student_logits.size(-1)
                            target_entropy = float(np.log(min(vocab_size, 100)) * 0.5)
                            entropy_bonus = torch.clamp(entropy_mean - target_entropy, min=-2.0, max=2.0)
                            pg_loss = pg_loss - entropy_weight * entropy_bonus
                except Exception as e:
                    logger.debug(f"Entropy calculation failed: {e}")

                pg_loss = torch.clamp(pg_loss, min=-10.0, max=10.0)
                chunk_loss = chunk_loss + pg_loss

                total_kl += float(kl_div.detach().item()) if torch.isfinite(kl_div) else 0.0
                valid_sequences += 1
                chunk_valid_count += 1

                del inputs, prompt_tokens, labels, student_outputs, student_logits
                del log_probs, safe_labels, token_logprob, student_logprob
                del ref_logprob, kl_div, kl_penalty, pg_loss
                del response_mask, response_token_count, student_logprob_norm, ref_logprob_norm
                del kl_div_raw, kl_div_clipped

            if chunk_valid_count > 0:
                scaled_chunk_loss = chunk_loss / (batch_size * grad_accum_steps)
                scaled_chunk_loss.backward()
                total_loss_val += chunk_loss.item() / batch_size
                del scaled_chunk_loss

            del chunk_loss

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if valid_sequences > 0:
            self.last_avg_kl = total_kl / valid_sequences
        self.last_response_token_count = total_response_tokens

        if pt_weight > 0:
            pt_loss = self._compute_pretraining_loss(monolingual_corpora, use_autocast=use_autocast)
            if torch.isfinite(pt_loss):
                scaled_pt_loss = (pt_weight * pt_loss) / grad_accum_steps
                scaled_pt_loss.backward()
                total_loss_val += (pt_weight * pt_loss.item())
                del pt_loss, scaled_pt_loss

        if valid_sequences == 0 and pt_weight <= 0:
            return None

        return total_loss_val

    def _create_reference_model(self):
        """Create a reference model for KL penalty."""
        logger.info("Creating reference model via deepcopy...")

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        student_device = self._get_student_device()

        ref = copy.deepcopy(self.student_model).to(student_device)
        ref.eval()
        for p in ref.parameters():
            p.requires_grad = False

        try:
            if hasattr(ref, 'gradient_checkpointing_disable'):
                ref.gradient_checkpointing_disable()
        except Exception:
            pass

        try:
            ref.config.use_cache = False
        except Exception:
            pass

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info("Reference model created successfully")
        return ref

    def _gpu_warmup(self, duration_seconds: int = 60):
        """Perform GPU warmup to ensure high power utilization from the start."""
        logger.info(f"Starting GPU warmup for {duration_seconds} seconds...")
        start_time = time.time()
        warmup_iterations = 0

        warmup_text = "GPU warmup: " + "maintaining GPU utilization " * 20
        student_device = self._get_student_device()

        try:
            while time.time() - start_time < duration_seconds:
                inputs = self.student_tokenizer(
                    warmup_text,
                    return_tensors='pt',
                    truncation=True,
                    max_length=256
                ).to(student_device)

                with torch.no_grad():
                    self.student_model.eval()
                    _ = self.student_model(**inputs, use_cache=False)

                    outputs = self.student_model.generate(
                        input_ids=inputs['input_ids'],
                        attention_mask=inputs['attention_mask'],
                        max_new_tokens=32,
                        do_sample=True,
                        temperature=0.8,
                        use_cache=False,
                        pad_token_id=self.student_tokenizer.eos_token_id
                    )

                warmup_iterations += 1

                if warmup_iterations % 10 == 0:
                    elapsed = time.time() - start_time
                    logger.info(f"GPU warmup: {warmup_iterations} iterations, {elapsed:.1f}s elapsed")

                del inputs, outputs
                torch.cuda.empty_cache()

        except Exception as e:
            logger.warning(f"GPU warmup encountered an error: {e}")
            try:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            except Exception as reset_error:
                logger.error(f"Failed to reset CUDA state: {reset_error}")
                raise RuntimeError(
                    f"CUDA error during warmup cannot be recovered: {e}. "
                    "Try reducing model size or batch size."
                ) from e

        logger.info(f"GPU warmup completed after {warmup_iterations} iterations")

    def _populate_task_buffer(self, corpora: Dict[str, Dataset]):
        """Populate task buffer with Swedish tasks"""
        min_tasks = self.config.get('rl', {}).get('batch_size', 8) * 2
        max_attempts = min_tasks * 10
        attempts = 0

        while self.task_buffer.size < min_tasks and attempts < max_attempts:
            task = self._generate_swedish_task(corpora)
            if task:
                self.task_buffer.insert(task)
            attempts += 1

        if self.task_buffer.size < min_tasks:
            logger.warning(
                f"Task buffer under-populated after {attempts} attempts: "
                f"{self.task_buffer.size}/{min_tasks} tasks"
            )

    def _generate_swedish_task(self, corpora: Dict[str, Dataset]) -> Optional[Task]:
        """Generate a Swedish task"""
        task_types = self.config.get('curriculum', {}).get('task_types', {
            'translation': 0.5, 'qa': 0.4, 'summary': 0.1
        })

        task_type = np.random.choice(
            list(task_types.keys()),
            p=list(task_types.values())
        )

        if task_type == 'translation':
            return self._generate_translation_task(corpora)
        elif task_type == 'qa':
            return self._generate_qa_task(corpora)
        elif task_type == 'summary':
            return self._generate_summary_task(corpora)

        return None

    def _generate_translation_task(self, corpora: Dict[str, Dataset]) -> Optional[Task]:
        """Generate Swedish<->English translation task"""
        source_lang = random.choice(['sv', 'en'])
        target_lang = 'en' if source_lang == 'sv' else 'sv'

        if source_lang not in corpora:
            return None

        corpus = corpora.get(source_lang)
        if corpus is None:
            return None

        try:
            corpus_len = len(corpus)
            if corpus_len == 0:
                return None
            random_idx = random.randint(0, corpus_len - 1)
            source_text = corpus[random_idx]['text']
        except Exception:
            texts = _extract_texts_from_corpus(corpus)
            if not texts:
                return None
            source_text = random.choice(texts)

        if target_lang == 'sv':
            prompt = f"Oversatt till svenska:\n{source_text}"
        else:
            prompt = f"Translate to English:\n{source_text}"

        return Task(
            task_type='translation',
            input_text=prompt,
            metadata={
                'language': target_lang,
                'source_lang': source_lang,
                'target_lang': target_lang,
                'source_text': source_text
            },
            expected_success_rate=0.7
        )

    def _generate_qa_task(self, corpora: Dict[str, Dataset]) -> Optional[Task]:
        """Generate Swedish QA task"""
        corpus = corpora.get('sv')
        if corpus is None:
            return None

        try:
            corpus_len = len(corpus)
            if corpus_len == 0:
                return None
            random_idx = random.randint(0, corpus_len - 1)
            context = corpus[random_idx]['text']
        except Exception:
            texts = _extract_texts_from_corpus(corpus)
            if not texts:
                return None
            context = random.choice(texts)

        prompt = f"Kontext: {context[:500]}\n\nFraga: Vad handlar texten om?\n\nSvar:"

        return Task(
            task_type='qa',
            input_text=prompt,
            metadata={
                'language': 'sv',
                'context': context[:500]
            },
            expected_success_rate=0.7
        )

    def _generate_summary_task(self, corpora: Dict[str, Dataset]) -> Optional[Task]:
        """Generate Swedish summary task"""
        corpus = corpora.get('sv')
        if corpus is None:
            return None

        try:
            corpus_len = len(corpus)
            if corpus_len == 0:
                return None
            random_idx = random.randint(0, corpus_len - 1)
            text = corpus[random_idx]['text']
        except Exception:
            texts = _extract_texts_from_corpus(corpus)
            if not texts:
                return None
            text = random.choice(texts)
        prompt = f"Sammanfatta foljande text pa svenska:\n\n{text[:600]}"

        return Task(
            task_type='summary',
            input_text=prompt,
            metadata={
                'language': 'sv',
                'passage': text[:600]
            },
            expected_success_rate=0.65
        )

    def _update_reference_model(self, tau: float = 0.95):
        """Soft update reference model towards current student."""
        if self.reference_model is None:
            return

        try:
            if hasattr(self, 'last_avg_kl') and abs(float(self.last_avg_kl)) > 5.0:
                logger.warning(f"Skipping reference update due to high |KL|: {abs(float(self.last_avg_kl)):.2f}")
                return
        except Exception:
            pass

        with torch.no_grad():
            base_tau = float(self.config.get('optimization', {}).get('reference_update_tau', tau))

            warmup_steps = int(self.config.get('rl', {}).get('kl_penalty_warmup_steps', 500))
            if warmup_steps <= 0:
                warmup_steps = 500

            if hasattr(self, 'iteration') and int(self.iteration) < warmup_steps:
                initial_tau = 0.80
                progress = float(self.iteration) / float(warmup_steps)
                tau_val = initial_tau + (base_tau - initial_tau) * progress
            else:
                tau_val = base_tau

            for ref_param, student_param in zip(
                self.reference_model.parameters(),
                self.student_model.parameters()
            ):
                ref_param.data.mul_(tau_val).add_(student_param.data, alpha=1 - tau_val)

    def _save_current_checkpoint(self, iteration: int):
        """Save rolling current checkpoint (overwrites previous)."""
        if self.current_checkpoint_dir.exists():
            shutil.rmtree(self.current_checkpoint_dir)

        self.current_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.student_model.save_pretrained(self.current_checkpoint_dir)
        self.student_tokenizer.save_pretrained(self.current_checkpoint_dir)

        metadata = {
            'iteration': iteration,
            'timestamp': datetime.now().isoformat(),
            'experiment': 'EXP-TRAIN-CDG',
            'cdg_metrics': self.cdg_metrics.copy(),
        }
        with open(self.current_checkpoint_dir / 'checkpoint_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Current checkpoint saved at iteration {iteration}")

    def _save_best_model(self, iteration: int, reward: float):
        """Save best model checkpoint (overwrites previous best)."""
        if self.best_model_dir.exists():
            shutil.rmtree(self.best_model_dir)

        self.best_model_dir.mkdir(parents=True, exist_ok=True)
        self.student_model.save_pretrained(self.best_model_dir)
        self.student_tokenizer.save_pretrained(self.best_model_dir)

        metadata = {
            'iteration': iteration,
            'training_reward': float(reward),
            'timestamp': datetime.now().isoformat(),
            'experiment': 'EXP-TRAIN-CDG',
            'cdg_metrics': self.cdg_metrics.copy(),
            'note': 'Best model by training reward (EuroEval evaluation pending)'
        }
        with open(self.best_model_dir / 'best_model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Best model saved at iteration {iteration} with reward {reward:.4f}")

    def _save_rolling_checkpoint(self, iteration: int):
        """Save rolling checkpoint (overwritten at next permanent checkpoint).

        This provides an intermediate checkpoint between permanent saves,
        allowing monitoring of training progress more frequently.
        The rolling checkpoint is deleted when a permanent checkpoint is saved.
        """
        if self.rolling_checkpoint_dir.exists():
            shutil.rmtree(self.rolling_checkpoint_dir)

        self.rolling_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.student_model.save_pretrained(self.rolling_checkpoint_dir)
        self.student_tokenizer.save_pretrained(self.rolling_checkpoint_dir)

        metadata = {
            'iteration': iteration,
            'experiment': 'EXP-TRAIN-CDG',
            'timestamp': datetime.now().isoformat(),
            'checkpoint_type': 'rolling',
            'cdg_metrics': self.cdg_metrics.copy(),
            'note': 'Rolling checkpoint - will be overwritten at next permanent checkpoint'
        }
        with open(self.rolling_checkpoint_dir / 'checkpoint_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Rolling checkpoint saved at iteration {iteration}")

    def _cleanup_rolling_checkpoint(self):
        """Remove rolling checkpoint after permanent checkpoint is saved."""
        if self.rolling_checkpoint_dir.exists():
            try:
                shutil.rmtree(self.rolling_checkpoint_dir)
                logger.info("Rolling checkpoint cleaned up (permanent checkpoint saved)")
            except Exception as e:
                logger.warning(f"Failed to cleanup rolling checkpoint: {e}")

    def register_checkpoint_for_eval(self, checkpoint_path: str, iteration: int):
        """Register a checkpoint for EuroEval evaluation."""
        eval_queue_file = self.metrics_dir / 'pending_eval_checkpoints.jsonl'

        entry = {
            'checkpoint_path': str(checkpoint_path),
            'iteration': iteration,
            'experiment': 'EXP-TRAIN-CDG',
            'timestamp': datetime.now().isoformat(),
            'evaluated': False
        }

        with open(eval_queue_file, 'a') as f:
            f.write(json.dumps(entry) + '\n')

        logger.info(f"Registered checkpoint for evaluation: {checkpoint_path} (iteration {iteration})")

        submit_eval_jobs = self.config.get('evaluation', {}).get('submit_eval_jobs', True)
        if submit_eval_jobs:
            self._submit_euroeval_job(checkpoint_path, iteration)

    def _submit_euroeval_job(self, checkpoint_path: str, iteration: int):
        """Submit an sbatch job to run EuroEval on a checkpoint."""
        eval_script = Path("$HOME/lagom/scripts/run_single_euroeval.sh")

        if not eval_script.exists():
            logger.warning(f"EuroEval script not found: {eval_script}")
            return

        eval_checkpoint_dir = self.output_dir / 'eval_checkpoints' / f'iter_{iteration}'

        try:
            if eval_checkpoint_dir.exists():
                shutil.rmtree(eval_checkpoint_dir)

            eval_checkpoint_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(checkpoint_path, eval_checkpoint_dir)
            logger.info(f"Copied checkpoint to {eval_checkpoint_dir} for evaluation")

            eval_checkpoint_path = str(eval_checkpoint_dir)

        except Exception as e:
            logger.warning(f"Failed to copy checkpoint for evaluation: {e}")
            eval_checkpoint_path = checkpoint_path

        try:
            cmd = [
                'sbatch',
                f'--export=CHECKPOINT_PATH={eval_checkpoint_path},ITERATION={iteration}',
                f'--job-name=euroeval-cdg-iter{iteration}',
                str(eval_script)
            ]

            hf_token = os.environ.get('HF_TOKEN', '')
            if hf_token:
                cmd[1] = f'--export=CHECKPOINT_PATH={eval_checkpoint_path},ITERATION={iteration},HF_TOKEN={hf_token}'

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30
            )

            if result.returncode == 0:
                job_id = result.stdout.strip().split()[-1] if result.stdout else 'unknown'
                logger.info(f"Submitted EuroEval job {job_id} for iteration {iteration}")

                job_log_file = self.metrics_dir / 'submitted_eval_jobs.jsonl'
                job_entry = {
                    'job_id': job_id,
                    'checkpoint_path': eval_checkpoint_path,
                    'iteration': iteration,
                    'submitted_at': datetime.now().isoformat()
                }
                with open(job_log_file, 'a') as f:
                    f.write(json.dumps(job_entry) + '\n')
            else:
                logger.warning(f"Failed to submit EuroEval job: {result.stderr}")

        except subprocess.TimeoutExpired:
            logger.warning("sbatch command timed out")
        except FileNotFoundError:
            logger.warning("sbatch command not found - not running on SLURM cluster?")
        except Exception as e:
            logger.warning(f"Failed to submit EuroEval job: {e}")

    def _log_training_metrics(self, iteration: int, loss: float, reward: float):
        """Log training metrics to CSV for tracking progress."""
        csv_file = self.metrics_dir / 'training_progress.csv'

        write_header = not csv_file.exists()

        row = {
            'iteration': iteration,
            'timestamp': datetime.now().isoformat(),
            'loss': loss,
            'avg_reward': reward,
            'best_reward': self.best_training_reward,
            'best_iteration': self.best_model_iteration,
            # CDG-specific metrics
            'cdg_episodes': self.cdg_metrics['total_episodes'],
            'wrong_to_right': self.cdg_metrics['wrong_to_right'],
            'right_to_wrong': self.cdg_metrics['right_to_wrong'],
            'filtered_episodes': self.cdg_metrics['filtered_episodes'],
            'avg_episode_quality': self.cdg_metrics['avg_episode_quality'],
        }

        with open(csv_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def _log_cdg_metrics(self):
        """Log CDG-specific metrics to JSONL file."""
        metrics_file = self.metrics_dir / 'cdg_metrics.jsonl'

        record = {
            'iteration': self.iteration,
            'timestamp': datetime.now().isoformat(),
            **self.cdg_metrics,
            'reward_model_summary': self.reward_model.get_cdg_metrics_summary(),
        }

        with open(metrics_file, 'a') as f:
            f.write(json.dumps(record) + '\n')

    def _save_training_summary(self):
        """Save final training summary."""
        # Count pending evaluations
        eval_queue_file = self.metrics_dir / 'pending_eval_checkpoints.jsonl'
        pending_count = 0
        if eval_queue_file.exists():
            with open(eval_queue_file, 'r') as f:
                pending_count = sum(1 for line in f if line.strip())

        summary = {
            'experiment': 'EXP-TRAIN-CDG',
            'total_iterations': self.iteration,
            'training_time_hours': (time.time() - self.start_time) / 3600 if self.start_time else 0,
            'eval_interval': self.eval_interval,
            'rolling_checkpoint_interval': self.rolling_checkpoint_interval,
            'pending_evaluations': pending_count,
            'eval_queue_file': str(eval_queue_file),
            'best_model': {
                'iteration': self.best_model_iteration,
                'training_reward': self.best_training_reward,
                'path': str(self.best_model_dir),
                'note': 'Best by training reward; run EuroEval for validation score'
            },
            'final_model': {
                'path': str(self.output_dir / 'final_model')
            },
            'cdg_metrics': self.cdg_metrics,
            'eval_history': self.eval_history,
            'config': {
                'cdg_config': self.config.get('cdg', {}),
                'rl_config': self.config.get('rl', {}),
            },
            'post_training_eval_required': True,
            'storage_note': 'Only best_model and final_model saved (storage-efficient)'
        }

        summary_file = self.output_dir / 'training_summary.json'
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)

        logger.info(f"Training summary saved to {summary_file}")

    def train_self_play_rl(
        self,
        monolingual_corpora: Dict[str, Dataset],
        n_iterations: int = 1000,
        start_iteration: int = 0
    ):
        """
        Run GRPO self-play RL training for Swedish with Critic-Discernment Game.

        EXP-TRAIN-CDG: Uses multi-turn CDG episodes for improved reasoning.

        Args:
            monolingual_corpora: Dictionary of monolingual corpora by language
            n_iterations: Total number of iterations to train
            start_iteration: Iteration to resume from (0 to start fresh)
        """
        logger.info("=" * 60)
        logger.info("Starting Swedish GRPO Self-Play RL Training (EXP-TRAIN-CDG)")
        logger.info("=" * 60)
        logger.info(f"CDG: enabled={self.use_cdg}, max_turns={self.max_cdg_turns}")
        logger.info(f"CDG roles: helpful_ratio={self.helpful_critic_ratio}")

        if start_iteration > 0:
            logger.info(f"Resuming from iteration {start_iteration}")
        logger.info(f"EuroEval evaluation every {self.eval_interval} iterations")
        self.start_time = time.time()

        # GPU warmup
        warmup_enabled = self.config.get('optimization', {}).get('gpu_warmup_enabled', True)
        warmup_duration = self.config.get('optimization', {}).get('gpu_warmup_duration', 30)

        if warmup_enabled:
            logger.info("Performing GPU warmup...")
            try:
                self._gpu_warmup(duration_seconds=warmup_duration)
            except RuntimeError as e:
                logger.error(f"GPU warmup failed: {e}")
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        rl_config = self.config.get('rl', {})

        # Create reference model
        logger.info("Creating reference model...")
        self.reference_model = self._create_reference_model()
        logger.info("Reference model created successfully")

        batch_size = rl_config.get('batch_size', 8)
        grad_accum = rl_config.get('gradient_accumulation_steps', 4)
        grpo_group_size = rl_config.get('grpo_group_size', 4)
        log_interval = self.config.get('logging', {}).get('log_interval', 5)

        # KL control parameters
        self.current_kl_coef = float(rl_config.get('init_kl_coef', rl_config.get('kl_penalty_coef', 0.08)))
        self.adap_kl_ctrl = bool(rl_config.get('adap_kl_ctrl', True))
        self.kl_target = float(rl_config.get('target', 6.0))
        self.kl_decay = float(rl_config.get('kl_decay', 0.8))
        self.kl_growth = float(rl_config.get('kl_growth', 1.5))
        self.kl_coef_min = float(rl_config.get('kl_coef_min', 0.001))
        self.kl_coef_max = float(rl_config.get('kl_coef_max', 0.5))
        self.ref_update_interval = int(rl_config.get('ref_update_interval', 50))

        self.kl_history = []
        self.negative_kl_warnings = 0

        # Gradient spike detection
        self.grad_spike_counter = 0
        self.grad_spike_threshold = float(self.config.get('optimization', {}).get('grad_spike_threshold', 10.0))

        self.use_mixed_precision = bool(self.config.get('optimization', {}).get('mixed_precision', True))

        self.current_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_model_dir.mkdir(parents=True, exist_ok=True)

        accumulated_loss = 0.0
        actual_start = start_iteration + 1
        remaining_iterations = n_iterations - start_iteration

        logger.info(f"Starting training loop: {n_iterations} total iterations, batch_size={batch_size}")

        for iteration in range(actual_start, n_iterations + 1):
            self.iteration = iteration
            iter_step_start = time.time()

            if iteration <= 5 or iteration % log_interval == 0:
                logger.info(f"=== Iteration {iteration} starting ===")

            # Periodic checkpoint saving with two-tier system:
            # - Permanent checkpoints at eval_interval (e.g., 100 iterations)
            # - Rolling checkpoint at rolling_interval (e.g., 50 iterations)
            if iteration % self.eval_interval == 0 and iteration > 0:
                logger.info(f"=== Permanent checkpoint at iteration {iteration} ===")
                self._save_current_checkpoint(iteration)
                self._log_cdg_metrics()
                # Register for EuroEval evaluation
                self.register_checkpoint_for_eval(str(self.current_checkpoint_dir), iteration)
                # Clean up rolling checkpoint since we have a permanent one
                self._cleanup_rolling_checkpoint()
            elif iteration % self.rolling_checkpoint_interval == 0 and iteration > 0:
                # Rolling checkpoint (will be overwritten at next permanent save)
                logger.info(f"=== Rolling checkpoint at iteration {iteration} ===")
                self._save_rolling_checkpoint(iteration)

            # Repopulate task buffer
            if self.task_buffer.size < batch_size:
                self._populate_task_buffer(monolingual_corpora)

            # Sample task batch using priority-based sampling
            curriculum_temp = self.config.get('curriculum', {}).get('temperature', 1.0)
            task_batch = self.task_buffer.sample_by_priority(batch_size, temperature=curriculum_temp)

            if not task_batch:
                logger.warning(f"Iteration {iteration}: No tasks sampled, refilling buffer")
                self._populate_task_buffer(monolingual_corpora)
                task_batch = self.task_buffer.sample_by_priority(batch_size, temperature=curriculum_temp)

            if not task_batch:
                logger.error(f"Iteration {iteration}: No tasks available, skipping")
                continue

            # Generate CDG rollouts
            if iteration <= 3:
                logger.info(f"  [Iter {iteration}] Starting CDG rollout for {len(task_batch)} tasks")

            rollout_start = time.time()
            solutions, rewards, advantages = self._self_play_rollout(task_batch)
            rollout_time = time.time() - rollout_start

            if iteration <= 3:
                logger.info(f"  [Iter {iteration}] CDG rollout complete ({rollout_time:.1f}s)")
                logger.info(f"    Solutions: {len(solutions)}, Mean advantage: {np.mean(advantages):.3f}")

            if not solutions:
                logger.warning(f"Iteration {iteration}: No valid solutions generated, skipping")
                continue

            # Compute average reward for logging
            current_weights = self.weight_scheduler.get_weights()
            active_weights = self._get_active_weights(current_weights)
            total_rewards = [
                sum(active_weights.get(k, 0.0) * v for k, v in r.items() if k != 'state_transition')
                for r in rewards
            ]
            avg_reward = np.mean(total_rewards) if total_rewards else 0.0

            # Update best model tracking
            if avg_reward > self.best_training_reward:
                self.best_training_reward = avg_reward
                self.best_model_iteration = iteration
                self._save_best_model(iteration, avg_reward)

            # Compute and apply policy gradient
            if iteration <= 3:
                logger.info(f"  [Iter {iteration}] Starting policy loss computation")

            loss_start = time.time()
            loss = self._compute_policy_loss(
                task_batch,
                solutions,
                advantages,
                monolingual_corpora,
                use_autocast=self.use_mixed_precision,
                grad_accum_steps=grad_accum
            )
            loss_time = time.time() - loss_start

            if iteration <= 3:
                logger.info(f"  [Iter {iteration}] Policy loss complete ({loss_time:.1f}s)")

            if loss is None:
                logger.warning(f"Iteration {iteration}: Loss computation failed, skipping")
                self.optimizer.zero_grad()
                continue

            accumulated_loss += loss

            # Gradient accumulation step
            if iteration % grad_accum == 0:
                # Clip gradients
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.student_model.parameters(),
                    self.config.get('optimization', {}).get('gradient_clipping', 1.0)
                )

                # Check for gradient spikes
                if grad_norm > self.grad_spike_threshold:
                    self.grad_spike_counter += 1
                    logger.warning(f"Gradient spike detected: {grad_norm:.2f} (counter: {self.grad_spike_counter})")

                self.optimizer.step()
                self.optimizer.zero_grad()

                # Update reference model periodically
                if iteration % self.ref_update_interval == 0:
                    self._update_reference_model()

            # Logging
            if iteration % log_interval == 0:
                iter_time = time.time() - iter_step_start
                logger.info(
                    f"Iter {iteration}: loss={loss:.4f}, reward={avg_reward:.4f}, "
                    f"time={iter_time:.1f}s"
                )
                logger.info(
                    f"  CDG: episodes={self.cdg_metrics['total_episodes']}, "
                    f"wrong->right={self.cdg_metrics['wrong_to_right']}, "
                    f"quality={self.cdg_metrics['avg_episode_quality']:.3f}"
                )

                self._log_training_metrics(iteration, loss, avg_reward)

            # Update adaptive weights
            if self.config.get('rl', {}).get('adaptive_weights', False):
                weight_interval = self.config.get('rl', {}).get('weight_update_interval', 100)
                if iteration % weight_interval == 0:
                    organized = self._organize_rewards_by_component(rewards)
                    self.weight_scheduler.update(organized, iteration)

            # Clear CUDA cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Training complete - save final model
        logger.info("=" * 60)
        logger.info("Training Complete - Saving Final Model")
        logger.info("=" * 60)

        final_model_dir = self.output_dir / 'final_model'
        final_model_dir.mkdir(parents=True, exist_ok=True)
        self.student_model.save_pretrained(final_model_dir)
        self.student_tokenizer.save_pretrained(final_model_dir)

        self._save_training_summary()
        self._log_cdg_metrics()

        logger.info(f"Final model saved to: {final_model_dir}")
        logger.info(f"Best model (iter {self.best_model_iteration}): {self.best_model_dir}")
        logger.info(f"CDG total episodes: {self.cdg_metrics['total_episodes']}")
        logger.info(f"CDG wrong->right rate: {self.cdg_metrics['wrong_to_right'] / max(1, self.cdg_metrics['total_episodes']):.3f}")

        logger.info("=" * 60)
        logger.info("EXP-TRAIN-CDG Training Complete!")
        logger.info("=" * 60)
