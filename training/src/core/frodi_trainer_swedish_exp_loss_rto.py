"""
FRÓÐI Trainer - SWEDISH ADAPTATION - EXP-LOSS-RTO

Experiment: Reinforced Token Optimization (RTO) - DPO Meets PPO
Ablation ID: EXP-LOSS-RTO

This experiment tests token-level reward computation using DPO-derived implicit rewards.
The key insight is that DPO's implicit reward at the token level:
    r_t = beta * (log pi_ref(a_t|s_t) - log pi_theta(a_t|s_t))
can be combined with GAE (Generalized Advantage Estimation) for better credit assignment.

Key changes from baseline:
1. Token-level implicit reward computation from log probability ratios
2. GAE advantage computation at token level instead of sequence level
3. PPO-style clipped surrogate objective with per-token advantages
4. Optional hybrid loss combining sequence-level and token-level signals

The training loop uses GRPO structure but modifies loss computation.

Based on: "DPO Meets PPO: Token-level MDP for Language Model Alignment"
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


class FrodiTrainerSwedishExpLossRTO:
    """
    FRÓÐI Trainer for Swedish - EXP-LOSS-RTO Experiment

    GRPO Self-Play RL with Token-Level Rewards (RTO) for better credit assignment.

    Key experiment feature:
    - Token-level implicit rewards from DPO formulation: r_t = beta * (log pi_ref - log pi_theta)
    - GAE (Generalized Advantage Estimation) at token level
    - PPO-style clipped surrogate objective
    - Optional hybrid loss combining sequence and token-level signals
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

        # Initialize Swedish reward model with RTO support
        from ..rl_loop.reward_swedish_exp_loss_rto import BinaryFlexibleFeedbackRewardSwedishExpLossRTO

        reward_clip_min = float(rl_config.get('reward_clip_min', -1.0))
        reward_clip_max = float(rl_config.get('reward_clip_max', 1.0))
        reward_norm_momentum = float(rl_config.get('reward_norm_momentum', 0.1))

        # RTO-specific configuration
        rto_config = config.get('rto', {})
        self.rto_enabled = rto_config.get('enabled', True)
        self.rto_beta = float(rto_config.get('beta', 0.1))
        self.rto_gamma = float(rto_config.get('gamma', 0.99))
        self.rto_gae_lambda = float(rto_config.get('gae_lambda', 0.95))
        self.rto_clip_range = float(rto_config.get('clip_range', 0.2))
        self.rto_use_sequence_baseline = rto_config.get('use_sequence_baseline', True)
        self.rto_sequence_weight = float(rto_config.get('sequence_weight', 0.3))
        self.rto_token_reward_clip_min = float(rto_config.get('reward_clip_min', -5.0))
        self.rto_token_reward_clip_max = float(rto_config.get('reward_clip_max', 5.0))
        self.rto_normalize_token_rewards = rto_config.get('normalize_token_rewards', True)

        self.reward_model = BinaryFlexibleFeedbackRewardSwedishExpLossRTO(
            teacher_model=teacher_model,
            teacher_tokenizer=teacher_tokenizer,
            device=device,
            clip_min=reward_clip_min,
            clip_max=reward_clip_max,
            norm_momentum=reward_norm_momentum,
            rto_beta=self.rto_beta,
            rto_gamma=self.rto_gamma,
            rto_gae_lambda=self.rto_gae_lambda,
            rto_token_reward_clip_min=self.rto_token_reward_clip_min,
            rto_token_reward_clip_max=self.rto_token_reward_clip_max,
            rto_normalize_token_rewards=self.rto_normalize_token_rewards,
        )

        # ===== RTO CONFIGURATION (EXP-LOSS-RTO specific) =====
        # RTO metrics tracking
        self.rto_metrics = {
            'total_samples': 0,
            'token_reward_sum': 0.0,
            'gae_advantage_sum': 0.0,
            'ppo_clip_count': 0,
            'ppo_total_count': 0,
        }

        logger.info(f"RTO Config: enabled={self.rto_enabled}, beta={self.rto_beta}, "
                   f"gamma={self.rto_gamma}, gae_lambda={self.rto_gae_lambda}, "
                   f"clip_range={self.rto_clip_range}")
        # ===== END RTO CONFIG =====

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
        self.output_dir = Path(rl_config.get('output_dir', 'outputs/self_play_rl_swedish_exp_loss_rto'))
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

        # Rolling checkpoint system:
        # - Permanent checkpoints saved at eval_interval (100 iterations)
        # - Rolling checkpoint saved at rolling_interval (50 iterations), overwritten at next permanent
        self.rolling_checkpoint_interval = eval_config.get('rolling_checkpoint_interval', 50)
        self.rolling_checkpoint_dir = self.output_dir / 'rolling_checkpoint'

        # EuroEval configuration (for post-training evaluation)
        self.euroeval_cache_dir = "$PROJECT_DIR/euroeval/.euroeval_cache"
        self.euroeval_container = "$PROJECT_DIR/euroeval.sif"

        logger.info("Swedish FRÓÐI GRPO Trainer (EXP-LOSS-RTO) initialized")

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
                    "Du är en översättare. Översätt användarens text korrekt. Ge endast översättningen utan förklaringar.",
                'teacher': "Du är en precis svensk↔engelsk översättare. Översätt texten korrekt och ge endast översättningen.",
            },
            'qa_sv': {
                'student': prompts_cfg.get('system_qa_sv') or
                    "Du är en precis fråga-svar-assistent. Besvara frågor endast baserat på den givna kontexten och svara tydligt på svenska.",
                'teacher': "Du är en noggrann QA-bedömare. Besvara frågan endast med information från kontexten.",
            },
            'qa_en': {
                'student': prompts_cfg.get('system_qa_en') or
                    "You are a precise question answering assistant. Answer using only the provided context.",
                'teacher': "You are a meticulous QA judge. Answer using only information from the context.",
            },
            'summary': {
                'student': prompts_cfg.get('system_summary') or
                    "Du är en precis sammanfattare. Sammanfatta texten i två till tre meningar.",
                'teacher': "Du är en noggrann sammanfattningsbedömare.",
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

    def train_self_play_rl(
        self,
        monolingual_corpora: Dict[str, Dataset],
        n_iterations: int = 1000,
        start_iteration: int = 0
    ):
        """Run GRPO self-play RL training for Swedish with RTO Token-Level Rewards

        EXP-LOSS-RTO: Uses token-level rewards derived from DPO formulation.

        Args:
            monolingual_corpora: Dictionary of monolingual corpora by language
            n_iterations: Total number of iterations to train
            start_iteration: Iteration to resume from (0 to start fresh)
        """
        logger.info("=" * 60)
        logger.info("Starting Swedish GRPO Self-Play RL Training (EXP-LOSS-RTO)")
        logger.info("=" * 60)
        logger.info(f"RTO Token-Level Rewards: enabled={self.rto_enabled}, beta={self.rto_beta}")

        if start_iteration > 0:
            logger.info(f"Resuming from iteration {start_iteration}")
            logger.info(f"Will train from iteration {start_iteration + 1} to {n_iterations}")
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
                logger.error(f"GPU warmup failed critically: {e}")
                logger.info("Attempting to continue without warmup...")
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        else:
            logger.info("GPU warmup disabled, skipping...")

        # Ensure CUDA is in clean state before creating reference model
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

        # Track KL history for early warning
        self.kl_history = []
        self.negative_kl_warnings = 0

        # Gradient spike detection
        self.grad_spike_counter = 0
        self.grad_spike_threshold = float(self.config.get('optimization', {}).get('grad_spike_threshold', 150.0))
        self.grad_spike_up = int(self.config.get('optimization', {}).get('grad_spike_up', 3))
        self.grad_spike_down = int(self.config.get('optimization', {}).get('grad_spike_down', 1))

        # Learning rate management
        self.initial_lr = float(rl_config.get('learning_rate', 5e-6))
        self.lr_floor = float(self.config.get('optimization', {}).get('lr_floor', 1e-6))
        self.lr_reset_interval = int(self.config.get('optimization', {}).get('lr_reset_interval', 50))
        self.lr_reduction_count = 0

        # Mixed precision control
        self.use_mixed_precision = bool(self.config.get('optimization', {}).get('mixed_precision', True))

        self.current_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_model_dir.mkdir(parents=True, exist_ok=True)

        accumulated_loss = 0.0
        iteration_start_time = time.time()

        # Calculate starting point for training loop
        actual_start = start_iteration + 1
        remaining_iterations = n_iterations - start_iteration

        logger.info(f"Starting training loop: {n_iterations} total iterations, batch_size={batch_size}, grad_accum={grad_accum}")
        if start_iteration > 0:
            logger.info(f"Resuming: starting at iteration {actual_start}, {remaining_iterations} iterations remaining")


        #define variables as None for later refence outside for loop
        solutions, rewards, advantages = None, None, None


        for iteration in range(actual_start, n_iterations + 1):
            self.iteration = iteration
            iter_step_start = time.time()

            # Log iteration start for every iteration (for debugging hangs)
            if iteration <= 5 or iteration % log_interval == 0:
                logger.info(f"=== Iteration {iteration} starting ===")

            # PERIODIC CHECKPOINT SAVING
            is_permanent_checkpoint = iteration % self.eval_interval == 0 and iteration > 0
            is_rolling_checkpoint = (iteration % self.rolling_checkpoint_interval == 0 and
                                     iteration > 0 and
                                     not is_permanent_checkpoint)

            if is_permanent_checkpoint:
                logger.info(f"=== PERMANENT Checkpoint at iteration {iteration} ===")

                # Save permanent checkpoint
                self._save_current_checkpoint(iteration)

                # Clean up rolling checkpoint (no longer needed)
                self._cleanup_rolling_checkpoint()

                # Check if we've seen a better reward since last checkpoint
                best_since_last = getattr(self, '_best_reward_value', float('-inf'))
                last_reward = getattr(self, '_last_avg_reward', float('-inf'))
                checkpoint_reward = max(best_since_last, last_reward)

                if checkpoint_reward > self.best_training_reward:
                    best_iter = getattr(self, '_best_reward_iteration', iteration)
                    logger.info(
                        f"New best training reward: {checkpoint_reward:.4f} "
                        f"(previous: {self.best_training_reward:.4f}, found at iter {best_iter})"
                    )
                    self.best_training_reward = checkpoint_reward
                    self.best_model_iteration = best_iter
                    self._save_best_model(iteration, checkpoint_reward)

                # Reset best reward tracking for next checkpoint window
                self._best_reward_value = float('-inf')
                self._best_reward_iteration = iteration

                # Log metrics for tracking
                self._log_training_metrics(iteration, accumulated_loss, last_reward)

                # Submit EuroEval job for the current checkpoint
                self.register_checkpoint_for_eval(str(self.current_checkpoint_dir), iteration)

                # Log evaluation status
                if iteration > self.eval_interval:
                    self.log_evaluation_status()

                logger.info(f"=== PERMANENT Checkpoint complete ===")

            elif is_rolling_checkpoint:
                logger.info(f"=== ROLLING Checkpoint at iteration {iteration} ===")

                # Save rolling checkpoint (will be overwritten at next permanent)
                self._save_rolling_checkpoint(iteration)

                # Log current metrics without triggering EuroEval
                last_reward = getattr(self, '_last_avg_reward', float('-inf'))
                logger.info(f"Rolling checkpoint: reward={last_reward:.4f}, best_so_far={self.best_training_reward:.4f}")

                logger.info(f"=== ROLLING Checkpoint complete ===")

            # Populate task buffer
            if iteration <= 5:
                logger.info(f"  [Iter {iteration}] Populating task buffer...")
            self._populate_task_buffer(monolingual_corpora)
            if iteration <= 5:
                logger.info(f"  [Iter {iteration}] Task buffer populated: {self.task_buffer.size} tasks ({time.time() - iter_step_start:.1f}s)")

            # Sample tasks
            if iteration <= 5:
                logger.info(f"  [Iter {iteration}] Sampling {batch_size} tasks...")
            task_batch = self.task_buffer.sample_by_priority(
                batch_size,
                temperature=self.config.get('curriculum', {}).get('temperature', 1.0)
            )

            if not task_batch:
                logger.warning(f"No tasks available at iteration {iteration}")
                continue

            if iteration <= 5:
                logger.info(f"  [Iter {iteration}] Sampled {len(task_batch)} tasks ({time.time() - iter_step_start:.1f}s)")

            # Generate solutions and compute rewards
            if iteration <= 5:
                logger.info(f"  [Iter {iteration}] Starting self-play rollout (RTO={self.rto_enabled})...")
            rollout_start = time.time()
            solutions, rewards, advantages = self._self_play_rollout(task_batch)
            if iteration <= 5:
                logger.info(f"  [Iter {iteration}] Rollout complete: {len(solutions)} solutions ({time.time() - rollout_start:.1f}s)")

            # CRITICAL FIX: Align tasks with all generated solutions
            num_tasks = len(task_batch)
            tasks_for_loss = task_batch
            try:
                if num_tasks > 0:
                    expected = num_tasks * grpo_group_size
                    if len(solutions) == expected:
                        tasks_for_loss = [t for t in task_batch for _ in range(grpo_group_size)]
                    elif len(solutions) % num_tasks == 0:
                        repeats = len(solutions) // num_tasks
                        logger.warning(
                            f"Solutions count {len(solutions)} != expected {expected}; assuming repeats={repeats} per task"
                        )
                        tasks_for_loss = [t for t in task_batch for _ in range(repeats)]
                    else:
                        min_len = min(len(solutions), num_tasks)
                        logger.error(
                            f"Cannot align tasks ({num_tasks}) and solutions ({len(solutions)}); truncating to {min_len}"
                        )
                        solutions = solutions[:min_len]
                        advantages = advantages[:min_len]
                        tasks_for_loss = task_batch[:min_len]
            except Exception as e:
                logger.warning(f"Task alignment failed: {e}, using original task_batch")
                tasks_for_loss = task_batch

            # Clear CUDA cache before policy loss
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

            # Compute policy loss with RTO token-level rewards
            policy_loss = self._compute_policy_loss_rto(
                tasks_for_loss, solutions, advantages, monolingual_corpora,
                use_autocast=self.use_mixed_precision,
                grad_accum_steps=grad_accum
            )

            if policy_loss is None or not math.isfinite(policy_loss):
                logger.warning(f"Non-finite or skipped loss at iteration {iteration}")
                self.optimizer.zero_grad()
                continue

            accumulated_loss += (policy_loss / grad_accum)

            # Optimizer step - track accumulated iterations for proper gradient accumulation
            avg_reward = 0.0
            if not hasattr(self, '_grad_accum_count'):
                self._grad_accum_count = 0
            self._grad_accum_count += 1

            # Only step when we've accumulated enough gradients
            if self._grad_accum_count >= grad_accum:
                # Compute gradient norm for spike detection
                grad_norm = None
                try:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.student_model.parameters(),
                        max_norm=1.0,
                        error_if_nonfinite=False
                    )
                    grad_norm = float(grad_norm.item()) if torch.isfinite(grad_norm) else None
                except Exception:
                    pass

                # Check for gradient spikes
                if grad_norm is not None and grad_norm > self.grad_spike_threshold:
                    self.grad_spike_counter += 1
                    logger.warning(
                        f"Large gradient norm: {grad_norm:.2f} > threshold {self.grad_spike_threshold:.2f} "
                        f"(spike #{self.grad_spike_counter}). Reducing LR and skipping step."
                    )
                    self.optimizer.zero_grad(set_to_none=True)
                    self._adjust_learning_rate(factor=0.7, min_lr=5e-7)
                    self._grad_accum_count = 0  # Reset accumulation counter

                    if self.grad_spike_counter >= self.grad_spike_up:
                        blend_alpha = float(self.config.get('optimization', {}).get('reference_blend_alpha', 0.3))
                        self._blend_student_with_reference(alpha=blend_alpha)
                        ref_sync_tau = float(self.config.get('optimization', {}).get('reference_sync_tau', 0.98))
                        self._update_reference_model(tau=ref_sync_tau)
                        self.grad_spike_counter = 0

                    accumulated_loss = 0.0
                    continue
                else:
                    self.grad_spike_counter = max(0, self.grad_spike_counter - self.grad_spike_down)

                # Check for NaN/Inf gradients
                has_bad_grad = False
                try:
                    for name, param in self.student_model.named_parameters():
                        if param.grad is not None and not torch.isfinite(param.grad).all():
                            logger.error(f"[NaN DETECTED] Gradient in {name} is non-finite. Restoring from reference.")
                            has_bad_grad = True
                            break
                except Exception:
                    pass

                if has_bad_grad:
                    self.optimizer.zero_grad(set_to_none=True)
                    self._restore_student_from_reference()
                    self._grad_accum_count = 0  # Reset accumulation counter
                    accumulated_loss = 0.0
                    continue

                # Apply optimizer step
                self.optimizer.step()
                self.optimizer.zero_grad()
                self._grad_accum_count = 0  # Reset accumulation counter

                # Compute average reward for logging
                if rewards:
                    avg_reward = np.mean([r if isinstance(r, (int, float)) else r.get('total', 0.0) for r in rewards])
                    self._last_avg_reward = avg_reward

                    # Track best reward in current window
                    if avg_reward > getattr(self, '_best_reward_value', float('-inf')):
                        self._best_reward_value = avg_reward
                        self._best_reward_iteration = iteration

                # Log training progress
                if iteration % log_interval == 0 or iteration <= 5:
                    elapsed = time.time() - iteration_start_time
                    kl_val = getattr(self, 'last_avg_kl', 0.0)
                    logger.info(
                        f"[Iter {iteration}] loss={accumulated_loss:.4f}, "
                        f"reward={avg_reward:.4f}, kl={kl_val:.4f}, "
                        f"lr={self.optimizer.param_groups[0]['lr']:.2e}, "
                        f"time={elapsed:.1f}s"
                    )

                    # Log RTO-specific metrics
                    if self.rto_enabled and self.rto_metrics['total_samples'] > 0:
                        clip_rate = self.rto_metrics['ppo_clip_count'] / max(1, self.rto_metrics['ppo_total_count'])
                        logger.info(f"  [RTO] samples={self.rto_metrics['total_samples']}, "
                                   f"clip_rate={clip_rate:.3f}")

                accumulated_loss = 0.0
                iteration_start_time = time.time()

                # Periodic reference model update
                if iteration % self.ref_update_interval == 0:
                    ref_sync_tau = float(self.config.get('optimization', {}).get('reference_sync_tau', 0.98))
                    self._update_reference_model(tau=ref_sync_tau)

                # Adaptive KL control
                if self.adap_kl_ctrl:
                    self._adaptive_kl_control()

        # Training complete
        logger.info("=" * 60)
        logger.info("Training complete!")
        logger.info(f"Best model saved at iteration {self.best_model_iteration} with reward {self.best_training_reward:.4f}")
        logger.info("=" * 60)

        # Save final model
        self._save_final_model()

        # Log final RTO statistics
        self._log_rto_summary()

    def _compute_policy_loss_rto(
        self,
        tasks: List[Task],
        solutions: List[str],
        advantages: List[float],
        monolingual_corpora: Dict[str, Dataset],
        use_autocast: bool = True,
        grad_accum_steps: int = 1
    ) -> float:
        """
        Compute policy loss with RTO token-level rewards.

        EXP-LOSS-RTO: Uses DPO-derived per-token implicit rewards and GAE advantages.

        Key differences from baseline GRPO:
        1. Token-level reward: r_t = beta * (log pi_ref(a_t|s_t) - log pi_theta(a_t|s_t))
        2. GAE advantages at token level for better credit assignment
        3. PPO-style clipped surrogate objective
        4. Hybrid loss combining sequence-level (30%) and token-level (70%) signals
        """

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

        # RTO parameters
        rto_beta = self.rto_beta
        rto_gamma = self.rto_gamma
        rto_gae_lambda = self.rto_gae_lambda
        rto_clip_range = self.rto_clip_range
        sequence_weight = self.rto_sequence_weight  # Weight for sequence-level loss
        token_weight = 1.0 - sequence_weight  # Weight for token-level loss

        # Track total loss for reporting
        total_loss_val = 0.0

        # Stats tracking
        valid_sequences = 0
        total_kl = 0.0
        total_response_tokens = 0
        total_clipped_tokens = 0
        total_tokens_processed = 0

        # Use policy_chunk_size from config for memory management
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

        for chunk_start in range(0, batch_size, chunk_size):
            chunk_end = min(chunk_start + chunk_size, batch_size)
            chunk_tasks = tasks[chunk_start:chunk_end]
            chunk_solutions = solutions[chunk_start:chunk_end]
            chunk_advantages = advantages[chunk_start:chunk_end]

            # Initialize chunk loss tensor
            chunk_loss = torch.tensor(0.0, device=student_device, requires_grad=True)
            chunk_valid_count = 0

            # Clear cache at start of each chunk
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            for task, solution, seq_advantage in zip(chunk_tasks, chunk_solutions, chunk_advantages):
                full_text = f"{task.input_text}\n{solution}"

                # Tokenize full sequence
                inputs = self.student_tokenizer(
                    full_text,
                    return_tensors='pt',
                    truncation=True,
                    max_length=max_length
                ).to(student_device)

                # Tokenize prompt only (for masking)
                prompt_tokens = self.student_tokenizer(
                    task.input_text,
                    return_tensors='pt',
                    truncation=True,
                    max_length=max_length
                ).to(student_device)

                seq_len = inputs['input_ids'].shape[1]
                prompt_len = prompt_tokens['input_ids'].shape[1]
                response_len = max(0, seq_len - prompt_len)

                # Skip sequences with insufficient response tokens
                if response_len < min_response_tokens:
                    logger.debug(f"Skipping sequence: response too short ({response_len} < {min_response_tokens})")
                    del inputs, prompt_tokens
                    continue

                total_response_tokens += response_len

                # Create labels with prompt masking
                labels = inputs['input_ids'].clone()
                if prompt_len > 0:
                    labels[:, :prompt_len] = -100  # Mask prompt tokens

                # Student forward pass with mixed precision
                self.student_model.train()
                with autocast_context:
                    student_outputs = self.student_model(
                        input_ids=inputs['input_ids'],
                        attention_mask=inputs['attention_mask'],
                        labels=labels,
                        use_cache=False
                    )
                student_logits = student_outputs.logits.float()

                # Compute student log probabilities for response tokens
                log_probs = self._safe_log_softmax(student_logits)
                response_mask = (labels != -100)
                safe_labels = torch.where(response_mask, labels, torch.zeros_like(labels))

                # Per-token log probabilities
                token_logprob = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
                token_logprob = token_logprob.masked_fill(~response_mask, 0.0)

                # Sequence-level log probability (sum over tokens)
                student_logprob = token_logprob.sum(dim=-1).squeeze(0)

                if not torch.isfinite(student_logprob):
                    logger.warning("Student logprob non-finite; skipping sequence")
                    del inputs, prompt_tokens, labels, student_outputs, student_logits
                    continue

                # Reference model forward pass (no gradients)
                ref_token_logprob = token_logprob.detach()  # Default: use student as reference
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
                        del ref_outputs, ref_logits, ref_log_probs

                # ========== RTO: Token-Level Rewards and Advantages ==========

                # Compute token-level implicit rewards: r_t = beta * (log pi_ref - log pi_theta)
                # Note: This is the DPO-derived implicit reward
                token_rewards = rto_beta * (ref_token_logprob.detach() - token_logprob.detach())
                token_rewards = token_rewards.masked_fill(~response_mask, 0.0)

                # Clip token rewards for stability
                token_rewards = torch.clamp(
                    token_rewards,
                    min=self.rto_token_reward_clip_min,
                    max=self.rto_token_reward_clip_max
                )

                # Compute GAE advantages at token level
                # GAE: A_t = sum_{l=0}^{inf} (gamma * lambda)^l * delta_{t+l}
                # For simplicity, we use delta_t = r_t (no value function baseline)
                # This is equivalent to discounted return from each position

                # Get response positions only
                response_positions = response_mask.squeeze(0).nonzero(as_tuple=True)[0]
                if len(response_positions) == 0:
                    del inputs, prompt_tokens, labels, student_outputs, student_logits
                    del log_probs, safe_labels, token_logprob, student_logprob
                    del ref_token_logprob, ref_logprob, token_rewards
                    continue

                # Compute GAE advantages (simplified without value function)
                # Using reverse cumulative sum with discount
                response_rewards = token_rewards.squeeze(0)[response_positions]
                n_response_tokens = len(response_rewards)

                # GAE computation: iterate backwards
                gae_advantages = torch.zeros_like(response_rewards)
                gae = 0.0
                for t in reversed(range(n_response_tokens)):
                    # delta_t = r_t (no value function)
                    delta = response_rewards[t]
                    gae = delta + rto_gamma * rto_gae_lambda * gae
                    gae_advantages[t] = gae

                # Normalize GAE advantages
                if self.rto_normalize_token_rewards and n_response_tokens > 1:
                    gae_mean = gae_advantages.mean()
                    gae_std = gae_advantages.std() + 1e-8
                    gae_advantages = (gae_advantages - gae_mean) / gae_std

                # ========== PPO-Style Clipped Objective ==========

                # Compute probability ratios at each response position
                # ratio_t = pi_theta(a_t|s_t) / pi_old(a_t|s_t)
                # For online training, pi_old = pi_ref (approximately)
                student_token_lp = token_logprob.squeeze(0)[response_positions]
                ref_token_lp = ref_token_logprob.squeeze(0)[response_positions]

                # Log ratio: log(pi_theta / pi_ref) = log pi_theta - log pi_ref
                log_ratio = student_token_lp - ref_token_lp

                # Clipped surrogate objective
                ratio = torch.exp(log_ratio)
                clipped_ratio = torch.clamp(ratio, 1.0 - rto_clip_range, 1.0 + rto_clip_range)

                # PPO loss: -min(ratio * A, clip(ratio) * A)
                surrogate1 = ratio * gae_advantages.detach()
                surrogate2 = clipped_ratio * gae_advantages.detach()
                ppo_loss = -torch.min(surrogate1, surrogate2).mean()

                # Track clipping statistics
                clipped_mask = (ratio != clipped_ratio)
                total_clipped_tokens += clipped_mask.sum().item()
                total_tokens_processed += n_response_tokens

                # Update RTO metrics
                self.rto_metrics['total_samples'] += 1
                self.rto_metrics['token_reward_sum'] += response_rewards.sum().item()
                self.rto_metrics['gae_advantage_sum'] += gae_advantages.sum().item()
                self.rto_metrics['ppo_clip_count'] += clipped_mask.sum().item()
                self.rto_metrics['ppo_total_count'] += n_response_tokens

                # ========== Sequence-Level Loss Component ==========

                # Compute KL divergence with normalization by response length
                response_token_count = response_mask.sum().float().clamp(min=1.0)
                student_logprob_norm = student_logprob / response_token_count
                ref_logprob_norm = ref_logprob / response_token_count

                # Raw KL (per-token average)
                kl_div_raw = student_logprob_norm - ref_logprob_norm

                # Adaptive clipping based on training progress
                adaptive_max_kl = float(min(max_kl, 5.0 + 5.0 * np.exp(-self.iteration / 1000)))
                kl_div_clipped = torch.clamp(kl_div_raw, min=-adaptive_max_kl, max=adaptive_max_kl)

                # Squared KL penalty
                kl_penalty = kl_div_clipped ** 2

                # Sequence-level policy gradient loss
                if torch.isfinite(kl_div_raw):
                    advantage_scaled = float(np.clip(seq_advantage, -2.0, 2.0))
                    seq_pg_loss = -advantage_scaled * student_logprob_norm + kl_coef * kl_penalty
                    kl_div = kl_div_raw
                else:
                    logger.warning("KL divergence non-finite; using student loss only")
                    seq_pg_loss = 0.1 * student_outputs.loss
                    kl_div = torch.tensor(0.0, device=student_device)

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
                            seq_pg_loss = seq_pg_loss - entropy_weight * entropy_bonus
                except Exception as e:
                    logger.debug(f"Entropy calculation failed: {e}")

                # ========== Hybrid Loss: Combine Token-Level and Sequence-Level ==========

                # Weighted combination of token-level (PPO) and sequence-level (GRPO) losses
                hybrid_loss = token_weight * ppo_loss + sequence_weight * seq_pg_loss

                # Clamp final loss and add to CHUNK loss
                hybrid_loss = torch.clamp(hybrid_loss, min=-10.0, max=10.0)
                chunk_loss = chunk_loss + hybrid_loss

                # Update stats
                total_kl += float(kl_div.detach().item()) if torch.isfinite(kl_div) else 0.0
                valid_sequences += 1
                chunk_valid_count += 1

                # Aggressive cleanup
                del inputs, prompt_tokens, labels, student_outputs, student_logits
                del log_probs, safe_labels, token_logprob, student_logprob
                del ref_token_logprob, ref_logprob, token_rewards
                del response_rewards, gae_advantages, log_ratio, ratio, clipped_ratio
                del surrogate1, surrogate2, ppo_loss, seq_pg_loss, hybrid_loss
                del response_mask, response_token_count, student_logprob_norm, ref_logprob_norm
                del kl_div_raw, kl_div_clipped, kl_div, kl_penalty

            # After processing chunk: BACKWARD immediately
            if chunk_valid_count > 0:
                scaled_chunk_loss = chunk_loss / (batch_size * grad_accum_steps)
                scaled_chunk_loss.backward()
                total_loss_val += chunk_loss.item() / batch_size
                del scaled_chunk_loss

            del chunk_loss

            # Clear cache after each chunk
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Store KL stats for logging
        if valid_sequences > 0:
            self.last_avg_kl = total_kl / valid_sequences
        self.last_response_token_count = total_response_tokens

        # Add pretraining loss to maintain language modeling
        if pt_weight > 0:
            pt_loss = self._compute_pretraining_loss(monolingual_corpora, use_autocast=use_autocast)
            if torch.isfinite(pt_loss):
                scaled_pt_loss = (pt_weight * pt_loss) / grad_accum_steps
                scaled_pt_loss.backward()
                total_loss_val += (pt_weight * pt_loss.item())
                del pt_loss, scaled_pt_loss

        # If no valid sequences and no PT loss, return None to signal skip
        if valid_sequences == 0 and pt_weight <= 0:
             return None

        return total_loss_val

    # ========== Helper methods ==========

    def _self_play_rollout(
        self,
        task_batch: List[Task]
    ) -> Tuple[List[str], List[Dict[str, float]], List[float]]:
        """
        Generate solutions and compute rewards for a batch of tasks.
        Uses GRPO-style group sampling for variance reduction.
        """
        all_solutions = []
        all_rewards = []
        all_advantages = []

        grpo_group_size = self.config.get('rl', {}).get('grpo_group_size', 4)

        for task in task_batch:
            # Generate multiple solutions per task (GRPO group)
            solutions = []
            for _ in range(grpo_group_size):
                solution = self._generate_student_solution(task)
                solutions.append(solution)

            # Compute rewards for all solutions
            rewards = []
            for solution in solutions:
                # compute_rewards returns (total_reward, details_dict)
                total_reward, reward_details = self.reward_model.compute_rewards(
                    task=task,
                    output=solution,
                    task_type=task.task_type
                )
                # Store the full reward info
                reward_info = reward_details.copy() if reward_details else {}
                reward_info['total'] = total_reward
                rewards.append(reward_info)

            # Extract total rewards
            total_rewards = [r.get('total', 0.0) for r in rewards]

            # Compute GRPO advantages (relative to group mean)
            group_mean = np.mean(total_rewards)
            group_std = np.std(total_rewards) + 1e-8
            advantages = [(r - group_mean) / group_std for r in total_rewards]

            # Update task buffer with results
            for sol, reward, adv in zip(solutions, rewards, advantages):
                success = (reward.get('total', 0.0) if isinstance(reward, dict) else float(reward)) > 0.0
                self.task_buffer.update_task_result(task, success, sol)

            all_solutions.extend(solutions)
            all_rewards.extend(rewards)
            all_advantages.extend(advantages)

            # Clear CUDA cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return all_solutions, all_rewards, all_advantages

    def _generate_student_solution(self, task: Task) -> str:
        """Generate solution from student model using standard sampling."""
        gen_config = self.config.get('rl', {}).get('generation', {})

        try:
            student_device = self._get_student_device()

            inputs = self.student_tokenizer(
                task.input_text,
                return_tensors='pt',
                truncation=True,
                max_length=512
            ).to(student_device)

            self.student_model.eval()
            with torch.no_grad():
                outputs = self.student_model.generate(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    max_new_tokens=gen_config.get('max_new_tokens', 256),
                    temperature=gen_config.get('temperature', 0.7),
                    top_p=gen_config.get('top_p', 0.9),
                    do_sample=gen_config.get('do_sample', True),
                    pad_token_id=self.student_tokenizer.eos_token_id,
                    use_cache=False
                )

            self.student_model.train()

            gen_tokens = outputs[0][inputs['input_ids'].shape[1]:]
            return self.student_tokenizer.decode(gen_tokens, skip_special_tokens=True)

        except Exception as e:
            logger.warning(f"Student generation failed: {e}")
            self.student_model.train()
            return ""

    def _create_reference_model(self):
        """Create a reference model for KL penalty and token-level rewards."""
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

    def _update_reference_model(self, tau: float = 0.98):
        """Update reference model with EMA of student weights."""
        if self.reference_model is None:
            return

        try:
            with torch.no_grad():
                for ref_param, student_param in zip(
                    self.reference_model.parameters(),
                    self.student_model.parameters()
                ):
                    ref_param.data.mul_(tau).add_(student_param.data, alpha=(1 - tau))

            logger.info(f"Reference model updated with tau={tau}")
        except Exception as e:
            logger.warning(f"Failed to update reference model: {e}")

    def _blend_student_with_reference(self, alpha: float = 0.3):
        """Blend student model weights with reference model."""
        if self.reference_model is None:
            return

        try:
            with torch.no_grad():
                for student_param, ref_param in zip(
                    self.student_model.parameters(),
                    self.reference_model.parameters()
                ):
                    student_param.data.mul_(1 - alpha).add_(ref_param.data, alpha=alpha)

            logger.info(f"Student model blended with reference (alpha={alpha})")
        except Exception as e:
            logger.warning(f"Failed to blend student with reference: {e}")

    def _restore_student_from_reference(self):
        """Restore student model from reference model."""
        if self.reference_model is None:
            return

        try:
            with torch.no_grad():
                for student_param, ref_param in zip(
                    self.student_model.parameters(),
                    self.reference_model.parameters()
                ):
                    student_param.data.copy_(ref_param.data)

            logger.info("Student model restored from reference")
        except Exception as e:
            logger.warning(f"Failed to restore student from reference: {e}")

    def _gpu_warmup(self, duration_seconds: int = 60):
        """Perform GPU warmup."""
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
            except Exception:
                pass

        logger.info(f"GPU warmup completed after {warmup_iterations} iterations")

    def _adjust_learning_rate(self, factor: float = 0.5, min_lr: float = 1e-7):
        """Adjust learning rate by a factor."""
        try:
            for group in self.optimizer.param_groups:
                old_lr = group['lr']
                new_lr = max(old_lr * factor, min_lr)
                group['lr'] = new_lr
            self.lr_reduction_count += 1
            logger.info(f"Learning rate adjusted: {old_lr:.2e} -> {new_lr:.2e}")
        except Exception as e:
            logger.warning(f"Failed to adjust learning rate: {e}")

    def _adaptive_kl_control(self):
        """Adaptive KL coefficient control based on KL divergence."""
        if not hasattr(self, 'last_avg_kl'):
            return

        kl = self.last_avg_kl
        self.kl_history.append(kl)

        # Keep only recent history
        if len(self.kl_history) > 100:
            self.kl_history = self.kl_history[-100:]

        # Adjust KL coefficient
        if kl > self.kl_target * 1.5:
            self.current_kl_coef = min(self.current_kl_coef * self.kl_growth, self.kl_coef_max)
            logger.info(f"KL too high ({kl:.4f}), increasing kl_coef to {self.current_kl_coef:.4f}")
        elif kl < self.kl_target * 0.5:
            self.current_kl_coef = max(self.current_kl_coef * self.kl_decay, self.kl_coef_min)
            logger.info(f"KL too low ({kl:.4f}), decreasing kl_coef to {self.current_kl_coef:.4f}")

    def _populate_task_buffer(self, monolingual_corpora: Dict[str, Dataset]):
        """Populate task buffer with Swedish tasks."""
        min_tasks = self.config.get('rl', {}).get('batch_size', 8) * 2
        max_attempts = min_tasks * 10
        attempts = 0

        while self.task_buffer.size < min_tasks and attempts < max_attempts:
            task = self._generate_swedish_task(monolingual_corpora)
            if task:
                self.task_buffer.insert(task)
            attempts += 1

        if self.task_buffer.size < min_tasks:
            logger.warning(
                f"Task buffer under-populated after {attempts} attempts: "
                f"{self.task_buffer.size}/{min_tasks} tasks"
            )

    def _generate_swedish_task(self, corpora: Dict[str, Dataset]) -> Optional[Task]:
        """Generate a Swedish task."""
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
        """Generate Swedish<->English translation task."""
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

        # Truncate to reasonable length
        source_text = source_text[:400]

        if target_lang == 'sv':
            prompt = f"Översätt till svenska:\n{source_text}"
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
        """Generate Swedish QA task."""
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

        prompt = f"Kontext: {context[:500]}\n\nFråga: Vad handlar texten om?\n\nSvar:"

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
        """Generate Swedish summarization task."""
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

        prompt = f"Sammanfatta följande text på svenska:\n\n{text[:600]}"

        return Task(
            task_type='summary',
            input_text=prompt,
            metadata={
                'language': 'sv',
                'passage': text[:600]
            },
            expected_success_rate=0.65
        )

    # ========== Checkpoint and evaluation methods ==========

    def _save_current_checkpoint(self, iteration: int):
        """Save rolling current checkpoint."""
        if self.current_checkpoint_dir.exists():
            shutil.rmtree(self.current_checkpoint_dir)

        self.current_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.student_model.save_pretrained(self.current_checkpoint_dir)
        self.student_tokenizer.save_pretrained(self.current_checkpoint_dir)

        metadata = {
            'iteration': iteration,
            'experiment': 'EXP-LOSS-RTO',
            'rto_enabled': self.rto_enabled,
            'rto_beta': self.rto_beta,
            'rto_metrics': self.rto_metrics.copy(),
            'timestamp': datetime.now().isoformat()
        }
        with open(self.current_checkpoint_dir / 'checkpoint_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Current checkpoint saved at iteration {iteration}")

    def _save_rolling_checkpoint(self, iteration: int):
        """Save rolling checkpoint (overwritten at next permanent checkpoint)."""
        if self.rolling_checkpoint_dir.exists():
            shutil.rmtree(self.rolling_checkpoint_dir)

        self.rolling_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.student_model.save_pretrained(self.rolling_checkpoint_dir)
        self.student_tokenizer.save_pretrained(self.rolling_checkpoint_dir)

        metadata = {
            'iteration': iteration,
            'experiment': 'EXP-LOSS-RTO',
            'rto_enabled': self.rto_enabled,
            'rto_metrics': self.rto_metrics.copy(),
            'checkpoint_type': 'rolling',
            'note': 'Rolling checkpoint - will be overwritten at next permanent checkpoint',
            'timestamp': datetime.now().isoformat()
        }
        with open(self.rolling_checkpoint_dir / 'checkpoint_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Rolling checkpoint saved at iteration {iteration}")

    def _cleanup_rolling_checkpoint(self):
        """Clean up rolling checkpoint after permanent checkpoint is saved."""
        if self.rolling_checkpoint_dir.exists():
            try:
                shutil.rmtree(self.rolling_checkpoint_dir)
                logger.info("Rolling checkpoint cleaned up")
            except Exception as e:
                logger.warning(f"Failed to clean up rolling checkpoint: {e}")

    def _save_best_model(self, iteration: int, reward: float):
        """Save the best model based on training reward."""
        if self.best_model_dir.exists():
            shutil.rmtree(self.best_model_dir)

        self.best_model_dir.mkdir(parents=True, exist_ok=True)
        self.student_model.save_pretrained(self.best_model_dir)
        self.student_tokenizer.save_pretrained(self.best_model_dir)

        metadata = {
            'iteration': iteration,
            'experiment': 'EXP-LOSS-RTO',
            'training_reward': float(reward),
            'rto_enabled': self.rto_enabled,
            'rto_metrics': self.rto_metrics.copy(),
            'note': 'Best model by training reward (EuroEval evaluation pending)',
            'timestamp': datetime.now().isoformat()
        }
        with open(self.best_model_dir / 'best_model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Best model saved at iteration {iteration} with reward {reward:.4f}")

    def _save_final_model(self):
        """Save final model at end of training."""
        final_dir = self.output_dir / 'final_model'
        if final_dir.exists():
            shutil.rmtree(final_dir)

        final_dir.mkdir(parents=True, exist_ok=True)
        self.student_model.save_pretrained(final_dir)
        self.student_tokenizer.save_pretrained(final_dir)

        metadata = {
            'iteration': self.iteration,
            'experiment': 'EXP-LOSS-RTO',
            'best_iteration': self.best_model_iteration,
            'best_reward': float(self.best_training_reward),
            'rto_enabled': self.rto_enabled,
            'rto_beta': self.rto_beta,
            'rto_metrics': self.rto_metrics.copy(),
            'timestamp': datetime.now().isoformat()
        }
        with open(final_dir / 'final_model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Final model saved at {final_dir}")

    def _log_training_metrics(self, iteration: int, loss: float, reward: float):
        """Log training metrics to file."""
        metrics_file = self.metrics_dir / 'training_metrics.csv'

        # Create header if file doesn't exist
        if not metrics_file.exists():
            with open(metrics_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'iteration', 'loss', 'reward', 'kl', 'kl_coef',
                    'rto_samples', 'ppo_clip_rate', 'timestamp'
                ])

        # Compute RTO metrics
        clip_rate = 0.0
        if self.rto_metrics['ppo_total_count'] > 0:
            clip_rate = self.rto_metrics['ppo_clip_count'] / self.rto_metrics['ppo_total_count']

        with open(metrics_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                iteration, loss, reward,
                getattr(self, 'last_avg_kl', 0.0),
                self.current_kl_coef,
                self.rto_metrics['total_samples'],
                clip_rate,
                datetime.now().isoformat()
            ])

    def _log_rto_summary(self):
        """Log summary of RTO metrics at end of training."""
        logger.info("=" * 60)
        logger.info("RTO Training Summary (EXP-LOSS-RTO)")
        logger.info("=" * 60)
        logger.info(f"Total samples processed: {self.rto_metrics['total_samples']}")

        if self.rto_metrics['total_samples'] > 0:
            avg_token_reward = self.rto_metrics['token_reward_sum'] / self.rto_metrics['total_samples']
            avg_gae_advantage = self.rto_metrics['gae_advantage_sum'] / self.rto_metrics['total_samples']
            logger.info(f"Avg token reward: {avg_token_reward:.4f}")
            logger.info(f"Avg GAE advantage: {avg_gae_advantage:.4f}")

        if self.rto_metrics['ppo_total_count'] > 0:
            clip_rate = self.rto_metrics['ppo_clip_count'] / self.rto_metrics['ppo_total_count']
            logger.info(f"PPO clip rate: {clip_rate:.3f}")

        logger.info("=" * 60)

    def register_checkpoint_for_eval(self, checkpoint_path: str, iteration: int):
        """Register a checkpoint for EuroEval evaluation."""
        eval_queue_file = self.metrics_dir / 'pending_eval_checkpoints.jsonl'

        entry = {
            'checkpoint_path': str(checkpoint_path),
            'iteration': iteration,
            'experiment': 'EXP-LOSS-RTO',
            'timestamp': datetime.now().isoformat(),
            'evaluated': False
        }

        with open(eval_queue_file, 'a') as f:
            f.write(json.dumps(entry) + '\n')

        logger.info(f"Registered checkpoint for evaluation: {checkpoint_path} (iteration {iteration})")

        # Submit evaluation job if enabled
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
            env = os.environ.copy()
            env['MODEL_PATH'] = eval_checkpoint_path
            env['RESULTS_FILE'] = str(self.metrics_dir / f'euroeval_iter_{iteration}.jsonl')

            result = subprocess.run(
                ['sbatch', str(eval_script)],
                capture_output=True,
                text=True,
                env=env
            )

            if result.returncode == 0:
                job_id = result.stdout.strip().split()[-1]
                logger.info(f"Submitted EuroEval job {job_id} for iteration {iteration}")
            else:
                logger.warning(f"Failed to submit EuroEval job: {result.stderr}")

        except Exception as e:
            logger.warning(f"Failed to submit EuroEval job: {e}")

    def log_evaluation_status(self):
        """Log status of pending evaluations."""
        eval_queue_file = self.metrics_dir / 'pending_eval_checkpoints.jsonl'

        if not eval_queue_file.exists():
            return

        pending = 0
        completed = 0

        with open(eval_queue_file, 'r') as f:
            for line in f:
                entry = json.loads(line)
                if entry.get('evaluated', False):
                    completed += 1
                else:
                    pending += 1

        logger.info(f"Evaluation status: {completed} completed, {pending} pending")

    def get_training_summary(self) -> Dict[str, Any]:
        """Get summary of training run."""
        clip_rate = 0.0
        if self.rto_metrics['ppo_total_count'] > 0:
            clip_rate = self.rto_metrics['ppo_clip_count'] / self.rto_metrics['ppo_total_count']

        return {
            'experiment': 'EXP-LOSS-RTO',
            'iterations_completed': self.iteration,
            'best_iteration': self.best_model_iteration,
            'best_reward': self.best_training_reward,
            'rto_config': {
                'enabled': self.rto_enabled,
                'beta': self.rto_beta,
                'gamma': self.rto_gamma,
                'gae_lambda': self.rto_gae_lambda,
                'clip_range': self.rto_clip_range,
                'sequence_weight': self.rto_sequence_weight,
            },
            'rto_metrics': {
                'total_samples': self.rto_metrics['total_samples'],
                'ppo_clip_rate': clip_rate,
            },
            'final_kl_coef': self.current_kl_coef,
            'output_dir': str(self.output_dir),
        }
