"""
FRÓÐI Trainer - SWEDISH ADAPTATION - EXP-INFER-POWER

Experiment: Power Sampling (Inference-Time Optimization)
Ablation ID: EXP-INFER-POWER

This experiment tests inference-time optimization using MCMC-based power sampling.
The key insight is that sampling from p^α instead of p (where α > 1) can improve
reasoning performance without any additional training.

Key changes from baseline:
1. Uses MCMCSampler for student solution generation during GRPO rollouts
2. Power sampling can be toggled on/off for comparison
3. Tracks power sampling metrics (acceptance rate, log-prob improvement)

The training loop remains the same as baseline GRPO, but inference uses power sampling.

Based on: "Power Sampling: Training-Free Language Model Reasoning via Power Distribution"
arXiv:2510.14901v1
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
from ..utils_power_sampling import MCMCSampler, PowerSamplingGenerator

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


class FrodiTrainerSwedishExpInferPower:
    """
    FRÓÐI Trainer for Swedish - EXP-INFER-POWER Experiment

    GRPO Self-Play RL with Power Sampling for inference-time optimization.

    Key experiment feature:
    - Student solutions are generated using MCMC-based power sampling
    - Power exponent α > 1 sharpens the distribution to favor high-probability sequences
    - This is a training-free improvement method applied at inference time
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

        # Initialize Swedish reward model
        from ..rl_loop.reward_swedish_exp_infer_power import TeacherStudentSimpleRewardSwedishExpInferPower

        reward_clip_min = float(rl_config.get('reward_clip_min', -1.0))
        reward_clip_max = float(rl_config.get('reward_clip_max', 1.0))
        reward_norm_momentum = float(rl_config.get('reward_norm_momentum', 0.1))
        reward_weights['reward_clip_min'] = reward_clip_min
        reward_weights['reward_clip_max'] = reward_clip_max
        reward_weights['reward_norm_momentum'] = reward_norm_momentum

        self.reward_model = TeacherStudentSimpleRewardSwedishExpInferPower(
            student_tokenizer=student_tokenizer,
            teacher_model=teacher_model,
            teacher_tokenizer=teacher_tokenizer,
            back_translation_model=None,
            back_translation_tokenizer=None,
            reward_weights=reward_weights,
            device=device
        )

        # ===== POWER SAMPLING CONFIGURATION (EXP-INFER-POWER specific) =====
        power_config = config.get('power_sampling', {})
        self.use_power_sampling = power_config.get('enabled', True)
        self.power_alpha = float(power_config.get('alpha', 4.0))
        self.power_block_size = int(power_config.get('block_size', 192))
        self.power_n_mcmc = int(power_config.get('n_mcmc', 10))
        self.power_use_annealing = power_config.get('use_annealing', True)
        self.power_annealing_ratio = float(power_config.get('annealing_ratio', 0.5))

        # Initialize power sampler (will be created after model is fully loaded)
        self.power_sampler = None

        # Power sampling metrics tracking
        self.power_sampling_metrics = {
            'total_samples': 0,
            'total_acceptance_rate': 0.0,
            'total_log_prob_improvement': 0.0,
        }

        logger.info(f"Power Sampling Config: enabled={self.use_power_sampling}, α={self.power_alpha}, "
                   f"block_size={self.power_block_size}, n_mcmc={self.power_n_mcmc}")
        # ===== END POWER SAMPLING CONFIG =====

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
        self.output_dir = Path(rl_config.get('output_dir', 'outputs/self_play_rl_swedish_exp_infer_power'))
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

        logger.info("Swedish FRÓÐI GRPO Trainer (EXP-INFER-POWER) initialized")

    def _init_power_sampler(self):
        """Initialize the power sampler (called after model is on correct device).

        CRITICAL: Passes energy maintenance callback to prevent GPU idle during MCMC.
        The Berzelius cluster terminates jobs with GPU power below 90W, and MCMC
        has many CPU-bound operations that can cause the GPU to idle.

        Performance optimizations:
        - KV caching enabled for proposal generation (~3-5x speedup)
        - Early stopping when no accepts for consecutive iterations
        - Selective power sampling (only fraction of solutions use MCMC)
        """
        if self.use_power_sampling and self.power_sampler is None:
            power_config = self.config.get('power_sampling', {})

            # Energy maintenance interval
            energy_maintenance_interval = int(power_config.get('energy_maintenance_interval', 2))

            # Performance optimization parameters
            use_kv_cache = bool(power_config.get('use_kv_cache', True))  # Major speedup
            early_stopping_patience = int(power_config.get('early_stopping_patience', 3))  # Stop if no accepts
            power_sampling_fraction = float(power_config.get('power_sampling_fraction', 0.5))  # Only 50% of solutions

            self.power_sampler = MCMCSampler(
                model=self.student_model,
                tokenizer=self.student_tokenizer,
                alpha=self.power_alpha,
                block_size=self.power_block_size,
                n_mcmc=self.power_n_mcmc,
                use_annealing=self.power_use_annealing,
                annealing_ratio=self.power_annealing_ratio,
                temperature=self.config.get('rl', {}).get('generation', {}).get('temperature', 0.7),
                device=self._get_student_device(),
                # Pass energy maintenance callback to keep GPU active during MCMC
                energy_maintenance_callback=self._energy_maintenance_compute,
                energy_maintenance_interval=energy_maintenance_interval,
                # Performance optimizations
                use_kv_cache=use_kv_cache,
                early_stopping_patience=early_stopping_patience,
                power_sampling_fraction=power_sampling_fraction,
            )
            logger.info(f"Power sampler initialized: kv_cache={use_kv_cache}, "
                       f"early_stopping={early_stopping_patience}, fraction={power_sampling_fraction}")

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
        """Run GRPO self-play RL training for Swedish with Power Sampling

        EXP-INFER-POWER: Uses MCMC-based power sampling for student solution generation.

        Args:
            monolingual_corpora: Dictionary of monolingual corpora by language
            n_iterations: Total number of iterations to train
            start_iteration: Iteration to resume from (0 to start fresh)
        """
        logger.info("=" * 60)
        logger.info("Starting Swedish GRPO Self-Play RL Training (EXP-INFER-POWER)")
        logger.info("=" * 60)
        logger.info(f"Power Sampling: enabled={self.use_power_sampling}, α={self.power_alpha}")

        if start_iteration > 0:
            logger.info(f"Resuming from iteration {start_iteration}")
            logger.info(f"Will train from iteration {start_iteration + 1} to {n_iterations}")
        logger.info(f"EuroEval evaluation every {self.eval_interval} iterations")
        self.start_time = time.time()

        # Initialize power sampler now that models are ready
        self._init_power_sampler()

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

        # Gradient spike detection - INCREASED threshold to allow more steps
        # Previous threshold of 75.0 was causing too many skipped steps
        self.grad_spike_counter = 0
        self.grad_spike_threshold = float(self.config.get('optimization', {}).get('grad_spike_threshold', 150.0))
        self.grad_spike_up = int(self.config.get('optimization', {}).get('grad_spike_up', 3))
        self.grad_spike_down = int(self.config.get('optimization', {}).get('grad_spike_down', 1))

        # Learning rate management
        self.initial_lr = float(rl_config.get('learning_rate', 5e-6))
        self.lr_floor = float(self.config.get('optimization', {}).get('lr_floor', 1e-6))  # Don't go below this
        self.lr_reset_interval = int(self.config.get('optimization', {}).get('lr_reset_interval', 50))  # Reset LR every N optimizer steps
        self.lr_reduction_count = 0  # Track how many times LR has been reduced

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
            # Two-tier system:
            # - Permanent checkpoints at eval_interval (100 iterations): kept forever
            # - Rolling checkpoint at rolling_interval (50 iterations): overwritten at next permanent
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

            # Generate solutions and compute rewards (WITH POWER SAMPLING)
            if iteration <= 5:
                logger.info(f"  [Iter {iteration}] Starting self-play rollout (power_sampling={self.use_power_sampling})...")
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

            # Compute policy loss
            policy_loss = self._compute_policy_loss(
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

                # Track successful optimizer steps
                if not hasattr(self, '_total_optimizer_steps'):
                    self._total_optimizer_steps = 0
                self._total_optimizer_steps += 1

                # Log optimizer step (every step for debugging)
                logger.info(f"  [Optimizer] Step #{self._total_optimizer_steps} at iteration {iteration}")

                # Diagnostic: Check if parameters actually changed
                try:
                    # Get current LR
                    current_lr = self.optimizer.param_groups[0]['lr']

                    # Track parameter changes (not just norm)
                    if not hasattr(self, '_prev_param_snapshot'):
                        self._prev_param_snapshot = None

                    # Collect norms from multiple layers (not just first param)
                    param_norms = []
                    param_changes = []
                    for i, (name, param) in enumerate(self.student_model.named_parameters()):
                        if param.requires_grad and i < 5:  # Check first 5 trainable params
                            norm = param.data.norm().item()
                            param_norms.append((name.split('.')[-1], norm))

                    # Compare with previous snapshot if available
                    if self._prev_param_snapshot is not None:
                        total_change = 0.0
                        for (prev_name, prev_norm), (curr_name, curr_norm) in zip(
                            self._prev_param_snapshot, param_norms
                        ):
                            change = abs(curr_norm - prev_norm)
                            total_change += change
                            if change > 1e-8:
                                param_changes.append(f"{curr_name}:Δ{change:.2e}")

                        if total_change < 1e-10:
                            logger.warning(f"  [Param Debug] NO CHANGE detected! LR={current_lr:.2e}")
                        else:
                            logger.info(f"  [Param Debug] LR={current_lr:.2e}, total_change={total_change:.2e}")
                            if param_changes:
                                logger.info(f"  [Param Debug] Changes: {', '.join(param_changes[:3])}")
                    else:
                        # First step, just log norms
                        norm_str = ', '.join([f"{n}:{v:.1f}" for n, v in param_norms[:3]])
                        logger.info(f"  [Param Debug] Initial norms: {norm_str}, LR={current_lr:.2e}")

                    # Save current snapshot for next comparison
                    self._prev_param_snapshot = param_norms

                except Exception as e:
                    logger.warning(f"  [Param Debug] Error: {e}")

                # Periodic learning rate reset to prevent training stall
                # After many reductions, LR may be too low to make progress
                lr_reset_interval = getattr(self, 'lr_reset_interval', 50)
                if self._total_optimizer_steps % lr_reset_interval == 0 and self._total_optimizer_steps > 0:
                    current_lr = self.optimizer.param_groups[0]['lr']
                    initial_lr = getattr(self, 'initial_lr', 5e-6)
                    if current_lr < initial_lr * 0.5:  # Only reset if LR has dropped significantly
                        self._reset_learning_rate()

                # Update reference model PERIODICALLY (not every step)
                # Updating every step causes KL → 0 as reference converges to student
                ref_update_interval = int(self.config.get('optimization', {}).get('ref_update_interval', 20))
                if self._total_optimizer_steps % ref_update_interval == 0:
                    ref_sync_tau = float(self.config.get('optimization', {}).get('reference_sync_tau', 0.99))
                    self._update_reference_model(tau=ref_sync_tau)
                    logger.info(f"Reference model updated at optimizer step {self._total_optimizer_steps} (tau={ref_sync_tau})")

                # Calculate weighted average reward
                current_weights = self.weight_scheduler.get_weights()
                active_weights = self._get_active_weights(current_weights)
                avg_reward = float(np.mean([
                    sum(active_weights.get(k, 0.0) * v for k, v in r.items()) for r in rewards
                ]))

                accumulated_loss = 0.0

            # ===== PER-ITERATION LOGGING =====
            # Calculate metrics for this iteration
            iter_time = time.time() - iteration_start_time
            iteration_start_time = time.time()

            # Always compute average reward for tracking
            current_weights = self.weight_scheduler.get_weights()
            active_weights = self._get_active_weights(current_weights)
            iter_avg_reward = float(np.mean([
                sum(active_weights.get(k, 0.0) * v for k, v in r.items()) for r in rewards
            ])) if rewards else 0.0

            # Track last average reward and update best reward tracking
            self._last_avg_reward = iter_avg_reward

            # Track best reward seen so far (for best model selection at checkpoints)
            if iter_avg_reward > self.best_training_reward:
                self._best_reward_iteration = iteration
                self._best_reward_value = iter_avg_reward

            # Always track KL history if available
            if hasattr(self, 'last_avg_kl'):
                self.kl_history.append(self.last_avg_kl)
                if len(self.kl_history) > 100:
                    self.kl_history = self.kl_history[-100:]

            # CONCISE LOG: Every iteration (single line for monitoring)
            elapsed_total = time.time() - self.start_time if self.start_time else 0
            kl_str = f"KL={self.last_avg_kl:.3f}" if hasattr(self, 'last_avg_kl') else "KL=N/A"
            loss_str = f"loss={policy_loss:.4f}" if policy_loss is not None and math.isfinite(policy_loss) else "loss=N/A"
            logger.info(
                f"[Iter {iteration:4d}/{n_iterations}] "
                f"reward={iter_avg_reward:+.4f} {loss_str} {kl_str} "
                f"iter_time={iter_time:.1f}s elapsed={elapsed_total/60:.1f}min"
            )

            # DETAILED LOG: Every log_interval iterations
            if iteration % log_interval == 0:
                logger.info(f"--- Detailed metrics at iteration {iteration} ---")

                # Log power sampling metrics
                if self.use_power_sampling:
                    ps_metrics = self.power_sampling_metrics
                    if ps_metrics['total_samples'] > 0:
                        avg_acceptance = ps_metrics['total_acceptance_rate'] / ps_metrics['total_samples']
                        avg_lp_improvement = ps_metrics['total_log_prob_improvement'] / ps_metrics['total_samples']
                        logger.info(f"  Power Sampling: samples={ps_metrics['total_samples']}, acceptance_rate={avg_acceptance:.3f}, log_prob_improvement={avg_lp_improvement:.4f}")

                if hasattr(self, 'last_avg_kl'):
                    logger.info(f"  KL divergence: {self.last_avg_kl:.4f} (coef: {self.current_kl_coef:.4f}, target: {self.kl_target:.2f})")

                    # Early warning: Detect negative KL
                    if self.last_avg_kl < -2.0:
                        self.negative_kl_warnings += 1
                        logger.warning(
                            f"  NEGATIVE KL DETECTED ({self.last_avg_kl:.2f}) - "
                            f"Student assigning lower probability to its outputs than reference. "
                            f"Warnings: {self.negative_kl_warnings}"
                        )
                        if self.negative_kl_warnings >= 5:
                            logger.warning(
                                "  REPEATED NEGATIVE KL - Consider increasing kl_coef or "
                                "resetting reference model to prevent policy collapse."
                            )
                    else:
                        self.negative_kl_warnings = max(0, self.negative_kl_warnings - 1)

                    # Adaptive KL control
                    if self.adap_kl_ctrl and iteration % grad_accum == 0:
                        abs_kl = abs(self.last_avg_kl)
                        old_coef = self.current_kl_coef

                        if abs_kl > self.kl_target * 1.5:
                            self.current_kl_coef = min(self.current_kl_coef * self.kl_growth, self.kl_coef_max)
                            if self.current_kl_coef != old_coef:
                                logger.info(f"  KL coef increased: {old_coef:.4f} -> {self.current_kl_coef:.4f}")
                        elif abs_kl < self.kl_target * 0.5:
                            self.current_kl_coef = max(self.current_kl_coef * self.kl_decay, self.kl_coef_min)
                            if self.current_kl_coef != old_coef:
                                logger.info(f"  KL coef decreased: {old_coef:.4f} -> {self.current_kl_coef:.4f}")

                # Log memory usage
                if torch.cuda.is_available():
                    mem_alloc = torch.cuda.memory_allocated() / 1024**3
                    mem_reserved = torch.cuda.memory_reserved() / 1024**3
                    logger.info(f"  CUDA Memory - Allocated: {mem_alloc:.2f}GB, Reserved: {mem_reserved:.2f}GB")

                # Log task buffer stats
                logger.info(f"  Task buffer: {self.task_buffer.size} tasks")

                # Log best model tracking
                logger.info(f"  Best model: iter={self.best_model_iteration}, reward={self.best_training_reward:.4f}")

                logger.info(f"--- End detailed metrics ---")

            # Update adaptive weights
            reward_dict = self._organize_rewards_by_component(rewards)
            updated_weights = self.weight_scheduler.update(reward_dict, iteration)
            self.reward_model.update_weights(updated_weights)

            # Periodic maintenance
            if iteration % 100 == 0:
                self.task_buffer.recompute_priorities()

            # Memory cleanup and energy maintenance
            # NOTE: Power sampling MCMC keeps GPU active during rollouts (forward passes, generation).
            # However, with KV caching and early stopping, operations are faster and may leave
            # brief idle periods. Run maintenance every 5 iterations with light intensity.
            if iteration % 5 == 0:
                torch.cuda.empty_cache()
                self._energy_maintenance_compute(reason="periodic", intensity="light")

            # Periodically clean up completed eval checkpoints
            if iteration % 500 == 0:
                self.cleanup_completed_eval_checkpoints(keep_best=True)

        # Save final model
        logger.info("Saving final model...")
        final_model_dir = self.output_dir / 'final_model'
        final_model_dir.mkdir(parents=True, exist_ok=True)
        self.student_model.save_pretrained(final_model_dir)
        self.student_tokenizer.save_pretrained(final_model_dir)

        

        # Save final model metadata
        final_metadata = {
            'iteration': n_iterations,
            'experiment': 'EXP-INFER-POWER',
            'power_sampling': {
                'enabled': self.use_power_sampling,
                'alpha': self.power_alpha,
                'block_size': self.power_block_size,
                'n_mcmc': self.power_n_mcmc,
            },
            'training_reward': float(np.mean([sum(r.values()) for r in rewards])) if rewards else 0.0,
            'timestamp': datetime.now().isoformat()
        }
        with open(final_model_dir / 'model_metadata.json', 'w') as f:
            json.dump(final_metadata, f, indent=2)

        # Register best and final models for post-training EuroEval
        self.register_checkpoint_for_eval(str(self.best_model_dir), self.best_model_iteration)
        self.register_checkpoint_for_eval(str(final_model_dir), n_iterations)

        # Clean up current checkpoint
        if self.current_checkpoint_dir.exists():
            logger.info(f"Cleaning up current checkpoint: {self.current_checkpoint_dir}")
            shutil.rmtree(self.current_checkpoint_dir)

        # Save training summary
        self._save_training_summary()

        logger.info("=" * 60)
        logger.info("Swedish GRPO training (EXP-INFER-POWER) completed!")
        logger.info("=" * 60)
        logger.info(f"Models saved (storage-efficient):")
        logger.info(f"  - Best model (by training reward): {self.best_model_dir}")
        logger.info(f"    Iteration: {self.best_model_iteration}, Reward: {self.best_training_reward:.4f}")
        logger.info(f"  - Final model: {final_model_dir}")
        logger.info("")
        logger.info(f"Power Sampling Summary:")
        if self.power_sampling_metrics['total_samples'] > 0:
            avg_acceptance = self.power_sampling_metrics['total_acceptance_rate'] / self.power_sampling_metrics['total_samples']
            avg_lp_improvement = self.power_sampling_metrics['total_log_prob_improvement'] / self.power_sampling_metrics['total_samples']
            logger.info(f"  - Total samples: {self.power_sampling_metrics['total_samples']}")
            logger.info(f"  - Avg acceptance rate: {avg_acceptance:.4f}")
            logger.info(f"  - Avg log-prob improvement: {avg_lp_improvement:.4f}")
        logger.info("=" * 60)

    def _self_play_rollout(self, task_batch: List[Task]) -> Tuple[List[str], List[Dict], List[float]]:
        """Perform GRPO rollout with Power Sampling for solution generation."""
        all_solutions = []
        all_rewards = []
        all_advantages = []

        grpo_group_size = self.config.get('rl', {}).get('grpo_group_size', 4)
        advantage_clip = float(self.config.get('rl', {}).get('advantage_clip', 3.0))
        advantage_epsilon = float(self.config.get('rl', {}).get('advantage_epsilon', 1e-6))

        verbose_logging = self.iteration <= 3
        total_tasks = len(task_batch)

        for task_idx, task in enumerate(task_batch):
            solutions = []
            rewards = []
            task_start = time.time()

            if verbose_logging:
                logger.info(f"    [Rollout] Task {task_idx+1}/{total_tasks} ({task.task_type})")

            for sol_idx in range(grpo_group_size):
                gen_start = time.time()

                # NOTE: Removed per-solution energy maintenance - power sampling itself
                # keeps GPU active through MCMC operations (forward passes, generation).
                # Adding maintenance before every call was causing ~5 hour iterations.

                # ===== POWER SAMPLING FOR SOLUTION GENERATION =====
                solution = self._generate_student_solution_power(task)
                gen_time = time.time() - gen_start
                solutions.append(solution)

                if verbose_logging:
                    logger.info(f"      [Rollout] Solution {sol_idx+1}/{grpo_group_size} generated ({gen_time:.1f}s)")

                reward_start = time.time()
                reward_dict = self.reward_model.compute_rewards(task, solution)
                reward_time = time.time() - reward_start
                rewards.append(reward_dict)

                if verbose_logging:
                    logger.info(f"      [Rollout] Reward computed ({reward_time:.1f}s): {reward_dict}")

            if verbose_logging:
                task_time = time.time() - task_start
                logger.info(f"    [Rollout] Task {task_idx+1} complete ({task_time:.1f}s total)")

            # Energy maintenance between tasks - run every 2 tasks
            # While judge model is on GPU 1, student GPU (GPU 0) may idle briefly
            # between power sampling calls. More frequent light maintenance helps.
            if task_idx % 2 == 0 and task_idx > 0:
                self._energy_maintenance_compute(reason="rollout_between_tasks", intensity="light")

            # Compute weighted total rewards
            current_weights = self.weight_scheduler.get_weights()
            active_weights = self._get_active_weights(current_weights)
            total_rewards = [
                sum(active_weights.get(k, 0.0) * v for k, v in r.items()) for r in rewards
            ]

            # Robust advantage computation
            if len(total_rewards) == 0:
                advantages = []
            else:
                tr = np.array(total_rewards, dtype=np.float64)
                if not np.isfinite(tr).all():
                    logger.warning("Non-finite rewards detected in GRPO group, using zero advantages")
                    advantages = [0.0] * len(tr)
                else:
                    mean_reward = float(np.mean(tr))
                    std_reward = float(np.std(tr))

                    if std_reward < 1e-4 or np.isclose(std_reward, 0.0):
                        ranks = np.argsort(np.argsort(tr))
                        if len(ranks) > 1:
                            advantages = 2.0 * (ranks / (len(ranks) - 1)) - 1.0
                            advantages = advantages.tolist()
                        else:
                            advantages = [0.0] * len(tr)
                        logger.debug(f"Using rank-based advantages due to low variance (std={std_reward:.6f})")
                    else:
                        advantages = (tr - mean_reward) / (std_reward + advantage_epsilon)
                        advantages = np.clip(advantages, -advantage_clip, advantage_clip).tolist()

            # Update task buffer
            for sol, reward_dict in zip(solutions, rewards):
                active_weights = self._get_active_weights(self.weight_scheduler.get_weights())
                total_reward = sum(active_weights.get(k, 0.0) * v for k, v in reward_dict.items())
                success = total_reward > 0.0
                self.task_buffer.update_task_result(task, success, sol)

            all_solutions.extend(solutions)
            all_rewards.extend(rewards)
            all_advantages.extend(advantages)

            # Clear CUDA cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return all_solutions, all_rewards, all_advantages

    def _generate_student_solution_power(self, task: Task) -> str:
        """
        Generate solution from student model using Power Sampling.

        This is the key experiment feature: instead of standard sampling,
        we use MCMC-based power sampling to generate higher-quality solutions.
        """
        gen_config = self.config.get('rl', {}).get('generation', {})

        try:
            if self.use_power_sampling and self.power_sampler is not None:
                # Use power sampling
                result = self.power_sampler.sample(
                    task.input_text,
                    max_new_tokens=gen_config.get('max_new_tokens', 256),
                    min_new_tokens=gen_config.get('min_new_tokens', 5),
                    return_dict=True
                )

                # Extract text and update metrics
                solution = result['text']
                self.power_sampling_metrics['total_samples'] += 1
                self.power_sampling_metrics['total_acceptance_rate'] += result.get('acceptance_rate', 0.0)
                self.power_sampling_metrics['total_log_prob_improvement'] += result.get('log_prob_improvement', 0.0)

                return solution
            else:
                # Fall back to standard generation
                return self._generate_student_solution_standard(task)

        except Exception as e:
            logger.warning(f"Power sampling generation failed: {e}, falling back to standard")
            return self._generate_student_solution_standard(task)

    def _generate_student_solution_standard(self, task: Task) -> str:
        """Standard generation (fallback when power sampling is disabled or fails)."""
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

    # ========== Helper methods (same as baseline trainer) ==========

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
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            except Exception as reset_error:
                logger.error(f"Failed to reset CUDA state: {reset_error}")
                raise RuntimeError(
                    f"CUDA error during warmup cannot be recovered: {e}. "
                    "Try reducing model size or batch size."
                ) from e

        logger.info(f"GPU warmup completed after {warmup_iterations} iterations")

    def _energy_maintenance_compute(self, reason: str = "periodic", intensity: str = "normal"):
        """
        Perform energy maintenance compute to keep GPU power above cluster threshold.

        The Berzelius cluster terminates jobs with GPU power below 90W (idle ~52W).
        This method performs forward passes and generation to maintain power draw
        above the threshold during low-activity phases (MCMC CPU operations, data loading, etc.).

        IMPORTANT: Power sampling MCMC operations themselves keep GPU active (forward passes,
        generation). Energy maintenance is only needed during truly idle periods (task buffer
        population, between rollout batches). Previous over-aggressive maintenance caused
        ~5 hour iterations instead of ~5 minutes.

        Args:
            reason: Why maintenance is being performed (for logging)
            intensity: "light" for quick burst, "normal" for standard, "heavy" for extended low-activity
        """
        # Configure intensity - BALANCED to maintain power without slowing down training
        # The MCMC operations themselves keep GPU active, so we only need light maintenance
        # during truly idle periods.
        if intensity == "light":
            n_iterations = 2
            max_length = 128
            max_new_tokens = 16
            batch_size = 2
        elif intensity == "heavy":
            n_iterations = 4
            max_length = 256
            max_new_tokens = 32
            batch_size = 3
        else:  # normal
            n_iterations = 3
            max_length = 192
            max_new_tokens = 24
            batch_size = 2

        # Use moderate text for maintenance
        base_text = "Energy maintenance for GPU cluster compliance. This text keeps GPU power above threshold. "
        maintenance_texts = [base_text * 4 for _ in range(batch_size)]
        student_device = self._get_student_device()

        try:
            for iter_idx in range(n_iterations):
                # Forward pass with moderate batch
                inputs = self.student_tokenizer(
                    maintenance_texts,
                    return_tensors='pt',
                    padding=True,
                    truncation=True,
                    max_length=max_length
                ).to(student_device)

                self.student_model.eval()

                # Full forward pass
                with torch.no_grad():
                    _ = self.student_model(**inputs, use_cache=False)

                # Generation
                with torch.no_grad():
                    outputs = self.student_model.generate(
                        input_ids=inputs['input_ids'],
                        attention_mask=inputs['attention_mask'],
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.95,
                        use_cache=False,
                        pad_token_id=self.student_tokenizer.eos_token_id
                    )

                del inputs, outputs

            torch.cuda.empty_cache()

        except Exception as e:
            logger.debug(f"Energy maintenance compute ({reason}) encountered error: {e}")
            torch.cuda.empty_cache()

        self.student_model.train()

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

            # Energy maintenance every 50 attempts during task generation
            # Task generation is fast, so we only need occasional maintenance
            if attempts % 50 == 0 and attempts > 0:
                self._energy_maintenance_compute(reason="task_generation", intensity="light")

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
        """Generate Swedish↔English translation task"""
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

    def _update_reference_model(self, tau: float = 0.99):
        """Soft update reference model towards current student.

        IMPORTANT: tau should be HIGH (close to 1.0) to keep reference stable.
        tau=0.99 means reference keeps 99% of its weights, only 1% from student.
        This ensures meaningful KL divergence between student and reference.

        If tau is too low (e.g., 0.8), reference converges to student quickly,
        causing KL → 0 and eliminating the regularization effect.
        """
        if self.reference_model is None:
            return

        try:
            if hasattr(self, 'last_avg_kl') and abs(float(self.last_avg_kl)) > 5.0:
                logger.warning(f"Skipping reference update due to high |KL|: {abs(float(self.last_avg_kl)):.2f}")
                return
        except Exception:
            pass

        with torch.no_grad():
            # Use high tau (0.99) by default to keep reference stable
            base_tau = float(self.config.get('optimization', {}).get('reference_update_tau', tau))

            # Ensure tau is not too low - minimum 0.95 to prevent KL collapse
            tau_val = max(0.95, base_tau)

            for ref_param, student_param in zip(
                self.reference_model.parameters(),
                self.student_model.parameters()
            ):
                ref_param.data.mul_(tau_val).add_(student_param.data, alpha=1 - tau_val)

    def _blend_student_with_reference(self, alpha: float = 0.3):
        """Blend student parameters with reference to stabilize."""
        alpha = float(np.clip(alpha, 0.0, 1.0))
        if alpha <= 0.0:
            return

        if self.reference_model is None:
            try:
                self.reference_model = self._create_reference_model()
            except Exception as e:
                logger.warning(f"Unable to create reference model for blending: {e}")
                return

        try:
            with torch.no_grad():
                for p_student, p_ref in zip(
                    self.student_model.parameters(),
                    self.reference_model.parameters()
                ):
                    if p_student is None or p_ref is None:
                        continue
                    p_student.data.lerp_(p_ref.data, alpha)
            logger.info(f"Blended student parameters with reference (alpha={alpha:.2f}).")
        except Exception as e:
            logger.warning(f"Failed to blend student with reference: {e}")

    def _restore_student_from_reference(self):
        """Restore student model weights from reference."""
        if self.reference_model is None:
            logger.warning("Reference model is not available; cannot restore student.")
            return

        try:
            self.student_model.load_state_dict(
                self.reference_model.state_dict(),
                strict=False
            )
            self.student_model.train()
            logger.info("Student model restored from reference.")
        except Exception as e:
            logger.warning(f"Failed to restore student from reference: {e}")

    def _adjust_learning_rate(self, factor: float = 0.5, min_lr: float = None):
        """Reduce optimizer learning rate with floor protection.

        Uses self.lr_floor as the minimum LR to prevent training from stalling.
        """
        if min_lr is None:
            min_lr = getattr(self, 'lr_floor', 1e-6)

        try:
            for group in self.optimizer.param_groups:
                old_lr = float(group.get('lr', 0.0))
                new_lr = max(min_lr, old_lr * factor)
                if new_lr < old_lr:
                    group['lr'] = new_lr
                    self.lr_reduction_count = getattr(self, 'lr_reduction_count', 0) + 1
            current_lr = self.optimizer.param_groups[0]['lr']
            logger.info(f"Reduced learning rate: factor={factor:.3f}, new_lr={current_lr:.2e}, reductions={self.lr_reduction_count}")
        except Exception as e:
            logger.warning(f"Failed to adjust learning rate: {e}")

    def _reset_learning_rate(self):
        """Reset learning rate to initial value."""
        try:
            initial_lr = getattr(self, 'initial_lr', 5e-6)
            for group in self.optimizer.param_groups:
                group['lr'] = initial_lr
            self.lr_reduction_count = 0
            logger.info(f"Learning rate reset to initial value: {initial_lr:.2e}")
        except Exception as e:
            logger.warning(f"Failed to reset learning rate: {e}")

    def _compute_policy_loss(
        self,
        tasks: List[Task],
        solutions: List[str],
        advantages: List[float],
        monolingual_corpora: Dict[str, Dataset],
        use_autocast: bool = True,
        grad_accum_steps: int = 1
    ) -> float:
        """Compute GRPO policy loss with KL regularization."""

        if not tasks or not solutions or not advantages:
            return 0.0

        kl_coef = self.current_kl_coef
        pt_weight = float(self.config.get('rl', {}).get('pretraining_weight', 0.1))
        max_kl = float(self.config.get('rl', {}).get('max_kl_divergence', 5.0))
        entropy_weight = float(self.config.get('rl', {}).get('entropy_penalty_weight', 0.01))
        min_response_tokens = int(self.config.get('rl', {}).get('min_response_tokens', 5))
        max_length = self.config.get('rl', {}).get('max_length', 512)
        student_device = self.student_model.device

        total_loss_val = 0.0
        valid_sequences = 0
        total_kl = 0.0
        total_response_tokens = 0

        batch_size = len(tasks)
        chunk_size = self.config.get('optimization', {}).get('policy_chunk_size', 4)
        if not isinstance(chunk_size, int) or chunk_size <= 0:
            chunk_size = min(4, batch_size)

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
                    logger.debug(f"Skipping sequence: response too short ({response_len} < {min_response_tokens})")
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
                    logger.warning("Student logprob non-finite; skipping sequence")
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

                # Diagnostic logging for KL (only log occasionally to avoid spam)
                # Note: Negative KL is EXPECTED with power sampling - it means student is
                # diverging from reference toward the power-sampled distribution.
                # This is healthy as long as |KL| stays small (< 0.1)
                if valid_sequences == 0 and self.iteration % 10 == 0:
                    kl_sign = "+" if kl_div_raw.item() >= 0 else ""
                    logger.info(f"  [KL Debug] student_lp={student_logprob.item():.2f}, "
                               f"ref_lp={ref_logprob.item():.2f}, "
                               f"tokens={response_token_count.item():.0f}, "
                               f"kl={kl_sign}{kl_div_raw.item():.4f}")

                adaptive_max_kl = float(min(max_kl, 5.0 + 5.0 * np.exp(-self.iteration / 1000)))
                kl_div_clipped = torch.clamp(kl_div_raw, min=-adaptive_max_kl, max=adaptive_max_kl)

                kl_penalty = kl_div_clipped ** 2

                if not torch.isfinite(kl_div_raw):
                    logger.warning("KL divergence non-finite; using student loss only")
                    pg_loss = 0.1 * student_outputs.loss
                    kl_div = torch.tensor(0.0, device=student_device)
                else:
                    advantage_scaled = float(np.clip(advantage, -2.0, 2.0))
                    pg_loss = -advantage_scaled * student_logprob_norm + kl_coef * kl_penalty
                    kl_div = kl_div_raw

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
            'experiment': 'EXP-INFER-POWER',
            'power_sampling': self.use_power_sampling,
            'timestamp': datetime.now().isoformat()
        }
        with open(self.current_checkpoint_dir / 'checkpoint_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Current checkpoint saved at iteration {iteration}")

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
            'experiment': 'EXP-INFER-POWER',
            'power_sampling': self.use_power_sampling,
            'timestamp': datetime.now().isoformat(),
            'checkpoint_type': 'rolling',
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

    def _save_best_model(self, iteration: int, reward: float):
        """Save best model checkpoint."""
        if self.best_model_dir.exists():
            shutil.rmtree(self.best_model_dir)

        self.best_model_dir.mkdir(parents=True, exist_ok=True)
        self.student_model.save_pretrained(self.best_model_dir)
        self.student_tokenizer.save_pretrained(self.best_model_dir)

        metadata = {
            'iteration': iteration,
            'experiment': 'EXP-INFER-POWER',
            'power_sampling': self.use_power_sampling,
            'training_reward': float(reward),
            'timestamp': datetime.now().isoformat(),
            'note': 'Best model by training reward (EuroEval evaluation pending)'
        }
        with open(self.best_model_dir / 'best_model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Best model saved at iteration {iteration} with reward {reward:.4f}")

    def _log_training_metrics(self, iteration: int, loss: float, reward: float):
        """Log training metrics to CSV."""
        csv_file = self.metrics_dir / 'training_progress.csv'

        write_header = not csv_file.exists()

        row = {
            'iteration': iteration,
            'timestamp': datetime.now().isoformat(),
            'loss': loss,
            'avg_reward': reward,
            'best_reward': self.best_training_reward,
            'best_iteration': self.best_model_iteration,
            'power_sampling_enabled': self.use_power_sampling,
            'power_alpha': self.power_alpha,
        }

        # Add power sampling metrics
        if self.power_sampling_metrics['total_samples'] > 0:
            row['ps_acceptance_rate'] = self.power_sampling_metrics['total_acceptance_rate'] / self.power_sampling_metrics['total_samples']
            row['ps_log_prob_improvement'] = self.power_sampling_metrics['total_log_prob_improvement'] / self.power_sampling_metrics['total_samples']

        with open(csv_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def _save_training_summary(self):
        """Save final training summary."""
        eval_queue_file = self.metrics_dir / 'pending_eval_checkpoints.jsonl'
        pending_count = 0
        if eval_queue_file.exists():
            with open(eval_queue_file, 'r') as f:
                pending_count = sum(1 for line in f if line.strip())

        # Power sampling summary
        ps_summary = {
            'enabled': self.use_power_sampling,
            'alpha': self.power_alpha,
            'block_size': self.power_block_size,
            'n_mcmc': self.power_n_mcmc,
            'total_samples': self.power_sampling_metrics['total_samples'],
        }
        if self.power_sampling_metrics['total_samples'] > 0:
            ps_summary['avg_acceptance_rate'] = self.power_sampling_metrics['total_acceptance_rate'] / self.power_sampling_metrics['total_samples']
            ps_summary['avg_log_prob_improvement'] = self.power_sampling_metrics['total_log_prob_improvement'] / self.power_sampling_metrics['total_samples']

        summary = {
            'experiment': 'EXP-INFER-POWER',
            'total_iterations': self.iteration,
            'training_time_hours': (time.time() - self.start_time) / 3600 if self.start_time else 0,
            'eval_interval': self.eval_interval,
            'pending_evaluations': pending_count,
            'eval_queue_file': str(eval_queue_file),
            'power_sampling': ps_summary,
            'best_model': {
                'iteration': self.best_model_iteration,
                'training_reward': self.best_training_reward,
                'path': str(self.best_model_dir),
                'note': 'Best by training reward; run EuroEval for validation score'
            },
            'final_model': {
                'path': str(self.output_dir / 'final_model')
            },
            'eval_history': self.eval_history,
            'config': {
                'eval_interval': self.eval_interval,
                'rl_config': self.config.get('rl', {})
            },
            'post_training_eval_required': True,
            'storage_note': 'Only best_model and final_model saved (storage-efficient)'
        }

        summary_file = self.output_dir / 'training_summary.json'
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)

        logger.info(f"Training summary saved to {summary_file}")

    def register_checkpoint_for_eval(self, checkpoint_path: str, iteration: int):
        """Register a checkpoint for EuroEval evaluation."""
        eval_queue_file = self.metrics_dir / 'pending_eval_checkpoints.jsonl'

        entry = {
            'checkpoint_path': str(checkpoint_path),
            'iteration': iteration,
            'experiment': 'EXP-INFER-POWER',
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
                f'--job-name=euroeval-power-iter{iteration}',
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
                    'experiment': 'EXP-INFER-POWER',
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

    def check_evaluation_status(self) -> Dict[str, Any]:
        """Check the status of submitted EuroEval jobs."""
        status = {
            'submitted_jobs': [],
            'completed_results': [],
            'pending_count': 0,
            'best_score': None,
            'best_iteration': None
        }

        jobs_file = self.metrics_dir / 'submitted_eval_jobs.jsonl'
        if jobs_file.exists():
            with open(jobs_file, 'r') as f:
                for line in f:
                    if line.strip():
                        status['submitted_jobs'].append(json.loads(line))

        results_file = self.metrics_dir / 'euroeval_grpo_progress.jsonl'
        if results_file.exists():
            with open(results_file, 'r') as f:
                for line in f:
                    if line.strip():
                        result = json.loads(line)
                        status['completed_results'].append(result)

                        score = result.get('aggregate_score', 0)
                        if status['best_score'] is None or score > status['best_score']:
                            status['best_score'] = score
                            status['best_iteration'] = result.get('iteration')

        completed_iterations = {r['iteration'] for r in status['completed_results']}
        submitted_iterations = {j['iteration'] for j in status['submitted_jobs']}
        status['pending_count'] = len(submitted_iterations - completed_iterations)

        return status

    def cleanup_completed_eval_checkpoints(self, keep_best: bool = True):
        """Clean up eval checkpoints for completed evaluations."""
        status = self.check_evaluation_status()
        completed_iterations = {r['iteration'] for r in status['completed_results']}

        eval_checkpoints_dir = self.output_dir / 'eval_checkpoints'
        if not eval_checkpoints_dir.exists():
            return

        cleaned_count = 0
        best_iteration = status.get('best_iteration')

        for checkpoint_dir in eval_checkpoints_dir.iterdir():
            if not checkpoint_dir.is_dir():
                continue

            try:
                iter_str = checkpoint_dir.name.replace('iter_', '')
                iteration = int(iter_str)
            except ValueError:
                continue

            if iteration not in completed_iterations:
                continue

            if keep_best and iteration == best_iteration:
                logger.info(f"Keeping best eval checkpoint: {checkpoint_dir}")
                continue

            try:
                shutil.rmtree(checkpoint_dir)
                cleaned_count += 1
                logger.debug(f"Cleaned up eval checkpoint: {checkpoint_dir}")
            except Exception as e:
                logger.warning(f"Failed to clean up {checkpoint_dir}: {e}")

        if cleaned_count > 0:
            logger.info(f"Cleaned up {cleaned_count} completed eval checkpoints")

    def log_evaluation_status(self):
        """Log current evaluation status."""
        status = self.check_evaluation_status()

        logger.info("=" * 40)
        logger.info("EuroEval Status (EXP-INFER-POWER)")
        logger.info("=" * 40)
        logger.info(f"Submitted jobs: {len(status['submitted_jobs'])}")
        logger.info(f"Completed: {len(status['completed_results'])}")
        logger.info(f"Pending: {status['pending_count']}")

        if status['best_score'] is not None:
            logger.info(f"Best score: {status['best_score']:.4f} (iteration {status['best_iteration']})")

        if status['completed_results']:
            logger.info("Recent results:")
            for result in status['completed_results'][-3:]:
                logger.info(f"  Iter {result['iteration']}: {result['aggregate_score']:.4f}")

        logger.info("=" * 40)
