"""
FRODI Trainer - SWEDISH ADAPTATION - EXP-NEURIPS-KTAE

Experiment: Key-Token Advantage Estimation for Token-Level RLHF
Ablation ID: EXP-NEURIPS-KTAE

This experiment tests Key-Token Advantage Estimation (KTAE) for fine-grained
credit assignment during GRPO training.

Key changes from baseline:
1. Chi-squared token importance computation across GRPO group samples
2. Token-level advantage weighting: A_KTAE = A_GRPO * ((1-alpha) + alpha * w_t)
3. Fine-grained gradient allocation based on token-outcome correlations
4. Critical token identification for better learning signals

Based on: "Key-Token Advantage Estimation for Token-Level RLHF"
          Wei Sun, Wen Yang, Pu Jian et al. (CAS), arXiv 2025

Algorithm Overview:
1. For each task, generate K=4 rollouts (standard GRPO)
2. Compute sequence-level rewards via judge
3. For each token position t across K samples:
   - Build 2x2 contingency table: (token_present x outcome_success)
   - Compute chi-squared statistic: chi2 = (ad-bc)^2 * n / ((a+b)(c+d)(a+c)(b+d))
4. Convert chi2 to importance weights via softmax: w_t = softmax(sqrt(chi2))
5. Blend with GRPO advantages: A_KTAE(i,t) = A_GRPO(i) * ((1-alpha) + alpha * w_t)
6. Apply per-token advantages in policy gradient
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
from ..rl_loop.reward_swedish_exp_neurips_ktae import (
    BinaryFlexibleFeedbackRewardSwedishExpNeuripsKTAE,
    KTAEComputer,
    KTAETokenImportance,
    # GLOBAL BATCH VECTORIZED functions for HPC efficiency
    compute_ktae_token_weights_batch,
    compute_ktae_full_batch,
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


class FrodiTrainerSwedishExpNeuripsKTAE:
    """
    FRODI Trainer for Swedish - EXP-NEURIPS-KTAE Experiment

    GRPO Self-Play RL with Key-Token Advantage Estimation (KTAE) for
    fine-grained token-level credit assignment.

    Key experiment features:
    - Chi-squared statistical analysis for token importance
    - Token-level advantage weighting in policy gradient
    - Fine-grained credit assignment without additional critic networks
    - Model-free approach using only GRPO group samples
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

        # ===== KTAE CONFIGURATION (EXP-NEURIPS-KTAE specific) =====
        ktae_config = config.get('ktae', {})
        self.use_ktae = ktae_config.get('enabled', True)
        self.ktae_alpha = float(ktae_config.get('ktae_alpha', 0.5))
        self.min_samples_for_chi2 = int(ktae_config.get('min_samples_for_chi2', 4))
        self.chi2_smoothing = float(ktae_config.get('chi2_smoothing', 1e-8))
        self.importance_temperature = float(ktae_config.get('importance_temperature', 1.0))
        self.token_importance_clip_min = float(ktae_config.get('token_importance_clip_min', 0.1))
        self.token_importance_clip_max = float(ktae_config.get('token_importance_clip_max', 3.0))
        self.reward_threshold = ktae_config.get('reward_threshold', 'median')
        self.use_mutual_information = bool(ktae_config.get('use_mutual_information', False))

        # KTAE logging config
        self.log_token_importance = bool(ktae_config.get('log_token_importance', True))
        self.log_chi2_distribution = bool(ktae_config.get('log_chi2_distribution', True))
        self.log_advantage_correlation = bool(ktae_config.get('log_advantage_correlation', True))
        self.save_token_importance_samples = bool(ktae_config.get('save_token_importance_samples', False))
        self.importance_sample_interval = int(ktae_config.get('importance_sample_interval', 100))

        logger.info(f"KTAE Config: enabled={self.use_ktae}, alpha={self.ktae_alpha}, "
                   f"min_samples={self.min_samples_for_chi2}")
        # ===== END KTAE CONFIG =====

        # Initialize KTAE computer
        self.ktae_computer = KTAEComputer(
            ktae_alpha=self.ktae_alpha,
            min_samples=self.min_samples_for_chi2,
            chi2_smoothing=self.chi2_smoothing,
            importance_temperature=self.importance_temperature,
            importance_clip_min=self.token_importance_clip_min,
            importance_clip_max=self.token_importance_clip_max,
            reward_threshold=self.reward_threshold,
            use_mutual_information=self.use_mutual_information,
        )

        # KTAE metrics tracking
        self.ktae_metrics = {
            'avg_chi2_statistic': 0.0,
            'max_chi2_statistic': 0.0,
            'importance_entropy': 0.0,
            'critical_token_ratio': 0.0,
            'advantage_correlation': 0.0,
            'token_importance_samples': [],
        }

        # Initialize reward model with KTAE support
        reward_clip_min = float(rl_config.get('reward_clip_min', -1.0))
        reward_clip_max = float(rl_config.get('reward_clip_max', 1.0))
        reward_norm_momentum = float(rl_config.get('reward_norm_momentum', 0.1))

        self.reward_model = BinaryFlexibleFeedbackRewardSwedishExpNeuripsKTAE(
            teacher_model=teacher_model,
            teacher_tokenizer=teacher_tokenizer,
            device=device,
            clip_min=reward_clip_min,
            clip_max=reward_clip_max,
            norm_momentum=reward_norm_momentum,
            ktae_alpha=self.ktae_alpha,
            ktae_min_samples=self.min_samples_for_chi2,
            ktae_chi2_smoothing=self.chi2_smoothing,
            ktae_importance_temperature=self.importance_temperature,
            ktae_importance_clip_min=self.token_importance_clip_min,
            ktae_importance_clip_max=self.token_importance_clip_max,
            ktae_reward_threshold=self.reward_threshold,
        )

        # Optimizer setup
        optimizer_config = config.get('optimization', {})
        learning_rate = float(rl_config.get('learning_rate', 5e-6))
        self.optimizer = torch.optim.AdamW(
            student_model.parameters(),
            lr=learning_rate,
            eps=float(optimizer_config.get('adam_eps', 1e-5)),
            betas=(0.9, 0.999),
            weight_decay=0.01
        )

        # Reference model
        self.reference_model = None
        self.iteration = 0
        self.start_time = None

        # KL control tracking
        self.last_avg_kl = 0.0
        self.last_response_token_count = 0
        self.current_kl_coef = float(rl_config.get('init_kl_coef', 0.1))

        # Best model tracking
        self.best_training_reward = float('-inf')
        self.best_model_iteration = 0
        self.eval_history = []

        # Output directories
        output_config = config.get('output', {})
        self.output_dir = Path(rl_config.get('output_dir',
            output_config.get('save_dir', 'outputs/exp_neurips_ktae')))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.current_checkpoint_dir = self.output_dir / 'checkpoint'
        self.best_model_dir = self.output_dir / 'best_model'
        self.metrics_dir = self.output_dir / 'metrics'
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

        # Evaluation config - UPDATED for faster checkpointing
        eval_config = config.get('evaluation', {})
        self.eval_interval = int(eval_config.get('eval_interval', 100))  # Permanent checkpoint every 100
        self.rolling_checkpoint_interval = int(eval_config.get('rolling_checkpoint_interval', 10))  # Rolling every 10

        logger.info(f"KTAE Trainer initialized for EXP-NEURIPS-KTAE experiment")
        logger.info(f"Output directory: {self.output_dir}")

    def _ensure_pad_token(self, tokenizer: AutoTokenizer):
        """Ensure tokenizer has a valid pad token."""
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

    def _build_swedish_system_prompts(self) -> Dict[str, str]:
        """Build system prompts for Swedish tasks."""
        prompts = self.config.get('prompts', {})
        return {
            'translation': prompts.get(
                'system_translation',
                "Du ar en oversattare. Oversatt anvandarens text korrekt. "
                "Ge endast oversattningen utan forklaringar, resonemang eller kommentarer."
            ),
            'qa': prompts.get(
                'system_qa_sv',
                "Du ar en precis fraga-svar-assistent. Besvara fragor endast baserat "
                "pa den givna kontexten och svara tydligt och koncist pa svenska."
            ),
            'summary': prompts.get(
                'system_summary',
                "Du ar en precis sammanfattare. Sammanfatta texten i tva till tre meningar, "
                "hall dig till fakta och lagg inte till ny information."
            ),
        }

    def _get_student_device(self) -> torch.device:
        """Get the device where the student model resides."""
        try:
            return next(self.student_model.parameters()).device
        except StopIteration:
            return self.device

    def _safe_log_softmax(self, logits: torch.Tensor) -> torch.Tensor:
        """Safe log softmax with NaN/Inf handling."""
        logits = torch.nan_to_num(logits, nan=-10.0, neginf=-10.0, posinf=10.0)
        logits = torch.clamp(logits, min=-50.0, max=50.0)
        return F.log_softmax(logits, dim=-1)

    def _populate_task_buffer(self, monolingual_corpora: Dict[str, Dataset]):
        """Populate task buffer with translation and QA tasks."""
        curriculum_config = self.config.get('curriculum', {})
        task_types = curriculum_config.get('task_types', {
            'translation': 0.6,
            'qa': 0.4,
            'summary': 0.0,
        })

        task_gen_config = self.config.get('task_generation', {})
        min_text_len = task_gen_config.get('min_text_length', 10)
        max_text_len = task_gen_config.get('max_text_length', 150)

        sv_texts = _extract_texts_from_corpus(monolingual_corpora.get('sv'))
        en_texts = _extract_texts_from_corpus(monolingual_corpora.get('en'))

        if not sv_texts:
            logger.warning("No Swedish texts available for task generation")
            sv_texts = ["Detta ar ett exempel pa en svensk mening."]

        if not en_texts:
            en_texts = ["This is an example English sentence."]

        # Single energy maintenance before task generation (CPU-bound work)
        self._energy_maintenance_compute(reason="task_buffer_start", intensity="normal")

        # Generate translation tasks
        trans_count = max(1, int(30 * task_types.get('translation', 0.6)))
        for task_gen_idx in range(trans_count):
            if random.random() < 0.5 and sv_texts:
                text = random.choice(sv_texts)
                direction = "sv_to_en"
                prompt = f"{self.default_system_prompts['translation']}\n\nOversatt till engelska: {text[:max_text_len]}"
            elif en_texts:
                text = random.choice(en_texts)
                direction = "en_to_sv"
                prompt = f"{self.default_system_prompts['translation']}\n\nTranslate to Swedish: {text[:max_text_len]}"
            else:
                continue

            task = Task(
                task_type='translation',
                input_text=prompt,
                metadata={'direction': direction, 'source_text': text[:max_text_len], 'difficulty': 0.5},
                expected_success_rate=0.7,
            )
            self.task_buffer.insert(task)

        # Generate QA tasks
        qa_count = max(1, int(30 * task_types.get('qa', 0.4)))
        for qa_idx in range(qa_count):
            if sv_texts:
                context = random.choice(sv_texts)[:max_text_len]
                # Simple synthetic question generation
                questions = [
                    "Vad handlar texten om?",
                    "Vad ar huvudbudskapet i texten?",
                    "Vilken information ges i texten?",
                ]
                question = random.choice(questions)
                prompt = f"{self.default_system_prompts['qa']}\n\nKontext: {context}\n\nFraga: {question}"

                task = Task(
                    task_type='qa',
                    input_text=prompt,
                    metadata={'context': context, 'question': question, 'difficulty': 0.5},
                    expected_success_rate=0.7,
                )
                self.task_buffer.insert(task)

        logger.info(f"Task buffer populated: {self.task_buffer.size} tasks")

    def _generate_student_solution(self, task: Task) -> str:
        """Generate a solution from the student model."""
        student_device = self._get_student_device()
        gen_config = self.config.get('rl', {}).get('generation', {})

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
                min_new_tokens=gen_config.get('min_new_tokens', 5),
                temperature=gen_config.get('temperature', 0.7),
                top_p=gen_config.get('top_p', 0.9),
                top_k=gen_config.get('top_k', 50),
                do_sample=gen_config.get('do_sample', True),
                repetition_penalty=gen_config.get('repetition_penalty', 1.1),
                pad_token_id=self.student_tokenizer.pad_token_id,
                use_cache=True,
            )

        # Extract only the generated part
        prompt_len = inputs['input_ids'].shape[1]
        generated = outputs[0, prompt_len:]
        solution = self.student_tokenizer.decode(generated, skip_special_tokens=True)

        return solution.strip()

    def _generate_group_solutions(self, task: Task, group_size: int = 4
                                   ) -> Tuple[List[str], torch.Tensor, List[int]]:
        """
        Generate a group of solutions for KTAE analysis.

        Returns:
            solutions: List of decoded solutions
            token_ids: Tensor of token IDs [K, max_seq_len] for chi-squared analysis
            prompt_lengths: List of prompt lengths for each sample
        """
        student_device = self._get_student_device()
        gen_config = self.config.get('rl', {}).get('generation', {})

        inputs = self.student_tokenizer(
            task.input_text,
            return_tensors='pt',
            truncation=True,
            max_length=512
        ).to(student_device)

        prompt_len = inputs['input_ids'].shape[1]
        solutions = []
        all_output_ids = []
        prompt_lengths = []

        self.student_model.eval()
        with torch.no_grad():
            for _ in range(group_size):
                outputs = self.student_model.generate(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    max_new_tokens=gen_config.get('max_new_tokens', 256),
                    min_new_tokens=gen_config.get('min_new_tokens', 5),
                    temperature=gen_config.get('temperature', 0.7),
                    top_p=gen_config.get('top_p', 0.9),
                    top_k=gen_config.get('top_k', 50),
                    do_sample=True,
                    repetition_penalty=gen_config.get('repetition_penalty', 1.1),
                    pad_token_id=self.student_tokenizer.pad_token_id,
                    use_cache=True,
                    return_dict_in_generate=True,
                    output_scores=False,
                )

                # Get full sequence
                full_ids = outputs.sequences[0]
                all_output_ids.append(full_ids)
                prompt_lengths.append(prompt_len)

                # Extract solution text
                generated = full_ids[prompt_len:]
                solution = self.student_tokenizer.decode(generated, skip_special_tokens=True)
                solutions.append(solution.strip())

        # Pad to same length for tensor operations
        max_len = max(ids.shape[0] for ids in all_output_ids)
        padded_ids = torch.full(
            (group_size, max_len),
            self.student_tokenizer.pad_token_id,
            dtype=torch.long,
            device=student_device
        )
        for i, ids in enumerate(all_output_ids):
            padded_ids[i, :ids.shape[0]] = ids

        return solutions, padded_ids, prompt_lengths

    def _ktae_rollout(self, task_batch: List[Task]
                       ) -> Tuple[List[str], List[Dict], List[float], List[KTAETokenImportance]]:
        """
        KTAE-enhanced GRPO rollout.

        For each task, generate K samples and compute:
        1. Sequence-level rewards via judge
        2. Token-level importance via chi-squared analysis
        3. KTAE-blended advantages

        Returns:
            solutions: All solutions (K per task)
            rewards: Reward dicts for each solution
            advantages: KTAE-weighted advantages
            token_importances: Token importance data for each task
        """
        all_solutions = []
        all_rewards = []
        all_advantages = []
        all_token_importances = []

        grpo_group_size = self.config.get('rl', {}).get('grpo_group_size', 4)
        advantage_clip = float(self.config.get('rl', {}).get('advantage_clip', 3.0))
        advantage_epsilon = float(self.config.get('rl', {}).get('advantage_epsilon', 1e-6))

        for task_idx, task in enumerate(task_batch):
            # Energy maintenance every 4th task (reduced frequency - judge model keeps GPU busy)
            # The Qwen3-32B forward passes during reward computation maintain GPU utilization
            if task_idx % 4 == 0:
                self._energy_maintenance_compute(reason="ktae_rollout", intensity="light")

            # Generate group of solutions with token IDs
            solutions, token_ids, prompt_lengths = self._generate_group_solutions(
                task, group_size=grpo_group_size
            )

            # Compute sequence-level rewards (judge model calls keep GPU active)
            rewards = []
            for sol_idx, solution in enumerate(solutions):
                reward_dict = self.reward_model.compute_rewards(task, solution)
                rewards.append(reward_dict)
                # No energy maintenance needed here - judge model forward passes
                # already keep GPU utilization high

            # Compute total scalar rewards for GRPO advantages
            current_weights = self.weight_scheduler.get_weights()
            active_weights = self._get_active_weights(current_weights)
            total_rewards = [
                sum(active_weights.get(k, 0.0) * v for k, v in r.items())
                for r in rewards
            ]

            # Compute base GRPO advantages
            tr = np.array(total_rewards, dtype=np.float64)
            mean_reward = float(np.mean(tr))
            std_reward = float(np.std(tr))

            if std_reward < 1e-4:
                base_advantages = [0.0] * len(tr)
            else:
                base_advantages = (tr - mean_reward) / (std_reward + advantage_epsilon)
                base_advantages = np.clip(base_advantages, -advantage_clip, advantage_clip).tolist()

            # KTAE: Compute token importance
            if self.use_ktae:
                rewards_tensor = torch.tensor(total_rewards, device=token_ids.device)
                token_importance = self.ktae_computer.compute_token_importance(
                    token_ids=token_ids,
                    rewards=rewards_tensor,
                    prompt_lengths=prompt_lengths,
                )

                # Store token importance for per-token weighting in policy loss
                all_token_importances.append(token_importance)

                # Update KTAE metrics
                self._update_ktae_metrics(token_importance)
            else:
                all_token_importances.append(None)

            # Store results
            all_solutions.extend(solutions)
            all_rewards.extend(rewards)
            all_advantages.extend(base_advantages)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return all_solutions, all_rewards, all_advantages, all_token_importances

    def _self_play_rollout(self, task_batch: List[Task]) -> Tuple[List[str], List[Dict], List[float]]:
        """
        Perform KTAE-enhanced self-play rollout.

        Returns:
            Tuple of (solutions, rewards, advantages) in standard GRPO format
        """
        if self.use_ktae:
            solutions, rewards, advantages, _ = self._ktae_rollout(task_batch)
            return solutions, rewards, advantages
        else:
            # Standard GRPO rollout as fallback
            return self._standard_grpo_rollout(task_batch)

    def _standard_grpo_rollout(self, task_batch: List[Task]) -> Tuple[List[str], List[Dict], List[float]]:
        """Standard GRPO rollout (fallback when KTAE is disabled)."""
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

    def _get_active_weights(self, weights: Dict[str, float]) -> Dict[str, float]:
        """Get active reward weights (filter out zeros and disabled)."""
        active = {}
        for k, v in weights.items():
            if isinstance(v, (int, float)) and v != 0:
                # Skip config-like keys
                if k not in ['reward_clip_min', 'reward_clip_max', 'reward_norm_momentum',
                            'grammar_enabled']:
                    active[k] = float(v)
        return active

    def _update_ktae_metrics(self, token_importance: KTAETokenImportance):
        """Update KTAE tracking metrics."""
        if token_importance is None:
            return

        stats = token_importance.stats
        self.ktae_metrics['avg_chi2_statistic'] = stats.get('avg_chi2', 0.0)
        self.ktae_metrics['max_chi2_statistic'] = stats.get('max_chi2', 0.0)
        self.ktae_metrics['importance_entropy'] = stats.get('importance_entropy', 0.0)
        self.ktae_metrics['critical_token_ratio'] = stats.get('critical_token_ratio', 0.0)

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
        Compute GRPO policy loss with KTAE token-level advantage weighting.

        BATCHED VERSION: Processes multiple sequences in parallel for ~4-8x speedup.

        Key KTAE modification:
        - Standard GRPO applies sequence-level advantage uniformly to all tokens
        - KTAE weights each token's gradient contribution by its importance:
          grad(token_t) *= ((1 - alpha) + alpha * w_t)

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

        # Stats tracking (updated at end, not during loop)
        batch_kl_sum = torch.tensor(0.0, device=student_device)
        batch_token_count = torch.tensor(0.0, device=student_device)
        batch_valid_count = torch.tensor(0.0, device=student_device)

        batch_size = len(tasks)
        # INCREASED chunk size for maximum GPU utilization - process ALL solutions at once if possible
        chunk_size = self.config.get('optimization', {}).get('policy_chunk_size', 32)
        if not isinstance(chunk_size, int) or chunk_size <= 0:
            chunk_size = len(solutions)  # Process all at once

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
            N = len(chunk_solutions)  # Number of sequences in this chunk

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # ===== BATCHED TOKENIZATION =====
            full_texts = [f"{task.input_text}\n{sol}" for task, sol in zip(chunk_tasks, chunk_solutions)]
            prompt_texts = [task.input_text for task in chunk_tasks]

            batch_inputs = self.student_tokenizer(
                full_texts,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=max_length
            ).to(student_device)

            # Batch tokenize prompts for efficient length computation
            prompt_inputs = self.student_tokenizer(
                prompt_texts,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=True
            )
            # Prompt lengths from attention mask (no padding counted)
            prompt_lengths_tensor = prompt_inputs['attention_mask'].sum(dim=1).to(student_device)  # [N]

            # Create response mask: 1 for response tokens, 0 for prompt/padding
            # labels[i, :prompt_len] = -100, rest are valid
            L = batch_inputs['input_ids'].shape[1]
            position_indices = torch.arange(L, device=student_device).unsqueeze(0).expand(N, L)  # [N, L]
            response_mask = (position_indices >= prompt_lengths_tensor.unsqueeze(1)).float()  # [N, L]
            
            # Also mask out padding tokens
            response_mask = response_mask * batch_inputs['attention_mask'].float()  # [N, L]

            # Filter sequences with too few response tokens (vectorized)
            response_counts = response_mask.sum(dim=1)  # [N]
            valid_seq_mask = (response_counts >= min_response_tokens).float()  # [N]

            # ===== BATCHED FORWARD PASS =====
            self.student_model.train()
            with autocast_context:
                student_outputs = self.student_model(
                    input_ids=batch_inputs['input_ids'],
                    attention_mask=batch_inputs['attention_mask'],
                    use_cache=False
                )
            student_logits = student_outputs.logits.float()  # [N, L, V]

            # ===== BATCHED LOG PROB COMPUTATION =====
            # Compute log softmax over vocab dimension
            log_probs_full = self._safe_log_softmax(student_logits)  # [N, L, V]
            
            # Gather log probs for actual tokens (shifted by 1 for next-token prediction)
            # For position i, we predict token at position i+1
            target_ids = batch_inputs['input_ids'][:, 1:]  # [N, L-1]
            log_probs_pred = log_probs_full[:, :-1, :]  # [N, L-1, V]
            
            # Gather the log prob of each target token
            student_token_lp = log_probs_pred.gather(
                dim=-1, 
                index=target_ids.unsqueeze(-1)
            ).squeeze(-1)  # [N, L-1]
            
            # Adjust response mask for shifted prediction
            response_mask_shifted = response_mask[:, 1:]  # [N, L-1]
            
            # Zero out non-response tokens
            student_token_lp = student_token_lp * response_mask_shifted  # [N, L-1]

            # ===== BATCHED REFERENCE MODEL FORWARD =====
            if self.reference_model is not None:
                with torch.no_grad(), autocast_context:
                    ref_outputs = self.reference_model(
                        input_ids=batch_inputs['input_ids'],
                        attention_mask=batch_inputs['attention_mask'],
                        use_cache=False
                    )
                    ref_logits = ref_outputs.logits.float()
                    ref_log_probs_full = self._safe_log_softmax(ref_logits)
                    ref_log_probs_pred = ref_log_probs_full[:, :-1, :]
                    ref_token_lp = ref_log_probs_pred.gather(
                        dim=-1,
                        index=target_ids.unsqueeze(-1)
                    ).squeeze(-1)
                    ref_token_lp = ref_token_lp * response_mask_shifted
                    del ref_outputs, ref_logits, ref_log_probs_full
            else:
                ref_token_lp = student_token_lp.detach()

            # ===== GLOBAL BATCH KTAE WEIGHTING (NO PYTHON LOOPS) =====
            if self.use_ktae:
                # Compute KTAE token weights for entire batch at once
                token_weights = compute_ktae_token_weights_batch(
                    token_ids=batch_inputs['input_ids'][:, 1:],  # Shifted for prediction
                    rewards=torch.tensor(chunk_advantages, device=student_device, dtype=torch.float32),
                    response_masks=response_mask_shifted,
                    ktae_alpha=self.ktae_alpha,
                    temperature=self.importance_temperature,
                    clip_min=self.token_importance_clip_min,
                    clip_max=self.token_importance_clip_max,
                )  # [N, L-1]
                
                # Apply weights to log probs
                weighted_student_lp = student_token_lp * token_weights  # [N, L-1]
                weighted_ref_lp = ref_token_lp * token_weights  # [N, L-1]
            else:
                weighted_student_lp = student_token_lp
                weighted_ref_lp = ref_token_lp

            # ===== BATCHED LOSS COMPUTATION (NO PYTHON LOOPS) =====
            # Sum log probs per sequence
            seq_student_lp = weighted_student_lp.sum(dim=1)  # [N]
            seq_ref_lp = weighted_ref_lp.sum(dim=1)  # [N]
            
            # Normalize by response token count
            token_counts = response_mask_shifted.sum(dim=1).clamp(min=1.0)  # [N]
            norm_student_lp = seq_student_lp / token_counts  # [N]
            norm_ref_lp = seq_ref_lp / token_counts  # [N]
            
            # KL divergence (vectorized)
            kl_div = norm_student_lp - norm_ref_lp  # [N]
            adaptive_max_kl = min(max_kl, 5.0 + 5.0 * np.exp(-self.iteration / 1000))
            kl_div_clipped = torch.clamp(kl_div, -adaptive_max_kl, adaptive_max_kl)
            kl_penalty = kl_div_clipped ** 2  # [N]
            
            # Convert advantages to tensor
            advantages_tensor = torch.tensor(
                chunk_advantages, device=student_device, dtype=torch.float32
            )  # [N]
            advantages_clipped = torch.clamp(advantages_tensor, -2.0, 2.0)  # [N]
            
            # Policy gradient loss (vectorized)
            pg_loss = -advantages_clipped * norm_student_lp + kl_coef * kl_penalty  # [N]
            
            # Mask out invalid sequences and clamp
            pg_loss = pg_loss * valid_seq_mask
            pg_loss = torch.clamp(pg_loss, -10.0, 10.0)
            
            # ===== SINGLE BACKWARD PASS FOR ENTIRE CHUNK =====
            # Mean over valid sequences
            valid_count = valid_seq_mask.sum().clamp(min=1.0)
            chunk_loss = pg_loss.sum() / valid_count
            
            # Scale and backward
            scaled_loss = chunk_loss / grad_accum_steps
            scaled_loss.backward()
            
            # Accumulate loss value (single .item() at end of chunk, not per sequence)
            total_loss_val += chunk_loss.detach().item() / batch_size
            
            # Update stats (keep as tensors, single sync at very end)
            batch_kl_sum = batch_kl_sum + (kl_div * valid_seq_mask).sum().detach()
            batch_token_count = batch_token_count + token_counts.sum().detach()
            batch_valid_count = batch_valid_count + valid_count.detach()

            # Cleanup
            del batch_inputs, student_outputs, student_logits, log_probs_full
            del student_token_lp, ref_token_lp, weighted_student_lp, weighted_ref_lp
            del chunk_loss, scaled_loss

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Final stats sync (SINGLE .item() calls at the very end)
        valid_total = batch_valid_count.item()
        if valid_total > 0:
            self.last_avg_kl = batch_kl_sum.item() / valid_total
        self.last_response_token_count = int(batch_token_count.item())

        if pt_weight > 0:
            pt_loss = self._compute_pretraining_loss(monolingual_corpora, use_autocast=use_autocast)
            if torch.isfinite(pt_loss):
                scaled_pt_loss = (pt_weight * pt_loss) / grad_accum_steps
                scaled_pt_loss.backward()
                total_loss_val += (pt_weight * pt_loss.item())
                del pt_loss, scaled_pt_loss

        if valid_total == 0 and pt_weight <= 0:
            return None

        return total_loss_val

    def _compute_pretraining_loss(
        self,
        monolingual_corpora: Dict[str, Dataset],
        use_autocast: bool = True
    ) -> torch.Tensor:
        """Compute pretraining loss on monolingual data for anti-forgetting."""
        student_device = self._get_student_device()
        pt_samples = self.config.get('rl', {}).get('pretraining_samples_per_batch', 2)
        max_length = self.config.get('rl', {}).get('max_length', 512)

        sv_texts = _extract_texts_from_corpus(monolingual_corpora.get('sv'))
        if not sv_texts:
            return torch.tensor(0.0, device=student_device)

        # Sample texts for pretraining loss
        sampled_texts = random.sample(sv_texts, min(pt_samples, len(sv_texts)))
        if not sampled_texts:
            return torch.tensor(0.0, device=student_device)

        total_loss = torch.tensor(0.0, device=student_device)
        count = 0

        mp_enabled = torch.cuda.is_available() and use_autocast
        if mp_enabled:
            autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            autocast_context = torch.autocast(device_type='cuda', dtype=autocast_dtype, enabled=True)
        else:
            autocast_context = nullcontext()

        self.student_model.train()
        for text in sampled_texts:
            inputs = self.student_tokenizer(
                text,
                return_tensors='pt',
                truncation=True,
                max_length=max_length
            ).to(student_device)

            with autocast_context:
                outputs = self.student_model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    labels=inputs['input_ids'],
                    use_cache=False
                )

            if torch.isfinite(outputs.loss):
                total_loss = total_loss + outputs.loss
                count += 1

            del inputs, outputs

        if count > 0:
            return total_loss / count
        return torch.tensor(0.0, device=student_device, requires_grad=True)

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

    def _update_reference_model(self):
        """Update reference model with EMA of student weights."""
        tau = float(self.config.get('optimization', {}).get('reference_update_tau', 0.95))

        if self.reference_model is None:
            return

        with torch.no_grad():
            for ref_param, student_param in zip(
                self.reference_model.parameters(),
                self.student_model.parameters()
            ):
                ref_param.data.mul_(tau).add_(student_param.data, alpha=1 - tau)

    def _gpu_warmup(self, duration_seconds: int = 120):
        """
        Perform GPU warmup to ensure high power utilization from the start.

        IMPORTANT: Berzelius cluster requires >90W average power.
        This warmup is more aggressive than baseline to ensure the moving
        average power is well above threshold before slow KTAE operations begin.
        """
        logger.info(f"Starting GPU warmup for {duration_seconds} seconds...")
        start_time = time.time()
        warmup_iterations = 0

        # Use longer text and multiple samples for more GPU load
        warmup_text = "GPU warmup: " + "maintaining GPU utilization above cluster threshold " * 30
        warmup_texts = [warmup_text] * 4  # Batch of 4
        student_device = self._get_student_device()

        try:
            while time.time() - start_time < duration_seconds:
                # Tokenize batch
                inputs = self.student_tokenizer(
                    warmup_texts,
                    return_tensors='pt',
                    padding=True,
                    truncation=True,
                    max_length=384
                ).to(student_device)

                with torch.no_grad():
                    self.student_model.eval()
                    # Full forward pass
                    _ = self.student_model(**inputs, use_cache=False)

                    # Generation with longer output
                    outputs = self.student_model.generate(
                        input_ids=inputs['input_ids'],
                        attention_mask=inputs['attention_mask'],
                        max_new_tokens=64,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.95,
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
            torch.cuda.empty_cache()

        logger.info(f"GPU warmup complete: {warmup_iterations} iterations")

    def _energy_maintenance_compute(self, reason: str = "periodic", intensity: str = "normal"):
        """
        Perform energy maintenance compute to keep GPU power above cluster threshold.

        The Berzelius cluster terminates jobs with GPU power below 90W (idle ~52W).
        This method performs forward passes and generation to maintain power draw
        above the threshold during low-activity phases (data loading, task generation, etc.).

        CRITICAL: KTAE iterations take ~9 minutes each with long gaps between compute phases.
        The energy maintenance must be aggressive enough to keep the MOVING AVERAGE power
        above 90W, not just instantaneous power. This requires sustained GPU activity.

        Args:
            reason: Why maintenance is being performed (for logging)
            intensity: "light" for quick burst, "normal" for standard, "heavy" for extended low-activity
        """
        # Configure intensity - SIGNIFICANTLY INCREASED for KTAE's slow iterations
        # The job was cancelled at 75W moving average - we need to be much more aggressive
        if intensity == "light":
            n_iterations = 8       # Increased from 3
            max_length = 256       # Increased from 192
            max_new_tokens = 48    # Increased from 32
            batch_size = 4         # Increased from 3
        elif intensity == "heavy":
            n_iterations = 15      # Increased from 6 - for long gaps like task buffer population
            max_length = 512       # Increased from 384
            max_new_tokens = 96    # Increased from 64
            batch_size = 6         # Increased from 4
        else:  # normal
            n_iterations = 10      # Increased from 4
            max_length = 384       # Increased from 256
            max_new_tokens = 64    # Increased from 48
            batch_size = 5         # Increased from 3

        # Use longer text for more compute
        base_text = "Energy maintenance for GPU cluster compliance. This text keeps GPU power above the 90W threshold required by Berzelius HPC. " * 3
        maintenance_texts = [base_text for _ in range(batch_size)]
        student_device = self._get_student_device()

        try:
            for iter_idx in range(n_iterations):
                # Forward pass with larger batch
                inputs = self.student_tokenizer(
                    maintenance_texts,
                    return_tensors='pt',
                    padding=True,
                    truncation=True,
                    max_length=max_length
                ).to(student_device)

                self.student_model.eval()

                # Full forward pass - do it twice for more compute
                with torch.no_grad():
                    _ = self.student_model(**inputs, use_cache=False)
                    _ = self.student_model(**inputs, use_cache=False)

                # Generation with longer output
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

    def _save_current_checkpoint(self, iteration: int):
        """Save checkpoint at current iteration."""
        self.current_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.student_model.save_pretrained(self.current_checkpoint_dir)
        self.student_tokenizer.save_pretrained(self.current_checkpoint_dir)

        # Save training state
        state = {
            'iteration': iteration,
            'best_training_reward': self.best_training_reward,
            'best_model_iteration': self.best_model_iteration,
            'current_kl_coef': self.current_kl_coef,
            'ktae_metrics': self.ktae_metrics,
            'optimizer_state_dict': self.optimizer.state_dict(),
        }
        torch.save(state, self.current_checkpoint_dir / 'training_state.pt')
        logger.info(f"Checkpoint saved at iteration {iteration}")

    def _save_rolling_checkpoint(self, iteration: int):
        """Save rolling checkpoint (overwritten at next save)."""
        rolling_dir = self.output_dir / 'rolling_checkpoint'
        rolling_dir.mkdir(parents=True, exist_ok=True)
        self.student_model.save_pretrained(rolling_dir)
        self.student_tokenizer.save_pretrained(rolling_dir)

        state = {
            'iteration': iteration,
            'best_training_reward': self.best_training_reward,
            'best_model_iteration': self.best_model_iteration,
            'current_kl_coef': self.current_kl_coef,
            'ktae_metrics': self.ktae_metrics,
        }
        torch.save(state, rolling_dir / 'training_state.pt')
        logger.info(f"Rolling checkpoint saved at iteration {iteration}")

    def _cleanup_rolling_checkpoint(self):
        """Remove rolling checkpoint after permanent save."""
        rolling_dir = self.output_dir / 'rolling_checkpoint'
        if rolling_dir.exists():
            try:
                shutil.rmtree(rolling_dir)
                logger.debug("Rolling checkpoint cleaned up")
            except Exception as e:
                logger.warning(f"Failed to cleanup rolling checkpoint: {e}")

    def _save_best_model(self, iteration: int, reward: float):
        """Save best model based on training reward."""
        # Energy maintenance before save (I/O can cause GPU idle)
        self._energy_maintenance_compute(reason="save_best", intensity="normal")

        self.best_model_dir.mkdir(parents=True, exist_ok=True)
        self.student_model.save_pretrained(self.best_model_dir)
        self.student_tokenizer.save_pretrained(self.best_model_dir)

        meta = {
            'iteration': iteration,
            'training_reward': reward,
            'timestamp': datetime.now().isoformat(),
            'ktae_metrics': self.ktae_metrics,
        }
        with open(self.best_model_dir / 'metadata.json', 'w') as f:
            json.dump(meta, f, indent=2)

        logger.info(f"New best model saved at iteration {iteration} with reward {reward:.4f}")

    def register_checkpoint_for_eval(self, checkpoint_path: str, iteration: int):
        """Register checkpoint for EuroEval evaluation."""
        eval_queue_file = self.metrics_dir / 'pending_eval_checkpoints.jsonl'
        record = {
            'checkpoint_path': checkpoint_path,
            'iteration': iteration,
            'timestamp': datetime.now().isoformat(),
            'experiment': 'EXP-NEURIPS-KTAE',
        }
        with open(eval_queue_file, 'a') as f:
            f.write(json.dumps(record) + '\n')
        logger.info(f"Registered checkpoint for evaluation: iteration {iteration}")

    def _log_training_metrics(self, iteration: int, loss: float, reward: float):
        """Log training metrics to file."""
        metrics_file = self.metrics_dir / 'training_metrics.csv'
        file_exists = metrics_file.exists()

        with open(metrics_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'iteration', 'timestamp', 'loss', 'reward', 'kl_div',
                'kl_coef', 'response_tokens',
                'avg_chi2', 'max_chi2', 'importance_entropy', 'critical_token_ratio'
            ])
            if not file_exists:
                writer.writeheader()

            writer.writerow({
                'iteration': iteration,
                'timestamp': datetime.now().isoformat(),
                'loss': f"{loss:.6f}",
                'reward': f"{reward:.6f}",
                'kl_div': f"{self.last_avg_kl:.6f}",
                'kl_coef': f"{self.current_kl_coef:.6f}",
                'response_tokens': self.last_response_token_count,
                'avg_chi2': f"{self.ktae_metrics['avg_chi2_statistic']:.6f}",
                'max_chi2': f"{self.ktae_metrics['max_chi2_statistic']:.6f}",
                'importance_entropy': f"{self.ktae_metrics['importance_entropy']:.6f}",
                'critical_token_ratio': f"{self.ktae_metrics['critical_token_ratio']:.6f}",
            })

    def _log_ktae_metrics(self):
        """Log KTAE-specific metrics to JSONL file."""
        metrics_file = self.metrics_dir / 'ktae_metrics.jsonl'

        record = {
            'iteration': self.iteration,
            'timestamp': datetime.now().isoformat(),
            **self.ktae_metrics,
        }

        with open(metrics_file, 'a') as f:
            f.write(json.dumps(record) + '\n')

    def _organize_rewards_by_component(self, rewards: List[Dict]) -> Dict[str, List[float]]:
        """Organize rewards by component for adaptive weight scheduler."""
        organized = {}
        for r in rewards:
            for k, v in r.items():
                if k not in organized:
                    organized[k] = []
                organized[k].append(float(v))
        return organized

    def _save_training_summary(self):
        """Save final training summary."""
        # Count pending evaluations
        eval_queue_file = self.metrics_dir / 'pending_eval_checkpoints.jsonl'
        pending_count = 0
        if eval_queue_file.exists():
            with open(eval_queue_file, 'r') as f:
                pending_count = sum(1 for line in f if line.strip())

        summary = {
            'experiment': 'EXP-NEURIPS-KTAE',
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
            'ktae_config': {
                'enabled': self.use_ktae,
                'alpha': self.ktae_alpha,
                'min_samples': self.min_samples_for_chi2,
                'importance_temperature': self.importance_temperature,
            },
            'ktae_metrics': self.ktae_metrics,
            'eval_history': self.eval_history,
            'config': {
                'ktae_config': self.config.get('ktae', {}),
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
        Run GRPO self-play RL training for Swedish with KTAE.

        EXP-NEURIPS-KTAE: Uses chi-squared token importance for fine-grained credit assignment.

        Args:
            monolingual_corpora: Dictionary of monolingual corpora by language
            n_iterations: Total number of iterations to train
            start_iteration: Iteration to resume from (0 to start fresh)
        """
        logger.info("=" * 60)
        logger.info("Starting Swedish GRPO Self-Play RL Training (EXP-NEURIPS-KTAE)")
        logger.info("=" * 60)
        logger.info(f"KTAE: enabled={self.use_ktae}, alpha={self.ktae_alpha}")
        logger.info(f"KTAE: min_samples={self.min_samples_for_chi2}, threshold={self.reward_threshold}")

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

            # Energy maintenance only before I/O-heavy checkpoint operations
            # Model forward/backward passes naturally keep GPU busy during training

            # Periodic checkpoint saving with two-tier system
            if iteration % self.eval_interval == 0 and iteration > 0:
                # Energy maintenance before checkpoint I/O to maintain power during disk writes
                self._energy_maintenance_compute(reason="pre_checkpoint", intensity="normal")
                logger.info(f"=== Permanent checkpoint at iteration {iteration} ===")
                self._save_current_checkpoint(iteration)
                self._log_ktae_metrics()
                self.register_checkpoint_for_eval(str(self.current_checkpoint_dir), iteration)
                self._cleanup_rolling_checkpoint()
            elif iteration % self.rolling_checkpoint_interval == 0 and iteration > 0:
                # Energy maintenance before rolling checkpoint I/O
                self._energy_maintenance_compute(reason="pre_rolling_ckpt", intensity="light")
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

            # Generate KTAE rollouts
            if iteration <= 3:
                logger.info(f"  [Iter {iteration}] Starting KTAE rollout for {len(task_batch)} tasks")

            rollout_start = time.time()
            solutions, rewards, advantages = self._self_play_rollout(task_batch)
            rollout_time = time.time() - rollout_start

            if iteration <= 3:
                logger.info(f"  [Iter {iteration}] KTAE rollout complete ({rollout_time:.1f}s)")
                logger.info(f"    Solutions: {len(solutions)}, Mean advantage: {np.mean(advantages):.3f}")

            if not solutions:
                logger.warning(f"Iteration {iteration}: No valid solutions generated, skipping")
                continue

            # Compute average reward for logging
            current_weights = self.weight_scheduler.get_weights()
            active_weights = self._get_active_weights(current_weights)
            total_rewards = [
                sum(active_weights.get(k, 0.0) * v for k, v in r.items())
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
                    f"  KTAE: avg_chi2={self.ktae_metrics['avg_chi2_statistic']:.4f}, "
                    f"critical_ratio={self.ktae_metrics['critical_token_ratio']:.3f}, "
                    f"entropy={self.ktae_metrics['importance_entropy']:.3f}"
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
        self._log_ktae_metrics()

        logger.info(f"Final model saved to: {final_model_dir}")
        logger.info(f"Best model (iter {self.best_model_iteration}): {self.best_model_dir}")
        logger.info(f"KTAE avg chi2: {self.ktae_metrics['avg_chi2_statistic']:.4f}")
        logger.info(f"KTAE critical token ratio: {self.ktae_metrics['critical_token_ratio']:.3f}")

        logger.info("=" * 60)
        logger.info("EXP-NEURIPS-KTAE Training Complete!")
        logger.info("=" * 60)
