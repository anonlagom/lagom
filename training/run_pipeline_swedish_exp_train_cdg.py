"""
FRODI Training Pipeline - CRITIC-DISCERNMENT GAME EXPERIMENT (EXP-TRAIN-CDG)

This script orchestrates the GRPO training with Critic-Discernment Game (CDG).
It uses the experiment-specific trainer that implements multi-turn episodes
with three roles: Prover, Helpful Critic, and Misleading Critic.

Based on: "Improving Rationality in the Reasoning Process of LMs Through Self-Playing Game"

EXPERIMENT DESCRIPTION:
- CDG uses multi-turn episodes: Initial answer -> Critique -> Revised answer
- Three roles: Prover (answer), Helpful Critic (improve), Misleading Critic (fool)
- Game-theoretic rewards based on correctness transitions
- ReST-style filtering keeps high-quality episodes
- ~2x training time overhead due to multi-turn generation

NOTE: Phase 1 (KD) is skipped - we use the existing KD checkpoint.
"""

import os
import argparse

# Set PyTorch CUDA memory allocation to help with fragmentation
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import yaml
import logging
import torch
import json
import random
import numpy as np
from pathlib import Path
from datetime import datetime
import warnings
from transformers.utils import logging as hf_logging

logger = logging.getLogger(__name__)


def set_seed(seed: int):
    """
    Set seed for reproducibility across all random sources.

    This ensures consistent behavior across:
    - Python's random module (used for sampling, shuffling)
    - NumPy's random (used for advantage computation, etc.)
    - PyTorch (model initialization, dropout, etc.)
    - CUDA operations

    Args:
        seed: Integer seed value (default in config is 42)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU

    logger.info(f"Random seed set to {seed} for reproducibility")


# Suppress repetitive generation warnings
warnings.filterwarnings(
    "ignore",
    message=".*generation flags are not valid and may be ignored.*",
)
hf_logging.set_verbosity_error()


def setup_logging(log_file: str):
    """Setup logging configuration"""
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )


def load_configurations():
    """Load experiment-specific configuration files"""
    configs = {}

    # Use experiment-specific config files
    config_files = {
        'default': 'configs/default_config_swedish.yaml',  # Same as baseline
        'model': 'configs/model_config_swedish_exp_train_cdg.yaml',  # Experiment-specific
        'training': 'configs/training_config_swedish_exp_train_cdg.yaml'  # Experiment-specific
    }

    for config_name, config_path in config_files.items():
        try:
            with open(config_path, 'r') as f:
                configs[config_name] = yaml.safe_load(f)
            logger.info(f"Loaded {config_name} configuration from {config_path}")
        except FileNotFoundError:
            logger.error(f"Configuration file not found: {config_path}")
            raise
        except yaml.YAMLError as e:
            logger.error(f"Error parsing YAML file {config_path}: {e}")
            raise

    return configs


def load_model(model_id: str, quantization: bool = False, device_index: int = None,
               quantization_config: dict = None, token: str = None, use_lora: bool = False,
               lora_config_dict: dict = None):
    """Load a model with optional quantization. Supports both HF model IDs and local paths."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    # Check if it's a local path
    is_local = model_id.startswith('/') or model_id.startswith('./')
    logger.info(f"Loading model: {model_id} ({'local path' if is_local else 'HuggingFace'})")

    # Tokenizer - don't pass token for local paths
    tokenizer_kwargs = {"trust_remote_code": True}
    if not is_local and token:
        tokenizer_kwargs["token"] = token

    tokenizer = AutoTokenizer.from_pretrained(model_id, **tokenizer_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Model loading kwargs
    model_kwargs = {
        "trust_remote_code": True,
    }
    # Only pass token for HuggingFace models, not local paths
    if not is_local and token:
        model_kwargs["token"] = token

    # Quantization config
    if quantization and quantization_config:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=quantization_config.get('load_in_4bit', True),
            load_in_8bit=quantization_config.get('load_in_8bit', False),
            bnb_4bit_compute_dtype=torch.bfloat16 if quantization_config.get('bnb_4bit_compute_dtype') == 'bfloat16' else torch.float16,
            bnb_4bit_quant_type=quantization_config.get('bnb_4bit_quant_type', 'nf4'),
            bnb_4bit_use_double_quant=quantization_config.get('bnb_4bit_use_double_quant', True),
        )
        model_kwargs["quantization_config"] = bnb_config
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16

    # Device mapping
    if device_index is not None:
        model_kwargs["device_map"] = {"": device_index}
    else:
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)

    logger.info(f"Model loaded: {model_id}")
    return model, tokenizer


def load_swedish_corpora(config: dict) -> dict:
    """Load Swedish and English monolingual corpora"""
    from datasets import Dataset

    data_dir = Path(config.get('data', {}).get('local_data_dir', 'frodi_data'))
    corpora = {}

    # Load Swedish data
    swedish_file = data_dir / 'swedish_monolingual.txt'
    if swedish_file.exists():
        with open(swedish_file, 'r', encoding='utf-8') as f:
            swedish_texts = [line.strip() for line in f if line.strip()]
        corpora['sv'] = Dataset.from_dict({
            'text': swedish_texts,
            'language': ['sv'] * len(swedish_texts)
        })
        logger.info(f"Loaded {len(swedish_texts)} Swedish texts")
    else:
        logger.warning(f"Swedish data file not found: {swedish_file}")
        corpora['sv'] = Dataset.from_dict({'text': [], 'language': []})

    # Load English anchor data
    english_file = data_dir / 'english_monolingual.txt'
    if english_file.exists():
        with open(english_file, 'r', encoding='utf-8') as f:
            english_texts = [line.strip() for line in f if line.strip()]
        corpora['en'] = Dataset.from_dict({
            'text': english_texts,
            'language': ['en'] * len(english_texts)
        })
        logger.info(f"Loaded {len(english_texts)} English anchor texts")
    else:
        corpora['en'] = Dataset.from_dict({'text': [], 'language': []})

    return corpora


def run_grpo_self_play_with_cdg(configs: dict, models: dict, kd_model_path: str = None, resume_checkpoint: str = None):
    """
    Run Phase 2: GRPO Self-Play RL with Critic-Discernment Game

    This uses the experiment-specific trainer that implements multi-turn CDG episodes
    with three roles: Prover, Helpful Critic, and Misleading Critic.

    Args:
        configs: Configuration dictionaries
        models: Dictionary of loaded models
        kd_model_path: Path to KD model (used if not resuming)
        resume_checkpoint: Path to checkpoint to resume from
    """
    logger.info("=" * 60)
    logger.info("EXPERIMENT: EXP-TRAIN-CDG")
    logger.info("GRPO Self-Play RL with Critic-Discernment Game")
    logger.info("=" * 60)

    # Import experiment-specific trainer
    from src.core.frodi_trainer_swedish_exp_train_cdg import FrodiTrainerSwedishExpTrainCDG

    # Log CDG configuration
    cdg_config = configs['training'].get('cdg', {})
    logger.info("CDG Configuration:")
    logger.info(f"  Enabled: {cdg_config.get('enabled', True)}")
    logger.info(f"  Max Turns: {cdg_config.get('max_turns', 2)}")
    logger.info(f"  Helpful Critic Ratio: {cdg_config.get('helpful_critic_ratio', 0.5)}")
    logger.info(f"  Prover Correct Bonus: {cdg_config.get('prover_correct_bonus', 0.3)}")
    logger.info(f"  ReST Filtering: {cdg_config.get('rest_filtering', {}).get('enabled', True)}")

    # Determine which model path to use
    model_load_path = None
    start_iteration = 0

    if resume_checkpoint and Path(resume_checkpoint).exists():
        model_load_path = resume_checkpoint
        logger.info(f"Resuming from checkpoint: {resume_checkpoint}")

        # Try to read the iteration from checkpoint metadata
        metadata_file = Path(resume_checkpoint) / 'checkpoint_metadata.json'
        if metadata_file.exists():
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
                start_iteration = metadata.get('iteration', 0)
                logger.info(f"Checkpoint iteration: {start_iteration}")
        else:
            # Try to extract iteration from path name (e.g., iter_300)
            checkpoint_name = Path(resume_checkpoint).name
            if checkpoint_name.startswith('iter_'):
                try:
                    start_iteration = int(checkpoint_name.split('_')[1])
                    logger.info(f"Extracted iteration {start_iteration} from checkpoint path")
                except (ValueError, IndexError):
                    logger.warning(f"Could not extract iteration from checkpoint name: {checkpoint_name}")
    elif kd_model_path and Path(kd_model_path).exists():
        model_load_path = kd_model_path
        logger.info(f"Loading KD model from: {kd_model_path}")

    # Load student model from the determined path
    if model_load_path:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Force student model to single GPU (cuda:0) - it's small enough (1.7B)
        models['student_model'] = AutoModelForCausalLM.from_pretrained(
            model_load_path,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},  # Force to cuda:0
            trust_remote_code=True
        )
        models['student_tokenizer'] = AutoTokenizer.from_pretrained(
            model_load_path,
            trust_remote_code=True
        )

    # Determine device for student model
    try:
        student_device = next(models['student_model'].parameters()).device
    except StopIteration:
        student_device = torch.device("cuda:0")
    logger.info(f"Student model device: {student_device}")

    # Initialize the experiment-specific trainer with CDG
    trainer = FrodiTrainerSwedishExpTrainCDG(
        student_model=models['student_model'],
        student_tokenizer=models['student_tokenizer'],
        teacher_model=models['judge_model'],  # Use judge model for GRPO
        teacher_tokenizer=models['judge_tokenizer'],
        config=configs['training'],
        device=student_device
    )

    # Load corpora
    corpora = load_swedish_corpora(configs['default'])

    # Run GRPO training with CDG
    rl_config = configs['training'].get('rl', {})
    n_iterations = rl_config.get('iterations', 100)  # Default 100 for ablation

    logger.info(f"Starting GRPO training for {n_iterations} iterations")
    logger.info(f"Starting from iteration: {start_iteration}")

    # Run training
    trainer.train_self_play_rl(
        monolingual_corpora=corpora,
        n_iterations=n_iterations,
        start_iteration=start_iteration
    )

    # Save final model
    output_dir = Path(rl_config.get('output_dir', 'outputs/exp_train_cdg'))
    model_name = configs['model'].get('output', {}).get('phase2_model_name', 'frodi-swedish-qwen3-1.7b-grpo-exp-train-cdg')
    save_path = output_dir / 'final_model'

    logger.info(f"Saving GRPO model to: {save_path}")
    save_path.mkdir(parents=True, exist_ok=True)
    models['student_model'].save_pretrained(save_path)
    models['student_tokenizer'].save_pretrained(save_path)

    # Save experiment metadata
    experiment_metadata = {
        'experiment_name': 'EXP-TRAIN-CDG',
        'model_name': model_name,
        'training_date': datetime.now().isoformat(),
        'cdg_config': cdg_config,
        'iterations_completed': n_iterations,
        'paper_reference': 'Improving Rationality in the Reasoning Process of LMs Through Self-Playing Game',
    }
    with open(save_path / 'experiment_metadata.json', 'w') as f:
        json.dump(experiment_metadata, f, indent=2)

    # Log CDG summary metrics
    if hasattr(trainer, 'cdg_metrics'):
        logger.info("CDG Metrics Summary:")
        for key, value in trainer.cdg_metrics.items():
            if isinstance(value, float):
                logger.info(f"  {key}: {value:.4f}")
            else:
                logger.info(f"  {key}: {value}")

        # Save CDG metrics
        (output_dir / 'metrics').mkdir(parents=True, exist_ok=True)
        with open(output_dir / 'metrics' / 'cdg_final_summary.json', 'w') as f:
            json.dump(trainer.cdg_metrics, f, indent=2)

    logger.info("=" * 60)
    logger.info("EXPERIMENT COMPLETED: EXP-TRAIN-CDG")
    logger.info("=" * 60)

    return save_path


def main():
    """Main entry point for Critic-Discernment Game experiment"""
    parser = argparse.ArgumentParser(description='FRODI Swedish CDG Experiment (EXP-TRAIN-CDG)')
    parser.add_argument('--phase', type=str, choices=['grpo'], default='grpo',
                        help='Phase to run (only grpo supported for this experiment)')
    parser.add_argument('--kd-model-path', type=str, default=None,
                        help='Path to pre-trained KD model')
    parser.add_argument('--resume-from', type=str, default=None,
                        help='Path to checkpoint to resume GRPO training from')
    args = parser.parse_args()

    try:
        # Load configurations
        configs = load_configurations()

        # Set random seed for reproducibility
        seed = configs['default'].get('seed', 42)
        set_seed(seed)

        # Setup logging - use experiment-specific log file
        log_dir = Path(configs['default']['logging']['log_file']).parent
        log_file = log_dir / 'frodi_exp_train_cdg_training.log'
        setup_logging(str(log_file))

        logger.info("=" * 60)
        logger.info("FRODI EXPERIMENT: EXP-TRAIN-CDG")
        logger.info("Critic-Discernment Game for Reasoning Verification")
        logger.info("=" * 60)
        logger.info(f"Seed: {seed}")
        logger.info(f"Date: {datetime.now().isoformat()}")

        # Setup output directories
        rl_config = configs['training'].get('rl', {})
        output_dir = rl_config.get('output_dir')
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            (Path(output_dir) / 'metrics').mkdir(parents=True, exist_ok=True)

        # Get HuggingFace token
        hf_token = os.environ.get('HF_TOKEN')
        if hf_token:
            logger.info("Using HuggingFace token from environment")
        else:
            logger.warning("No HuggingFace token found")

        models = {}
        model_config = configs['model']

        # Load student model if path provided or using KD checkpoint
        kd_model_path = args.kd_model_path
        if not kd_model_path:
            # Use default KD checkpoint path from config
            kd_model_path = model_config.get('student') or model_config.get('cpt_checkpoint')

        if kd_model_path and Path(kd_model_path).exists():
            logger.info(f"Loading student model from: {kd_model_path}")
            models['student_model'], models['student_tokenizer'] = load_model(
                kd_model_path,
                quantization=False,
                device_index=0,
                token=hf_token
            )
        else:
            logger.error(f"KD model not found at: {kd_model_path}")
            raise FileNotFoundError(f"KD model not found: {kd_model_path}")

        # Load judge model for GRPO
        logger.info(f"Loading judge model: {model_config['judge']}")
        models['judge_model'], models['judge_tokenizer'] = load_model(
            model_config['judge'],
            quantization=True,
            quantization_config=model_config.get('judge_quantization', {}),
            device_index=1 if torch.cuda.device_count() >= 2 else None,
            token=hf_token
        )

        # Enable TF32 for better throughput
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            logger.info("Enabled TF32 and cuDNN benchmark")

        # Run GRPO with CDG
        run_grpo_self_play_with_cdg(
            configs, models, kd_model_path,
            resume_checkpoint=args.resume_from
        )

        logger.info("=" * 60)
        logger.info("FRODI EXPERIMENT EXP-TRAIN-CDG COMPLETED SUCCESSFULLY")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        logger.exception("Full traceback:")
        raise


if __name__ == "__main__":
    main()
