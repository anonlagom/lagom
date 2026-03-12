"""
FRÓÐI Training Pipeline - NUMERIC JUDGE EXPERIMENT (EXP-REWARD-NUMERIC-JUDGE)

This script runs the GRPO self-play RL phase with numeric 1-10 judge scoring
instead of binary YES/NO feedback.

EXPERIMENT ID: EXP-REWARD-NUMERIC-JUDGE

Key changes from baseline:
- Uses FrodiTrainerSwedishNumericJudge instead of FrodiTrainerSwedish
- Judge outputs JSON: {"REASONING": "...", "SCORE": N}
- Loads experiment-specific configs (training_config_swedish_exp_numeric_judge.yaml)

Usage:
    python run_pipeline_swedish_exp_numeric_judge.py
    python run_pipeline_swedish_exp_numeric_judge.py --resume-from /path/to/checkpoint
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
    """Set seed for reproducibility across all random sources."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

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

    config_files = {
        'default': 'configs/default_config_swedish.yaml',
        'model': 'configs/model_config_swedish_exp_numeric_judge.yaml',
        'training': 'configs/training_config_swedish_exp_numeric_judge.yaml'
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
               quantization_config: dict = None, token: str = None):
    """Load a model with optional quantization."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    is_local = model_id.startswith('/') or model_id.startswith('./')
    logger.info(f"Loading model: {model_id} ({'local path' if is_local else 'HuggingFace'})")

    tokenizer_kwargs = {"trust_remote_code": True}
    if not is_local and token:
        tokenizer_kwargs["token"] = token

    tokenizer = AutoTokenizer.from_pretrained(model_id, **tokenizer_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model_kwargs = {
        "trust_remote_code": True,
    }
    if not is_local and token:
        model_kwargs["token"] = token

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


def run_grpo_numeric_judge(configs: dict, models: dict, resume_checkpoint: str = None):
    """
    Run GRPO Self-Play RL with NUMERIC JUDGE (1-10 scale)

    This is the main entry point for the numeric judge experiment.
    """
    logger.info("=" * 60)
    logger.info("EXP-REWARD-NUMERIC-JUDGE: GRPO with Numeric 1-10 Scoring")
    logger.info("=" * 60)

    # Import the numeric judge trainer
    from src.core.frodi_trainer_swedish_exp_numeric_judge import FrodiTrainerSwedishNumericJudge

    # Determine starting point
    model_load_path = None
    start_iteration = 0

    if resume_checkpoint and Path(resume_checkpoint).exists():
        model_load_path = resume_checkpoint
        logger.info(f"Resuming from checkpoint: {resume_checkpoint}")

        metadata_file = Path(resume_checkpoint) / 'checkpoint_metadata.json'
        if metadata_file.exists():
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
                start_iteration = metadata.get('iteration', 0)
                logger.info(f"Checkpoint iteration: {start_iteration}")
    else:
        # Use CPT checkpoint as starting point (same as baseline)
        cpt_checkpoint = configs['model'].get('cpt_checkpoint')
        if cpt_checkpoint and Path(cpt_checkpoint).exists():
            model_load_path = cpt_checkpoint
            logger.info(f"Starting from CPT checkpoint: {cpt_checkpoint}")
        else:
            # Fall back to student model path from config
            model_load_path = configs['model'].get('student')
            logger.info(f"Starting from student model: {model_load_path}")

    # Load student model
    if model_load_path:
        from transformers import AutoModelForCausalLM, AutoTokenizer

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
        logger.info(f"Loaded student model from: {model_load_path}")

    # Determine device for student model
    try:
        student_device = next(models['student_model'].parameters()).device
    except StopIteration:
        student_device = torch.device("cuda:0")
    logger.info(f"Student model device: {student_device}")

    # Initialize the NUMERIC JUDGE trainer
    trainer = FrodiTrainerSwedishNumericJudge(
        student_model=models['student_model'],
        student_tokenizer=models['student_tokenizer'],
        teacher_model=models['judge_model'],  # Judge model
        teacher_tokenizer=models['judge_tokenizer'],
        config=configs['training'],
        device=student_device
    )

    # Set starting iteration if resuming
    if start_iteration > 0:
        trainer.iteration = start_iteration
        logger.info(f"Resuming from iteration {start_iteration}")

    # Load corpora
    corpora = load_swedish_corpora(configs['default'])

    # Run GRPO training with numeric judge
    rl_config = configs['training'].get('rl', {})
    n_iterations = rl_config.get('iterations', 300)

    logger.info(f"Running {n_iterations} iterations with NUMERIC JUDGE scoring")
    trainer.train_rl(
        monolingual_corpora=corpora,
        max_iterations=n_iterations
    )

    # Save final model
    output_dir = Path(rl_config.get('output_dir', 'outputs/exp_reward_numeric_judge'))
    model_name = configs['model'].get('output', {}).get('phase2_model_name', 'frodi-swedish-numeric-judge')
    save_path = output_dir / model_name

    logger.info(f"Saving final model to: {save_path}")
    save_path.mkdir(parents=True, exist_ok=True)
    models['student_model'].save_pretrained(save_path)
    models['student_tokenizer'].save_pretrained(save_path)

    # Save experiment metadata
    metadata = {
        'experiment_id': 'EXP-REWARD-NUMERIC-JUDGE',
        'model_name': model_name,
        'judge_model': configs['model'].get('judge'),
        'student_model': configs['model'].get('student'),
        'training_date': datetime.now().isoformat(),
        'total_iterations': n_iterations,
        'extraction_stats': trainer.reward_model.get_extraction_stats()
    }
    with open(save_path / 'experiment_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    logger.info("EXP-REWARD-NUMERIC-JUDGE completed!")
    return save_path


def main():
    """Main entry point for Numeric Judge experiment"""
    parser = argparse.ArgumentParser(
        description='FRÓÐI Numeric Judge Experiment (EXP-REWARD-NUMERIC-JUDGE)'
    )
    parser.add_argument(
        '--resume-from', type=str, default=None,
        help='Path to checkpoint to resume training from'
    )
    args = parser.parse_args()

    try:
        # Load configurations
        configs = load_configurations()

        # Set random seed for reproducibility
        seed = configs['default'].get('seed', 42)
        set_seed(seed)

        # Setup logging
        log_dir = Path(configs['training'].get('rl', {}).get(
            'output_dir', 'outputs/exp_reward_numeric_judge'
        )) / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = str(log_dir / 'training.log')
        setup_logging(log_file)

        logger.info("=" * 60)
        logger.info("FRÓÐI EXPERIMENT: EXP-REWARD-NUMERIC-JUDGE")
        logger.info("=" * 60)
        logger.info(f"Numeric 1-10 Judge Scoring instead of Binary YES/NO")
        logger.info(f"Seed: {seed}")
        logger.info(f"Date: {datetime.now().isoformat()}")

        # Setup output directories
        output_dir = configs['training'].get('rl', {}).get('output_dir')
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Get HuggingFace token
        hf_token = os.environ.get('HF_TOKEN')
        if hf_token:
            logger.info("Using HuggingFace token from environment")
        else:
            logger.warning("No HuggingFace token found")

        models = {}
        model_config = configs['model']

        # Load judge model (Qwen3-32B with quantization)
        logger.info(f"Loading judge model: {model_config['judge']}")
        models['judge_model'], models['judge_tokenizer'] = load_model(
            model_config['judge'],
            quantization=True,
            quantization_config=model_config.get('judge_quantization', {}),
            device_index=1 if torch.cuda.device_count() >= 2 else None,
            token=hf_token
        )
        
        # Check and log generation config for Qwen3 thinking mode
        if hasattr(models['judge_model'], 'generation_config'):
            gen_config = models['judge_model'].generation_config
            thinking_enabled = getattr(gen_config, 'enable_thinking', 'not set')
            logger.info(f"Judge model generation_config.enable_thinking: {thinking_enabled}")
            
            # Try to disable thinking mode if enabled
            if thinking_enabled is True:
                try:
                    gen_config.enable_thinking = False
                    logger.info("Disabled thinking mode on judge model")
                except Exception as e:
                    logger.warning(f"Could not disable thinking mode: {e}")

        # Enable TF32 for better throughput
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            logger.info("Enabled TF32 and cuDNN benchmark")

        # Run the experiment
        run_grpo_numeric_judge(configs, models, resume_checkpoint=args.resume_from)

        logger.info("=" * 60)
        logger.info("EXP-REWARD-NUMERIC-JUDGE COMPLETED SUCCESSFULLY")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        logger.exception("Full traceback:")
        raise


if __name__ == "__main__":
    main()
