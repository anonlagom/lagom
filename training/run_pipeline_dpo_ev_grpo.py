"""
FRÓÐI DPO → EuroEval GRPO Training Pipeline

Runs Phase 2 (GRPO RL with EuroEval task source) starting from a DPO fine-tuned
Qwen3-1.7B model instead of the usual CPT/SFT checkpoint.

Task source: EuroEval Swedish training sets (6 benchmarks)
  - swerec (sentiment), scala-sv (acceptability), suc3 (NER),
    scandiqa-sv (reading comprehension), hellaswag-sv (commonsense),
    mmlu-sv (knowledge)
  - Adaptive self-play unlocks once overall accuracy >= 70%

Checkpoints:
  - Rolling checkpoint (current_checkpoint/) overwritten every eval_interval
  - Persistent checkpoints (checkpoints/iter_N/) kept permanently
  - Emergency checkpoint (emergency_checkpoint/) written on SIGTERM
"""

import os
import signal
import sys
import argparse
import json
import logging
import random

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,garbage_collection_threshold:0.6'

import yaml
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
import warnings
from transformers.utils import logging as hf_logging

logger = logging.getLogger(__name__)

# ── Global trainer reference for SIGTERM emergency save ──────────────────────
_active_trainer = None


def _sigterm_handler(signum, frame):
    """
    Called when SLURM sends SIGTERM (~90 s before hard kill via --signal=TERM@90).
    Saves current model state to emergency_checkpoint/ so training can resume.
    """
    logger.warning("=" * 60)
    logger.warning("SIGTERM received — saving emergency checkpoint before shutdown")
    logger.warning("=" * 60)

    if _active_trainer is not None:
        try:
            emergency_dir = Path(_active_trainer.output_dir) / 'emergency_checkpoint'
            emergency_dir.mkdir(parents=True, exist_ok=True)

            _active_trainer.student_model.save_pretrained(emergency_dir)
            _active_trainer.student_tokenizer.save_pretrained(emergency_dir)

            # Pull last saved iteration from rolling checkpoint metadata
            current_iter = 0
            rolling_meta = _active_trainer.current_checkpoint_dir / 'checkpoint_metadata.json'
            if rolling_meta.exists():
                with open(rolling_meta) as f:
                    current_iter = json.load(f).get('iteration', 0)

            with open(emergency_dir / 'checkpoint_metadata.json', 'w') as f:
                json.dump({
                    'iteration': current_iter,
                    'timestamp': datetime.now().isoformat(),
                    'reason': 'SIGTERM — emergency save for resume'
                }, f, indent=2)

            logger.info(f"Emergency checkpoint saved (last completed iter: {current_iter}) → {emergency_dir}")
        except Exception as exc:
            logger.error(f"Emergency save failed: {exc}")

    sys.exit(0)


signal.signal(signal.SIGTERM, _sigterm_handler)

# ─────────────────────────────────────────────────────────────────────────────

warnings.filterwarnings("ignore", message=".*generation flags are not valid and may be ignored.*")
hf_logging.set_verbosity_error()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    logger.info(f"Seed set to {seed}")


def setup_logging(log_file: str):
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
    configs = {}
    config_files = {
        'default':  'configs/default_config_dpo_ev_grpo.yaml',
        'model':    'configs/model_config_dpo_ev_grpo.yaml',
        'training': 'configs/training_config_dpo_ev_grpo.yaml',
    }
    for name, path in config_files.items():
        with open(path, 'r') as f:
            configs[name] = yaml.safe_load(f)
        logger.info(f"Loaded {name} config from {path}")
    return configs


def load_model(model_id: str, quantization: bool = False, device_index: int = None,
               quantization_config: dict = None, token: str = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    is_local = model_id.startswith('/') or model_id.startswith('./')
    logger.info(f"Loading model: {model_id} ({'local' if is_local else 'HuggingFace'})")

    tok_kwargs = {"trust_remote_code": True}
    if not is_local and token:
        tok_kwargs["token"] = token
    tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model_kwargs = {"trust_remote_code": True}
    if not is_local and token:
        model_kwargs["token"] = token

    if quantization and quantization_config:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=quantization_config.get('load_in_4bit', True),
            load_in_8bit=quantization_config.get('load_in_8bit', False),
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type=quantization_config.get('bnb_4bit_quant_type', 'nf4'),
            bnb_4bit_use_double_quant=quantization_config.get('bnb_4bit_use_double_quant', True),
        )
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16

    if device_index is not None:
        model_kwargs["device_map"] = {"": device_index}

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    logger.info(f"Loaded: {model_id}")
    return model, tokenizer


def load_swedish_corpora(config: dict) -> dict:
    from datasets import Dataset

    data_dir = Path(config.get('data', {}).get('local_data_dir', ''))
    corpora = {}

    sv_file = data_dir / 'swedish_monolingual.txt'
    if sv_file.exists():
        texts = [l.strip() for l in sv_file.read_text(encoding='utf-8').splitlines() if l.strip()]
        corpora['sv'] = Dataset.from_dict({'text': texts, 'language': ['sv'] * len(texts)})
        logger.info(f"Loaded {len(texts)} Swedish texts")
    else:
        logger.warning(f"Swedish corpus not found: {sv_file} (pretraining loss disabled)")
        corpora['sv'] = Dataset.from_dict({'text': [], 'language': []})

    en_file = data_dir / 'english_monolingual.txt'
    if en_file.exists():
        texts = [l.strip() for l in en_file.read_text(encoding='utf-8').splitlines() if l.strip()]
        corpora['en'] = Dataset.from_dict({'text': texts, 'language': ['en'] * len(texts)})
        logger.info(f"Loaded {len(texts)} English texts")
    else:
        corpora['en'] = Dataset.from_dict({'text': [], 'language': []})

    return corpora


def run_grpo_euroeval(configs: dict, models: dict, dpo_model_path: str, resume_checkpoint: str = None):
    global _active_trainer

    logger.info("=" * 60)
    logger.info("DPO → EUROEVAL GRPO TRAINING")
    logger.info("=" * 60)

    from src.core.frodi_trainer_swedish_euro import FrodiTrainerSwedish, load_euroeval_training_data

    model_load_path = None
    start_iteration = 0

    if resume_checkpoint and Path(resume_checkpoint).exists():
        model_load_path = resume_checkpoint
        logger.info(f"Resuming from: {resume_checkpoint}")
        meta_file = Path(resume_checkpoint) / 'checkpoint_metadata.json'
        if meta_file.exists():
            with open(meta_file) as f:
                start_iteration = json.load(f).get('iteration', 0)
            logger.info(f"Resuming at iteration {start_iteration}")
        else:
            name = Path(resume_checkpoint).name
            if name.startswith('iter_'):
                try:
                    start_iteration = int(name.split('_')[1])
                except (ValueError, IndexError):
                    pass
    else:
        model_load_path = dpo_model_path
        logger.info(f"Starting fresh from DPO model: {dpo_model_path}")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    models['student_model'] = AutoModelForCausalLM.from_pretrained(
        model_load_path,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True
    )
    models['student_tokenizer'] = AutoTokenizer.from_pretrained(
        model_load_path, trust_remote_code=True
    )

    try:
        student_device = next(models['student_model'].parameters()).device
    except StopIteration:
        student_device = torch.device("cuda:0")
    logger.info(f"Student device: {student_device}")

    # Load EuroEval training data
    euroeval_train_dir = configs['default'].get(
        'euroeval_train_dir',
        '$PROJECT_DIR/euroeval/train_sets/sv'
    )
    logger.info(f"Loading EuroEval training data from: {euroeval_train_dir}")
    euroeval_data = load_euroeval_training_data(euroeval_train_dir)
    total = sum(len(v) for v in euroeval_data.values())
    logger.info(f"Loaded {len(euroeval_data)} datasets, {total} total samples")
    for ds, samples in euroeval_data.items():
        logger.info(f"  {ds}: {len(samples)} samples")

    trainer = FrodiTrainerSwedish(
        student_model=models['student_model'],
        student_tokenizer=models['student_tokenizer'],
        teacher_model=models['judge_model'],
        teacher_tokenizer=models['judge_tokenizer'],
        config=configs['training'],
        device=student_device,
        euroeval_data=euroeval_data
    )

    # Expose trainer globally so SIGTERM handler can save it
    _active_trainer = trainer

    # Monolingual corpora used only for pretraining anti-forgetting loss
    corpora = load_swedish_corpora(configs['default'])
    rl_config = configs['training'].get('rl', {})
    n_iterations = rl_config.get('iterations', 400)

    trainer.train_self_play_rl(
        monolingual_corpora=corpora,
        n_iterations=n_iterations,
        start_iteration=start_iteration
    )

    _active_trainer = None

    output_dir = Path(rl_config.get('output_dir'))
    final_path = output_dir / 'final_model'
    logger.info(f"Final model saved to: {final_path}")
    logger.info("EuroEval GRPO training complete.")
    return final_path


def main():
    parser = argparse.ArgumentParser(description='FRÓÐI DPO → EuroEval GRPO')
    parser.add_argument('--dpo-model-path', type=str,
                        default='$PROJECT_DIR/frodi_data/dpo_model/dpo_base',
                        help='Path to DPO fine-tuned student model')
    parser.add_argument('--resume-from', type=str, default=None,
                        help='Checkpoint path to resume from (e.g. emergency_checkpoint/ or checkpoints/iter_200/)')
    args = parser.parse_args()

    configs = load_configurations()
    seed = configs['default'].get('seed', 42)
    set_seed(seed)
    setup_logging(configs['default']['logging']['log_file'])

    logger.info("=" * 60)
    logger.info("FRÓÐI: DPO → EUROEVAL GRPO")
    logger.info("=" * 60)
    logger.info(f"DPO base: {args.dpo_model_path}")
    logger.info(f"Resume:   {args.resume_from or 'None (fresh start)'}")
    logger.info(f"Date:     {datetime.now().isoformat()}")

    for key in ['rl']:
        out = configs['training'].get(key, {}).get('output_dir')
        if out:
            Path(out).mkdir(parents=True, exist_ok=True)

    hf_token = os.environ.get('HF_TOKEN')
    model_config = configs['model']
    models = {}

    logger.info(f"Loading judge model: {model_config['judge']}")
    models['judge_model'], models['judge_tokenizer'] = load_model(
        model_config['judge'],
        quantization=True,
        quantization_config=model_config.get('judge_quantization', {}),
        device_index=1 if torch.cuda.device_count() >= 2 else 0,
        token=hf_token
    )

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    try:
        run_grpo_euroeval(configs, models, args.dpo_model_path, resume_checkpoint=args.resume_from)
    except Exception as e:
        logger.error(f"Training failed: {e}")
        logger.exception("Traceback:")
        raise

    logger.info("=" * 60)
    logger.info("DPO → EUROEVAL GRPO COMPLETED")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
