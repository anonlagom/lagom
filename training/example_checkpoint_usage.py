#!/usr/bin/env python3
"""
Example script demonstrating enhanced checkpointing and resume functionality
for the FRÓÐI trainer.
"""

import logging
from pathlib import Path
from src.core.frodi_trainer import FrodiTrainer
from run_pipeline import load_models, load_datasets, load_configs

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler('checkpoint_example.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def main():
    """Example of using checkpointing and resume functionality"""
    
    # Load configurations
    configs = load_configs()
    
    # Check if we should resume from a checkpoint
    checkpoint_dir = Path("outputs/checkpoints/latest")
    resume_training = checkpoint_dir.exists()
    
    if resume_training:
        logger.info("Found existing checkpoint. Resuming training...")
        
        # Load models (required for trainer initialization)
        models = load_models(configs['model'])
        datasets = load_datasets(configs['data'])
        
        # Initialize trainer
        trainer = FrodiTrainer(
            student_model=models['student_model'],
            student_tokenizer=models['student_tokenizer'],
            teacher_model=models['teacher_model'],
            teacher_tokenizer=models['teacher_tokenizer'],
            back_translation_model=models.get('bt_model'),
            back_translation_tokenizer=models.get('bt_tokenizer'),
            config=configs,
            device=configs.get('device', 'cuda')
        )
        
        # Resume from checkpoint
        if trainer.resume_from_checkpoint():
            logger.info(f"Successfully resumed from iteration {trainer.iteration}")
            
            # Check which phase we're in
            if not trainer.phase1_completed:
                logger.info("Resuming Phase 1: Distillation warm-start")
                trainer.distillation_warmstart(
                    datasets['seed_tasks'],
                    datasets['monolingual_corpora'],
                    n_epochs=configs.get('distillation', {}).get('n_epochs', 5)
                )
            
            # Continue with Phase 2
            logger.info("Continuing Phase 2: Self-play RL training")
            trainer.train_self_play_rl(
                datasets['monolingual_corpora'],
                n_iterations=configs.get('rl', {}).get('n_iterations', 10000)
            )
        else:
            logger.error("Failed to resume from checkpoint. Starting fresh training.")
            start_fresh_training(trainer, datasets, configs)
    
    else:
        logger.info("No checkpoint found. Starting fresh training...")
        
        # Load models and datasets
        models = load_models(configs['model'])
        datasets = load_datasets(configs['data'])
        
        # Initialize trainer
        trainer = FrodiTrainer(
            student_model=models['student_model'],
            student_tokenizer=models['student_tokenizer'],
            teacher_model=models['teacher_model'],
            teacher_tokenizer=models['teacher_tokenizer'],
            back_translation_model=models.get('bt_model'),
            back_translation_tokenizer=models.get('bt_tokenizer'),
            config=configs,
            device=configs.get('device', 'cuda')
        )
        
        start_fresh_training(trainer, datasets, configs)

def start_fresh_training(trainer, datasets, configs):
    """Start training from the beginning"""
    
    # Phase 1: Distillation warm-start
    logger.info("Starting Phase 1: Distillation warm-start")
    trainer.distillation_warmstart(
        datasets['seed_tasks'],
        datasets['monolingual_corpora'],
        n_epochs=configs.get('distillation', {}).get('n_epochs', 5)
    )
    
    # Phase 2: Self-play RL training
    logger.info("Starting Phase 2: Self-play RL training")
    trainer.train_self_play_rl(
        datasets['monolingual_corpora'],
        n_iterations=configs.get('rl', {}).get('n_iterations', 10000)
    )

def analyze_training_progress(checkpoint_path=None):
    """Analyze training progress from saved metrics"""
    
    if checkpoint_path is None:
        checkpoint_path = Path("outputs/checkpoints/latest")
    else:
        checkpoint_path = Path(checkpoint_path)
    
    metrics_file = checkpoint_path / "metrics.json"
    
    if not metrics_file.exists():
        logger.error(f"Metrics file not found: {metrics_file}")
        return
    
    import json
    import matplotlib.pyplot as plt
    import numpy as np
    
    # Load metrics
    with open(metrics_file, 'r') as f:
        metrics = json.load(f)
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Training Loss
    if metrics.get('training_loss'):
        axes[0, 0].plot(metrics['training_loss'])
        axes[0, 0].set_title('Training Loss (Distillation Phase)')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
    
    # Plot 2: Policy Loss
    if metrics.get('policy_loss'):
        axes[0, 1].plot(metrics['policy_loss'])
        axes[0, 1].set_title('Policy Loss (RL Phase)')
        axes[0, 1].set_xlabel('Iteration')
        axes[0, 1].set_ylabel('Loss')
    
    # Plot 3: Reward History
    if metrics.get('reward_history'):
        axes[1, 0].plot(metrics['reward_history'])
        axes[1, 0].set_title('Average Reward')
        axes[1, 0].set_xlabel('Iteration')
        axes[1, 0].set_ylabel('Reward')
    
    # Plot 4: Success Rate
    if metrics.get('success_rates'):
        axes[1, 1].plot(metrics['success_rates'])
        axes[1, 1].set_title('Success Rate')
        axes[1, 1].set_xlabel('Iteration')
        axes[1, 1].set_ylabel('Success Rate')
    
    plt.tight_layout()
    plt.savefig(f"outputs/metrics/training_analysis_{checkpoint_path.name}.png")
    plt.show()
    
    # Print summary statistics
    logger.info("=== Training Progress Summary ===")
    if metrics.get('success_rates'):
        logger.info(f"Current Success Rate: {metrics['success_rates'][-1]:.4f}")
        logger.info(f"Best Success Rate: {max(metrics['success_rates']):.4f}")
    
    if metrics.get('reward_history'):
        logger.info(f"Current Average Reward: {metrics['reward_history'][-1]:.4f}")
        logger.info(f"Best Average Reward: {max(metrics['reward_history']):.4f}")
    
    if metrics.get('iteration_times'):
        avg_time = np.mean(metrics['iteration_times'])
        logger.info(f"Average Iteration Time: {avg_time:.2f}s")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="FRÓÐI Training with Checkpointing")
    parser.add_argument("--resume", action="store_true", help="Force resume from checkpoint")
    parser.add_argument("--analyze", action="store_true", help="Analyze training progress")
    parser.add_argument("--checkpoint", type=str, help="Specific checkpoint path")
    
    args = parser.parse_args()
    
    try:
        if args.analyze:
            analyze_training_progress(args.checkpoint)
        else:
            main()
    except KeyboardInterrupt:
        logger.info("Training interrupted by user. Checkpoint saved.")
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise