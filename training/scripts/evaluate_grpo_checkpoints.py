#!/usr/bin/env python3
"""
Post-Training EuroEval Evaluation for GRPO Checkpoints

This script evaluates GRPO training checkpoints using EuroEval Swedish validation.
It must be run inside the euroeval.sif container (separate from GRPO training which uses env.sif).

Usage:
    # From SLURM script (inside euroeval.sif container):
    python scripts/evaluate_grpo_checkpoints.py \
        --metrics-dir /path/to/self_play_rl_swedish/metrics \
        --output-dir /path/to/self_play_rl_swedish

    # Or evaluate specific checkpoint:
    python scripts/evaluate_grpo_checkpoints.py \
        --checkpoint /path/to/checkpoint \
        --iteration 100
"""

import argparse
import json
import logging
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Swedish benchmark metrics
SWEDISH_METRICS = {
    'swerec': 'test_mcc',
    'scala-sv': 'test_mcc',
    'suc3': 'test_micro_f1_no_misc',
    'scandiqa-sv': 'test_f1',
    'swedn': 'test_bertscore',
    'mmlu-sv': 'test_mcc',
    'hellaswag-sv': 'test_mcc',
}


def run_euroeval_on_checkpoint(
    checkpoint_path: str,
    iteration: int,
    results_dir: Path,
    cache_dir: str,
    num_iterations: int = 1,
    batch_size: int = 16
) -> Optional[Dict[str, Any]]:
    """
    Run EuroEval Swedish validation on a single checkpoint.
    
    Args:
        checkpoint_path: Path to the model checkpoint
        iteration: Training iteration number
        results_dir: Directory to save results
        cache_dir: EuroEval cache directory
        num_iterations: Number of evaluation iterations
        batch_size: Batch size for evaluation
        
    Returns:
        Dictionary with evaluation results or None if failed
    """
    try:
        from euroeval import Benchmarker
    except ImportError:
        logger.error(
            "EuroEval not available. Make sure you're running inside euroeval.sif container."
        )
        return None
    
    logger.info(f"Evaluating checkpoint at iteration {iteration}: {checkpoint_path}")
    
    # Create results file for this evaluation
    results_file = results_dir / f'euroeval_iter_{iteration}.jsonl'
    
    try:
        benchmarker = Benchmarker(
            results_path=str(results_file),
            cache_dir=cache_dir
        )
        
        # Run Swedish validation benchmark
        results = benchmarker.benchmark(
            model=checkpoint_path,
            language="sv",
            device="cuda",
            evaluate_val_split=True,
            trust_remote_code=True,
            save_results=True,
            verbose=True,
            num_iterations=num_iterations,
            batch_size=batch_size
        )
        
        logger.info(f"EuroEval completed for iteration {iteration}")
        
        # Parse results
        return parse_euroeval_results(results_file, iteration)
        
    except Exception as e:
        logger.error(f"EuroEval failed for iteration {iteration}: {e}")
        return None


def parse_euroeval_results(results_file: Path, iteration: int) -> Optional[Dict[str, Any]]:
    """Parse EuroEval results from JSONL file."""
    
    # Try to find results file (euroeval may use different naming)
    possible_files = [
        results_file,
        results_file.parent / 'euroeval_benchmark_results.jsonl'
    ]
    
    results_path = None
    for path in possible_files:
        if path.exists():
            results_path = path
            break
    
    if not results_path:
        logger.warning(f"No results file found for iteration {iteration}")
        return None
    
    scores = {}
    
    try:
        with open(results_path, 'r') as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                
                # Filter for Swedish
                if 'sv' not in record.get('dataset_languages', []):
                    continue
                
                dataset = record.get('dataset', '')
                if dataset in SWEDISH_METRICS:
                    metric_key = SWEDISH_METRICS[dataset]
                    value = record.get('results', {}).get('total', {}).get(metric_key)
                    if value is not None:
                        scores[dataset] = float(value)
    
    except Exception as e:
        logger.error(f"Failed to parse results: {e}")
        return None
    
    if not scores:
        logger.warning(f"No Swedish benchmark scores found for iteration {iteration}")
        return None
    
    # Compute aggregate score
    aggregate_score = np.mean(list(scores.values()))
    
    return {
        'iteration': iteration,
        'timestamp': datetime.now().isoformat(),
        'aggregate_score': float(aggregate_score),
        'scores': scores,
        'num_datasets': len(scores)
    }


def load_pending_checkpoints(metrics_dir: Path, output_dir: Path) -> List[Dict[str, Any]]:
    """
    Load list of checkpoints pending evaluation.
    
    With storage-efficient mode, only best_model and final_model are saved.
    Falls back to queue file if it exists for backwards compatibility.
    """
    checkpoints = []
    
    # Check for queue file (backwards compatibility)
    queue_file = metrics_dir / 'pending_eval_checkpoints.jsonl'
    if queue_file.exists():
        with open(queue_file, 'r') as f:
            for line in f:
                if not line.strip():
                    continue
                entry = json.loads(line)
                if not entry.get('evaluated', False):
                    # Verify checkpoint still exists
                    if Path(entry.get('checkpoint_path', '')).exists():
                        checkpoints.append(entry)
    
    # If no queue file or empty, check for best_model and final_model directly
    if not checkpoints:
        logger.info("No queue file found, checking for best_model and final_model...")
        
        # Check best_model
        best_model_dir = output_dir / 'best_model'
        if best_model_dir.exists():
            metadata_file = best_model_dir / 'best_model_metadata.json'
            iteration = 0
            if metadata_file.exists():
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                    iteration = metadata.get('iteration', 0)
            checkpoints.append({
                'checkpoint_path': str(best_model_dir),
                'iteration': iteration,
                'model_type': 'best_model'
            })
            logger.info(f"Found best_model at iteration {iteration}")
        
        # Check final_model
        final_model_dir = output_dir / 'final_model'
        if final_model_dir.exists():
            metadata_file = final_model_dir / 'model_metadata.json'
            iteration = 0
            if metadata_file.exists():
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                    iteration = metadata.get('iteration', 0)
            checkpoints.append({
                'checkpoint_path': str(final_model_dir),
                'iteration': iteration,
                'model_type': 'final_model'
            })
            logger.info(f"Found final_model at iteration {iteration}")
    
    # Sort by iteration
    checkpoints.sort(key=lambda x: x.get('iteration', 0))
    return checkpoints


def save_progress_results(
    result: Dict[str, Any],
    progress_file: Path
):
    """Append evaluation result to progress file."""
    with open(progress_file, 'a') as f:
        f.write(json.dumps(result) + '\n')


def save_csv_results(result: Dict[str, Any], csv_file: Path):
    """Save result to CSV file."""
    import csv
    
    scores = result.get('scores', {})
    row = {
        'iteration': result.get('iteration', 0),
        'timestamp': result.get('timestamp', ''),
        'aggregate_score': result.get('aggregate_score', 0),
        **scores
    }
    
    write_header = not csv_file.exists()
    
    with open(csv_file, 'a', newline='') as f:
        fieldnames = ['iteration', 'timestamp', 'aggregate_score'] + list(SWEDISH_METRICS.keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def update_best_model_with_euroeval(
    eval_results: List[Dict[str, Any]],
    output_dir: Path
):
    """
    Update best model metadata with EuroEval scores.
    
    In storage-efficient mode, best_model was already saved during training
    based on training reward. This updates its metadata with EuroEval scores.
    """
    if not eval_results:
        logger.warning("No evaluation results")
        return
    
    best_model_dir = output_dir / 'best_model'
    final_model_dir = output_dir / 'final_model'
    
    # Find results for best_model and final_model
    best_model_result = None
    final_model_result = None
    
    for result in eval_results:
        model_type = result.get('model_type', '')
        if model_type == 'best_model':
            best_model_result = result
        elif model_type == 'final_model':
            final_model_result = result
    
    # Update best_model metadata with EuroEval score
    if best_model_result and best_model_dir.exists():
        metadata_file = best_model_dir / 'best_model_metadata.json'
        metadata = {}
        if metadata_file.exists():
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
        
        metadata['euroeval_aggregate_score'] = best_model_result.get('aggregate_score')
        metadata['euroeval_scores'] = best_model_result.get('scores', {})
        metadata['euroeval_timestamp'] = datetime.now().isoformat()
        
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Updated best_model metadata with EuroEval score: {best_model_result.get('aggregate_score'):.2f}")
    
    # Update final_model metadata with EuroEval score
    if final_model_result and final_model_dir.exists():
        metadata_file = final_model_dir / 'model_metadata.json'
        metadata = {}
        if metadata_file.exists():
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
        
        metadata['euroeval_aggregate_score'] = final_model_result.get('aggregate_score')
        metadata['euroeval_scores'] = final_model_result.get('scores', {})
        metadata['euroeval_timestamp'] = datetime.now().isoformat()
        
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Updated final_model metadata with EuroEval score: {final_model_result.get('aggregate_score'):.2f}")
    
    # Report which model is actually best by EuroEval
    if best_model_result and final_model_result:
        best_score = best_model_result.get('aggregate_score', 0)
        final_score = final_model_result.get('aggregate_score', 0)
        
        if final_score > best_score:
            logger.info(
                f"NOTE: final_model ({final_score:.2f}) scores higher than "
                f"best_model ({best_score:.2f}) on EuroEval. "
                f"Consider using final_model for deployment."
            )
        else:
            logger.info(
                f"best_model ({best_score:.2f}) confirmed as best by EuroEval "
                f"(final_model: {final_score:.2f})"
            )


def update_training_summary(output_dir: Path, eval_results: List[Dict[str, Any]]):
    """Update training summary with evaluation results."""
    summary_file = output_dir / 'training_summary.json'
    
    if not summary_file.exists():
        logger.warning("Training summary not found, creating new one")
        summary = {}
    else:
        with open(summary_file, 'r') as f:
            summary = json.load(f)
    
    # Find best result
    if eval_results:
        best_result = max(eval_results, key=lambda x: x.get('aggregate_score', float('-inf')))
        summary['best_model'] = {
            'iteration': best_result.get('iteration', 0),
            'score': best_result.get('aggregate_score', 0),
            'path': str(output_dir / 'best_model')
        }
    
    summary['eval_history'] = eval_results
    summary['post_training_eval_completed'] = True
    summary['post_training_eval_timestamp'] = datetime.now().isoformat()
    summary['pending_evaluations'] = 0
    
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Updated training summary: {summary_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Run EuroEval on GRPO training checkpoints'
    )
    parser.add_argument(
        '--metrics-dir',
        type=str,
        default='$PROJECT_DIR/frodi_data/self_play_rl_swedish/metrics',
        help='Directory containing pending_eval_checkpoints.jsonl'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='$PROJECT_DIR/frodi_data/self_play_rl_swedish',
        help='Output directory for best model and results'
    )
    parser.add_argument(
        '--cache-dir',
        type=str,
        default='$PROJECT_DIR/euroeval/.euroeval_cache',
        help='EuroEval cache directory'
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Evaluate a specific checkpoint instead of pending queue'
    )
    parser.add_argument(
        '--iteration',
        type=int,
        default=0,
        help='Iteration number for specific checkpoint evaluation'
    )
    parser.add_argument(
        '--num-iterations',
        type=int,
        default=1,
        help='Number of EuroEval iterations (1 for speed, 3 for stability)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=16,
        help='Batch size for evaluation'
    )
    
    args = parser.parse_args()
    
    metrics_dir = Path(args.metrics_dir)
    output_dir = Path(args.output_dir)
    cache_dir = args.cache_dir
    
    # Ensure directories exist
    metrics_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Results files
    progress_file = metrics_dir / 'euroeval_grpo_progress.jsonl'
    csv_file = metrics_dir / 'euroeval_progress.csv'
    results_dir = metrics_dir / 'euroeval_runs'
    results_dir.mkdir(exist_ok=True)
    
    print("=" * 60)
    print("GRPO Checkpoint EuroEval Evaluation")
    print("=" * 60)
    print(f"Metrics directory: {metrics_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Cache directory: {cache_dir}")
    print()
    
    eval_results = []
    
    if args.checkpoint:
        # Evaluate single checkpoint
        result = run_euroeval_on_checkpoint(
            args.checkpoint,
            args.iteration,
            results_dir,
            cache_dir,
            args.num_iterations,
            args.batch_size
        )
        
        if result:
            eval_results.append(result)
            save_progress_results(result, progress_file)
            save_csv_results(result, csv_file)
            print(f"\nResult: aggregate_score={result['aggregate_score']:.2f}")
            print(f"Scores: {result['scores']}")
    else:
        # Evaluate all pending checkpoints (storage-efficient: only best_model and final_model)
        pending = load_pending_checkpoints(metrics_dir, output_dir)
        
        if not pending:
            print("No checkpoints to evaluate.")
            print("Run GRPO training first: sbatch scripts/frodi_grpo_swedish.sh")
            sys.exit(0)
        
        print(f"Found {len(pending)} checkpoints to evaluate")
        for entry in pending:
            model_type = entry.get('model_type', 'checkpoint')
            print(f"  - {model_type}: iteration {entry.get('iteration', 0)}")
        print()
        
        for entry in pending:
            checkpoint_path = entry.get('checkpoint_path')
            iteration = entry.get('iteration', 0)
            model_type = entry.get('model_type', 'checkpoint')
            
            if not checkpoint_path or not Path(checkpoint_path).exists():
                logger.warning(f"Checkpoint not found: {checkpoint_path}")
                continue
            
            print(f"Evaluating {model_type} (iteration {iteration})...")
            
            result = run_euroeval_on_checkpoint(
                checkpoint_path,
                iteration,
                results_dir,
                cache_dir,
                args.num_iterations,
                args.batch_size
            )
            
            if result:
                result['model_type'] = model_type
                eval_results.append(result)
                save_progress_results(result, progress_file)
                save_csv_results(result, csv_file)
                
                print(f"  {model_type} (iter {iteration}): aggregate={result['aggregate_score']:.2f}")
        
        # Update best model metadata with EuroEval score (if best_model was evaluated)
        update_best_model_with_euroeval(eval_results, output_dir)
        
        # Update training summary
        update_training_summary(output_dir, eval_results)
    
    print()
    print("=" * 60)
    print("Evaluation Complete!")
    print("=" * 60)
    
    if eval_results:
        best = max(eval_results, key=lambda x: x.get('aggregate_score', 0))
        print(f"Best model: iteration {best['iteration']} with score {best['aggregate_score']:.2f}")
        print(f"Results saved to: {progress_file}")
        print(f"CSV results: {csv_file}")
        print()
        print("Generate plots with:")
        print(f"  python /home/YOUR_USERNAME/evaluation/scripts/plot_grpo_progress.py \\")
        print(f"    --results-dir {metrics_dir}")


if __name__ == "__main__":
    main()

