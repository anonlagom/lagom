#!/usr/bin/env python3
"""
Memory monitoring utility for FRÓÐI training pipeline
"""

import time
import torch
import psutil
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

def log_memory_usage(iteration=None, phase="Unknown"):
    """Log current memory usage"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # CPU Memory
    cpu_memory = psutil.virtual_memory()
    cpu_used_gb = cpu_memory.used / (1024**3)
    cpu_total_gb = cpu_memory.total / (1024**3)
    cpu_percent = cpu_memory.percent
    
    # GPU Memory
    if torch.cuda.is_available():
        gpu_allocated = torch.cuda.memory_allocated() / (1024**3)
        gpu_reserved = torch.cuda.memory_reserved() / (1024**3)
        gpu_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        gpu_free = gpu_total - gpu_allocated
        gpu_percent = (gpu_allocated / gpu_total) * 100
        
        log_msg = (
            f"[{timestamp}] {phase}"
            + (f" - Iter {iteration}" if iteration else "")
            + f"\n  CPU: {cpu_used_gb:.2f}/{cpu_total_gb:.2f}GB ({cpu_percent:.1f}%)"
            + f"\n  GPU: {gpu_allocated:.2f}/{gpu_total:.2f}GB ({gpu_percent:.1f}%) "
            + f"Reserved: {gpu_reserved:.2f}GB Free: {gpu_free:.2f}GB"
        )
    else:
        log_msg = (
            f"[{timestamp}] {phase}"
            + (f" - Iter {iteration}" if iteration else "")
            + f"\n  CPU: {cpu_used_gb:.2f}/{cpu_total_gb:.2f}GB ({cpu_percent:.1f}%)"
            + f"\n  GPU: Not available"
        )
    
    logger.info(log_msg)
    return {
        'timestamp': timestamp,
        'cpu_used_gb': cpu_used_gb,
        'cpu_percent': cpu_percent,
        'gpu_allocated_gb': gpu_allocated if torch.cuda.is_available() else 0,
        'gpu_percent': gpu_percent if torch.cuda.is_available() else 0
    }

def monitor_training_memory(log_file="logs/memory_usage.log"):
    """Continuous memory monitoring during training"""
    import os
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    logger.info("Starting memory monitoring...")
    logger.info("="*60)
    
    try:
        iteration = 0
        while True:
            log_memory_usage(iteration, "Monitoring")
            time.sleep(30)  # Log every 30 seconds
            iteration += 1
    except KeyboardInterrupt:
        logger.info("\nMemory monitoring stopped.")

if __name__ == "__main__":
    monitor_training_memory() 