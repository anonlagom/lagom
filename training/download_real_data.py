#!/usr/bin/env python3
"""
Download Real Datasets for FRÓÐI Training

Simple script to download and prepare all real datasets.
"""

import logging
import sys
import yaml
from pathlib import Path
from typing import Dict

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from data_loader import RealDataManager

def _get_data_config() -> Dict[str, str]:
    """Helper function to get data directories from config"""
    try:
        with open('configs/default_config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        data_config = config.get('data', {})
        return {
            'local_data_dir': data_config.get('local_data_dir', 'frodi_data'),
            'hf_cache_dir': data_config.get('hf_cache_dir', None)
        }
    except (FileNotFoundError, yaml.YAMLError):
        return {
            'local_data_dir': 'frodi_data',
            'hf_cache_dir': None
        }

def main():
    """Download and prepare all real datasets"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("FRÓÐI Real Dataset Downloader")
    print("=" * 40)
    
    # Get data directories from config
    config_dirs = _get_data_config()
    local_data_dir = config_dirs['local_data_dir']
    hf_cache_dir = config_dirs['hf_cache_dir']
    
    print(f"Processed data will be saved to: {local_data_dir}")
    if hf_cache_dir:
        print(f"HuggingFace cache directory: {hf_cache_dir}")
    
    # Initialize data manager
    data_manager = RealDataManager(data_dir=local_data_dir)
    
    # Download and prepare datasets
    try:
        data_manager.download_and_prepare_datasets()
        
        print("\n✅ SUCCESS: All datasets downloaded and prepared!")
        print("\nDatasets saved:")
        print(f"  - {local_data_dir}/german_monolingual.txt (German texts from OSCAR)")
        print(f"  - {local_data_dir}/english_monolingual.txt (English texts from FineWeb)")
        print(f"  - {local_data_dir}/seed_tasks.jsonl (Seed tasks for training)")
        print(f"  - {local_data_dir}/parallel_translation.jsonl (WMT14 parallel data)")
        print(f"  - {local_data_dir}/qa_data.jsonl (German and English QA data)")
        
        if hf_cache_dir:
            print(f"\nRaw HuggingFace datasets cached at: {hf_cache_dir}")
        
        print("\n🚀 Ready for training! Run: python run_pipeline.py")
        
    except Exception as e:
        print(f"\n❌ ERROR: Failed to download datasets: {e}")
        print("Please check your internet connection and try again.")
        sys.exit(1)

if __name__ == "__main__":
    main() 