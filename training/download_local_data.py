#!/usr/bin/env python3
"""
Download Real Datasets for FRÓÐI Training - LOCAL VERSION

Simple script to download and prepare all real datasets on local machine.
"""

import logging
import sys
import yaml
import os
from pathlib import Path
from typing import Dict

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from data_loader import RealDataManager

def _get_data_config() -> Dict[str, str]:
    """Helper function to get data directories from LOCAL config"""
    try:
        with open('configs/local_config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        data_config = config.get('data', {})
        return {
            'local_data_dir': data_config.get('local_data_dir', 'local_data'),
            'hf_cache_dir': data_config.get('hf_cache_dir', '.huggingface_cache')
        }
    except (FileNotFoundError, yaml.YAMLError) as e:
        print(f"❌ ERROR: Could not load local_config.yaml: {e}")
        print("Make sure you're running from the frodi directory and local_config.yaml exists")
        sys.exit(1)

def main():
    """Download and prepare all real datasets"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("FRÓÐI Real Dataset Downloader - LOCAL VERSION")
    print("=" * 50)
    
    # Check HuggingFace authentication
    try:
        from huggingface_hub import whoami
        user_info = whoami()
        print(f"✅ HuggingFace authenticated as: {user_info['name']}")
    except Exception as e:
        print(f"❌ HuggingFace authentication failed: {e}")
        print("Please run: huggingface-cli login")
        sys.exit(1)
    
    # Get data directories from config
    config_dirs = _get_data_config()
    local_data_dir = config_dirs['local_data_dir']
    hf_cache_dir = config_dirs['hf_cache_dir']
    
    print(f"📁 Processed data will be saved to: {local_data_dir}")
    print(f"💾 HuggingFace cache directory: {hf_cache_dir}")
    
    # Create directories
    Path(local_data_dir).mkdir(exist_ok=True)
    Path(hf_cache_dir).mkdir(exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    
    # Initialize data manager
    data_manager = RealDataManager(data_dir=local_data_dir)
    
    # Download and prepare datasets
    try:
        print("\n🚀 Starting dataset download...")
        print("This will download ~10GB of data and may take 15-30 minutes...")
        
        data_manager.download_and_prepare_datasets()
        
        print("\n✅ SUCCESS: All datasets downloaded and prepared!")
        print("\nDatasets saved locally:")
        print(f"  - {local_data_dir}/german_monolingual.txt (German texts from OSCAR)")
        print(f"  - {local_data_dir}/english_monolingual.txt (English texts from FineWeb)")
        print(f"  - {local_data_dir}/seed_tasks.jsonl (Seed tasks for training)")
        print(f"  - {local_data_dir}/parallel_translation.jsonl (WMT14 parallel data)")
        print(f"  - {local_data_dir}/qa_data.jsonl (German and English QA data)")
        
        print(f"\n💾 Raw HuggingFace datasets cached at: {hf_cache_dir}")
        
        # Show file sizes
        print("\n📊 File sizes:")
        for file_path in Path(local_data_dir).glob("*.txt"):
            size_mb = file_path.stat().st_size / (1024 * 1024)
            print(f"  - {file_path.name}: {size_mb:.1f} MB")
        
        for file_path in Path(local_data_dir).glob("*.jsonl"):
            size_mb = file_path.stat().st_size / (1024 * 1024)
            print(f"  - {file_path.name}: {size_mb:.1f} MB")
        
        print("\n🚀 Ready for transfer to Berzelius!")
        print(f"Next step: Run the transfer commands shown below")
        
    except Exception as e:
        print(f"\n❌ ERROR: Failed to download datasets: {e}")
        print("Check your HuggingFace authentication and internet connection.")
        sys.exit(1)

if __name__ == "__main__":
    main()