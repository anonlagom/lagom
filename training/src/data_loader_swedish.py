"""
Swedish Data Loading for FRÓÐI

This module provides data loading for Swedish-English training.
Loads data from local parquet files or processed text files.
"""

import json
import logging
import random
import os
from pathlib import Path
from typing import Dict, List, Optional, Any
import yaml

# Import datasets only when needed (may not be available in all environments)
try:
    from datasets import Dataset
except ImportError:
    Dataset = None

logger = logging.getLogger(__name__)

# Local parquet file paths
SWEDISH_PARQUET = Path("$PROJECT_DIR/frodi_data/large_shuffled_swedish.parquet")
ENGLISH_PARQUET = Path("$PROJECT_DIR/frodi_data/large_shuffled_english.parquet")


def _get_swedish_data_config() -> Dict[str, str]:
    """Get data directories from Swedish config"""
    config_files = ['configs/local_config.yaml', 'configs/default_config_swedish.yaml']
    
    for config_file in config_files:
        try:
            with open(config_file, 'r') as f:
                config = yaml.safe_load(f)
            data_config = config.get('data', {})
            return {
                'local_data_dir': data_config.get('local_data_dir', '$PROJECT_DIR/frodi_data'),
                'hf_cache_dir': data_config.get('hf_cache_dir', None)
            }
        except (FileNotFoundError, yaml.YAMLError):
            continue
    
    return {
        'local_data_dir': '$PROJECT_DIR/frodi_data',
        'hf_cache_dir': None
    }


def load_swedish_seed_tasks(file_path: str) -> Dataset:
    """Load Swedish seed tasks from JSONL file"""
    if not os.path.exists(file_path):
        logger.warning(f"Seed tasks file not found: {file_path}")
        return Dataset.from_dict({
            'task_type': [], 'source_lang': [], 'target_lang': [],
            'source_text': [], 'target_text': [], 'difficulty': []
        })
    
    data = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        
        logger.info(f"Loaded {len(data)} Swedish seed tasks from {file_path}")
        return Dataset.from_list(data)
    
    except Exception as e:
        logger.error(f"Error loading seed tasks: {e}")
        return Dataset.from_dict({
            'task_type': [], 'source_lang': [], 'target_lang': [],
            'source_text': [], 'target_text': [], 'difficulty': []
        })


def load_swedish_corpora(config: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    Load Swedish and English monolingual corpora.
    
    First tries to load from processed text files. If not found, falls back to
    loading directly from local parquet files.
    
    Returns dict with 'sv' and 'en' keys containing Dataset-like objects.
    """
    config_dirs = _get_swedish_data_config()
    data_dir = Path(config_dirs['local_data_dir'])
    
    corpora = {}
    
    # Load Swedish data
    swedish_file = data_dir / 'swedish_monolingual.txt'
    if swedish_file.exists():
        swedish_texts = []
        with open(swedish_file, 'r', encoding='utf-8') as f:
            swedish_texts = [line.strip() for line in f if line.strip()]
        
        if Dataset is not None:
            corpora['sv'] = Dataset.from_dict({
                'text': swedish_texts,
                'language': ['sv'] * len(swedish_texts)
            })
        else:
            # Fallback to simple dict if datasets not available
            corpora['sv'] = {'text': swedish_texts, 'language': ['sv'] * len(swedish_texts)}
        logger.info(f"Loaded {len(swedish_texts)} Swedish texts from text file")
    elif SWEDISH_PARQUET.exists():
        # Fallback: load directly from parquet
        logger.info(f"Loading Swedish data directly from parquet: {SWEDISH_PARQUET}")
        try:
            import pandas as pd
            df = pd.read_parquet(SWEDISH_PARQUET)
            text_col = 'text' if 'text' in df.columns else df.columns[0]
            swedish_texts = [t.strip() for t in df[text_col] if isinstance(t, str) and 50 < len(t) < 4000]
            if Dataset is not None:
                corpora['sv'] = Dataset.from_dict({
                    'text': swedish_texts,
                    'language': ['sv'] * len(swedish_texts)
                })
            else:
                corpora['sv'] = {'text': swedish_texts, 'language': ['sv'] * len(swedish_texts)}
            logger.info(f"Loaded {len(swedish_texts)} Swedish texts from parquet")
            del df
        except Exception as e:
            logger.error(f"Failed to load Swedish parquet: {e}")
            corpora['sv'] = {'text': [], 'language': []} if Dataset is None else Dataset.from_dict({'text': [], 'language': []})
    else:
        logger.warning(f"Swedish data not found at {swedish_file} or {SWEDISH_PARQUET}")
        corpora['sv'] = {'text': [], 'language': []} if Dataset is None else Dataset.from_dict({'text': [], 'language': []})
    
    # Load English data (anchor for CPT)
    english_file = data_dir / 'english_monolingual.txt'
    if english_file.exists():
        english_texts = []
        with open(english_file, 'r', encoding='utf-8') as f:
            english_texts = [line.strip() for line in f if line.strip()]
        
        if Dataset is not None:
            corpora['en'] = Dataset.from_dict({
                'text': english_texts,
                'language': ['en'] * len(english_texts)
            })
        else:
            corpora['en'] = {'text': english_texts, 'language': ['en'] * len(english_texts)}
        logger.info(f"Loaded {len(english_texts)} English anchor texts from text file")
    elif ENGLISH_PARQUET.exists():
        # Fallback: load directly from parquet
        logger.info(f"Loading English data directly from parquet: {ENGLISH_PARQUET}")
        try:
            import pandas as pd
            df = pd.read_parquet(ENGLISH_PARQUET)
            text_col = 'text' if 'text' in df.columns else df.columns[0]
            english_texts = [t.strip() for t in df[text_col] if isinstance(t, str) and 100 < len(t) < 2000]
            if Dataset is not None:
                corpora['en'] = Dataset.from_dict({
                    'text': english_texts,
                    'language': ['en'] * len(english_texts)
                })
            else:
                corpora['en'] = {'text': english_texts, 'language': ['en'] * len(english_texts)}
            logger.info(f"Loaded {len(english_texts)} English texts from parquet")
            del df
        except Exception as e:
            logger.error(f"Failed to load English parquet: {e}")
            corpora['en'] = {'text': [], 'language': []} if Dataset is None else Dataset.from_dict({'text': [], 'language': []})
    else:
        corpora['en'] = {'text': [], 'language': []} if Dataset is None else Dataset.from_dict({'text': [], 'language': []})
    
    # Calculate total
    total_texts = 0
    for key, dataset in corpora.items():
        if isinstance(dataset, dict):
            total_texts += len(dataset.get('text', []))
        else:
            total_texts += len(dataset)
    
    logger.info(f"Loaded corpora: {total_texts} total texts across {len(corpora)} languages")
    
    return corpora


def load_swedish_parallel_data(file_path: str = None) -> List[Dict]:
    """Load Swedish-English parallel translation data"""
    if file_path is None:
        config_dirs = _get_swedish_data_config()
        file_path = Path(config_dirs['local_data_dir']) / 'parallel_translation_sv_en.jsonl'
    
    parallel_data = []
    
    if not Path(file_path).exists():
        logger.warning(f"Parallel data file not found: {file_path}")
        return parallel_data
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    parallel_data.append(json.loads(line.strip()))
        
        logger.info(f"Loaded {len(parallel_data)} Swedish-English parallel pairs")
    except Exception as e:
        logger.error(f"Error loading parallel data: {e}")
    
    return parallel_data


def load_swedish_qa_data(file_path: str = None) -> List[Dict]:
    """Load Swedish QA data"""
    if file_path is None:
        config_dirs = _get_swedish_data_config()
        file_path = Path(config_dirs['local_data_dir']) / 'qa_data_swedish.jsonl'
    
    qa_data = []
    
    if not Path(file_path).exists():
        logger.warning(f"QA data file not found: {file_path}")
        return qa_data
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    qa_data.append(json.loads(line.strip()))
        
        logger.info(f"Loaded {len(qa_data)} Swedish QA examples")
    except Exception as e:
        logger.error(f"Error loading QA data: {e}")
    
    return qa_data


class SwedishTaskSampler:
    """Task sampler for Swedish training"""
    
    def __init__(self, data_dir: str = None):
        if data_dir is None:
            config_dirs = _get_swedish_data_config()
            data_dir = config_dirs['local_data_dir']
        
        self.data_dir = Path(data_dir)
        self.parallel_data = []
        self.qa_data = []
        self._load_task_data()
    
    def _load_task_data(self):
        """Load task-specific data"""
        # Load parallel translation data
        parallel_file = self.data_dir / 'parallel_translation_sv_en.jsonl'
        if parallel_file.exists():
            with open(parallel_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        self.parallel_data.append(json.loads(line.strip()))
        
        # Load QA data
        qa_file = self.data_dir / 'qa_data_swedish.jsonl'
        if qa_file.exists():
            with open(qa_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        self.qa_data.append(json.loads(line.strip()))
        
        logger.info(f"Loaded {len(self.parallel_data)} parallel pairs and {len(self.qa_data)} QA examples")
    
    def sample_translation_task(self) -> Dict:
        """Sample a Swedish↔English translation task"""
        if self.parallel_data:
            return random.choice(self.parallel_data)
        else:
            return {
                'source_text': 'Hello, how are you?',
                'target_text': 'Hej, hur mår du?',
                'source_lang': 'en',
                'target_lang': 'sv'
            }
    
    def sample_qa_task(self) -> Dict:
        """Sample a Swedish QA task"""
        if self.qa_data:
            return random.choice(self.qa_data)
        else:
            return {
                'question': 'Vad är huvudstaden i Sverige?',
                'answer': 'Stockholm',
                'context': 'Sverige är ett nordiskt land med Stockholm som huvudstad.',
                'language': 'sv'
            }


# Initialize global sampler
_swedish_task_sampler = None


def get_swedish_task_sampler() -> SwedishTaskSampler:
    """Get the global Swedish task sampler"""
    global _swedish_task_sampler
    if _swedish_task_sampler is None:
        _swedish_task_sampler = SwedishTaskSampler()
    return _swedish_task_sampler

