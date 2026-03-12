"""
Swedish Data Preparation Script for FRÓÐI Swedish Adaptation

Loads Swedish and English monolingual data from LOCAL parquet files:
- $PROJECT_DIR/frodi_data/large_shuffled_swedish.parquet (~8.7GB)
- $PROJECT_DIR/frodi_data/large_shuffled_english.parquet

Prepares data for the two-stage distillation process:
- Stage 1 (CPT): Large-scale Swedish text for fluency + English anchor
- Stage 2 (SFT): Instruction data for reasoning in Swedish

Output is saved to $PROJECT_DIR/frodi_data
"""

import os
import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Data directory (input and output)
DATA_DIR = Path("$PROJECT_DIR/frodi_data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Local parquet file paths
SWEDISH_PARQUET = DATA_DIR / "large_shuffled_swedish.parquet"
ENGLISH_PARQUET = DATA_DIR / "large_shuffled_english.parquet"


def load_swedish_monolingual() -> List[str]:
    """
    Load Swedish monolingual data from LOCAL parquet file.
    
    File: $PROJECT_DIR/frodi_data/large_shuffled_swedish.parquet
    """
    logger.info("=" * 60)
    logger.info("Loading Swedish monolingual data from LOCAL parquet")
    logger.info(f"File: {SWEDISH_PARQUET}")
    logger.info("=" * 60)
    
    if not SWEDISH_PARQUET.exists():
        logger.error(f"Swedish parquet file not found: {SWEDISH_PARQUET}")
        return []
    
    swedish_texts = []
    
    try:
        # Load parquet with pandas
        logger.info("Loading parquet file...")
        df = pd.read_parquet(SWEDISH_PARQUET)
        logger.info(f"✓ Loaded {len(df):,} rows from parquet")
        logger.info(f"  Columns: {list(df.columns)}")
        logger.info(f"  Memory usage: {df.memory_usage(deep=True).sum() / 1e9:.2f} GB")
        
        # Find text column
        text_column = None
        for col in ['text', 'content', 'sentence', 'document']:
            if col in df.columns:
                text_column = col
                break
        
        if text_column is None:
            text_column = df.columns[0]
            logger.info(f"  Using first column as text: {text_column}")
        else:
            logger.info(f"  Using text column: {text_column}")
        
        # Extract texts with length filtering
        logger.info("Extracting and filtering texts...")
        for i, text in enumerate(df[text_column]):
            if isinstance(text, str) and len(text) > 50 and len(text) < 4000:
                swedish_texts.append(text.strip())
            
            # Progress logging
            if (i + 1) % 500000 == 0:
                logger.info(f"  Processed {i + 1:,} rows, kept {len(swedish_texts):,} texts")
        
        logger.info(f"✓ Extracted {len(swedish_texts):,} Swedish texts after filtering")
        
        # Free memory
        del df
        
        return swedish_texts
        
    except Exception as e:
        logger.error(f"Failed to load Swedish parquet: {e}")
        return []


def load_english_anchor_data() -> List[str]:
    """
    Load English anchor data from LOCAL parquet file.
    
    File: $PROJECT_DIR/frodi_data/large_shuffled_english.parquet
    
    This maintains 10-15% English during CPT to prevent catastrophic forgetting.
    """
    logger.info("=" * 60)
    logger.info("Loading English anchor data from LOCAL parquet")
    logger.info(f"File: {ENGLISH_PARQUET}")
    logger.info("=" * 60)
    
    if not ENGLISH_PARQUET.exists():
        logger.warning(f"English parquet file not found: {ENGLISH_PARQUET}")
        logger.warning("Continuing without English anchor data...")
        return []
    
    english_texts = []
    
    try:
        # Load parquet with pandas
        logger.info("Loading parquet file...")
        df = pd.read_parquet(ENGLISH_PARQUET)
        logger.info(f"✓ Loaded {len(df):,} rows from parquet")
        logger.info(f"  Columns: {list(df.columns)}")
        
        # Find text column
        text_column = None
        for col in ['text', 'content', 'sentence', 'document']:
            if col in df.columns:
                text_column = col
                break
        
        if text_column is None:
            text_column = df.columns[0]
        
        logger.info(f"  Using text column: {text_column}")
        
        # Extract texts with length filtering
        # We only need ~15% of Swedish data size for anchor
        logger.info("Extracting and filtering texts...")
        for i, text in enumerate(df[text_column]):
            if isinstance(text, str) and 100 < len(text) < 2000:
                english_texts.append(text.strip())
            
            # Progress logging
            if (i + 1) % 500000 == 0:
                logger.info(f"  Processed {i + 1:,} rows, kept {len(english_texts):,} texts")
        
        logger.info(f"✓ Extracted {len(english_texts):,} English texts after filtering")
        
        # Free memory
        del df
        
        return english_texts
        
    except Exception as e:
        logger.error(f"Failed to load English parquet: {e}")
        return []




def create_swedish_parallel_data() -> List[Dict]:
    """
    Create Swedish-English parallel translation pairs from the loaded data.
    This is ~20% of the SFT data mix.
    
    Note: For now, we create simple translation pairs from the monolingual data
    by using sentence pairs. For production, you may want to use OPUS-100 or similar.
    """
    logger.info("Creating Swedish-English parallel data...")
    
    parallel_data = []
    
    # Create some basic translation templates
    # These serve as seed examples - the teacher model will generate more during training
    translation_templates = [
        {
            'source_text': 'Hej, hur mår du?',
            'target_text': 'Hello, how are you?',
            'source_lang': 'sv',
            'target_lang': 'en'
        },
        {
            'source_text': 'Hello, how are you?',
            'target_text': 'Hej, hur mår du?',
            'source_lang': 'en',
            'target_lang': 'sv'
        },
        {
            'source_text': 'Sverige är ett vackert land.',
            'target_text': 'Sweden is a beautiful country.',
            'source_lang': 'sv',
            'target_lang': 'en'
        },
        {
            'source_text': 'Sweden is a beautiful country.',
            'target_text': 'Sverige är ett vackert land.',
            'source_lang': 'en',
            'target_lang': 'sv'
        },
        {
            'source_text': 'Jag gillar att läsa böcker.',
            'target_text': 'I like to read books.',
            'source_lang': 'sv',
            'target_lang': 'en'
        },
        {
            'source_text': 'I like to read books.',
            'target_text': 'Jag gillar att läsa böcker.',
            'source_lang': 'en',
            'target_lang': 'sv'
        },
        {
            'source_text': 'Vädret är kallt idag.',
            'target_text': 'The weather is cold today.',
            'source_lang': 'sv',
            'target_lang': 'en'
        },
        {
            'source_text': 'The weather is cold today.',
            'target_text': 'Vädret är kallt idag.',
            'source_lang': 'en',
            'target_lang': 'sv'
        },
    ]
    
    parallel_data.extend(translation_templates)
    logger.info(f"Created {len(parallel_data)} Swedish-English parallel pairs (seed templates)")
    logger.info("Note: More translation pairs will be generated by the teacher during training")
    
    return parallel_data


def create_swedish_qa_data() -> List[Dict]:
    """
    Create Swedish QA data for instruction tuning.
    This is part of the 50% native Swedish instructions.
    
    Creates template QA pairs - the teacher model will generate more during training.
    """
    logger.info("Creating Swedish QA data...")
    
    qa_data = []
    
    # Create Swedish QA templates
    qa_templates = [
        {
            'question': 'Vad är huvudstaden i Sverige?',
            'context': 'Sverige är ett nordiskt land i Skandinavien. Huvudstaden är Stockholm, som ligger på östkusten. Stockholm är också landets största stad.',
            'answer': 'Stockholm',
            'language': 'sv',
            'task_type': 'qa'
        },
        {
            'question': 'Vilket språk talas i Sverige?',
            'context': 'Sverige har svenska som officiellt språk. De flesta invånare talar svenska som modersmål. Många svenskar talar också engelska flytande.',
            'answer': 'Svenska',
            'language': 'sv',
            'task_type': 'qa'
        },
        {
            'question': 'Hur många invånare har Sverige ungefär?',
            'context': 'Sverige är ett land i Nordeuropa med cirka 10 miljoner invånare. Landet har en yta på omkring 450 000 kvadratkilometer.',
            'answer': 'Cirka 10 miljoner',
            'language': 'sv',
            'task_type': 'qa'
        },
        {
            'question': 'Vilken valuta används i Sverige?',
            'context': 'Sverige är medlem i EU men har valt att behålla sin egen valuta. Den svenska valutan heter kronor och förkortas SEK.',
            'answer': 'Svenska kronor (SEK)',
            'language': 'sv',
            'task_type': 'qa'
        },
        {
            'question': 'Vad heter Sveriges kung?',
            'context': 'Sverige är en konstitutionell monarki. Kung Carl XVI Gustaf har varit Sveriges statschef sedan 1973.',
            'answer': 'Carl XVI Gustaf',
            'language': 'sv',
            'task_type': 'qa'
        },
        {
            'question': 'Vilka länder gränsar till Sverige?',
            'context': 'Sverige ligger på Skandinaviska halvön. Landet gränsar till Norge i väst och Finland i nordost. I söder finns Danmark över Öresund.',
            'answer': 'Norge och Finland',
            'language': 'sv',
            'task_type': 'qa'
        },
    ]
    
    qa_data.extend(qa_templates)
    logger.info(f"Created {len(qa_data)} Swedish QA examples (seed templates)")
    logger.info("Note: More QA pairs will be generated by the teacher during training")
    
    return qa_data


def create_swedish_seed_tasks(
    parallel_data: List[Dict],
    qa_data: List[Dict]
) -> List[Dict]:
    """
    Create seed tasks for FRÓÐI training
    Mix of translation, QA, and reasoning tasks
    """
    logger.info("Creating Swedish seed tasks...")
    
    seed_tasks = []
    
    # Translation tasks (from parallel data)
    for pair in parallel_data[:200]:
        seed_tasks.append({
            'task_type': 'translation',
            'source_lang': pair['source_lang'],
            'target_lang': pair['target_lang'],
            'source_text': pair['source_text'],
            'target_text': pair['target_text'],
            'difficulty': estimate_difficulty(pair['source_text'])
        })
    
    # QA tasks
    for qa in qa_data[:100]:
        seed_tasks.append({
            'task_type': 'qa',
            'language': qa['language'],
            'question': qa['question'],
            'answer': qa['answer'],
            'context': qa['context'],
            'difficulty': estimate_difficulty(qa['context'])
        })
    
    # Swedish reasoning tasks
    reasoning_templates = [
        {
            'premise': 'Om det regnar blir gatan våt. Det regnar.',
            'conclusion': 'Gatan blir våt.',
            'language': 'sv'
        },
        {
            'premise': 'Alla fåglar kan flyga. En örn är en fågel.',
            'conclusion': 'En örn kan flyga.',
            'language': 'sv'
        },
        {
            'premise': 'Om solen skiner är det varmt. Solen skiner.',
            'conclusion': 'Det är varmt.',
            'language': 'sv'
        },
        {
            'premise': 'Alla hundar är däggdjur. Max är en hund.',
            'conclusion': 'Max är ett däggdjur.',
            'language': 'sv'
        }
    ]
    
    for template in reasoning_templates:
        seed_tasks.append({
            'task_type': 'reasoning',
            'language': template['language'],
            'premise': template['premise'],
            'conclusion': template['conclusion'],
            'difficulty': 0.3
        })
    
    logger.info(f"Created {len(seed_tasks)} seed tasks")
    return seed_tasks


def estimate_difficulty(text: str) -> float:
    """Estimate text difficulty based on length and complexity"""
    if not text:
        return 0.0
    
    words = text.split()
    if not words:
        return 0.0
    
    # Length factor
    length_factor = min(len(words) / 50, 1.0)
    
    # Average word length (Swedish has longer compound words)
    avg_word_len = sum(len(word) for word in words) / len(words)
    length_complexity = min(avg_word_len / 12, 1.0)  # Adjusted for Swedish
    
    difficulty = 0.6 * length_factor + 0.4 * length_complexity
    return min(difficulty, 1.0)


def save_datasets(
    swedish_texts: List[str],
    english_texts: List[str],
    parallel_data: List[Dict],
    qa_data: List[Dict],
    seed_tasks: List[Dict]
):
    """Save all datasets to the data directory"""
    
    # Save Swedish monolingual data
    swedish_file = DATA_DIR / 'swedish_monolingual.txt'
    with open(swedish_file, 'w', encoding='utf-8') as f:
        for text in swedish_texts:
            f.write(text + '\n')
    logger.info(f"Saved {len(swedish_texts)} Swedish texts to {swedish_file}")
    
    # Save English anchor data
    english_file = DATA_DIR / 'english_monolingual.txt'
    with open(english_file, 'w', encoding='utf-8') as f:
        for text in english_texts:
            f.write(text + '\n')
    logger.info(f"Saved {len(english_texts)} English texts to {english_file}")
    
    # Save parallel translation data
    parallel_file = DATA_DIR / 'parallel_translation_sv_en.jsonl'
    with open(parallel_file, 'w', encoding='utf-8') as f:
        for pair in parallel_data:
            f.write(json.dumps(pair, ensure_ascii=False) + '\n')
    logger.info(f"Saved {len(parallel_data)} parallel pairs to {parallel_file}")
    
    # Save QA data
    qa_file = DATA_DIR / 'qa_data_swedish.jsonl'
    with open(qa_file, 'w', encoding='utf-8') as f:
        for qa in qa_data:
            f.write(json.dumps(qa, ensure_ascii=False) + '\n')
    logger.info(f"Saved {len(qa_data)} QA examples to {qa_file}")
    
    # Save seed tasks
    seed_file = DATA_DIR / 'seed_tasks.jsonl'
    with open(seed_file, 'w', encoding='utf-8') as f:
        for task in seed_tasks:
            f.write(json.dumps(task, ensure_ascii=False) + '\n')
    logger.info(f"Saved {len(seed_tasks)} seed tasks to {seed_file}")
    
    # Create summary
    summary = {
        'swedish_texts': len(swedish_texts),
        'english_anchor_texts': len(english_texts),
        'parallel_pairs': len(parallel_data),
        'qa_examples': len(qa_data),
        'seed_tasks': len(seed_tasks),
        'data_dir': str(DATA_DIR)
    }
    
    summary_file = DATA_DIR / 'data_summary.json'
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Data summary saved to {summary_file}")


def main():
    """Main function to prepare all Swedish data from LOCAL parquet files"""
    logger.info("=" * 60)
    logger.info("FRÓÐI Swedish Data Preparation")
    logger.info("=" * 60)
    logger.info(f"Data directory: {DATA_DIR}")
    logger.info("")
    
    # Check that local parquet files exist
    logger.info("Checking local parquet files...")
    if not SWEDISH_PARQUET.exists():
        logger.error(f"❌ Swedish parquet not found: {SWEDISH_PARQUET}")
        return
    else:
        logger.info(f"✓ Found: {SWEDISH_PARQUET}")
        logger.info(f"  Size: {SWEDISH_PARQUET.stat().st_size / 1e9:.2f} GB")
    
    if not ENGLISH_PARQUET.exists():
        logger.warning(f"⚠ English parquet not found: {ENGLISH_PARQUET}")
        logger.warning("  Continuing without English anchor data...")
    else:
        logger.info(f"✓ Found: {ENGLISH_PARQUET}")
        logger.info(f"  Size: {ENGLISH_PARQUET.stat().st_size / 1e9:.2f} GB")
    
    logger.info("")
    
    # Stage 1: Load Swedish monolingual data (for CPT)
    swedish_texts = load_swedish_monolingual()
    
    # Load English anchor data (10-15% for CPT)
    english_texts = load_english_anchor_data()
    
    # Stage 2: Create instruction data (for SFT)
    parallel_data = create_swedish_parallel_data()
    qa_data = create_swedish_qa_data()
    
    # Create seed tasks
    seed_tasks = create_swedish_seed_tasks(parallel_data, qa_data)
    
    # Save all datasets
    save_datasets(
        swedish_texts=swedish_texts,
        english_texts=english_texts,
        parallel_data=parallel_data,
        qa_data=qa_data,
        seed_tasks=seed_tasks
    )
    
    logger.info("=" * 60)
    logger.info("Swedish data preparation complete!")
    logger.info(f"Data saved to: {DATA_DIR}")
    logger.info("=" * 60)
    logger.info("")
    logger.info("Next steps:")
    logger.info("  1. Run Phase 1 (KD): sbatch scripts/frodi_kd_swedish.sh")
    logger.info("  2. Run Phase 2 (GRPO): sbatch scripts/frodi_grpo_swedish.sh")


if __name__ == "__main__":
    main()

