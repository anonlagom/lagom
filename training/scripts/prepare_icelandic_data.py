#!/usr/bin/env python3
"""
Prepare Icelandic data for GRPO training.

This script processes the raw Icelandic parquet data and creates the required
files for the FRODI Icelandic training pipeline:
- icelandic_monolingual.txt (one text per line)
- seed_tasks.jsonl (QA, translation, reasoning tasks)
- parallel_translation_is_en.jsonl (translation pairs)
- qa_data_icelandic.jsonl (QA examples)

Usage:
    python scripts/prepare_icelandic_data.py --input_dir /path/to/icelandic/parquet --output_dir /path/to/output
"""

import argparse
import json
import random
import os
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd
from tqdm import tqdm


def load_icelandic_texts(input_dir: Path, max_samples: int = None) -> List[str]:
    """Load Icelandic texts from parquet files."""
    texts = []

    # Prefer the shuffled file if available
    shuffled_file = input_dir / "large_shuffled_icelandic.parquet"
    if shuffled_file.exists():
        print(f"Loading from {shuffled_file}...")
        df = pd.read_parquet(shuffled_file, columns=['text'])
        texts = df['text'].dropna().tolist()
    else:
        # Fall back to individual files
        parquet_files = list(input_dir.glob("*.parquet"))
        for pf in parquet_files:
            print(f"Loading from {pf}...")
            df = pd.read_parquet(pf, columns=['text'])
            texts.extend(df['text'].dropna().tolist())

    # Filter out very short or empty texts
    texts = [t for t in texts if t and len(t.strip()) > 50]

    if max_samples and len(texts) > max_samples:
        random.shuffle(texts)
        texts = texts[:max_samples]

    print(f"Loaded {len(texts):,} Icelandic texts")
    return texts


def create_monolingual_file(texts: List[str], output_path: Path, max_samples: int = 500000):
    """Create monolingual text file (one text per line)."""
    print(f"Creating monolingual file: {output_path}")

    # Sample if we have too many
    if len(texts) > max_samples:
        sampled = random.sample(texts, max_samples)
    else:
        sampled = texts

    with open(output_path, 'w', encoding='utf-8') as f:
        for text in tqdm(sampled, desc="Writing monolingual"):
            # Clean text: remove excessive whitespace, keep single line per text
            cleaned = ' '.join(text.split())
            if cleaned:
                f.write(cleaned + '\n')

    print(f"Wrote {len(sampled):,} texts to {output_path}")


def create_seed_tasks(texts: List[str], output_path: Path, n_tasks: int = 5000):
    """Create seed tasks for SFT training."""
    print(f"Creating seed tasks: {output_path}")

    tasks = []
    task_id = 0

    # Sample texts for task generation
    if len(texts) > n_tasks * 3:
        sampled_texts = random.sample(texts, n_tasks * 3)
    else:
        sampled_texts = texts

    # --- QA Tasks (40% of tasks) ---
    n_qa = int(n_tasks * 0.4)
    qa_templates = [
        ("Hver er aðalatriðið í þessum texta?", "Aðalatriðið er"),
        ("Hvað fjallar þessi texti um?", "Textinn fjallar um"),
        ("Hvaða upplýsingar er hægt að draga út úr þessum texta?", "Hægt er að draga út"),
        ("Hvað er meginefni textans?", "Meginefni textans er"),
        ("Hvaða niðurstaða má draga af þessum texta?", "Niðurstaðan er"),
    ]

    for i in range(min(n_qa, len(sampled_texts))):
        text = sampled_texts[i]
        context = text[:800] if len(text) > 800 else text
        question, answer_prefix = random.choice(qa_templates)

        tasks.append({
            "id": f"qa_{task_id}",
            "task_type": "qa",
            "language": "is",
            "context": context,
            "question": question,
            "answer": f"{answer_prefix} [byggt á samhengi]",  # Placeholder
            "metadata": {"source": "synthetic"}
        })
        task_id += 1

    # --- Translation Tasks (30% of tasks) ---
    n_trans = int(n_tasks * 0.3)

    # Icelandic to English templates
    is_to_en_prompts = [
        "Þýddu eftirfarandi texta á ensku:",
        "Translate this Icelandic text to English:",
        "Ensk þýðing:",
    ]

    # English to Icelandic templates (using simple English sentences)
    en_sentences = [
        "The weather in Iceland is very changeable.",
        "Reykjavik is the capital of Iceland.",
        "Icelandic horses are known for their unique gait.",
        "The Northern Lights are often visible in Iceland.",
        "Icelandic is one of the oldest languages in Europe.",
        "Geysers and hot springs are common in Iceland.",
        "The Icelandic sagas are famous literary works.",
        "Fishing is an important industry in Iceland.",
        "Iceland has many active volcanoes.",
        "The Blue Lagoon is a popular tourist destination.",
        "Icelandic music has gained international recognition.",
        "The Icelandic language has changed little over centuries.",
        "Glaciers cover about 11% of Iceland.",
        "Iceland became independent in 1944.",
        "The population of Iceland is about 370,000 people.",
    ]

    for i in range(n_trans):
        if random.random() < 0.6 and i < len(sampled_texts):
            # Icelandic to English
            text = sampled_texts[i]
            source_text = text[:300] if len(text) > 300 else text
            tasks.append({
                "id": f"trans_{task_id}",
                "task_type": "translation",
                "source_lang": "is",
                "target_lang": "en",
                "source_text": source_text,
                "target_text": "[English translation]",  # Placeholder
                "metadata": {"direction": "is_to_en"}
            })
        else:
            # English to Icelandic
            source_text = random.choice(en_sentences)
            tasks.append({
                "id": f"trans_{task_id}",
                "task_type": "translation",
                "source_lang": "en",
                "target_lang": "is",
                "source_text": source_text,
                "target_text": "[Icelandic þýðing]",  # Placeholder
                "metadata": {"direction": "en_to_is"}
            })
        task_id += 1

    # --- Reasoning Tasks (20% of tasks) ---
    n_reasoning = int(n_tasks * 0.2)
    reasoning_templates = [
        ("Ef {premise}, þá...", "Niðurstaðan er"),
        ("Miðað við að {premise}, hvað má álykta?", "Álykta má að"),
        ("Hvaða röksemdafærsla leiðir af {premise}?", "Röksemdafærslan er"),
    ]

    icelandic_premises = [
        "veðrið er gott",
        "morgunn er sólríkur",
        "vetrarkvöld eru löng",
        "hafið er rótt",
        "fjöllin eru há",
        "jökullinn bráðnar",
        "eldgos er yfirvofandi",
        "þjóðhátíð er í nánd",
        "lestur er gagnlegur",
        "hreyfing er heilsusamleg",
    ]

    for i in range(n_reasoning):
        premise = random.choice(icelandic_premises)
        template, answer_prefix = random.choice(reasoning_templates)

        tasks.append({
            "id": f"reason_{task_id}",
            "task_type": "reasoning",
            "language": "is",
            "premise": premise,
            "conclusion": f"{answer_prefix} [rökrétt niðurstaða]",
            "metadata": {"source": "synthetic"}
        })
        task_id += 1

    # --- Summarization Tasks (10% of tasks) ---
    n_summary = int(n_tasks * 0.1)

    for i in range(min(n_summary, len(sampled_texts) - n_qa)):
        text = sampled_texts[n_qa + i]
        if len(text) > 200:
            tasks.append({
                "id": f"summary_{task_id}",
                "task_type": "summarization",
                "language": "is",
                "context": text[:1000],
                "summary": "[Samantekt]",  # Placeholder
                "metadata": {"source": "synthetic"}
            })
            task_id += 1

    # Shuffle tasks
    random.shuffle(tasks)

    # Write to file
    with open(output_path, 'w', encoding='utf-8') as f:
        for task in tasks:
            f.write(json.dumps(task, ensure_ascii=False) + '\n')

    print(f"Wrote {len(tasks):,} seed tasks to {output_path}")
    return tasks


def create_parallel_translation_data(texts: List[str], output_path: Path, n_pairs: int = 2000):
    """Create parallel translation data (Icelandic-English pairs)."""
    print(f"Creating parallel translation data: {output_path}")

    pairs = []

    # Sample short Icelandic texts for translation
    short_texts = [t for t in texts if 50 < len(t) < 500]
    if len(short_texts) > n_pairs:
        short_texts = random.sample(short_texts, n_pairs)

    for i, text in enumerate(short_texts):
        # Clean the text
        cleaned = ' '.join(text.split())

        pairs.append({
            "id": f"parallel_{i}",
            "source_text": cleaned,
            "target_text": "[English translation - to be generated by teacher]",
            "source_lang": "is",
            "target_lang": "en",
            "metadata": {"source": "synthetic"}
        })

    # Also add some English to Icelandic pairs
    en_texts = [
        "Hello, how are you today?",
        "The weather is beautiful this morning.",
        "I would like to visit Iceland someday.",
        "Can you help me find the way to the museum?",
        "Thank you for your assistance.",
        "What time does the store open?",
        "I enjoy reading books about Nordic history.",
        "The mountains in Iceland are magnificent.",
        "Would you like some coffee or tea?",
        "I am learning to speak Icelandic.",
        "The Northern Lights are amazing to see.",
        "How much does this cost?",
        "Where is the nearest bus stop?",
        "I love the Icelandic countryside.",
        "This is my first time in Reykjavik.",
        "The food here is delicious.",
        "Can you recommend a good restaurant?",
        "I need to exchange some money.",
        "What are the opening hours of the museum?",
        "The Icelandic people are very friendly.",
    ]

    for i, text in enumerate(en_texts * 50):  # Repeat to get 1000 pairs
        pairs.append({
            "id": f"parallel_en_{i}",
            "source_text": text,
            "target_text": "[Íslensk þýðing - verður búin til af kennaranum]",
            "source_lang": "en",
            "target_lang": "is",
            "metadata": {"source": "synthetic_en"}
        })

    random.shuffle(pairs)

    with open(output_path, 'w', encoding='utf-8') as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + '\n')

    print(f"Wrote {len(pairs):,} parallel pairs to {output_path}")
    return pairs


def create_qa_data(texts: List[str], output_path: Path, n_examples: int = 3000):
    """Create QA training data."""
    print(f"Creating QA data: {output_path}")

    qa_data = []

    # Filter texts suitable for QA (not too short, not too long)
    suitable_texts = [t for t in texts if 200 < len(t) < 2000]
    if len(suitable_texts) > n_examples:
        suitable_texts = random.sample(suitable_texts, n_examples)

    question_templates = [
        "Hvað er aðalatriðið í þessum texta?",
        "Hvaða upplýsingar er að finna í textanum?",
        "Um hvað fjallar þessi texti?",
        "Hvaða niðurstöðu má draga af textanum?",
        "Hver er meginboðskapur textans?",
        "Hvað segir textinn okkur?",
        "Hvaða staðreyndir koma fram í textanum?",
        "Hvað er aðaláhersla textans?",
        "Hvaða þemu eru ráðandi í textanum?",
        "Hvað er megintilgangur textans?",
    ]

    for i, text in enumerate(suitable_texts):
        context = text[:1000] if len(text) > 1000 else text
        question = random.choice(question_templates)

        qa_data.append({
            "id": f"qa_{i}",
            "context": context,
            "question": question,
            "answer": "[Svar byggt á samhengi - verður búið til af kennaranum]",
            "language": "is",
            "metadata": {"source": "synthetic"}
        })

    # Add some simple factual questions
    factual_qa = [
        {
            "context": "Reykjavík er höfuðborg Íslands og stærsta borg landsins. Borgin er við Faxaflóa og er sunnanverst á landinu.",
            "question": "Hver er höfuðborg Íslands?",
            "answer": "Reykjavík er höfuðborg Íslands."
        },
        {
            "context": "Ísland varð lýðveldi árið 1944 þegar sambandið við Danmörku var rofið á stríðstímum.",
            "question": "Hvenær varð Ísland lýðveldi?",
            "answer": "Ísland varð lýðveldi árið 1944."
        },
        {
            "context": "Halldór Laxness hlaut Nóbelsverðlaunin í bókmenntum árið 1955 fyrir skáldskaparlist sína.",
            "question": "Hvaða ár hlaut Halldór Laxness Nóbelsverðlaunin?",
            "answer": "Halldór Laxness hlaut Nóbelsverðlaunin árið 1955."
        },
        {
            "context": "Íslenskir hestar eru þekktir fyrir sérstakar hraðgangsgangsgreinar, sérstaklega tölt og skeið.",
            "question": "Fyrir hvað eru íslenskir hestar þekktir?",
            "answer": "Íslenskir hestar eru þekktir fyrir sérstakar hraðgangsgangsgreinar eins og tölt og skeið."
        },
        {
            "context": "Vatnajökull er stærsti jökull Íslands og Evrópu. Hann þekur um 8% af landinu.",
            "question": "Hver er stærsti jökull Íslands?",
            "answer": "Vatnajökull er stærsti jökull Íslands."
        },
    ]

    for i, qa in enumerate(factual_qa * 100):  # Repeat to get 500 examples
        qa_data.append({
            "id": f"qa_factual_{i}",
            "context": qa["context"],
            "question": qa["question"],
            "answer": qa["answer"],
            "language": "is",
            "metadata": {"source": "factual"}
        })

    random.shuffle(qa_data)

    with open(output_path, 'w', encoding='utf-8') as f:
        for qa in qa_data:
            f.write(json.dumps(qa, ensure_ascii=False) + '\n')

    print(f"Wrote {len(qa_data):,} QA examples to {output_path}")
    return qa_data


def main():
    parser = argparse.ArgumentParser(description="Prepare Icelandic data for GRPO training")
    parser.add_argument(
        "--input_dir",
        type=str,
        default="./data/icelandic",
        help="Directory containing Icelandic parquet files"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="$HOME/lagom/data/icelandic",
        help="Output directory for processed data"
    )
    parser.add_argument(
        "--max_monolingual",
        type=int,
        default=500000,
        help="Maximum number of texts for monolingual file"
    )
    parser.add_argument(
        "--n_seed_tasks",
        type=int,
        default=5000,
        help="Number of seed tasks to create"
    )
    parser.add_argument(
        "--n_parallel",
        type=int,
        default=3000,
        help="Number of parallel translation pairs"
    )
    parser.add_argument(
        "--n_qa",
        type=int,
        default=3000,
        help="Number of QA examples"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )

    args = parser.parse_args()

    # Set random seed
    random.seed(args.seed)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_dir = Path(args.input_dir)

    print("=" * 60)
    print("FRODI Icelandic Data Preparation")
    print("=" * 60)
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print()

    # Load Icelandic texts
    print("Loading Icelandic texts...")
    texts = load_icelandic_texts(input_dir)

    # Create monolingual file
    print("\n" + "-" * 40)
    create_monolingual_file(
        texts,
        output_dir / "icelandic_monolingual.txt",
        max_samples=args.max_monolingual
    )

    # Create seed tasks
    print("\n" + "-" * 40)
    create_seed_tasks(
        texts,
        output_dir / "seed_tasks.jsonl",
        n_tasks=args.n_seed_tasks
    )

    # Create parallel translation data
    print("\n" + "-" * 40)
    create_parallel_translation_data(
        texts,
        output_dir / "parallel_translation_is_en.jsonl",
        n_pairs=args.n_parallel
    )

    # Create QA data
    print("\n" + "-" * 40)
    create_qa_data(
        texts,
        output_dir / "qa_data_icelandic.jsonl",
        n_examples=args.n_qa
    )

    print("\n" + "=" * 60)
    print("Data preparation complete!")
    print("=" * 60)
    print(f"\nOutput files in {output_dir}:")
    for f in output_dir.glob("*"):
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  - {f.name}: {size_mb:.2f} MB")

    print("\nNext steps:")
    print("1. Transfer data to HPC:")
    print(f"   scp -r {output_dir}/* YOUR_HPC_LOGIN_NODE:$PROJECT_DIR/frodi_data_icelandic/")
    print("\n2. Copy English anchor data on HPC:")
    print('   ssh YOUR_HPC_LOGIN_NODE "cp $PROJECT_DIR/frodi_data/english_monolingual.txt $PROJECT_DIR/frodi_data_icelandic/"')
    print("\n3. Run training:")
    print("   ssh YOUR_HPC_LOGIN_NODE")
    print("   cd $HOME/lagom")
    print("   sbatch scripts/frodi_grpo_icelandic.sh")


if __name__ == "__main__":
    main()
