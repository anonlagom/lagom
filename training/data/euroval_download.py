"""Download German datasets for EuroEval"""

from euroeval import Benchmarker

# Set paths
CACHE_DIR = "$PROJECT_DIR/euroeval/cache"
MODEL_PATH = "$PROJECT_DIR/frodi_data/self_play_rl/job_14301925/checkpoints/latest/student_model"

print("Initializing EuroEval Benchmarker...")
print(f"Cache directory: {CACHE_DIR}")
print(f"Model path: {MODEL_PATH}")

# Initialize benchmarker with download_only=True
benchmark = Benchmarker(
    cache_dir=CACHE_DIR,
    download_only=True,
    verbose=True
)

print("\nDownloading German datasets...")

# Download datasets for German language
# Using a lightweight model reference for downloading
benchmark.benchmark(
    model="bert-base-german-cased",  # Just for downloading datasets
    language="de",
    download_only=True
)

print("\n" + "="*50)
print("Download complete!")
print("="*50)
print(f"\nDatasets cached in: {CACHE_DIR}")
print("\nYou can now run evaluation offline on compute nodes.")