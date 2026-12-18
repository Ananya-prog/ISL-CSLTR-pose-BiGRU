import os
import torch

# =====================================================
# DATASET PATHS
# =====================================================

DATASET_PATH = r"path/to/ISL_CSLRT_Corpus/Frames_Sentence_Level"   # set to your copy

EXPANDED_DATASET = "Expanded_Dataset"

# All clips from ALL sentence folders (no cap, no oversampling)
CLIPS_CSV = os.path.join(EXPANDED_DATASET, "clips.csv")

# Same clips plus video-disjoint split columns (split_f0 ... split_f4)
SPLITS_CSV = os.path.join(EXPANDED_DATASET, "clips_split.csv")

# One feature file per backbone: saved_features/<backbone>.pt
FEATURE_DIR = "saved_features"

RESULTS_DIR = "results"

# =====================================================
# CLIP SETTINGS (unchanged)
# =====================================================

CLIP_LENGTH = 16

MIN_FRAMES = 16

WINDOW_OVERLAPS = [8, 12]   # window step = 16 - overlap = 8 or 4 frames

START_OFFSETS = [0, 2]

TEMPORAL_STRIDES = [1, 2]

IMAGE_SIZE = 224

# =====================================================
# EVALUATION PROTOCOL (Reviewer issues 1 and 2)
# =====================================================

# Videos (not clips) are assigned to train / val / test.
# For each sentence class, one video goes to test and one to val
# in each fold; the remaining videos go to train. Clips inherit the
# split of their source video, so no clip of a test video is ever
# seen in training.
NUM_FOLDS = 5

# =====================================================
# TRAINING SETTINGS
# =====================================================

FEATURE_BATCH_SIZE = 16

BATCH_SIZE = 32

NUM_WORKERS = 0

EPOCHS = 60

# Reviewer: 1e-5 is very low for a small head trained from scratch.
# 3e-4 with cosine decay is a standard choice for a ~0.4M-parameter head.
# Run lr_sweep in run_experiments.py to report the choice.
LEARNING_RATE = 3e-4

WEIGHT_DECAY = 1e-4

PATIENCE = 10

# Class-weighted cross-entropy replaces duplicate oversampling
USE_CLASS_WEIGHTS = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =====================================================
# MODEL SETTINGS
# =====================================================

BACKBONE = "efficientvit_b0"   # timm: MIT EfficientViT (Cai et al., ICCV 2023)

PRETRAINED = True

EMBED_DIM = 128

NUM_HEADS = 4                  # d_k = 128 / 4 = 32

NUM_LAYERS = 2

MLP_RATIO = 2

DROPOUT = 0.1

# =====================================================
# SEED
# =====================================================

SEED = 42
