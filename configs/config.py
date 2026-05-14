#Stores all paths, debug flags, and hyperparameters

import os
import torch

DATA_PATH = "/kaggle/input/datasets/asmrhi/psl-pose/PakSign_Pose/PSL_Pose"
ANNO_FILE = "/kaggle/input/datasets/asmrhi/psl-pose/PSL_LabelFile.txt"
SAVE_DIR  = "/kaggle/working/outputs"
os.makedirs(SAVE_DIR, exist_ok=True)

DEBUG          = True          
DEBUG_CLASSES  = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30]
DEBUG_EPOCHS   = 30            
FULL_EPOCHS    = 120

NUM_CLASSES    = 31  if DEBUG else 52
EPOCHS         = DEBUG_EPOCHS if DEBUG else FULL_EPOCHS
T_FRAMES       = 64
BATCH_SIZE     = 16
LR             = 0.1
WEIGHT_DECAY   = 0.0001
MOMENTUM       = 0.9
DROPOUT        = 0.4
WARMUP_EP      = 5  if DEBUG else 10
K_FOLDS        = 4
N_RUNS         = 1  if DEBUG else 5   
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"\nMode     : {'DEBUG (5 classes)' if DEBUG else 'FULL (52 classes)'}")
print(f"Classes  : {NUM_CLASSES}")
print(f"Epochs   : {EPOCHS}")
print(f"Device   : {DEVICE}")
print(f"Save dir : {SAVE_DIR}")