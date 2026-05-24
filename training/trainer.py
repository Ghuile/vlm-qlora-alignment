# training/trainer.py
import torch
from transformers import Trainer, TrainingArguments

def get_training_arguments(output_directory="./qlora_pokemon_output"):
    """
    Highly optimized hyper-parameters for my laptop of 6GB VRAM.
    """
    print("[-] Step 3.1: Defining Ultra-Low VRAM Hyperparameters...", flush=True)
    return TrainingArguments(
        output_dir=output_directory,
        per_device_train_batch_size=1,     # Process 1 item at a time to minimize activation VRAM
        gradient_accumulation_steps=8,      # Accumulate 8 items sequentially before updating weights
        learning_rate=2e-4,                 
        warmup_steps=2,                     
        max_steps=10,                       # Capped at 10 steps for quick verification
        optim="adamw_torch_fused",          
        fp16=True,                          
        logging_steps=1,                    # Log every single step so we can watch it run live
        save_strategy="no",                 # Turn off checkpoints during debugging to save disk overhead
        remove_unused_columns=False,        
        report_to="none"                    
    )

class VlmTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        print("[+] Training engine compiled successfully!", flush=True)