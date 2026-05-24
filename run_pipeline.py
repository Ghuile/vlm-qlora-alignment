# run_pipeline.py
import sys
import os

# Force the terminal to display text instantly without holding it in memory
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore

print("==================================================", flush=True)
print("=== LAUNCHING MULTIMODAL FINE-TUNING PIPELINE ===", flush=True)
print("==================================================\n", flush=True)

print("[Phase 1] Importing architectural building blocks...", flush=True)
from data.pipeline import load_multimodal_dataset, MultimodalDataCollator
from model.adapter_config import load_quantized_vlm_with_adapters
from training.trainer import get_training_arguments, VlmTrainer

if __name__ == "__main__":
    # 1. Initialize our open dataset mirror
    dataset = load_multimodal_dataset()
    
    # 2. Bind the processing collation functions
    collator = MultimodalDataCollator()
    
    # 3. Spin up our 4-bit quantized model and inject LoRA parameters
    model = load_quantized_vlm_with_adapters()
    
    # 4. Fetch optimization parameters
    training_args = get_training_arguments()
    
    # 5. Instantiate the final Trainer engine
    print("\n[Phase 3] Instantiating Training loop framework...", flush=True)
    trainer = VlmTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator
    )
    
   # 6. Begin Optimization!
    print("\n[Phase 4] Launching gradient steps...", flush=True)
    print("--------------------------------------------------")
    trainer.train()
    print("--------------------------------------------------")
    
    # CRITICAL FIX: Explicitly serialize and save the adapter layers to disk!
    print("\n[Phase 5] Saving fine-tuned LoRA adapters...", flush=True)
    trainer.save_model("./qlora_pokemon_output")
    
    print("\n[+] Success! Training loop complete. Adapters safely saved to ./qlora_pokemon_output")