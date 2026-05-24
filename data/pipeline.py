# data/pipeline.py
import torch
from datasets import load_dataset
from transformers import AutoProcessor

def load_multimodal_dataset():
    """Loads a highly compact slice of the open-access dataset mirror."""
    print("[data/pipeline.py] Contacting HF Hub for dataset...", flush=True)
    dataset = load_dataset("reach-vb/pokemon-blip-captions", split="train[:5%]")
    return dataset

class MultimodalDataCollator:
    """Formats raw images and text into aligned tensor batches."""
    def __init__(self, model_id="Qwen/Qwen2-VL-2B-Instruct"):
        print(f"[data/pipeline.py] Loading processor for {model_id}...", flush=True)
        self.processor = AutoProcessor.from_pretrained(model_id)

    def __call__(self, batch):
        render_messages = []
        for sample in batch:
            # CRITICAL VRAM FIX: Downscale the raw image to 160x160 pixels cause laptop only 6GB VRAM!
            # This crushes the number of visual patches the model generates!
            image = sample["image"].convert("RGB").resize((160, 160))
            
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": "Describe this character."},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": sample["text"]}]
                }
            ]
            text_prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            render_messages.append((text_prompt, image))
            
        prompts = [m[0] for m in render_messages]
        images = [m[1] for m in render_messages]
        
        inputs = self.processor(
            text=prompts,
            images=images,
            padding=True,
            return_tensors="pt"
        )
        inputs["labels"] = inputs["input_ids"].clone()
        return inputs