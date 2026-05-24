# app.py
import os
import sys
import torch
import gradio as gr
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel

# Force the terminal to display text instantly without holding it in memory
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore

# Define our saved adapter directory
ADAPTER_PATH = "./qlora_pokemon_output"
BASE_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"

print("[-] Phase 5.1: Initializing Showcase App. Loading Base Model in 4-bit...", flush=True)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

# 1. Load the frozen base architecture
base_model = Qwen2VLForConditionalGeneration.from_pretrained(
    BASE_MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto"
)

# 2. Load and snap our fine-tuned LoRA adapters directly on top
print(f"[-] Phase 5.2: Snapping trained adapters from {ADAPTER_PATH} onto base model...", flush=True)
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval() # Put the model in evaluation mode to turn off dropout regularizers

# 3. Load the corresponding processor
processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)

def generate_description(input_image):
    """Takes a user image from the UI, formats it, and runs inference."""
    if input_image is None:
        return "Please upload an image first!"
    
    # 1. Preprocess the input image exactly like we did during training
    image = input_image.convert("RGB").resize((160, 160))
    
    # 2. Structure the inference text request
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "Describe this character."},
            ],
        }
    ]
    
    # 3. Format tokens with structural chat templates
    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    # 4. Compile into system tensors and send to GPU
    inputs = processor(text=[text_prompt], images=[image], padding=True, return_tensors="pt")
    inputs = {k: v.to("cuda" if torch.cuda.is_available() else "cpu") for k, v in inputs.items()}
    
    # 5. Autoregressively generate the text response
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=50)
        
    # === THE FIX: Measure the exact prompt length along the token dimension ===
    prompt_length = inputs["input_ids"].shape[1]
    
    # Slice the 1D array from the prompt length onward to isolate ONLY the new answer
    new_generated_tokens = output_ids[0][prompt_length:]
    
    # Decode just those new tokens into clean, raw text
    response_text = processor.decode(new_generated_tokens, skip_special_tokens=True)
    
    return response_text.strip()

# 4. Construct the Gradio Web Interface
print("[+] Phase 5.3: Compiling Gradio Web Server...", flush=True)
demo = gr.Interface(
    fn=generate_description,
    inputs=gr.Image(type="pil", label="Upload a Character Image"),
    outputs=gr.Textbox(label="Fine-Tuned VLM Vision Alignment Generation"),
    title="⚡ Parameter-Efficient Multimodal Alignment: QLoRA VLM Showcase",
    description="This portfolio application demonstrates a fine-tuned 1.2-Billion parameter Qwen2-VL model optimized via 4-bit Quantized Low-Rank Adaptation (QLoRA) to align vision structures with precise textual context.",
    flagging_mode="never" # FIX: Modern parameter name replacing allow_flagging
)

if __name__ == "__main__":
    # Launch the server locally
    demo.launch(server_name="127.0.0.1", server_port=7860)