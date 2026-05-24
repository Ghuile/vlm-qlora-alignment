# model/adapter_config.py
import torch
from transformers import Qwen2VLForConditionalGeneration, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

def load_quantized_vlm_with_adapters(model_id="Qwen/Qwen2-VL-2B-Instruct"):
    """
    Loads the VLM in 4-bit precision, freezes base weights, and injects LoRA adapters.
    """
    print("[-] Step 2.1: Defining 4-Bit Quantization Config...", flush=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    print("[-] Step 2.2: Fetching base model weights from Hub...", flush=True)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto"
    )

    print("[-] Step 2.3: Preparing model for k-bit training...", flush=True)
    model = prepare_model_for_kbit_training(model)

    print("[-] Step 2.4: Setting up LoRA matrices...", flush=True)
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    print("[+] Step 2.5: Injecting adapters into frozen layers...", flush=True)
    model = get_peft_model(model, lora_config)
    
    return model