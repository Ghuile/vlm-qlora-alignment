# ⚡ Parameter-Efficient Multimodal Alignment: Fine-Tuning a VLM via QLoRA
![Project Pipeline Architecture](assets/QLoRA.png)

This repository contains a production-grade, end-to-end pipeline for fine-tuning a multi-billion parameter Vision-Language Model (VLM) using 4-bit NormalFloat quantization and Low-Rank Adaptation (LoRA). By targeting projection matrices inside the self-attention blocks, the optimization surface is constrained to just **0.1780%** of the model's native weights, making alignment accessible on consumer hardware layouts.

---

##  Project Objective
The objective of this project was to implement an end-to-end engineering pipeline to fine-tune a multi-billion parameter **Vision-Language Model (VLM)** on consumer-grade hardware. Specifically, the goal was to align the model’s visual processing capabilities with structured textual descriptions using a specialized dataset. 

By utilizing **QLoRA (Quantized Low-Rank Adaptation)**, the project drastically lowered the hardware barrier, restricting the active optimization surface to a minor fraction of the overall architecture while preserving the model’s capacity to learn domain-specific features.

---

##  Architecture & Component Layout

The technical pipeline is engineered across separate micro-phases to ensure strict separation of concerns and system stability:

* **Data Engineering (`data/pipeline.py`):** Multi-modal batch compilation handling aspect-ratio token variations, image token downscaling boundaries, and dynamic collation padding arrays.
* **Model Interfacing (`model/adapter_config.py`):** 4-bit NormalFloat (NF4) quantization utilizing double quantization variables, target adapter tracking layers, and k-bit parameter initialization routines.
* **Optimization Architecture (`training/trainer.py`):** Loss-preserving serialization utilizing custom gradient accumulations, AdamW tensor fusion optimizations, and tracking checkpoints.
* **Interactive Interface (`app.py`):** Clean Gradio interface serving adapter weight serialization models under live user evaluation frameworks.

### System Metric Summary
| Metric | Specification |
| :--- | :--- |
| **Base Model** | Qwen/Qwen2-VL-2B-Instruct |
| **Total Parameters** | 1,224,454,656 |
| **Trainable LoRA Parameters** | 2,179,072 |
| **Hardware Profile** | 6.00 GiB Local GPU VRAM Environment |
| **Optimization Ratio** | 0.1780% Efficiency Factor |

---

##  Re-Running Locally

### 1. Clone and Setup Environment
```bash
git clone [https://github.com/ghuile/vlm-qlora-alignment.git](https://github.com/YOUR_USERNAMghuile/vlm-qlora-alignment.git)
cd vlm-qlora-alignment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Project Technical Report: Parameter-Efficient Multimodal Alignment via QLoRA

**Author:** Vasileios Nikolaou

**Project Domain:** Multimodal Artificial Intelligence / Computer Vision-Language Alignment

**Target Architecture:** Qwen2-VL-2B-Instruct

---

## 1. Project Objective

The objective of this project was to implement an end-to-end engineering pipeline to fine-tune a multi-billion parameter **Vision-Language Model (VLM)** on consumer-grade hardware. Specifically, the goal was to align the model’s visual processing capabilities with structured textual descriptions using a specialized dataset.

By utilizing **QLoRA (Quantized Low-Rank Adaptation)**, the project aimed to drastically lower the hardware barrier, restricting the active optimization surface to a minor fraction of the overall architecture while preserving the model’s capacity to learn domain-specific features.

---

## 2. The Engineering Process

The technical pipeline was engineered across four separate micro-phases to ensure strict separation of concerns and system stability:

### Phase 1: Data Ingestion & Collation

* **Source:** A public image-caption dataset hosted on the Hugging Face Hub.
* **Processing:** Images are loaded, normalized, and mapped alongside their corresponding text strings.
* **Tokenization:** A multimodal processor translates text prompts and image structures into integrated tensor matrices, dynamically generating chat templates that separate system, user, and assistant boundaries.

### Phase 2: Quantization & Adapter Injection

* **Base Model Compression:** The base model weights were loaded in **4-bit precision** using the **NormalFloat4 (NF4)** data type. Double quantization and 16-bit compute data types (`torch.float16`) were enabled to preserve mathematical stability.
* **LoRA Configuration:** Trainable low-rank adapter matrices were injected into the deep self-attention layers targeting the Query, Value, Key, and Output (`q_proj`, `v_proj`, `k_proj`, `o_proj`) projection tensors.
* **Parameter Isolation:** This restricted the trainable parameter footprint to just **2,179,072 variables** out of the model's **1,224,454,656 total parameters**, leaving **0.1780%** of the network active during backpropagation.

### Phase 3: Optimized Training Loop

* **Orchestration:** The training loop was governed by a customized Hugging Face `Trainer` instance.
* **Hyperparameters:** Configured with a fused AdamW optimizer (`adamw_torch_fused`), mixed-precision tracking (`fp16=True`), and strict rules to retain unmapped multimodal tensor columns (`remove_unused_columns=False`).

### Phase 4: Showcase Application Deployment

* **Serving Layer:** A local web server was built using the Gradio framework.
* **Inference Pipeline:** The saved adapter weights are dynamically snapped on top of the frozen 4-bit base model at runtime. The interface accepts a user-uploaded image, wraps it in the correct chat prompt layout, runs autoregressive generation, and decodes the response tokens.

---

## 3. Pitfalls Encountered & Engineering Solutions

Building custom multimodal pipelines on bounded consumer hardware exposes several infrastructure bottlenecks. Below are the specific technical pitfalls encountered during development and the solutions implemented to resolve them:

### Pitfall 1: Remote Gateway Authentication Bans

* **Problem:** The baseline repository (`lambdalabs/pokemon-blip-captions`) was updated to a gated authentication structure on the Hugging Face Hub, causing immediate script crashes due to missing user access tokens.
* **Solution:** Bypassed the authentication bottleneck by redirecting the data ingestion layer to a fully verified, open-access public mirror (`reach-vb/pokemon-blip-captions`) containing an identical data distribution.

### Pitfall 2: Hardware Memory Depletion (CUDA Out of Memory)

* **Problem:** The system suffered a fatal `torch.OutOfMemoryError` on the first training step. High-resolution raw images forced the Vision Transformer to extract up to **2,152 visual patch tokens** per sample. Processing this sequence length across a batch size of 2 exceeded the 6.00 GiB local GPU VRAM boundary during activation mapping.
* **Solution:** A two-pronged memory optimization was deployed:
1. **Image Token Capping:** Images were explicitly downscaled to a normalized $160 \times 160$ boundary during data collation, crushing the visual patch sequence count.
2. **Gradient Serialization:** The execution batch size was dropped to 1 to reduce instant activation overhead, coupled with a `gradient_accumulation_steps=8` configuration to virtually maintain mathematical step stability.



### Pitfall 3: Model Volatility & Ephemeral Serialization

* **Problem:** The training loop executed successfully, but launching the Gradio interface triggered an error stating `adapter_config.json` was missing. Because intermediate training checkpoints were disabled to conserve disk space, the trainer exited memory without writing the final adapter states to the local file system.
* **Solution:** Injected an explicit serialization command (`trainer.save_model("./qlora_pokemon_output")`) immediately following the completion of the training sequence, safely writing the safe-tensors and configuration states to the WSL disk.

### Pitfall 4: Autoregressive Prompt Leakage (Token Slicing Bug)

* **Problem:** The Gradio interface output displayed the entire input prompt context (including hidden system prompts, raw token arrays, and structural tags) alongside the response. The slicing logic measured the raw batch size dimension rather than the token sequence dimension.
* **Solution:** Overhauled the post-processing engine to dynamically query the sequence dimension of the input tensor:

$$\text{prompt\_length} = \text{inputs["input\_ids"].shape[1]}$$



The array slicing was anchored to this index (`output_ids[0][prompt_length:]`), cleanly isolating and decoding only the newly generated tokens.

---

## 4. Further Work

While the project successfully demonstrated parameter-efficient alignment on bounded hardware, several vectors exist for subsequent research and expansion:

* **Hyperparameter Sweeps:** Implementing systematic evaluation across variations of the adapter rank ($r=16, r=32$) and scaling factor ($\alpha$) boundaries to map the degradation vs. capacity trade-offs.
* **Dynamic Resolution Slicing:** Moving beyond strict downscaling by utilizing adaptive image patch-pooling, allowing the model to process non-square or high-fidelity visual aspects without memory overflow.
* **Quantized Serving Optimization:** Migrating the inference script from standard Hugging Face pipelines to high-throughput inference backends like **vLLM** or **TensorRT-LLM** to reduce token generation latency.
* **Multimodal Alignment Metric Tracking:** Integrating automated evaluation metrics (such as CIDEr, BLEU-4, or CLIP-score) to mathematically benchmark the fine-tuned adapters against the un-adapted base model.