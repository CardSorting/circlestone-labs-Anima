# Anima Model Documentation

This document describes how to use and operate the **Anima** text-to-image model within the Anima Engine workspace.

## Model Summary
- **Model Name (ID)**: `anima`
- **Hugging Face Repository**: `circlestone-labs/Anima` (ComfyUI / single-file checkpoints)
- **Modality**: Image
- **Precision**: `bf16` (bfloat16)
- **Primary Use-Case**: Anime illustration, characters, and non-photorealistic art styles. (Note: Not designed for photorealistic generation).

## Required Files from model repository
The engine verifies that the following files from the `circlestone-labs/Anima` repository are present and uncorrupted:
- `anima-base-v1.0.safetensors` (staged from `split_files/diffusion_models/anima-base-v1.0.safetensors`)
- `qwen_3_06b_base.safetensors` (staged from `split_files/text_encoders/qwen_3_06b_base.safetensors`)
- `qwen_image_vae.safetensors` (staged from `split_files/vae/qwen_image_vae.safetensors`)

## Prompting Guidelines
Anima was trained on Danbooru-style tags, natural language captions, and combined prompts.
- **Positive Prefix Override**: The engine automatically adds:
  `masterpiece, best quality, score_7, safe, `
- **Negative Prefix Override**: The engine automatically adds:
  `worst quality, low quality, score_1, score_2, score_3`
- **Danbooru Tags**: Use lowercase for tags and space instead of underscores.
- **Artist Tags**: Always prefix artist names with `@`, e.g., `@big chungus`.

## Recommended Hyperparameters
- **Steps**: 30 (range 30-50)
- **CFG Scale**: 4.5 (range 4.0-5.0)
- **Scheduler**: `FlowMatchEuler`

---

## Operating Procedures (Download & Deployment)

### 1. Download Model Locally
Before running or deploying the app on Modal, download the weights locally to your workspace:
```bash
python download_anima.py
```
This downloads and renames the required files from `circlestone-labs/Anima` into your root workspace directory:
- `anima-base-v1.0.safetensors`
- `qwen_3_06b_base.safetensors`
- `qwen_image_vae.safetensors`

### 2. Sync to Modal Volume
Upload the files to the Modal volume `anima-model-volume`:
```bash
modal volume put anima-model-volume anima-base-v1.0.safetensors anima-base-v1.0.safetensors
modal volume put anima-model-volume qwen_3_06b_base.safetensors qwen_3_06b_base.safetensors
modal volume put anima-model-volume qwen_image_vae.safetensors qwen_image_vae.safetensors
```
Alternatively, you can run the sync entrypoint to automatically upload all configured models (including `kiwimix` and `hassaku`) that are present locally to the Modal volume:
```bash
modal run modal_anima.py::sync
```

### 3. Deploy the Modal App
After syncing the volume, deploy the app:
```bash
modal deploy modal_anima.py
```

### 4. Running Verification
Submit a request using the local client:
```bash
python test_inference.py
```
