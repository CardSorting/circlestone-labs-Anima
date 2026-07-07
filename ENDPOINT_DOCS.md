# Anima Modal Endpoint Documentation

## Overview
This service hosts the **Anima** text-to-image model (built on NVIDIA Cosmos / Modular Diffusers) on Modal, accessible via a public HTTP Web Endpoint.

## Base URL

| Tier | Description | Base URL |
|------|-------------|----------|
| **RTX6000** | High Performance, Blackwell 96GB | `https://mariecoderinc--anima-inference-animainference-web.modal.run` |

## Usage

### Web Endpoint (HTTP)

You can call the endpoint directly using HTTP GET requests.

**RTX6000:** `https://mariecoderinc--anima-inference-animainference-web.modal.run`

#### Parameters (Query String)

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `prompt` | `str` | **Required** | The text prompt for image generation. |
| `model` | `str` | `"anima"` | The model to use. Options: `"anima"`, `"kiwimix"`, `"hassaku"`. |
| `negative_prompt` | `str` | `""` | Items to exclude from the image. |
| `steps` | `int` | `30` | Number of inference steps. Recommended: 30-50. |
| `cfg` | `float` | `4.5` | Guidance scale. Recommended: 4.0-5.0. |
| `scheduler` | `str` | `"FlowMatchEuler"` | Scheduler logic. Options: `"Euler a"`, `"DPM++ 2M Karras"`, `"FlowMatchEuler"`. |

> **Note:** The endpoint supports multiple fine-tunes built on NVIDIA Cosmos/Modular Diffusers (`anima`, `kiwimix`, `hassaku`), specialized for anime illustration and non-photorealistic art. The core model files (`anima-base-v1.0.safetensors`, `qwen_3_06b_base.safetensors`, and `qwen_image_vae.safetensors`), along with target checkpoint weights, must be staged on the volume. It defaults to `FlowMatchEuler` scheduler, `steps=30`, and `cfg=4.5`. It automatically handles quality tag prefixing and negatives per checkpoint.

#### Example: API Request (RTX6000)
```bash
curl -o output.png "https://mariecoderinc--anima-inference-animainference-web.modal.run/generate?prompt=cyberpunk%20cat&model=anima&steps=30"
```

#### Swagger UI
Interactive API documentation (Swagger UI):
- **RTX6000**: `https://mariecoderinc--anima-inference-animainference-web.modal.run/docs`

---

## Python Client (Modal API)
Alternatively, you can still use the Modal Python client for internal usage.

```python
import modal

def generate_image():
    Model = modal.Cls.lookup("anima-inference", "AnimaInference")
    image_bytes = Model().process_job.remote(
        job_id="test-job",
        input_data={
            "prompt": "A beautiful anime girl holding a book",
            "model": "anima",
            "steps": 30,
            "cfg": 4.5,
            "scheduler": "FlowMatchEuler"
        }
    )
    with open("output_rpc.png", "wb") as f:
        f.write(image_bytes)
```
