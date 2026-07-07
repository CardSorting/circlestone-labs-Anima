import os
import io
import threading
import gc
import time
import uuid
import sys
import torch
from collections import OrderedDict
from typing import Optional, Literal, Union
from PIL import Image

# Package Imports
from config import (
    MODEL_FILE, TEXT_ENCODER_FILE, VAE_FILE, PRECISION, 
    LOCK_TIMEOUT, FREEU_CONFIG, MODEL_FILES
)
from logger import log

def build_image(python_version="3.12", common_dir=None):
    """
    Standardizes the environment with Torch 2.11 and Diffusers 0.39.dev0.
    """
    import modal
    if common_dir is None:
        common_dir = os.path.dirname(os.path.abspath(__file__))
    
    return (
        modal.Image.from_registry(f"nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python=python_version)
        .env({
            "TORCH_CUDNN_V8_API_ENABLED": "1", 
            "PYTHONPATH": "/root",
            "REFRESH_TAG": "2026-04-10-rollback-v2",
            "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
            "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor_cache",
            "TRITON_NUM_STAGES": "1",
            "HF_HUB_ENABLE_HF_TRANSFER": "1"
        })
        .apt_install("libgl1", "libglib2.0-0", "git", "ffmpeg")
        .pip_install("numpy", "Cython", "setuptools", "wheel", "packaging", "ninja")
        .pip_install(
            "torch==2.11.0", 
            "torchvision==0.26.0", 
            "transformers==5.4.0", 
            "diffusers[torch,audio,vision] @ git+https://github.com/rmatif/diffusers.git@anima", 
            "accelerate==1.13.0", 
            "safetensors",
            "fastapi[standard]",
            "psutil",
            "opencv-python",
            "peft",
            "bitsandbytes",
            "huggingface_hub[hf_transfer]"
        )
        .add_local_dir(common_dir, remote_path="/root")
    )

def log_resource_usage(tag: str = ""):
    """Logs current RAM and VRAM usage with structured logging."""
    try:
        import psutil
        import torch
        
        ram = psutil.virtual_memory()
        ram_usage = f"{ram.used / (1024**3):.2f}/{ram.total / (1024**3):.2f} GB ({ram.percent}%)"
        
        vram_status = "N/A"
        if torch.cuda.is_available():
            vram_alloc = torch.cuda.memory_allocated() / (1024**3)
            vram_res = torch.cuda.memory_reserved() / (1024**3)
            vram_status = f"{vram_alloc:.2f}GB alloc / {vram_res:.2f}GB res"
            
        log.info(f"[Telemetry] {tag} | RAM: {ram_usage} | VRAM: {vram_status}")
    except Exception as e:
        log.error(f"[Telemetry] Error logging resources: {e}")

class AnimaEngine:
    """A focused engine optimized for Anima (NVIDIA Cosmos / Modular Diffusers) inference."""
    
    def __init__(self, model_volume, semaphore_limit: int = 1, h100_optimizations: bool = False):
        self.lock = threading.Semaphore(semaphore_limit) 
        self.pipe = None
        self.current_model = None
        self.model_volume = model_volume
        self.h100_optimizations = h100_optimizations

    def _verify_integrity(self, path: str, file_tag: str) -> bool:
        if not os.path.exists(path): return False
        try:
            size = os.path.getsize(path)
            min_size = 100 * 1024 * 1024 if file_tag != "vae" else 10 * 1024 * 1024
            if size < min_size:
                log.warning(f"[Integrity] File {path} too small: {size} bytes.")
                return False
            return True
        except Exception as e:
            log.error(f"[Integrity] Error checking {path}: {e}")
            return False

    def _truncate_prompt(self, prompt: str, max_length: int = 77) -> str:
        """Safely truncates prompt to specified length using pipeline tokenizers."""
        if not self.pipe or not prompt: return prompt
        
        tokenizer = getattr(self.pipe, "tokenizer", None)
        if not tokenizer: return prompt
        
        try:
            tokens = tokenizer.encode(prompt, add_special_tokens=False)
            if len(tokens) > max_length:
                log.warning(f"[Engine] Prompt too long ({len(tokens)} tokens), truncating to {max_length} to avoid indexing errors.")
                return tokenizer.decode(tokens[:max_length], skip_special_tokens=True)
        except Exception as e:
            log.warning(f"[Engine] Truncation failed: {e}")
        return prompt

    def load_pipeline(self, model_name: str = "anima", enable_h100_optimizations: Optional[bool] = None):
        """Unified loader for the Anima pipeline."""
        if enable_h100_optimizations is None:
            enable_h100_optimizations = self.h100_optimizations
        
        log.info(f">>> ANIMA ENGINE INITIALIZATION ({model_name.upper()} CHECKPOINT) <<<")
        gc.collect()
        torch.cuda.empty_cache()
        
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True 
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        torch.set_float32_matmul_precision("high")
        
        log_resource_usage("Pre-Load")

        # Resolve paths
        model_file = MODEL_FILES.get(model_name, MODEL_FILE)
        vol_path = f"/mnt/vol/{model_file}"
        nfs_path = f"/mnt/nfs/{model_file}"
        
        load_path = vol_path if self._verify_integrity(vol_path, model_name) else (nfs_path if self._verify_integrity(nfs_path, model_name) else None)
        
        if not load_path:
             raise FileNotFoundError(f"Model file {model_file} not found on mounts.")

        # Verify associated Anima model files exist on the same mount
        parent_dir = os.path.dirname(load_path)
        text_encoder_path = os.path.join(parent_dir, TEXT_ENCODER_FILE)
        vae_path = os.path.join(parent_dir, VAE_FILE)
        if not self._verify_integrity(text_encoder_path, "text_encoder") or not self._verify_integrity(vae_path, "vae"):
             raise FileNotFoundError("Associated Anima files (text_encoder or vae) not found or corrupt on mount.")

        self.torch_dtype = torch.bfloat16 if (PRECISION == "bf16" or enable_h100_optimizations) else torch.float16

        log.info(f"Loading Anima Pipeline via AnimaModularPipeline (DType: {self.torch_dtype})...")
        from diffusers import AnimaModularPipeline
        
        # Step 1: Lazy load pipeline structure (reads modular_model_index.json, no weights yet)
        log.info("Step 1/3: Loading pipeline structure from circlestone-labs/Anima-Base-v1.0-Diffusers...")
        self.pipe = AnimaModularPipeline.from_pretrained("circlestone-labs/Anima-Base-v1.0-Diffusers")
        
        # Step 2: Load actual model weights into memory (supporting single-file safetensors for transformer)
        log.info(f"Step 2/3: Loading model components (weights) for {model_name} from {load_path}...")
        self.pipe.load_components(
            torch_dtype=self.torch_dtype,
            pretrained_model_name_or_path={"transformer": load_path},
            config={"transformer": "circlestone-labs/Anima-Base-v1.0-Diffusers"},
            subfolder={"transformer": "transformer"}
        )
        
        # Step 3: Move to GPU
        log.info("Step 3/3: Moving pipeline to CUDA...")
        self.pipe.to("cuda")

        self.current_model = model_name
        log.info(f"Successfully initialized AnimaEngine with model: {model_name}")
        return "DISK"

    def generate(self, prompt: str, **kwargs) -> bytes:
        """Executes image generation using Anima's AnimaModularPipeline and prompt heuristics."""
        from anima_utils import get_model_config
        
        model_name = kwargs.get("model", "anima")

        heuristics = get_model_config(prompt, kwargs.get("negative_prompt", ""), model_name=model_name)
        
        with self.lock:
            if self.pipe is None or getattr(self, "current_model", None) != model_name:
                self.load_pipeline(model_name=model_name, enable_h100_optimizations=self.h100_optimizations)

            log.info(f"[Inference] Executing Anima generation with model: {model_name}")
            
            effective_steps = kwargs.get("steps", heuristics["steps"])
            
            final_prompt = heuristics["prompt"]
            
            # AnimaModularPipeline (Cosmos-based) does not support guidance_scale or negative_prompt
            output = self.pipe(
                prompt=final_prompt,
                num_inference_steps=effective_steps,
                width=kwargs.get("width", 1024),
                height=kwargs.get("height", 1024)
            )
            
            img_byte_arr = io.BytesIO()
            output.images[0].save(img_byte_arr, format='PNG')
            return img_byte_arr.getvalue()
