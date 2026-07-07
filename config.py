import os

# Anima Model Assets Configuration
MODEL_FILE = "anima-base-v1.0.safetensors"
TEXT_ENCODER_FILE = "qwen_3_06b_base.safetensors"
VAE_FILE = "qwen_image_vae.safetensors"
PRECISION = "bf16"

# Supported model checkpoints
MODEL_FILES = {
    "anima": "anima-base-v1.0.safetensors",
    "kiwimix": "kiwimixAnima_v1.safetensors",
    "hassaku": "hassakuAnima_v1Style.safetensors"
}

# Infrastructure Settings
LOCK_TIMEOUT = 1800  

# Default Sampler Parameters
DEFAULT_STEPS = 30
DEFAULT_CFG = 4.5
DEFAULT_SCHEDULER = "FlowMatchEuler"

# Post-Process Optimizations
FREEU_CONFIG = {
    "s1": 0.6,
    "s2": 0.4,
    "b1": 1.1,
    "b2": 1.2
}
