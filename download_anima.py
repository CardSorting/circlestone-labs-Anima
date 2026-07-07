#!/usr/bin/env python3
import os
import argparse
from huggingface_hub import hf_hub_download

def main():
    parser = argparse.ArgumentParser(description="Download official Anima model weights from Hugging Face.")
    parser.add_argument(
        "--local-dir",
        type=str,
        default=".",
        help="Local directory to download the model files into (default: current directory)"
    )
    args = parser.parse_args()

    files_to_download = [
        ("split_files/diffusion_models/anima-base-v1.0.safetensors", "anima-base-v1.0.safetensors"),
        ("split_files/text_encoders/qwen_3_06b_base.safetensors", "qwen_3_06b_base.safetensors"),
        ("split_files/vae/qwen_image_vae.safetensors", "qwen_image_vae.safetensors")
    ]

    print(f"Staging download of 'circlestone-labs/Anima' files into '{args.local_dir}'...")
    os.makedirs(args.local_dir, exist_ok=True)
    
    for hf_path, local_name in files_to_download:
        dest_path = os.path.join(args.local_dir, local_name)
        if os.path.exists(dest_path):
            print(f"File {local_name} already exists locally. Skipping.")
            continue
        try:
            print(f"Downloading {hf_path} -> {local_name}...")
            # Download file using huggingface_hub
            hf_hub_download(
                repo_id="circlestone-labs/Anima",
                filename=hf_path,
                local_dir=args.local_dir,
                local_dir_use_symlinks=False
            )
            # hf_hub_download places it in args.local_dir/split_files/...
            # Move/rename it to local_name directly in args.local_dir
            source_path = os.path.join(args.local_dir, hf_path)
            if os.path.exists(source_path):
                os.rename(source_path, dest_path)
                print(f"Saved to {dest_path}")
        except Exception as e:
            print(f"Error downloading {local_name}: {e}")

    # Clean up empty split_files directory
    split_files_dir = os.path.join(args.local_dir, "split_files")
    if os.path.exists(split_files_dir):
        import shutil
        shutil.rmtree(split_files_dir)

    print("\nStaging complete!")
    print(f"To sync these model files to your Modal Volume, run:")
    for _, local_name in files_to_download:
        print(f"  modal volume put anima-model-volume {os.path.join(args.local_dir, local_name)} {local_name}")

if __name__ == "__main__":
    main()
