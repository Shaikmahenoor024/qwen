import subprocess
from pathlib import Path
import modal

# Constants
WANGP_PATH = '/root/Wan2GP'
MODEL_PATH = f'{WANGP_PATH}/models'
OUTPUT_PATH = f'{WANGP_PATH}/output'


def install_wangp() -> None:
    """Install WanGP and its dependencies during image build."""
    import os
    import subprocess
    import sys

    # Enable hf_transfer for faster downloads
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    print("Installing Qwen dependencies...")

    # Clone Qwen repository instead of Wan2GP
    subprocess.run([
        "git", "clone", "https://github.com/Shaikmahenoor024/qwen.git", "/root/Wan2GP"
    ], check=True)

    # Change to Qwen directory
    os.chdir("/root/Wan2GP")

    # Install PyTorch with CUDA support (as per README)
    subprocess.run([
        sys.executable, "-m", "pip", "install",
        "torch==2.7.0", "torchvision", "torchaudio",
        "--index-url", "https://download.pytorch.org/whl/test/cu128"
    ], check=True)

    # Install requirements.txt
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
    ], check=True)

    print("Qwen installation completed successfully!")


cuda_version = "12.8.0"
flavor = "devel"
operating_sys = "ubuntu22.04"
tag = f"{cuda_version}-{flavor}-{operating_sys}"

image = (
    modal.Image.from_registry(f"nvidia/cuda:{tag}", add_python="3.10")
    .apt_install([
        "git",
        "curl",
        "wget",
        "build-essential",
        "ninja-build",
        "nvidia-cuda-toolkit",
        "ffmpeg",
        "libgl1-mesa-glx",
        "libglib2.0-0",
        "libsm6",
        "libxext6",
        "libxrender-dev",
        "libgomp1",
        "clang",
    ])
    # Install WanGP
    .run_function(install_wangp)
    # Install SageAttention
    .run_commands([
        "cd /root && git clone https://github.com/thu-ml/SageAttention.git",
        "cd /root/SageAttention && pip install -e .",
        "echo 'SageAttention installation completed.'"
    ], gpu="A100-40GB")
    .pip_install("triton>=3.3.0")
    .pip_install("hf_transfer")
    .env({
        "PYTHONPATH": "/root/Wan2GP",
        "CUDA_VISIBLE_DEVICES": "0",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
    })
)

# Persistent volumes
models_volume = modal.Volume.from_name("wangp-models", create_if_missing=True)
output_volume = modal.Volume.from_name("wangp-output", create_if_missing=True)

app = modal.App(
    name="qwen-video-generator",
    image=image,
)

# SINGLE GPU FUNCTION - This is the only one that uses GPU resources


@app.function(
    max_containers=1,
    scaledown_window=300,  # 5 minutes
    timeout=3600,  # 1 hour
    gpu="A100-40GB",  # ONLY GPU allocation
    memory=32768,
    cpu=8,
    secrets=[
        modal.Secret.from_name("huggingface-secret")
    ]
)
@modal.concurrent(max_inputs=10)
@modal.web_server(7860, startup_timeout=600)
def ui():
    """Launch Qwen web interface - SINGLE GPU INSTANCE"""
    import os
    import sys

    os.chdir("/root/Wan2GP")

    # Launch Qwen with optimized settings
    cmd = [
        sys.executable, "wgp.py",
        "--share",
        "--server-name", "0.0.0.0",
        "--server-port", "7860",
        "--attention", "sage",
        "--compile",
    ]

    print(f"Starting Qwen with command: {' '.join(cmd)}")
    subprocess.Popen(" ".join(cmd), shell=True)


@app.local_entrypoint()
def main():
    """Start Qwen server - only one GPU instance"""
    print("🚀 Starting Qwen on Modal A100 (SINGLE GPU)")
    print("💰 Cost-optimized: Only one GPU instance running")
    print("🔥 Features: SageAttention, A100 optimization, web interface")
