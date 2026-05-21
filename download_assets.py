import os
from pathlib import Path

from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(os.environ.get("PODCAST_LTX_ROOT", Path(__file__).resolve().parent))
MODEL_ROOT = Path(os.environ.get("PODCAST_LTX_MODEL_ROOT", PROJECT_ROOT / "models"))
LTX_ROOT = MODEL_ROOT / "ltx-2.3"
GEMMA_ROOT = Path(os.environ.get("GEMMA_ROOT", MODEL_ROOT / "gemma-3-12b-it-qat-q4_0-unquantized"))

LTX_FILES = [
    "ltx-2.3-22b-distilled-1.1.safetensors",
    "ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
]
GEMMA_FILES = [
    "added_tokens.json",
    "chat_template.json",
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "model-00001-of-00005.safetensors",
    "model-00002-of-00005.safetensors",
    "model-00003-of-00005.safetensors",
    "model-00004-of-00005.safetensors",
    "model-00005-of-00005.safetensors",
]


def download_files(repo_id: str, filenames: list[str], local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    for filename in filenames:
        print(f"Downloading {repo_id}/{filename} -> {local_dir}", flush=True)
        hf_hub_download(repo_id=repo_id, filename=filename, local_dir=local_dir)


def main() -> None:
    download_files("Lightricks/LTX-2.3", LTX_FILES, LTX_ROOT)
    download_files("google/gemma-3-12b-it-qat-q4_0-unquantized", GEMMA_FILES, GEMMA_ROOT)
    print("Assets ready:")
    print(f"- {LTX_ROOT}")
    print(f"- {GEMMA_ROOT}")


if __name__ == "__main__":
    main()
