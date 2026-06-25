import os
# Set environment variables before any other imports
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "1200"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "120"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_COMPILATION_CACHE_DIR"] = "/home/marco/.cache/jax_compilation_cache"
os.environ["XLA_FLAGS"] = "--xla_backend_optimization_level=1"

# Monkeypatch transformers to avoid importing broken PyTorch
import transformers.utils.import_utils as import_utils
import_utils._torch_available = False
import_utils._torch_fx_available = False
import_utils.is_torch_available = lambda: False
import_utils.is_torch_fx_available = lambda: False

# Monkeypatch JAX compatibility layer for legacy Flax/dalle-mini on JAX 0.4.x
import jax
import jax.core as jax_core
jax.ShapedArray = jax_core.ShapedArray

import jax.experimental.pjit as pjit
import jax.sharding as sharding
pjit.PartitionSpec = sharding.PartitionSpec

import jax.experimental
jax.experimental.PartitionSpec = sharding.PartitionSpec

import jax.numpy as jnp
jnp.DeviceArray = jax.Array

from dalle_mini import DalleBart, DalleBartProcessor
from vqgan_jax.modeling_flax_vqgan import VQModel
from transformers import CLIPProcessor, FlaxCLIPModel

def download():
    print("=== 1. Baixando DALL-E mini ===")
    model, params = DalleBart.from_pretrained("dalle-mini/dalle-mini", dtype=jnp.float16, _do_init=False)
    processor = DalleBartProcessor.from_pretrained("dalle-mini/dalle-mini")
    print("DALL-E mini baixado com sucesso!\n")

    print("=== 2. Baixando DALL-E Mega (Pesado: ~5.2 GB) ===")
    mega_model, mega_params = DalleBart.from_pretrained("dalle-mini/dalle-mega", dtype=jnp.float16, _do_init=False)
    mega_processor = DalleBartProcessor.from_pretrained("dalle-mini/dalle-mega")
    print("DALL-E Mega baixado com sucesso!\n")

    print("=== 3. Baixando VQGAN ===")
    vqgan, vqgan_params = VQModel.from_pretrained("dalle-mini/vqgan_imagenet_f16_16384", _do_init=False)
    print("VQGAN baixado com sucesso!\n")

    print("=== 4. Baixando CLIP ===")
    clip, clip_params = FlaxCLIPModel.from_pretrained("openai/clip-vit-base-patch32", dtype=jnp.float16, _do_init=False)
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    print("CLIP baixado com sucesso!\n")

    print("=== Todos os modelos foram baixados e salvos em cache com sucesso! ===")

if __name__ == "__main__":
    download()
