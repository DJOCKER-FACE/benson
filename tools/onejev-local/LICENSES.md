# Licences

| component | licence | commercial use |
|---|---|---|
| model weights: OmniJev/OneJev1.6-0.8B (official checkpoint, downloaded from Hugging Face) | Apache-2.0 (OmniJev Team) | yes |
| base model of OneJev1.6-0.8B: Qwen/Qwen3.5-0.8B | Apache-2.0 | yes |
| prompt template, slot labels and readout in onejev_prompt.py / server.py (ported from Flide's flide_onejev, OmniJev/Flide) | Apache-2.0 | yes |

Runtime dependencies: PyTorch (BSD-3-Clause), torchvision (BSD-3-Clause), Transformers (Apache-2.0),
Accelerate (Apache-2.0), huggingface_hub (Apache-2.0), safetensors (Apache-2.0), tokenizers (Apache-2.0),
Pillow (MIT-CMU), NumPy (BSD-3-Clause). See NOTICE for attribution.
