# Licences

| component | licence | commercial use |
|---|---|---|
| model weights (model/model.onnx): OneJev1.6-0.8B text decoder and output-head letter rows, projections stored as int8 and embedding as fp16, otherwise unchanged | Apache-2.0 (OmniJev/OneJev1.6-0.8B; OmniJev Team) | yes |
| base model of OneJev1.6-0.8B: Qwen/Qwen3.5-0.8B | Apache-2.0 | yes |
| model/tokenizer.json (copied from OneJev1.6-0.8B) | Apache-2.0 | yes |
| prompt and readout in onejev_onnx.py (ported from flide_onejev 0.1.7, OmniJev/Flide) | Apache-2.0 | yes |
| onejev_onnx.py, example.py (Altertable) | Apache-2.0 | yes |
| Decision Index kit (scores quoted from its public board; not redistributed) | see the kit's repository | n/a |

Runtime dependencies: onnxruntime (MIT), tokenizers (Apache-2.0), numpy (BSD-3-Clause).
See NOTICE for attribution.
