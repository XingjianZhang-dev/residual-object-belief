# Models

Weights are not redistributed. `MODELS_DIR` holds local copies under the folder names below;
`environment/model_weights.sha256` records the SHA-256 of every weight file of the reported runs, and
`python scripts/verify_weights.py --models-dir $MODELS_DIR` checks a local copy against it. The licence of each
model is stated on its model card.

## Audited vision–language models

| Key | Hub id | Folder under `MODELS_DIR` |
|---|---|---|
| `qwen25vl7b` | `Qwen/Qwen2.5-VL-7B-Instruct` | `Qwen2.5-VL-7B-Instruct` |
| `llava_ov7b` | `llava-hf/llava-onevision-qwen2-7b-ov-hf` | `LLaVA-OneVision-Qwen2-7B-OV-HF` |
| `internvl35_8b` | `OpenGVLab/InternVL3_5-8B-HF` (revision `3974c115d44f0e13eae8b654f680b1e561c71ae9`) | `InternVL3_5-8B-HF` |
| `qwen3vl32b` | `Qwen/Qwen3-VL-32B-Instruct` | `Qwen3-VL-32B-Instruct` |

Every model is scored at the first answer token: the probability of *yes* is renormalized over the yes and no
spellings of the tokenizer (`residual_belief/models/hf_vlm.py`). The three prompts and the questions put to the
judges are in `residual_belief/configs.py`, with the pixel caps and batch sizes of each stage.

## Removal operators

| Operator id | Method | Implementation |
|---|---|---|
| `bbox_mean` | the target's bounding box, enlarged by 5% on each side, filled with the median colour of the image | `residual_belief/render/` |
| `telea` | Telea inpainting | OpenCV |
| `lama_modelscope` | LaMa | ModelScope `damo/cv_fft_inpainting_lama` |
| `photoreal_objectclear` | ObjectClear | weights `jixin0101/ObjectClear`, with the code of its repository (commit `c052d91`) |
| `photoreal_rorem` | RORem | weights `LetsThink/RORem` |

## Verifiers of removal

| Verifier | Model |
|---|---|
| `damoyolo` | ModelScope `damo/cv_tinynas_object-detection_damoyolo` |
| `owlv2` | `google/owlv2-base-patch16-ensemble` |
| `mask2former` | `facebook/mask2former-swin-large-coco-panoptic` |

`environment/python_runtime.json` and `requirements.txt` give the package versions of the reported runs.
