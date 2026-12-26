from __future__ import annotations

from pathlib import Path
from typing import Any
import math

import torch
import transformers
from packaging import version
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from transformers.generation.utils import GenerationMixin
from transformers import (
    AutoModel,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
)
from transformers.modeling_utils import PreTrainedModel


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _cap_image_processor_pixels(
    image_processor: Any, max_pixels: int
) -> list[list[int]] | None:
    """Apply a comparable visual-size cap across Qwen and LLaVA processors.

    Qwen processors expose ``max_pixels`` directly. LLaVA-OneVision instead
    chooses from ``image_grid_pinpoints`` and otherwise may expand a single
    image to a multi-megapixel canvas. Filter those pinpoints so the caller's
    memory/compute cap is effective for either processor family.
    """

    if max_pixels <= 0:
        raise ValueError("max_pixels must be positive")
    if hasattr(image_processor, "max_pixels"):
        image_processor.max_pixels = int(max_pixels)

    grid = getattr(image_processor, "image_grid_pinpoints", None)
    if not isinstance(grid, (list, tuple)) or not grid:
        return None
    valid_points = []
    numeric_points = []
    for point in grid:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            continue
        height, width = int(point[0]), int(point[1])
        if height <= 0 or width <= 0:
            continue
        normalized = [height, width]
        numeric_points.append(normalized)
        if height * width <= int(max_pixels):
            valid_points.append(normalized)
    if not numeric_points:
        return None
    if not valid_points:
        valid_points = [min(numeric_points, key=lambda point: point[0] * point[1])]
    image_processor.image_grid_pinpoints = valid_points
    return valid_points


def _ensure_transformers_tied_weight_compat() -> None:
    if hasattr(PreTrainedModel, "all_tied_weights_keys"):
        return

    def get_all_tied_weights_keys(self):
        if "_all_tied_weights_keys_compat" in self.__dict__:
            return self.__dict__["_all_tied_weights_keys_compat"]
        keys = getattr(self, "_tied_weights_keys", None) or []
        if isinstance(keys, dict):
            return keys
        return {str(key): None for key in keys}

    def set_all_tied_weights_keys(self, value):
        self.__dict__["_all_tied_weights_keys_compat"] = value or {}

    PreTrainedModel.all_tied_weights_keys = property(
        get_all_tied_weights_keys, set_all_tied_weights_keys
    )


def _ensure_generation_mixin_compat(model: torch.nn.Module) -> None:
    language_model = getattr(model, "language_model", None)
    if language_model is None:
        return
    cls = language_model.__class__
    for name in dir(GenerationMixin):
        if name.startswith("__") or hasattr(cls, name):
            continue
        setattr(cls, name, getattr(GenerationMixin, name))
    if not hasattr(language_model, "generation_config"):
        language_model.generation_config = GenerationConfig.from_model_config(
            language_model.config
        )
    if version.parse(transformers.__version__) >= version.parse("5.0.0"):
        raise RuntimeError(
            "InternVL2.5 remote generation is compatible with transformers 4.x; "
            "install transformers==4.49.0 before running InternVLVLM."
        )


def discover_local_mllm() -> str | None:
    candidates = []
    for root in [Path("./models"), Path("./models"), Path("/models")]:
        if root.exists():
            candidates.extend(
                p
                for p in root.iterdir()
                if p.is_dir()
                and any(name in p.name.lower() for name in ["llava", "qwen", "internvl", "minicpm"])
            )
    cache = Path.home() / ".cache" / "huggingface" / "hub"
    if cache.exists():
        candidates.extend(
            p
            for p in cache.iterdir()
            if p.is_dir()
            and any(name in p.name.lower() for name in ["llava", "qwen", "internvl", "minicpm"])
            and (p / "snapshots").exists()
        )
    if not candidates:
        return None
    return str(sorted(candidates, key=lambda p: str(p))[0])


class LocalHfVLM:
    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        max_new_tokens: int = 8,
        local_files_only: bool = True,
    ):
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        dtype: Any = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            local_files_only=local_files_only,
            trust_remote_code=True,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            local_files_only=local_files_only,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        self.model.to(device)
        self.model.eval()

    def _messages(self, image_path: str, prompt: str) -> list[dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

    def _format_prompt(self, image_path: str, prompt: str) -> str:
        if hasattr(self.processor, "apply_chat_template"):
            messages = self._messages(image_path, prompt)
            try:
                return self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                return prompt
        return prompt

    @torch.inference_mode()
    def generate(self, image_path: str, prompt: str, max_new_tokens: int | None = None) -> str:
        image = Image.open(image_path).convert("RGB")
        text = self._format_prompt(image_path, prompt)
        inputs = self.processor(images=[image], text=[text], padding=True, return_tensors="pt")
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens or self.max_new_tokens,
            do_sample=False,
        )
        input_ids = inputs.get("input_ids")
        if input_ids is not None:
            output_ids = output_ids[:, input_ids.shape[-1] :]
        return self.processor.batch_decode(
            output_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()


class ScoredHfVLM:
    """A Qwen-compatible VLM wrapper exposing calibrated binary evidence.

    A generated yes/no label alone loses the size of an effect and turns each
    ablation into a brittle flip.  This wrapper stores the conditional first-token evidence for both answers and reports
    their two-way probability and log-odds.  The exact token ids are included
    in every output manifest so the score remains auditable.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        local_files_only: bool = False,
        attn_implementation: str | None = None,
        max_pixels: int | None = None,
        gpu_memory_fraction: float | None = None,
    ):
        self.model_path = model_path
        if device.startswith("cuda") and gpu_memory_fraction is not None:
            if not 0 < gpu_memory_fraction <= 1:
                raise ValueError("gpu_memory_fraction must be in (0, 1]")
            torch.cuda.set_per_process_memory_fraction(gpu_memory_fraction)
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            local_files_only=local_files_only,
            trust_remote_code=True,
        )
        image_processor = getattr(self.processor, "image_processor", None)
        capped_grid_pinpoints = None
        if max_pixels is not None and image_processor is not None:
            capped_grid_pinpoints = _cap_image_processor_pixels(
                image_processor, int(max_pixels)
            )
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        if hasattr(tokenizer, "padding_side"):
            tokenizer.padding_side = "left"
        load_kwargs: dict[str, Any] = {
            "local_files_only": local_files_only,
            "torch_dtype": torch.bfloat16 if device.startswith("cuda") else torch.float32,
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }
        if device.startswith("cuda"):
            load_kwargs["device_map"] = "auto"
        if attn_implementation:
            load_kwargs["attn_implementation"] = attn_implementation
        self.model = AutoModelForImageTextToText.from_pretrained(model_path, **load_kwargs)
        # LLaVA-OneVision independently derives the expected number of image
        # patches from ``model.config.image_grid_pinpoints``.  Keep that list
        # identical to the processor cap or forward() will expect a different
        # patch count than the processor emitted.
        if capped_grid_pinpoints is not None and hasattr(
            self.model.config, "image_grid_pinpoints"
        ):
            self.model.config.image_grid_pinpoints = capped_grid_pinpoints
        if not device.startswith("cuda"):
            self.model.to(device)
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.tokenizer = tokenizer
        self.answer_token_ids = {
            answer: self._single_token_variants(variants)
            for answer, variants in {
                "yes": ["Yes", "yes", " Yes", " yes"],
                "no": ["No", "no", " No", " no"],
            }.items()
        }

    def _single_token_variants(self, variants: list[str]) -> list[int]:
        ids: list[int] = []
        for text in variants:
            token_ids = self.tokenizer.encode(text, add_special_tokens=False)
            if len(token_ids) == 1 and int(token_ids[0]) not in ids:
                ids.append(int(token_ids[0]))
        if not ids:
            raise RuntimeError(f"No one-token answer variant for {variants}")
        return ids

    @staticmethod
    def _messages(image_path: str, prompt: str) -> list[dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

    def _prepare_batch(
        self, image_paths: list[str], prompts: list[str]
    ) -> dict[str, Any]:
        images = [Image.open(path).convert("RGB") for path in image_paths]
        texts = [
            self.processor.apply_chat_template(
                self._messages(path, prompt), tokenize=False, add_generation_prompt=True
            )
            for path, prompt in zip(image_paths, prompts)
        ]
        inputs = self.processor(
            images=images,
            text=texts,
            padding=True,
            return_tensors="pt",
        )
        return {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

    @torch.inference_mode()
    def score_batch(
        self, image_paths: list[str], prompts: list[str]
    ) -> list[dict[str, Any]]:
        if len(image_paths) != len(prompts):
            raise ValueError("image_paths and prompts must have equal length")
        inputs = self._prepare_batch(image_paths, prompts)
        outputs = self.model(**inputs, use_cache=False, return_dict=True)
        logits = outputs.logits.float()
        attention = inputs.get("attention_mask")
        if attention is None:
            last_positions = torch.full(
                (logits.shape[0],), logits.shape[1] - 1, device=logits.device
            )
        else:
            positions = torch.arange(attention.shape[1], device=attention.device)[None, :]
            last_positions = (positions * attention.long()).max(dim=1).values
        batch_indices = torch.arange(logits.shape[0], device=logits.device)
        next_logits = logits[batch_indices, last_positions]
        yes_ids = torch.tensor(self.answer_token_ids["yes"], device=logits.device)
        no_ids = torch.tensor(self.answer_token_ids["no"], device=logits.device)
        # Average, rather than sum, over casing/whitespace variants. A raw
        # logsumexp would favor whichever answer happens to have more
        # one-token spellings in a tokenizer.
        yes_logits = torch.logsumexp(next_logits.index_select(1, yes_ids), dim=1) - math.log(
            len(self.answer_token_ids["yes"])
        )
        no_logits = torch.logsumexp(next_logits.index_select(1, no_ids), dim=1) - math.log(
            len(self.answer_token_ids["no"])
        )
        margins = yes_logits - no_logits
        probabilities = torch.sigmoid(margins)
        results = []
        for index in range(len(image_paths)):
            results.append(
                {
                    "p_yes": float(probabilities[index].item()),
                    "yes_no_log_odds": float(margins[index].item()),
                    "yes_logit_group": float(yes_logits[index].item()),
                    "no_logit_group": float(no_logits[index].item()),
                    "answer_token_ids": self.answer_token_ids,
                }
            )
        return results

    @torch.inference_mode()
    def generate_batch(
        self,
        image_paths: list[str],
        prompts: list[str],
        max_new_tokens: int = 4,
    ) -> list[str]:
        inputs = self._prepare_batch(image_paths, prompts)
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        input_ids = inputs.get("input_ids")
        if input_ids is not None:
            output_ids = output_ids[:, input_ids.shape[-1] :]
        return self.processor.batch_decode(
            output_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )


def _internvl_transform(input_size: int = 448):
    return transforms.Compose(
        [
            transforms.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            transforms.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class InternVLVLM:
    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        max_new_tokens: int = 8,
        local_files_only: bool = False,
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.max_new_tokens = max_new_tokens
        dtype: Any = torch.bfloat16 if device.startswith("cuda") else torch.float32
        _ensure_transformers_tied_weight_compat()
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=local_files_only,
            use_fast=False,
        )
        self.model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=False,
            trust_remote_code=True,
            local_files_only=local_files_only,
            use_flash_attn=False,
        ).eval()
        _ensure_generation_mixin_compat(self.model)
        self.model.to(device)
        self.transform = _internvl_transform()

    @torch.inference_mode()
    def generate(self, image_path: str, prompt: str, max_new_tokens: int | None = None) -> str:
        image = Image.open(image_path).convert("RGB")
        pixel_values = self.transform(image).unsqueeze(0)
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        pixel_values = pixel_values.to(dtype=dtype, device=self.device)
        generation_config = {
            "max_new_tokens": max_new_tokens or self.max_new_tokens,
            "do_sample": False,
        }
        return self.model.chat(self.tokenizer, pixel_values, prompt, generation_config).strip()

    @torch.inference_mode()
    def generate_batch(
        self,
        image_paths: list[str],
        prompts: list[str],
        max_new_tokens: int | None = None,
    ) -> list[str]:
        if len(image_paths) != len(prompts):
            raise ValueError("image_paths and prompts must have equal length")
        if not hasattr(self.model, "batch_chat"):
            return [
                self.generate(path, prompt, max_new_tokens=max_new_tokens)
                for path, prompt in zip(image_paths, prompts)
            ]
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        pixel_values = torch.stack(
            [self.transform(Image.open(path).convert("RGB")) for path in image_paths]
        ).to(dtype=dtype, device=self.device)
        generation_config = {
            "max_new_tokens": max_new_tokens or self.max_new_tokens,
            "do_sample": False,
        }
        try:
            outputs = self.model.batch_chat(
                self.tokenizer,
                pixel_values,
                num_patches_list=[1] * len(image_paths),
                questions=prompts,
                generation_config=generation_config,
            )
            return [str(output).strip() for output in outputs]
        except (TypeError, AttributeError):
            return [
                self.generate(path, prompt, max_new_tokens=max_new_tokens)
                for path, prompt in zip(image_paths, prompts)
            ]
