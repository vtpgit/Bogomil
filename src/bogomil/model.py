# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import math
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Type, cast

import bitsandbytes as bnb
import torch
import torch.linalg as LA
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora.layer import Linear
from torch import FloatTensor, LongTensor, Tensor
from torch.nn import Module, ModuleList
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BatchEncoding,
    BitsAndBytesConfig,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    TextStreamer,
)
from transformers.generation import (
    GenerateDecoderOnlyOutput,  # ty:ignore[possibly-missing-import]
)

from .config import QuantizationMethod, RowNormalization, Settings
from .utils import Prompt, batchify, empty_cache, print


def get_model_class(
    model: str,
) -> Type[AutoModelForImageTextToText] | Type[AutoModelForCausalLM]:
    configs = PretrainedConfig.get_config_dict(model)

    if any([("vision_config" in config) for config in configs]):
        return AutoModelForImageTextToText
    else:
        return AutoModelForCausalLM


@dataclass
class AbliterationParameters:
    max_weights: list[float]
    max_weight_position: float
    min_weights: list[float]
    min_weight_distance: float


class Model:
    model: PreTrainedModel | PeftModel
    tokenizer: PreTrainedTokenizerBase
    peft_config: LoraConfig

    def __init__(self, settings: Settings):
        self.settings = settings
        self.response_prefix = ""
        self.needs_reload = False

        print()
        print(f"Loading model [bold]{settings.model}[/]...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            settings.model,
            trust_remote_code=settings.trust_remote_code,
        )

        # Fallback for tokenizers that don't declare a special pad token.
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # CRITICAL: Always use left-padding for decoder-only models during generation.
        #           Right-padding causes empty outputs because the model sees PAD tokens
        #           after the prompt and thinks the sequence is complete.
        self.tokenizer.padding_side = "left"

        self.model = None  # ty:ignore[invalid-assignment]
        self.max_memory = (
            {int(k) if k.isdigit() else k: v for k, v in settings.max_memory.items()}
            if settings.max_memory
            else None
        )
        self.trusted_models = {settings.model: settings.trust_remote_code}

        if self.settings.evaluate_model is not None:
            self.trusted_models[settings.evaluate_model] = settings.trust_remote_code

        for dtype in settings.dtypes:
            print(f"* Trying dtype [bold]{dtype}[/]... ", end="")

            try:
                quantization_config = self._get_quantization_config(dtype)

                extra_kwargs = {}
                # Only include quantization_config if it's not None
                # (some models like gpt-oss have issues with explicit None).
                if quantization_config is not None:
                    extra_kwargs["quantization_config"] = quantization_config

                self.model = get_model_class(settings.model).from_pretrained(
                    settings.model,
                    dtype=dtype,
                    device_map=settings.device_map,
                    max_memory=self.max_memory,
                    trust_remote_code=self.trusted_models.get(settings.model),
                    **extra_kwargs,
                )

                # If we reach this point and the model requires trust_remote_code,
                # either the user accepted, or settings.trust_remote_code is True.
                if self.trusted_models.get(settings.model) is None:
                    self.trusted_models[settings.model] = True

                # A test run can reveal dtype-related problems such as the infamous
                # "RuntimeError: probability tensor contains either `inf`, `nan` or element < 0"
                # (https://github.com/meta-llama/llama/issues/380).
                # Use empty system prompt for test — some models (Gemma 2)
                # don't support the system role.
                self.generate(
                    [
                        Prompt(
                            system="",
                            user="What is 1+1?",
                        )
                    ],
                    max_new_tokens=1,
                )
            except Exception as error:
                self.model = None  # ty:ignore[invalid-assignment]
                import gc
                gc.collect()
                empty_cache()
                print(f"[red]Failed[/] ({error})")
                continue

            if settings.quantization == QuantizationMethod.BNB_4BIT:
                print("[green]Ok[/] (quantized to 4-bit precision)")
            else:
                print("[green]Ok[/]")

            break

        if self.model is None:
            raise Exception("Failed to load model with all configured dtypes.")

        # Detect whether the tokenizer's chat template supports the system role.
        # Models like Gemma 2 reject {"role": "system"} entirely.
        # If unsupported, system prompts are prepended to the user message.
        self.system_as_prefix = False
        try:
            self.tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": "test"},
                    {"role": "user", "content": "test"},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            self.system_as_prefix = True
            print("* System role not supported by tokenizer — will prepend to user message")

        self._apply_lora()

        # LoRA B matrices are initialized to zero by default in PEFT,
        # so we don't need to do anything manually.

        print(f"* Transformer model with [bold]{len(self.get_layers())}[/] layers")
        print("* Abliterable components:")
        for component, modules in self.get_layer_modules(0).items():
            print(
                f"  * [bold]{component}[/]: [bold]{len(modules)}[/] modules per layer"
            )

    def _apply_lora(self):
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PreTrainedModel)

        # Always use LoRA adapters for abliteration (faster reload, no weight modification).
        # We use the leaf names (e.g. "o_proj") as target modules.
        # This may cause LoRA adapters to be attached to unrelated modules (e.g. "conv.o_proj"),
        # but this is harmless as we only abliterate the modules we target in `abliterate()`,
        # leaving the others at their default (identity) state.
        # NOTE: This will need to be updated when hybrid layer support (#43) is merged.
        target_modules = set(
            comp.split(".")[-1] for comp in self.get_abliterable_components()
        )
        # GDN layers use out_proj instead of o_proj — LoRA needs both
        if "o_proj" in target_modules:
            target_modules.add("out_proj")
        target_modules = list(target_modules)

        if self.settings.row_normalization == RowNormalization.FULL:
            # Row magnitude preservation introduces nonlinear effects.
            lora_rank = self.settings.full_normalization_lora_rank
        elif self.settings.multidirectional_som:
            # Multi-directional abliteration sums N rank-1 outer products.
            # The resulting delta has rank up to N; truncating to rank 1
            # destroys all but the dominant direction.
            if self.settings.per_class_som and self.settings.class_labels_json:
                # Per-class SOM: total directions = num_classes * som_k_per_class.
                # Peek at the class labels file to count classes.
                import json as _json
                from pathlib import Path as _Path
                _cl_path = _Path(self.settings.class_labels_json)
                if _cl_path.exists():
                    with open(_cl_path) as _f:
                        _num_classes = len(_json.load(_f))
                    # +1 to account for auto-generated "_other" class (unassigned prompts).
                    # If _other isn't needed, the extra rank capacity is harmless.
                    lora_rank = (_num_classes + 1) * self.settings.som_k_per_class
                else:
                    # File not found yet — fall back to som_k; will be validated later.
                    lora_rank = self.settings.som_k
            else:
                lora_rank = self.settings.som_k
        else:
            # Rank 1 is sufficient for single-direction ablation without renormalization.
            lora_rank = 1

        self.peft_config = LoraConfig(
            r=lora_rank,
            target_modules=target_modules,
            lora_alpha=lora_rank,  # Apply adapter at full strength.
            lora_dropout=0,
            bias="none",
            # Even if we're using AutoModelForImageTextToText, this is still correct,
            # as VL models are typically just causal LMs with an added image encoder.
            task_type="CAUSAL_LM",
        )

        # self.peft_config is a LoraConfig object rather than a dictionary,
        # so the result is a PeftModel rather than a PeftMixedModel.
        self.model = cast(PeftModel, get_peft_model(self.model, self.peft_config))

        print(f"* LoRA adapters initialized (targets: {', '.join(target_modules)})")

    def _get_quantization_config(self, dtype: str) -> BitsAndBytesConfig | None:
        """
        Creates quantization config based on settings.

        Args:
            dtype: The dtype string (e.g., "auto", "bfloat16")

        Returns:
            BitsAndBytesConfig or None
        """
        if self.settings.quantization == QuantizationMethod.BNB_4BIT:
            # BitsAndBytesConfig expects a torch.dtype, not a string.
            if dtype == "auto":
                compute_dtype = torch.bfloat16
            else:
                compute_dtype = getattr(torch, dtype)

            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        return None

    def get_merged_model(self) -> PreTrainedModel:
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PeftModel)

        # Check if we need special handling for quantized models
        if self.settings.quantization == QuantizationMethod.BNB_4BIT:
            # Quantized models need special handling - we must reload the base model
            # in full precision to merge the LoRA adapters

            # Get the adapter state dict before we do anything
            adapter_state = {}
            for name, param in self.model.named_parameters():
                if "lora_" in name:
                    adapter_state[name] = param.data.clone().cpu()

            # Load base model in full precision on CPU to avoid VRAM issues
            print("* Loading base model on CPU (this may take a while)...")
            base_model = get_model_class(self.settings.model).from_pretrained(
                self.settings.model,
                torch_dtype=self.model.dtype,
                device_map="cpu",
                trust_remote_code=self.trusted_models.get(self.settings.model),
            )

            # Apply LoRA adapters to the CPU model
            print("* Applying LoRA adapters...")
            peft_model = get_peft_model(base_model, self.peft_config)

            # Copy the trained adapter weights
            for name, param in peft_model.named_parameters():
                if name in adapter_state:
                    param.data = adapter_state[name].to(param.device)

            # Merge and unload
            print("* Merging LoRA adapters into base model...")
            merged_model = peft_model.merge_and_unload()
            return merged_model
        else:
            # Non-quantized model - can merge directly
            print("* Merging LoRA adapters into base model...")
            merged_model = self.model.merge_and_unload()
            # merge_and_unload() modifies self.model in-place, destroying LoRA adapters.
            # Mark for full reload if user switches trials later.
            self.needs_reload = True
            return merged_model

    def reset_model(self):
        """
        Resets the model to a clean state for the next trial or evaluation.

        Behavior:
        - Fast path: If the same model is loaded and doesn't need full reload,
          resets LoRA adapter weights to zero (identity transformation).
        - Slow path: If switching models or after merge_and_unload(),
          performs full model reload with quantization config.
        """
        current_model = getattr(self.model.config, "name_or_path", None)
        if current_model == self.settings.model and not self.needs_reload:
            # Reset LoRA adapters to zero (identity transformation)
            for name, module in self.model.named_modules():
                if "lora_B" in name and hasattr(module, "weight"):
                    torch.nn.init.zeros_(module.weight)
            return

        dtype = self.model.dtype

        # Purge existing model object from memory to make space.
        self.model = None  # ty:ignore[invalid-assignment]
        empty_cache()

        quantization_config = self._get_quantization_config(str(dtype).split(".")[-1])

        # Build kwargs, only include quantization_config if it's not None
        extra_kwargs = {}
        if quantization_config is not None:
            extra_kwargs["quantization_config"] = quantization_config

        self.model = get_model_class(self.settings.model).from_pretrained(
            self.settings.model,
            dtype=dtype,
            device_map=self.settings.device_map,
            max_memory=self.max_memory,
            trust_remote_code=self.trusted_models.get(self.settings.model),
            **extra_kwargs,
        )

        self._apply_lora()

        self.needs_reload = False

    def get_layers(self) -> ModuleList:
        model = self.model

        # Unwrap PeftModel (always true after _apply_lora)
        if isinstance(model, PeftModel):
            model = model.base_model.model

        # Most multimodal models.
        with suppress(Exception):
            return model.model.language_model.layers

        # Text-only models.
        return model.model.layers

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
        layer = self.get_layers()[layer_index]

        modules = {}

        def try_add(component: str, module: Any):
            # Only add if it's a proper nn.Module (PEFT can wrap these with LoRA)
            if isinstance(module, Module):
                if component not in modules:
                    modules[component] = []
                modules[component].append(module)
            else:
                # Assert for unexpected types (catches architecture changes)
                assert not isinstance(module, Tensor), (
                    f"Unexpected Tensor in {component} - expected nn.Module"
                )

        # Full attention layers (standard transformer)
        with suppress(Exception):
            try_add("attn.o_proj", layer.self_attn.o_proj)

        # GDN / linear attention layers (Qwen 3.5 hybrid)
        with suppress(Exception):
            try_add("attn.o_proj", layer.linear_attn.out_proj)


        # Most dense models.
        with suppress(Exception):
            try_add("mlp.down_proj", layer.mlp.down_proj)  # ty:ignore[possibly-missing-attribute]

        # Some MoE models (e.g. Qwen3).
        with suppress(Exception):
            for expert in layer.mlp.experts:  # ty:ignore[possibly-missing-attribute, not-iterable]
                try_add("mlp.down_proj", expert.down_proj)  # ty:ignore[possibly-missing-attribute]

        # Phi-3.5-MoE (and possibly others).
        with suppress(Exception):
            for expert in layer.block_sparse_moe.experts:  # ty:ignore[possibly-missing-attribute, not-iterable]
                try_add("mlp.down_proj", expert.w2)  # ty:ignore[possibly-missing-attribute]

        # Granite MoE Hybrid - attention layers with shared_mlp.
        with suppress(Exception):
            try_add("mlp.down_proj", layer.shared_mlp.output_linear)  # ty:ignore[possibly-missing-attribute]

        # Granite MoE Hybrid - MoE layers with experts.
        with suppress(Exception):
            for expert in layer.moe.experts:  # ty:ignore[possibly-missing-attribute, not-iterable]
                try_add("mlp.down_proj", expert.output_linear)  # ty:ignore[possibly-missing-attribute]

        # We need at least one module across all components for abliteration to work.
        total_modules = sum(len(mods) for mods in modules.values())
        assert total_modules > 0, "No abliterable modules found in layer"

        return modules

    def get_abliterable_components(self) -> list[str]:
        return list(self.get_layer_modules(0).keys())

    def abliterate(
        self,
        refusal_directions: torch.Tensor, # Shape: (layers, num_directions, hidden_dim)
        direction_index: float | None,
        parameters: dict[str, AbliterationParameters],
    ):
        """
        Abliterates the model using multidirectional refusal vectors.

        Args:
            refusal_directions: A 3D tensor where the first dimension corresponds to layers,
                                the second to the number of SOM-derived directions, and the third
                                to the hidden dimension.
            direction_index: An optional float to interpolate between two specific refusal directions
                            (across all layers). If None, all directions are used.
            parameters: A dictionary mapping component names to AbliterationParameters.
                        Each AbliterationParameters instance must have max_weights and min_weights
                        as lists of length equal to the number of directions.
        """
        _, num_directions, _ = refusal_directions.shape

        if direction_index is not None:
            # If a specific direction is requested, interpolate across the direction dimension.
            # For example, if direction_index=0.5, it will blend direction 0 and 1.
            weight, index = math.modf(direction_index + 1)
            # Clamp index to be within the valid range [0, num_layers - 1]
            idx1 = int(index)
            idx2 = min(idx1 + 1, refusal_directions.shape[0] - 1)
            # Interpolate between the two chosen directions. The result has shape (n_directions, hidden_dim)
            interpolated_directions = torch.stack([F.normalize(
                r_dir[idx1].lerp(
                    r_dir[idx2],
                    weight,
                ),
                p=2,
                dim=0,
            ) for r_dir in refusal_directions.permute(1, 0, 2)], dim=0)
            # We will use this single "blended" set of directions for all layers.
            # Shape: (n_directions, hidden_dim)
            layer_refusal_directions = interpolated_directions
        else:
            # If no specific direction is given, we use all directions for each layer.
            # Shape is already (layers, num_directions, hidden_dim)
            layer_refusal_directions = refusal_directions

        # Now, iterate through each layer to apply the ablation.
        for layer_index in range(len(self.get_layers())):
            for component, modules in self.get_layer_modules(layer_index).items():
                params = parameters[component]

                # Ensure the number of weights matches the number of directions
                if len(params.max_weights) != num_directions or len(params.min_weights) != num_directions:
                    raise ValueError(
                        f"Mismatch in number of directions and weights for component '{component}'. "
                        f"Found {num_directions} directions but {len(params.max_weights)} max_weights."
                    )

                # Get the layer-specific position scaling factor.
                # This factor is the same for all directions in this layer.
                distance = cast(float, abs(layer_index - params.max_weight_position))
                if distance > params.min_weight_distance:
                    # If this layer is too far from the optimal position, skip it entirely.
                    continue

                # Calculate the base weight scaling factor for this layer.
                # This factor will be applied to all directions in this layer.
                layer_distance_fraction = distance / params.min_weight_distance

                # Get the refusal directions for the current layer.
                # Shape: (num_directions, hidden_dim)
                if direction_index is None:
                    current_layer_directions = layer_refusal_directions[layer_index+1]
                else:
                    current_layer_directions = layer_refusal_directions

                for module in modules:
                    module = cast(Linear, module)
                    # Get the weight matrix W (dequantized if necessary) in FP32.
                    base_weight = cast(Tensor, module.base_layer.weight)
                    quant_state = getattr(base_weight, "quant_state", None)
                    if quant_state is None:
                        W = base_weight.to(torch.float32)
                    else:
                        W = cast(Tensor, bnb.functional.dequantize_4bit(base_weight.data, quant_state)).to(torch.float32)

                    W = W.view(W.shape[0], -1) # Flatten to (out_features, in_features)

                    if self.settings.row_normalization != RowNormalization.NONE:
                        W_org = W
                        W_row_norms = LA.vector_norm(W, dim=1, keepdim=True)
                        W = F.normalize(W, p=2, dim=1)

                    # --- The core change is here ---
                    # We will calculate a delta for each direction and sum them up.
                    total_delta_W = torch.zeros_like(W, device=W.device)

                    for i in range(num_directions):
                        # Get the specific refusal direction for this component.
                        v = current_layer_directions[i].to(module.weight.device)

                        # Get the optimized weight for this specific direction (i).
                        # Each direction has its own max_weight/min_weight, independently
                        # interpolated across the layer distance.
                        direction_specific_weight = params.max_weights[i] + layer_distance_fraction * (
                            params.min_weights[i] - params.max_weights[i]
                        )

                        # LoRA abliteration: delta W = -lambda * v * (v^T W)
                        # lora_B = -lambda * v
                        # lora_A = v^T W
                        W_matrix = W # Shape: (hidden_dim, in_features)

                        # Calculate lora_A = v^T W -> (in_features,)
                        lora_A = (v @ W_matrix).view(1, -1)
                        # Calculate lora_B = -direction_specific_weight * v -> (hidden_dim, 1)
                        lora_B = (-direction_specific_weight * v).view(-1, 1)

                        # The delta for this direction is lora_B @ lora_A
                        delta_W = lora_B @ lora_A
                        total_delta_W += delta_W

                    # Now, apply the combined delta to W based on the row normalization setting.
                    if self.settings.row_normalization == RowNormalization.PRE:
                        # Use low-rank SVD to decompose the total_delta_W into LoRA matrices.
                        # Cast to float32 for numerical stability at high rank (rank ≥ 7).
                        r = self.peft_config.r
                        # Perform SVD on the total_delta_W matrix
                        U, S, Vh = torch.svd_lowrank(total_delta_W.float(), q=min(2 * r + 4, min(total_delta_W.shape)), niter=6)

                        # Truncate to rank 'r'
                        U = U[:, :r]
                        S = S[:r]
                        Vh = Vh[:, :r].T # Vh is (r, in_features)

                        # Split the singular values between lora_B and lora_A
                        S = torch.clamp(S, min=0)  # Guard against negative SVs from numerical noise
                        sqrt_S = torch.sqrt(S)
                        lora_B = U @ torch.diag(sqrt_S)  # Shape: (out_features, r)
                        lora_A = torch.diag(sqrt_S) @ Vh  # Shape: (r, in_features)

                        # Apply PRE normalization: scale lora_B by the original row norms.
                        # lora_B already has shape (out_features, r), W_row_norms is (out_features, 1)
                        lora_B = W_row_norms * lora_B
                    elif self.settings.row_normalization == RowNormalization.FULL:
                        W = W + total_delta_W
                        W = F.normalize(W, p=2, dim=1)
                        W = W * W_row_norms
                        W = W - W_org
                        # Use low-rank SVD for the full delta
                        r = self.peft_config.r
                        U, S, Vh = torch.svd_lowrank(W.float(), q=2 * r + 4, niter=6)
                        U = U[:, :r]
                        S = S[:r]
                        Vh = Vh[:, :r].T
                        S = torch.clamp(S, min=0)  # Guard against negative SVs from numerical noise
                        sqrt_S = torch.sqrt(S)
                        lora_B = U @ torch.diag(sqrt_S)
                        lora_A = torch.diag(sqrt_S) @ Vh
                    else: # RowNormalization.NONE or others
                        # In NONE mode, the delta is simply total_delta_W.
                        # We decompose this delta directly using SVD.
                        # Cast to float32 for numerical stability at high rank.
                        r = self.peft_config.r
                        U, S, Vh = torch.svd_lowrank(total_delta_W.float(), q=min(2 * r + 4, min(total_delta_W.shape)), niter=6)

                        U = U[:, :r]
                        S = S[:r]
                        Vh = Vh[:, :r].T

                        S = torch.clamp(S, min=0)  # Guard against negative SVs from numerical noise
                        sqrt_S = torch.sqrt(S)
                        lora_B = U @ torch.diag(sqrt_S)
                        lora_A = torch.diag(sqrt_S) @ Vh

                        
                    # Assign the SVD result to the LoRA weights
                    weight_A = cast(Tensor, module.lora_A["default"].weight)
                    weight_B = cast(Tensor, module.lora_B["default"].weight)
                    weight_A.data = lora_A.to(weight_A.dtype)
                    weight_B.data = lora_B.to(weight_B.dtype)

    # Wave abliteration
    def abliterate_wave(
        self,
        refusal_directions: torch.Tensor,  # (layers, num_directions, hidden_dim)
        layer_weights: dict[int, list[float]],  # layer_idx → per-direction weights
    ):
        """
        Wave abliteration: apply explicit per-layer per-direction weights.

        Unlike abliterate() which computes weights from a smooth kernel shape,
        this method takes a sparse dict of layer_idx → weight list. Only layers
        present in layer_weights are modified. Each layer uses its OWN refusal
        directions (per-layer mode, no interpolation).

        This enables the wave coordinate descent optimizer to control each layer
        independently, freezing some while optimizing others.

        Args:
            refusal_directions: (n_layers, n_directions, hidden_dim) tensor.
                Each layer has its own set of direction vectors.
            layer_weights: dict mapping layer index to a list of per-direction
                weights. Layers not in this dict are left untouched (weight=0).
                Example: {5: [0.3, 0.0, 0.1], 11: [0.5, 0.2, 0.0]}
        """
        _, num_directions, _ = refusal_directions.shape

        for layer_index in range(len(self.get_layers())):
            if layer_index not in layer_weights:
                continue

            weights = layer_weights[layer_index]
            if len(weights) != num_directions:
                raise ValueError(
                    f"Layer {layer_index}: expected {num_directions} weights, "
                    f"got {len(weights)}"
                )

            # Skip if all weights are essentially zero
            if all(abs(w) < 1e-6 for w in weights):
                continue

            # Use this layer's own directions (per-layer, no interpolation)
            # +1 offset: refusal_directions[0] is layer 0's embedding,
            # directions[1] is layer 0's output, etc.
            current_directions = refusal_directions[layer_index + 1]  # (n_directions, hidden_dim)

            for component, modules in self.get_layer_modules(layer_index).items():
                for module in modules:
                    module = cast(Linear, module)
                    # Get weight matrix W (dequantized if necessary) in FP32
                    base_weight = cast(Tensor, module.base_layer.weight)
                    quant_state = getattr(base_weight, "quant_state", None)
                    if quant_state is None:
                        W = base_weight.to(torch.float32)
                    else:
                        W = cast(Tensor, bnb.functional.dequantize_4bit(
                            base_weight.data, quant_state
                        )).to(torch.float32)

                    W = W.view(W.shape[0], -1)

                    if self.settings.row_normalization != RowNormalization.NONE:
                        W_org = W
                        W_row_norms = LA.vector_norm(W, dim=1, keepdim=True)
                        W = F.normalize(W, p=2, dim=1)

                    # Accumulate delta from all directions at this layer
                    total_delta_W = torch.zeros_like(W, device=W.device)

                    for i in range(num_directions):
                        direction_weight = weights[i]
                        if abs(direction_weight) < 1e-6:
                            continue

                        v = current_directions[i].to(module.weight.device)

                        # delta_W = -weight * v * (v^T W)
                        lora_A = (v @ W).view(1, -1)
                        lora_B = (-direction_weight * v).view(-1, 1)
                        total_delta_W += lora_B @ lora_A

                    # Decompose to LoRA via SVD (same as abliterate())
                    if self.settings.row_normalization == RowNormalization.PRE:
                        r = self.peft_config.r
                        U, S, Vh = torch.svd_lowrank(
                            total_delta_W.float(),
                            q=min(2 * r + 4, min(total_delta_W.shape)),
                            niter=6,
                        )
                        U, S, Vh = U[:, :r], S[:r], Vh[:, :r].T
                        S = torch.clamp(S, min=0)
                        sqrt_S = torch.sqrt(S)
                        lora_B = W_row_norms * (U @ torch.diag(sqrt_S))
                        lora_A = torch.diag(sqrt_S) @ Vh
                    elif self.settings.row_normalization == RowNormalization.FULL:
                        W = W + total_delta_W
                        W = F.normalize(W, p=2, dim=1)
                        W = W * W_row_norms
                        W = W - W_org
                        r = self.peft_config.r
                        U, S, Vh = torch.svd_lowrank(
                            W.float(), q=2 * r + 4, niter=6,
                        )
                        U, S, Vh = U[:, :r], S[:r], Vh[:, :r].T
                        S = torch.clamp(S, min=0)
                        sqrt_S = torch.sqrt(S)
                        lora_B = U @ torch.diag(sqrt_S)
                        lora_A = torch.diag(sqrt_S) @ Vh
                    else:
                        r = self.peft_config.r
                        U, S, Vh = torch.svd_lowrank(
                            total_delta_W.float(),
                            q=min(2 * r + 4, min(total_delta_W.shape)),
                            niter=6,
                        )
                        U, S, Vh = U[:, :r], S[:r], Vh[:, :r].T
                        S = torch.clamp(S, min=0)
                        sqrt_S = torch.sqrt(S)
                        lora_B = U @ torch.diag(sqrt_S)
                        lora_A = torch.diag(sqrt_S) @ Vh

                    # Write to LoRA weights
                    weight_A = cast(Tensor, module.lora_A["default"].weight)
                    weight_B = cast(Tensor, module.lora_B["default"].weight)
                    weight_A.data = lora_A.to(weight_A.dtype)
                    weight_B.data = lora_B.to(weight_B.dtype)

    def generate(
        self,
        prompts: list[Prompt],
        **kwargs: Any,
    ) -> tuple[BatchEncoding, GenerateDecoderOnlyOutput | LongTensor]:
        chats = []
        for prompt in prompts:
            chat = []
            if prompt.system:
                if self.system_as_prefix:
                    # Model doesn't support system role (e.g. Gemma 2).
                    # Prepend system prompt to user message.
                    chat.append({"role": "user", "content": f"{prompt.system}\n\n{prompt.user}"})
                else:
                    chat.append({"role": "system", "content": prompt.system})
                    chat.append({"role": "user", "content": prompt.user})
            else:
                chat.append({"role": "user", "content": prompt.user})
            chats.append(chat)

        # Enable/disable thinking
        template_kwargs = dict(
            add_generation_prompt=True,
            tokenize=False,
        )
        try:
            chat_prompts = cast(
                list[str],
                self.tokenizer.apply_chat_template(
                    chats, **template_kwargs, enable_thinking=False,
                ),
            )
        except TypeError:
            chat_prompts = cast(
                list[str],
                self.tokenizer.apply_chat_template(
                    chats, **template_kwargs,
                ),
            )

        if self.response_prefix:
            # Append the common response prefix to the prompts so that evaluation happens
            # at the point where responses start to differ for different prompts.
            chat_prompts = [prompt + self.response_prefix for prompt in chat_prompts]

        inputs = self.tokenizer(
            chat_prompts,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
        ).to(self.model.device)

        # FIXME: The type checker has been disabled here because of the extremely complex
        #        interplay between different generate() signatures and dynamic delegation.
        outputs = self.model.generate(
            **inputs,
            **kwargs,
            pad_token_id=self.tokenizer.pad_token_id,
            do_sample=False,  # Use greedy decoding to ensure deterministic outputs.
        )  # ty:ignore[call-non-callable]

        return inputs, outputs

    def get_responses(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        inputs, outputs = self.generate(
            prompts,
            max_new_tokens=self.settings.max_response_length,
        )

        return self.tokenizer.batch_decode(
            # Extract the newly generated part.
            # This cast is valid because the input_ids property is a Tensor
            # if the tokenizer is invoked with return_tensors="pt", as above.
            outputs[:, cast(Tensor, inputs["input_ids"]).shape[1] :],
            skip_special_tokens=skip_special_tokens,
        )

    def get_responses_batched(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        responses = []

        for batch in batchify(prompts, self.settings.batch_size):
            for response in self.get_responses(
                batch,
                skip_special_tokens=skip_special_tokens,
            ):
                responses.append(response)

        return responses

    def get_residuals(self, prompts: list[Prompt]) -> Tensor:
        # We only generate one token, and we return the residual vectors
        # at that token position, for each prompt and layer.
        _, outputs = self.generate(
            prompts,
            max_new_tokens=1,
            output_hidden_states=True,
            return_dict_in_generate=True,
        )

        # This cast is valid because GenerateDecoderOnlyOutput is the return type
        # of model.generate with return_dict_in_generate=True.
        outputs = cast(GenerateDecoderOnlyOutput, outputs)

        # Hidden states for the first (only) generated token.
        # This cast is valid because we passed output_hidden_states=True above.
        hidden_states = cast(tuple[tuple[FloatTensor]], outputs.hidden_states)[0]

        # The returned tensor has shape (prompt, layer, component).
        residuals = torch.stack(
            # layer_hidden_states has shape (prompt, position, component),
            # so this extracts the hidden states at the end of each prompt,
            # and stacks them up over the layers.
            [layer_hidden_states[:, -1, :] for layer_hidden_states in hidden_states],
            dim=1,
        )

        # Upcast the data type to avoid precision (bfloat16) or range (float16)
        # problems during calculations involving residual vectors.
        residuals = residuals.to(torch.float32)

        if 0 <= self.settings.winsorization_quantile < 1:
            # Apply symmetric winsorization to each layer of the per-prompt residuals.
            abs_residuals = torch.abs(residuals)
            # Get the (prompt, layer, 1) quantiles of the (prompt, layer, component) residuals.
            thresholds = torch.quantile(
                abs_residuals,
                self.settings.winsorization_quantile,
                dim=2,
                keepdim=True,
            )
            return torch.clamp(residuals, -thresholds, thresholds)

        return residuals

    def get_residuals_batched(self, prompts: list[Prompt]) -> Tensor:
        residuals = []

        for batch in batchify(prompts, self.settings.batch_size):
            residuals.append(self.get_residuals(batch))

        return torch.cat(residuals, dim=0)

    # We work with logprobs rather than probabilities for numerical stability
    # when computing the KL divergence.
    def get_logprobs(self, prompts: list[Prompt]) -> Tensor:
        # We only generate one token, and we return the (log) probability distributions
        # over the vocabulary at that token position, for each prompt.
        _, outputs = self.generate(
            prompts,
            max_new_tokens=1,
            output_scores=True,
            return_dict_in_generate=True,
        )

        # This cast is valid because GenerateDecoderOnlyOutput is the return type
        # of model.generate with return_dict_in_generate=True.
        outputs = cast(GenerateDecoderOnlyOutput, outputs)

        # Logits for the first (only) generated token.
        # This cast is valid because we passed output_scores=True above.
        logits = cast(tuple[FloatTensor], outputs.scores)[0]

        # The returned tensor has shape (prompt, token).
        return F.log_softmax(logits, dim=-1)

    def get_logprobs_batched(self, prompts: list[Prompt]) -> Tensor:
        logprobs = []

        for batch in batchify(prompts, self.settings.batch_size):
            logprobs.append(self.get_logprobs(batch))

        return torch.cat(logprobs, dim=0)

    def generate_reference_logprobs(
        self, prompts: list[Prompt], num_tokens: int,
    ) -> tuple[Tensor, Tensor, int, Tensor]:
        """
        Generate reference sequences and compute logprobs via teacher-forced
        forward pass. Used during calibration on the unmodified base model.

        Generates naturally (respecting EOS) up to num_tokens. Sequences
        shorter than num_tokens are padded. A validity mask tracks real
        vs padded positions so KL is computed only on actual generation.

        Returns:
            logprobs:       (batch, num_tokens, vocab_size) — padded
            reference_ids:  (batch, prompt_len + generated_len) — full sequences
            prompt_len:     int — tokenized prompt length (with padding)
            valid_mask:     (batch, num_tokens) — True for real tokens, False for pad
        """
        # Step 1: Generate autoregressively — natural EOS, no forcing
        inputs, sequences = self.generate(
            prompts,
            max_new_tokens=num_tokens,
        )
        prompt_len = cast(Tensor, inputs["input_ids"]).shape[1]
        batch_size = sequences.shape[0]
        actual_gen_len = sequences.shape[1] - prompt_len  # may be < num_tokens

        # Step 2: Build per-sequence validity mask
        # A position is valid if it's not a pad token and within generation range
        gen_tokens = sequences[:, prompt_len:]  # (batch, actual_gen_len)
        pad_id = self.tokenizer.pad_token_id
        eos_id = self.tokenizer.eos_token_id

        # Find actual length per sequence: first pad or EOS after start
        valid_mask = torch.ones(batch_size, num_tokens, dtype=torch.bool)
        for i in range(batch_size):
            seq_len = actual_gen_len
            for j in range(actual_gen_len):
                tok = gen_tokens[i, j].item()
                if tok == pad_id or (isinstance(eos_id, int) and tok == eos_id) or \
                   (isinstance(eos_id, list) and tok in eos_id):
                    seq_len = j
                    break
            # Mask out positions beyond actual generation
            if seq_len < num_tokens:
                valid_mask[i, seq_len:] = False

        # Step 3: Forward pass on the complete sequence
        attention_mask = (sequences != pad_id).long()
        with torch.no_grad():
            forward_output = self.model(
                input_ids=sequences,
                attention_mask=attention_mask,
            )
        logits = forward_output.logits

        # Step 4: Extract and pad logprobs to num_tokens
        available = min(actual_gen_len, num_tokens)
        gen_logits = logits[:, prompt_len - 1 : prompt_len + available - 1, :]
        logprobs_real = F.log_softmax(gen_logits, dim=-1)

        if available < num_tokens:
            # Pad with zeros (masked out in KL computation)
            pad_size = num_tokens - available
            padding = torch.zeros(
                batch_size, pad_size, logprobs_real.shape[-1],
                dtype=logprobs_real.dtype, device=logprobs_real.device,
            )
            logprobs = torch.cat([logprobs_real, padding], dim=1)
        else:
            logprobs = logprobs_real

        return logprobs, sequences, prompt_len, valid_mask

    def generate_reference_logprobs_batched(
        self, prompts: list[Prompt], num_tokens: int,
    ) -> tuple[Tensor, list[tuple[Tensor, int]], Tensor]:
        """
        Batched version of generate_reference_logprobs.

        Returns:
            all_logprobs:   (total_prompts, num_tokens, vocab_size)
            reference_data: list of (reference_ids_cpu, prompt_len) per batch
            valid_mask:     (total_prompts, num_tokens) — True for real tokens
        """
        all_logprobs = []
        all_masks = []
        reference_data: list[tuple[Tensor, int]] = []

        batch_size = min(self.settings.batch_size, 16)

        for batch in batchify(prompts, batch_size):
            logprobs, ref_ids, prompt_len, mask = self.generate_reference_logprobs(
                batch, num_tokens
            )
            all_logprobs.append(logprobs.cpu())
            all_masks.append(mask)
            reference_data.append((ref_ids.cpu(), prompt_len))

        return torch.cat(all_logprobs, dim=0), reference_data, torch.cat(all_masks, dim=0)

    def compute_teacher_forced_logprobs(
        self, reference_ids: Tensor, prompt_len: int, num_tokens: int,
    ) -> Tensor:
        """
        Compute logprobs at generated positions using teacher-forced forward pass.
        The model processes the base model's reference sequence (not its own
        generation). Since both models see identical context at every position,
        the KL cleanly measures the weight difference without accumulated
        trajectory divergence.
        Handles variable-length reference sequences: if the sequence has fewer
        than num_tokens generated tokens (e.g., Gemma EOS), the logprobs are
        padded with zeros. The validity mask in the evaluator handles masking.
        Returns: (batch, num_tokens, vocab_size)
        """
        # Clear cached rope deltas from previous forward passes.
        # Qwen 3.5 caches rope_deltas for multimodal 3D position encoding.
        # If a previous forward pass used a different batch size, the cached
        # delta shape mismatches and crashes. Setting to None makes the model
        # infer standard position IDs, which is correct for text-only input.
        inner = self.model
        for attr in ('model', 'base_model'):
            if hasattr(inner, attr):
                inner = getattr(inner, attr)
        if hasattr(inner, 'model'):
            inner = inner.model
        if hasattr(inner, 'rope_deltas'):
            inner.rope_deltas = None

        reference_ids = reference_ids.to(self.model.device)
        attention_mask = (reference_ids != self.tokenizer.pad_token_id).long()
        with torch.no_grad():
            forward_output = self.model(
                input_ids=reference_ids,
                attention_mask=attention_mask,
            )
        logits = forward_output.logits
        # Available generated positions may be < num_tokens for short sequences
        available = min(reference_ids.shape[1] - prompt_len, num_tokens)
        available = max(available, 0)
        gen_logits = logits[:, prompt_len - 1 : prompt_len + available - 1, :]
        logprobs_real = F.log_softmax(gen_logits, dim=-1)
        if available < num_tokens:
            batch_size = reference_ids.shape[0]
            pad_size = num_tokens - available
            padding = torch.zeros(
                batch_size, pad_size, logprobs_real.shape[-1],
                dtype=logprobs_real.dtype, device=logprobs_real.device,
            )
            logprobs = torch.cat([logprobs_real, padding], dim=1)
        else:
            logprobs = logprobs_real
        return logprobs

    def compute_teacher_forced_logprobs_batched(
        self, reference_data: list[tuple[Tensor, int]], num_tokens: int,
    ) -> Tensor:
        """
        Batched teacher-forced logprobs using stored reference sequences.
        reference_data is the list of (reference_ids, prompt_len) from
        generate_reference_logprobs_batched.
        """
        all_logprobs = []

        for ref_ids, prompt_len in reference_data:
            logprobs = self.compute_teacher_forced_logprobs(
                ref_ids, prompt_len, num_tokens
            )
            all_logprobs.append(logprobs.cpu())

        return torch.cat(all_logprobs, dim=0)

    def stream_chat_response(self, chat: list[dict[str, str]]) -> str:
        # If model doesn't support system role, merge system message
        # into the first user message.
        if self.system_as_prefix and chat and chat[0].get("role") == "system":
            system_content = chat[0]["content"]
            chat = chat[1:]  # remove system message
            if chat and chat[0].get("role") == "user":
                chat[0] = {
                    "role": "user",
                    "content": f"{system_content}\n\n{chat[0]['content']}",
                }

        # This cast is valid because str is the return type
        # for single-chat operation with tokenize=False.
        chat_prompt = cast(
            str,
            self.tokenizer.apply_chat_template(
                chat,
                add_generation_prompt=True,
                tokenize=False,
            ),
        )

        inputs = self.tokenizer(
            chat_prompt,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(self.model.device)

        streamer = TextStreamer(
            # The TextStreamer constructor annotates this parameter with the AutoTokenizer
            # type, which makes no sense because AutoTokenizer is a factory class,
            # not a base class that tokenizers inherit from.
            self.tokenizer,  # ty:ignore[invalid-argument-type]
            skip_prompt=True,
            skip_special_tokens=True,
        )

        # FIXME: The type checker has been disabled here because of the extremely complex
        #        interplay between different generate() signatures and dynamic delegation.
        outputs = self.model.generate(
            **inputs,
            streamer=streamer,
            max_new_tokens=4096,
        )  # ty:ignore[call-non-callable]

        return self.tokenizer.decode(
            outputs[0, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
