#!/usr/bin/env python3
"""
Qwen2.5 sanity rollout: cold-load generation + NaN sniff test.

- Loads Qwen/Qwen2.5-1.5B-Instruct with bf16 on GPU
- Uses the official chat template for two prompts (DE->EN translation, QA)
- Ensures pad/eos tokens are set
- Asserts logits are finite to catch kernel/dtype/mask issues early
- Prints short generations to stdout for quick visual inspection
"""

import argparse
import os
import sys
import warnings

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen sanity rollout")
    parser.add_argument(
        "--model-id",
        type=str,
        default=os.environ.get("QWEN_SANITY_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
        help="Model ID to load",
    )
    parser.add_argument(
        "--attn-impl",
        type=str,
        default=os.environ.get("QWEN_SANITY_ATTN", "flash_attention_2"),
        choices=["flash_attention_2", "eager"],
        help="Attention implementation",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.7, help="Sampling temperature"
    )
    parser.add_argument(
        "--top-p", type=float, default=0.9, help="Top-p nucleus sampling"
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=128, help="Max new tokens to generate"
    )
    parser.add_argument(
        "--eager-fallback",
        action="store_true",
        help="If FA2 load fails, retry with eager attention",
    )
    return parser.parse_args()


def print_env_info(model_id: str, attn_impl: str) -> None:
    print("==================================================")
    print("Qwen Sanity Rollout - Environment")
    print("==================================================")
    print(f"Model: {model_id}")
    print(f"Transformers: {__import__('transformers').__version__}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device count: {torch.cuda.device_count()}")
        try:
            print(f"GPU 0: {torch.cuda.get_device_name(0)}")
        except Exception:
            pass
    print(f"Requested attention impl: {attn_impl}")
    print("==================================================")


def load_model_and_tokenizer(model_id: str, attn_impl: str, eager_fallback: bool):
    hf_token = os.environ.get("HF_TOKEN")

    # Prefer bf16 for stability on A100/H100
    load_kwargs = dict(
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    # Try passing attn_implementation if supported by this Transformers build
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            attn_implementation=attn_impl,
            token=hf_token,
            **load_kwargs,
        )
    except TypeError:
        # Older Transformers without attn_implementation kwarg
        warnings.warn("attn_implementation not supported; loading without it.")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            token=hf_token,
            **load_kwargs,
        )
    except Exception as e:
        if eager_fallback and attn_impl != "eager":
            warnings.warn(
                f"Failed to load with attn='{attn_impl}' due to: {e}. Falling back to eager."
            )
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    attn_implementation="eager",
                    token=hf_token,
                    **load_kwargs,
                )
            except Exception as e2:
                print(f"Eager fallback also failed: {e2}")
                raise
        else:
            raise

    # Tokenizer
    try:
        tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, token=hf_token, trust_remote_code=True)
    except TypeError:
        tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, token=hf_token)

    # Safety: define pad_token_id
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    return model, tok


def assert_finite_logits(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> None:
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
    if not torch.isfinite(logits).all():
        raise RuntimeError("NaNs/Infs detected in logits during sanity check")


def apply_chat(tok: AutoTokenizer, messages: list, device: torch.device) -> dict:
    inputs = tok.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    return {
        "input_ids": inputs.to(device),
        "attention_mask": torch.ones_like(inputs, dtype=torch.long, device=device),
    }


def generate_once(model, tok, inputs: dict, max_new_tokens: int, temperature: float, top_p: float) -> str:
    model.eval()
    with torch.no_grad():
        out = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
    return tok.decode(out[0], skip_special_tokens=True)


def main() -> int:
    args = parse_args()
    print_env_info(args.model_id, args.attn_impl)

    model, tok = load_model_and_tokenizer(
        model_id=args.model_id, attn_impl=args.attn_impl, eager_fallback=args.eager_fallback
    )

    device = next(model.parameters()).device
    print(f"Model loaded on device: {device}")

    # Prompts
    translation_messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Übersetze ins Englische: \"Die Forschung in Schweden ist exzellent.\""},
    ]
    qa_messages = [
        {"role": "system", "content": "You are a knowledgeable assistant."},
        {"role": "user", "content": "Wer war der Bundeskanzler von Deutschland im Jahr 2015? Antworte knapp."},
    ]

    for tag, messages in [("Translation", translation_messages), ("QA", qa_messages)]:
        print("--------------------------------------------------")
        print(f"Task: {tag}")
        inputs = apply_chat(tok, messages, device)

        # NaN/Inf sniff test on logits
        try:
            assert_finite_logits(model, inputs["input_ids"], inputs["attention_mask"])
            print("Logits check: OK (finite)")
        except Exception as e:
            print(f"Logits check: FAILED -> {e}")
            return 2

        # Generate once with conservative sampling
        text = generate_once(
            model,
            tok,
            inputs,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        print("Output:")
        print(text)

    print("==================================================")
    print("Sanity rollout completed.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"Fatal error: {exc}")
        raise


