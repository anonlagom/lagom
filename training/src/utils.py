import logging
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers import AutoModelForSeq2SeqLM  # Add this import
from peft import LoraConfig, get_peft_model

def setup_logging(log_file="logs/training.log", level=logging.INFO):
    """Sets up logging to file and console."""
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    logging.info("Logging configured.")

def load_translation_model(model_name: str, quantization: bool = True, token: str = None):
    """
    Loads a sequence-to-sequence translation model.
    
    Args:
        model_name (str): The Hugging Face model identifier.
        quantization (bool): Whether to use 4-bit quantization for memory efficiency.
        token (str): HuggingFace access token for private/gated models.
        
    Returns:
        model, tokenizer: The loaded translation model and tokenizer.
        
    Raises:
        RuntimeError: If the model cannot be loaded due to security restrictions.
    """
    try:
        if quantization:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            # For quantized models, we must NOT pass device_map as it conflicts with quantization
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                torch_dtype=torch.float16,
                trust_remote_code=True,
                token=token,
                use_safetensors=True,
            )
        else:
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
                token=token,
                use_safetensors=True,
            )
        
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, token=token)
        
        logging.info(f"Loaded translation model: {model_name}")
        return model, tokenizer
        
    except (ValueError, NotImplementedError) as e:
        if "torch.load" in str(e) and "CVE-2025-32434" in str(e):
            logging.error(f"Failed to load {model_name} due to PyTorch security restrictions")
            logging.error("The model may not support safetensors format or requires PyTorch >= 2.6")
            logging.error("Back-translation functionality will be disabled")
            raise RuntimeError(f"Cannot load translation model {model_name}: PyTorch security restriction. "
                             f"Model may not support safetensors format.") from e
        elif "Cannot copy out of meta tensor" in str(e):
            logging.error(f"Failed to load {model_name} due to device mapping conflict with quantization")
            logging.error("The model cannot be loaded with current quantization settings")
            logging.error("Back-translation functionality will be disabled")
            raise RuntimeError(f"Cannot load translation model {model_name}: Device mapping conflict with quantization.") from e
        else:
            raise

def load_model(
    model_name: str,
    quantization: bool = False,
    use_lora: bool = False,
    lora_config_dict: dict = None,
    token: str = None,
    quantization_config: dict | None = None,
    device_index: int | None = None,
):
    """
    Loads a Hugging Face model with optional quantization and LoRA configuration.

    Args:
        model_name (str): The Hugging Face model identifier.
        quantization (bool): Whether to use 4-bit quantization.
        use_lora (bool): Whether to apply LoRA configuration.
        lora_config_dict (dict): Dictionary containing LoRA parameters.
        token (str): HuggingFace access token for private/gated models.

    Returns:
        model, tokenizer: The loaded model and tokenizer.
    """
    if quantization or (quantization_config and (quantization_config.get("load_in_4bit") or quantization_config.get("load_in_8bit"))):
        # Support both 4-bit and 8-bit via BitsAndBytesConfig
        if quantization_config and quantization_config.get("load_in_8bit"):
            bnb_config = BitsAndBytesConfig(
                load_in_8bit=True,
            )
        else:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
        # Prefer assigning quantized model to a specific GPU if requested
        if device_index is not None and torch.cuda.is_available():
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    quantization_config=bnb_config,
                    torch_dtype=torch.float16,
                    trust_remote_code=True,
                    token=token,
                    use_safetensors=True,
                    device_map={"": device_index},
                )
            except Exception:
                # Fallback without device_map if unsupported
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    quantization_config=bnb_config,
                    torch_dtype=torch.float16,
                    trust_remote_code=True,
                    token=token,
                    use_safetensors=True,
                )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                torch_dtype=torch.float16,
                trust_remote_code=True,
                token=token,
                use_safetensors=True,
            )
    else:
        # For non-quantized models, we can use device_map to spread across GPUs or pin to a single GPU.
        if device_index is not None and torch.cuda.is_available():
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map={"": device_index},
                trust_remote_code=True,
                token=token,
                use_safetensors=True,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
                token=token,
                use_safetensors=True,
            )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, token=token)
    tokenizer.pad_token = tokenizer.eos_token

    if use_lora and lora_config_dict:
        lora_config = LoraConfig(**lora_config_dict)
        model = get_peft_model(model, lora_config)
        logging.info(f"Applied LoRA to model {model_name}")
        model.print_trainable_parameters()

    logging.info(f"Loaded model: {model_name}")
    return model, tokenizer 