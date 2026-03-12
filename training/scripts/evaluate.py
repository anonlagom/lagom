import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import logging

def evaluate_model(model_path, lora_path=None):
    """
    Loads a trained model and generates a sample translation.
    """
    logging.info(f"Loading model from {model_path}")
    
    base_model = AutoModelForCausalLM.from_pretrained(model_path)
    if lora_path:
        model = PeftModel.from_pretrained(base_model, lora_path)
    else:
        model = base_model
        
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model.eval()
    
    # --- Example Icelandic sentence for translation ---
    prompt_text = "Þýddu yfir á færeysku: Hvernig er veðrið í dag?"
    inputs = tokenizer(prompt_text, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=50)
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print("--- Evaluation ---")
    print(f"Prompt: {prompt_text}")
    print(f"Generated Text: {generated_text}")
    print("------------------")

if __name__ == "__main__":
    # NOTE: Replace with the actual path to your trained model
    final_model_path = "./model_output/rl/final" 
    # If you used LoRA, the base model is the original one, and you load the adapter
    # evaluate_model(model_path="mistralai/Mistral-7B-v0.1", lora_path=final_model_path)
    
    # If you saved the merged model, you can load it directly
    try:
        evaluate_model(model_path=final_model_path)
    except Exception as e:
        print(f"Could not load the final model. Make sure to train it first.")
        print(f"If you used LoRA, you might need to merge the weights first or load the adapter separately.")
        print(f"Error: {e}")
