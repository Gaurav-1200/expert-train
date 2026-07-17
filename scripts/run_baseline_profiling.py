import os
import torch
import pandas as pd
from typing import Dict, Any, List, Tuple
from transformers import AutoProcessor, AutoModelForCausalLM
from data_loaders.textvqa_loader import TextVQALoader
from utils.profiler import Profiler
from utils.config import load_config

def load_config_params(config_path: str = "config.json") -> Tuple[str, int]:
    """
    Loads configuration and returns model parameters.
    
    Args:
        config_path: Path to the JSON configuration file.
        
    Returns:
        A tuple of (model_id, subset_size).
    """
    config = load_config(config_path)
    model_id = config.get("model", {}).get("model_id")
    subset_size = config.get("data", {}).get("textvqa_subset_size")
    return model_id, subset_size

def load_model_and_processor(model_id: str) -> Tuple[AutoModelForCausalLM, AutoProcessor]:
    """
    Initializes and loads the model and processor for causal LM task.
    
    Args:
        model_id: The Hugging Face model identifier.
        
    Returns:
        A tuple of (model, processor).
    """
    print(f"Loading processor and model: {model_id}")
    try:
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="flash_attention_2",
            trust_remote_code=True
        )
        model.eval()
        return model, processor
    except Exception as e:
        print(f"Error loading model {model_id}: {e}")
        print("Note: Ensure the model is available on Hugging Face and you have access.")
        raise e

def load_dataset_subset(subset_size: int) -> List[Tuple[Any, str, str]]:
    """
    Loads TextVQA dataset subset using TextVQALoader.
    
    Args:
        subset_size: Number of images/samples to load.
        
    Returns:
        A list of tuples containing (image, question, ground_truth).
    """
    print(f"Loading TextVQA dataset subset (size: {subset_size})...")
    data_loader = TextVQALoader(split="validation")
    return list(data_loader.get_subset(n=subset_size))

def extract_visual_token_count(inputs: Dict[str, Any]) -> int:
    """
    Extracts the number of uncompressed visual tokens (N) from the processed inputs.
    
    For the Qwen VL architectures:
    `image_grid_thw` contains token dimensions [T, H, W] for each image.
    T: temporal dimension (typically 1 for static images).
    H: height in grid units.
    W: width in grid units.
    N (total uncompressed visual tokens) is calculated as the sum of T * H * W across all images.
    
    Args:
        inputs: Dictionary of tokenized and processed model inputs.
        
    Returns:
        The total count of visual tokens N.
    """
    if "image_grid_thw" in inputs:
        # Sum the product of T*H*W for all images in the batch to get total visual tokens.
        # Shape of image_grid_thw: [num_images, 3], with dimensions (T, H, W)
        grid_thw = inputs["image_grid_thw"]
        return int(torch.prod(grid_thw, dim=1).sum().item())
    
    # Fallback if image_grid_thw is not available
    print("Warning: image_grid_thw not found in inputs. Attempting to estimate N.")
    if "pixel_values" in inputs:
        # In some models, pixel_values shape can give a hint, or we just set it to -1
        return inputs["pixel_values"].shape[0]
    
    return -1

def profile_sample(
    model: AutoModelForCausalLM,
    processor: AutoProcessor,
    sample: Tuple[Any, str, str],
    profiler: Profiler,
    sample_index: int
) -> Dict[str, Any]:
    """
    Preprocesses inputs, defines the forward pass, and profiles it.
    
    Args:
        model: Loaded VLM model.
        processor: Processor for formatting images and text inputs.
        sample: A tuple of (image, question, ground_truth).
        profiler: Profiler instance.
        sample_index: Integer index of the current sample.
        
    Returns:
        A dictionary containing profiling metrics for this sample.
    """
    image, question, _ = sample
    
    # Format the message in the structure expected by the Qwen VLM template
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question}
            ]
        }
    ]
    
    # Process inputs and move them to the CUDA device
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text],
        images=[image],
        padding=True,
        return_tensors="pt"
    ).to("cuda")
    
    # Extract total number of uncompressed visual tokens N
    N = extract_visual_token_count(inputs)
    
    # Define a closure for the forward/generation pass
    # For prefill latency, max_new_tokens=1 is sufficient to measure time to first token
    def forward_pass():
        return model.generate(**inputs, max_new_tokens=1)
        
    # Profile the forward pass
    prof_results = profiler.profile_forward(forward_pass)
    
    # Log results
    metrics = {
        "image_index": sample_index,
        "num_visual_tokens_N": N,
        "peak_memory_gb": prof_results["peak_memory_gb"],
        "prefill_latency_ms": prof_results["prefill_latency_ms"]
    }
    
    return metrics

def save_metrics(metrics: List[Dict[str, Any]], output_dir: str = "Output", filename: str = "baseline_metrics.csv"):
    """
    Saves the list of collected metrics to a CSV file.
    
    Args:
        metrics: List of metrics dictionaries.
        output_dir: Path to directory where results should be written.
        filename: Name of the output CSV file.
    """
    if not metrics:
        print("No metrics collected. Check for errors during processing.")
        return
        
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, filename)
    
    df = pd.DataFrame(metrics)
    df.to_csv(output_path, index=False)
    print(f"Profiling complete. Metrics saved to {output_path}")

def main():
    print("Initializing Phase 1 Baseline Profiling...")
    
    # Load config parameters
    model_id, subset_size = load_config_params("config.json")
    
    # Initialize processor and model
    try:
        model, processor = load_model_and_processor(model_id)
    except Exception:
        # Diagnostic message already printed in load_model_and_processor
        return
        
    # Initialize data loader and subset
    try:
        subset = load_dataset_subset(subset_size)
    except Exception as e:
        print(f"Error loading dataset subset: {e}")
        return
        
    # Initialize profiler (reads warmup_iters from config.json automatically)
    profiler = Profiler()
    
    metrics = []
    print("Starting execution loop...")
    
    for i, sample in enumerate(subset):
        try:
            with torch.no_grad():
                sample_metrics = profile_sample(model, processor, sample, profiler, i)
            metrics.append(sample_metrics)
            
            # Print feedback for user
            N = sample_metrics["num_visual_tokens_N"]
            mem = sample_metrics["peak_memory_gb"]
            latency = sample_metrics["prefill_latency_ms"]
            print(f"Processed image {i+1}/{len(subset)} | N={N} | Mem={mem:.2f}GB | Latency={latency:.2f}ms")
            
        except Exception as e:
            print(f"Error processing image {i}: {e}")
            # Try to continue with the next image even if one fails
            continue
            
    # Save the collected metrics
    save_metrics(metrics)

if __name__ == "__main__":
    main()
