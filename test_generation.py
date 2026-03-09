#!/usr/bin/env python3
"""
Test generation script for Qwen model.
Extracts a test prompt from training data and compares base vs fine-tuned model.
Usage: uv run test_generation.py [--base-only]
"""

import os
import sys
import json
import argparse
from datetime import datetime
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import pyarrow.parquet as pq

# Configuration
BASE_MODEL_PATH = "../qwen_model"
CHECKPOINT_PATH = "qwen_checkpoint"
RESULTS_FILE = "test_results.json"
DATA_DIR = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch", "data")

def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        return "cuda"
    # MPS has compatibility issues with Qwen architecture, use CPU
    return "cpu"

def extract_test_from_training_data():
    """Extract a test prompt from the training data."""
    # Find parquet files
    if not os.path.exists(DATA_DIR):
        print(f"Error: Data directory not found at {DATA_DIR}")
        print("Please run: uv run prepare.py")
        return None
    
    parquet_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.parquet')]
    if not parquet_files:
        print(f"Error: No parquet files found in {DATA_DIR}")
        return None
    
    # Read first few documents from first shard
    first_shard = os.path.join(DATA_DIR, sorted(parquet_files)[0])
    print(f"Reading training data from: {first_shard}")
    
    try:
        pf = pq.ParquetFile(first_shard)
        # Read first row group
        table = pf.read_row_group(0)
        texts = table.column('text').to_pylist()
        
        if not texts:
            print("Error: No text found in training data")
            return None
        
        # Use the first document as our test
        # Take first 200 characters as prompt, rest as expected continuation
        first_doc = texts[0].strip()
        
        # Find a good breaking point (end of sentence)
        prompt_length = min(200, len(first_doc) // 3)
        prompt = first_doc[:prompt_length]
        
        # Find last period to end at sentence boundary
        last_period = prompt.rfind('.')
        if last_period > 50:  # Ensure we have at least 50 chars
            prompt = prompt[:last_period + 1]
        
        expected_continuation = first_doc[len(prompt):len(prompt) + 300].strip()
        
        test = {
            "name": "training_data_continuation",
            "prompt": prompt,
            "expected_continuation": expected_continuation,
            "source": first_shard
        }
        
        return test
        
    except Exception as e:
        print(f"Error reading training data: {e}")
        return None

def load_model(model_path, device):
    """Load model and tokenizer from path."""
    print(f"Loading model from: {model_path}")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    # Load with appropriate settings for Mac
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.float32
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = model.to(device)
    model.eval()
    
    return model, tokenizer

def generate_response(model, tokenizer, device, prompt, max_tokens=300):
    """Generate response from model."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Extract only the generated part
    if full_text.startswith(prompt):
        response = full_text[len(prompt):].strip()
    else:
        response = full_text.strip()
    
    return response

def calculate_perplexity(model, tokenizer, device, text):
    """Calculate perplexity of text under model."""
    encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    input_ids = encodings.input_ids.to(device)
    
    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
        loss = outputs.loss
    
    perplexity = torch.exp(loss).item()
    return perplexity

def calculate_similarity(text1, text2):
    """Calculate simple word overlap similarity between two texts."""
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    
    if not words1 or not words2:
        return 0.0
    
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    
    return len(intersection) / len(union)

def run_test(model, tokenizer, device, model_name, test):
    """Run single test on a model."""
    results = {
        "model": model_name,
        "timestamp": datetime.now().isoformat(),
        "device": device,
        "test": test,
        "result": {}
    }
    
    print(f"\n{'='*60}")
    print(f"Testing: {model_name}")
    print(f"{'='*60}\n")
    
    prompt = test["prompt"]
    expected = test.get("expected_continuation", "")
    
    print(f"Prompt ({len(prompt)} chars):")
    print(f"  {prompt[:150]}...")
    print()
    
    # Generate response
    print("Generating response...")
    response = generate_response(model, tokenizer, device, prompt)
    
    # Calculate perplexity on prompt
    perplexity = calculate_perplexity(model, tokenizer, device, prompt)
    
    # Calculate similarity to expected continuation
    similarity = calculate_similarity(response, expected) if expected else None
    
    # Store results
    results["result"] = {
        "prompt": prompt,
        "response": response,
        "expected_continuation": expected,
        "perplexity": perplexity,
        "response_length": len(response.split()),
        "similarity_to_expected": similarity
    }
    
    print(f"Generated Response ({len(response)} chars):")
    print(f"  {response[:200]}...")
    print()
    print(f"Perplexity: {perplexity:.2f}")
    if similarity is not None:
        print(f"Similarity to expected: {similarity:.2%}")
    
    return results

def compare_results(base_results, tuned_results):
    """Compare base vs fine-tuned results."""
    print(f"\n{'='*60}")
    print("COMPARISON: Base vs Fine-tuned")
    print(f"{'='*60}\n")
    
    base = base_results["result"]
    tuned = tuned_results["result"]
    
    # Calculate perplexity improvement
    ppl_diff = base["perplexity"] - tuned["perplexity"]
    ppl_improvement = (ppl_diff / base["perplexity"]) * 100 if base["perplexity"] > 0 else 0
    
    # Compare similarities
    base_sim = base.get("similarity_to_expected")
    tuned_sim = tuned.get("similarity_to_expected")
    sim_change = None
    if base_sim is not None and tuned_sim is not None:
        sim_change = tuned_sim - base_sim
    
    comparison = {
        "timestamp": datetime.now().isoformat(),
        "perplexity_base": base["perplexity"],
        "perplexity_tuned": tuned["perplexity"],
        "perplexity_improvement_pct": ppl_improvement,
        "similarity_base": base_sim,
        "similarity_tuned": tuned_sim,
        "similarity_change": sim_change,
        "response_length_base": base["response_length"],
        "response_length_tuned": tuned["response_length"]
    }
    
    print(f"Perplexity: {base['perplexity']:.2f} → {tuned['perplexity']:.2f} ({ppl_improvement:+.1f}%)")
    print(f"Response length: {base['response_length']} → {tuned['response_length']} words")
    
    if sim_change is not None:
        direction = "↑" if sim_change > 0 else "↓" if sim_change < 0 else "="
        print(f"Similarity to training data: {base_sim:.2%} → {tuned_sim:.2%} ({direction} {abs(sim_change):.2%})")
    
    # Determine if training improved the model
    improved = ppl_improvement > 5  # 5% perplexity reduction threshold
    
    print(f"\n{'='*60}")
    if improved:
        print("✓ Training appears to have improved the model")
    else:
        print("✗ Training improvement is unclear (may need more training or different data)")
    print(f"{'='*60}")
    
    return comparison

def save_results(results, filename):
    """Save results to JSON file."""
    with open(filename, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {filename}")

def main():
    parser = argparse.ArgumentParser(description="Test Qwen model on training data")
    parser.add_argument("--base-only", action="store_true", help="Only test base model")
    parser.add_argument("--checkpoint-only", action="store_true", help="Only test checkpoint")
    args = parser.parse_args()
    
    device = get_device()
    print(f"Using device: {device}")
    
    # Extract test from training data
    print("\nExtracting test prompt from training data...")
    test = extract_test_from_training_data()
    if test is None:
        print("Failed to extract test from training data")
        return 1
    
    print(f"Test source: {test['source']}")
    
    all_results = {
        "test_definition": test,
        "base": None,
        "tuned": None,
        "comparison": None
    }
    
    # Test base model
    if not args.checkpoint_only:
        try:
            base_model, base_tokenizer = load_model(BASE_MODEL_PATH, device)
            base_results = run_test(base_model, base_tokenizer, device, "Qwen3.5-0.8B (Base)", test)
            all_results["base"] = base_results
            
            # Save base results
            save_results(base_results, "test_results_base.json")
            
            # Clean up
            del base_model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
                
        except FileNotFoundError as e:
            print(f"Error: {e}")
            print("Please ensure base model exists at ../qwen_model")
            return 1
    
    # Test fine-tuned checkpoint
    if not args.base_only:
        if not os.path.exists(CHECKPOINT_PATH):
            print(f"\nCheckpoint not found at {CHECKPOINT_PATH}")
            print("Please run training first: uv run train_qwen.py")
            return 1
        
        tuned_model, tuned_tokenizer = load_model(CHECKPOINT_PATH, device)
        tuned_results = run_test(tuned_model, tuned_tokenizer, device, "Qwen3.5-0.8B (Fine-tuned)", test)
        all_results["tuned"] = tuned_results
        
        # Save tuned results
        save_results(tuned_results, "test_results_tuned.json")
    
    # Compare results
    if all_results["base"] and all_results["tuned"]:
        comparison = compare_results(all_results["base"], all_results["tuned"])
        all_results["comparison"] = comparison
        save_results(comparison, "test_comparison.json")
    
    # Save all results
    save_results(all_results, RESULTS_FILE)
    
    print(f"\n{'='*60}")
    print("Testing complete!")
    print(f"{'='*60}")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
