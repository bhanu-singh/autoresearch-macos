# Testing Guide for Qwen Fine-Tuning

This document describes how to validate that fine-tuning the Qwen3.5-0.8B model adds new knowledge from the training data.

## Overview

The testing process compares the base model against the fine-tuned model using a test prompt extracted directly from the training data. This ensures the test is relevant to what the model was trained on.

## Test Methodology

### How the Test Works

1. **Extract Test from Training Data**: The script reads the first document from the ClimbMix training data (`~/.cache/autoresearch/data/`)
2. **Create Prompt**: Takes the first ~200 characters as the prompt
3. **Expected Continuation**: Uses the next ~300 characters as the expected continuation
4. **Generate & Compare**: Both models generate text from the same prompt
5. **Calculate Metrics**:
   - **Perplexity**: How well the model understands the text (lower is better)
   - **Similarity**: Word overlap between generated and expected text (higher is better)

### Test Prompt Example

From the base model run:
```
Prompt: "Protect your business and employee's during flu seaon

Starting in 2005, the Center for Disease Control (CDC) established the National Influenza Vacci..."
```

This prompt is extracted from the actual training data, making it a realistic test of whether the model learned from the dataset.

## Running Tests

### Step 1: Test Base Model (Before Training)

```bash
cd /Users/bhanusingh/Documents/rnd/autoresearch/mac
uv run test_generation.py --base-only
```

**Expected Output:**
```
Using device: cpu
Extracting test prompt from training data...
Reading training data from: /Users/bhanusingh/.cache/autoresearch/data/shard_00000.parquet
Test source: /Users/bhanusingh/.cache/autoresearch/data/shard_00000.parquet
Loading model from: ../qwen_model
...

============================================================
Testing: Qwen3.5-0.8B (Base)
============================================================

Prompt (200 chars):
  Protect your business and employee's during flu seaon

Starting in 2005, the Center for Disease Control (CDC) established the National Influenza Vacci...

Generating response...
Generated Response (1378 chars):
  ous influenza vaccine. In 2005, it was first recognized as a national effort to promote flu vaccine use...

Perplexity: 43.76
Similarity to expected: 8.11%

Results saved to: test_results_base.json
```

**What to Note:**
- Perplexity value (e.g., 43.76)
- Similarity percentage (e.g., 8.11%)
- Response style and content

### Step 2: Train the Model

```bash
uv run train_qwen.py
```

Training will:
- Run for 5 minutes
- Fine-tune on ClimbMix data
- Save checkpoint to `qwen_checkpoint/`
- Output validation BPB metric

### Step 3: Compare Base vs Fine-Tuned

```bash
uv run test_generation.py
```

This will:
1. Load the saved base model results
2. Test the fine-tuned checkpoint
3. Compare metrics
4. Generate comparison report

**Expected Output:**
```
============================================================
COMPARISON: Base vs Fine-tuned
============================================================

Perplexity: 43.76 → 25.12 (+42.6%)
Response length: 45 → 52 words
Similarity to training data: 8.11% → 28.45% (↑ 20.34%)

============================================================
✓ Training appears to have improved the model
============================================================
```

## Interpreting Results

### Perplexity

| Value | Interpretation |
|-------|----------------|
| < 20 | Excellent - model understands text very well |
| 20-40 | Good - reasonable understanding |
| 40-60 | Moderate - some confusion |
| > 60 | Poor - model struggles with text |

**Goal**: Reduce perplexity by at least 5-10% after training.

### Similarity to Expected

| Value | Interpretation |
|-------|----------------|
| > 30% | Strong alignment with training data style |
| 15-30% | Moderate alignment |
| < 15% | Weak alignment - may need more training |

**Goal**: Increase similarity significantly (e.g., 8% → 25%).

### Success Indicators

Training is successful if:
- ✅ Perplexity decreases by > 5%
- ✅ Similarity increases by > 10%
- ✅ Generated text matches training data style
- ✅ Model produces coherent, relevant continuations

### Red Flags

Training may have failed if:
- ❌ Perplexity increases (model got worse)
- ❌ Similarity stays the same or decreases
- ❌ Generated text is gibberish or unrelated
- ❌ Model repeats the same phrases

## Output Files

After running tests, these files are created:

| File | Contains |
|------|----------|
| `test_results_base.json` | Base model test results |
| `test_results_tuned.json` | Fine-tuned model results |
| `test_comparison.json` | Side-by-side comparison |
| `test_results.json` | Combined all results |

### Example Results File Structure

```json
{
  "test_definition": {
    "name": "training_data_continuation",
    "prompt": "Protect your business and employee's during flu seaon...",
    "expected_continuation": "nationwide vaccination program...",
    "source": "/Users/bhanusingh/.cache/autoresearch/data/shard_00000.parquet"
  },
  "base": {
    "model": "Qwen3.5-0.8B (Base)",
    "timestamp": "2026-03-09T11:12:15",
    "device": "cpu",
    "result": {
      "perplexity": 43.76,
      "similarity_to_expected": 0.0811,
      "response_length": 74
    }
  },
  "tuned": {
    "model": "Qwen3.5-0.8B (Fine-tuned)",
    "timestamp": "2026-03-09T12:30:22",
    "device": "cpu",
    "result": {
      "perplexity": 25.12,
      "similarity_to_expected": 0.2845,
      "response_length": 52
    }
  },
  "comparison": {
    "perplexity_improvement_pct": 42.6,
    "similarity_change": 0.2034
  }
}
```

## Troubleshooting

### "Data directory not found"

Run data preparation first:
```bash
uv run prepare.py
```

### "Checkpoint not found"

Train the model first:
```bash
uv run train_qwen.py
```

### MPS/CUDA Errors

The script automatically falls back to CPU for compatibility with Qwen architecture.

### Low Similarity After Training

Possible causes:
- Training time too short (increase TIME_BUDGET)
- Learning rate too low
- Batch size too small
- Need more diverse training data

## Advanced Usage

### Custom Test Prompts

Edit `test_generation.py` and modify the `extract_test_from_training_data()` function to:
- Use a different document from training data
- Use a specific domain/topic
- Create manual test prompts

### Multiple Test Samples

To test on multiple samples, modify the script to:
1. Extract multiple documents
2. Run tests on each
3. Average the metrics

### Visual Comparison

Load results in Python for visualization:

```python
import json
import matplotlib.pyplot as plt

with open('test_results.json') as f:
    results = json.load(f)

base_ppl = results['base']['result']['perplexity']
tuned_ppl = results['tuned']['result']['perplexity']

plt.bar(['Base', 'Fine-tuned'], [base_ppl, tuned_ppl])
plt.title('Perplexity Comparison')
plt.ylabel('Perplexity (lower is better)')
plt.show()
```

## Summary

This testing framework provides:
- ✅ Objective metrics (perplexity, similarity)
- ✅ Direct comparison base vs fine-tuned
- ✅ Clear success/failure indicators
- ✅ Reproducible results

Run the tests before and after training to validate that your fine-tuning actually improved the model's knowledge of the training data.
