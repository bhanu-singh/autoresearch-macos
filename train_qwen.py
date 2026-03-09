"""
Autoresearch training script for Qwen3.5-0.8B on macOS.
Fine-tunes a pre-trained Qwen model on custom data.
Usage: uv run train_qwen.py
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import gc
import sys
import time
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

# Verify macOS environment
def verify_macos_env():
    if sys.platform != "darwin":
        print(f"Warning: Not on macOS (detected: {sys.platform}). Continuing anyway...")
    elif not torch.backends.mps.is_available():
        print("Warning: MPS not available. Will use CPU.")
    else:
        print("Environment: macOS with Metal (MPS) available.")
    print()

verify_macos_env()

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from prepare import MAX_SEQ_LEN, TIME_BUDGET, make_dataloader, evaluate_bpb

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_PATH = "../qwen_model"  # Path to downloaded Qwen model

# Hyperparameters
TOTAL_BATCH_SIZE = 2**14     # ~16K tokens per optimizer step (smaller for 0.8B model)
DEVICE_BATCH_SIZE = 8        # Per-device batch size (small for Mac)
LEARNING_RATE = 5e-5         # Conservative LR for fine-tuning
WEIGHT_DECAY = 0.01          # Standard weight decay
WARMUP_RATIO = 0.1           # 10% warmup
WARMDOWN_RATIO = 0.2         # 20% warmdown
FINAL_LR_FRAC = 0.1          # End at 10% of initial LR
MAX_GRAD_NORM = 1.0          # Gradient clipping

# Training mode
FREEZE_VISION = True         # Freeze vision encoder (text-only training)
FREEZE_EMBEDDINGS = False    # Allow embedding fine-tuning

# ---------------------------------------------------------------------------
# Device Setup
# ---------------------------------------------------------------------------

t_start = time.time()
torch.manual_seed(42)

# Detect device
device_type = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
device = torch.device(device_type)
print(f"Using device: {device}")

# Autocast context
if device_type == "cuda":
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
elif device_type == "cpu":
    autocast_ctx = torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16)
else:
    import contextlib
    autocast_ctx = contextlib.nullcontext()  # MPS doesn't support bfloat16 autocast well

# ---------------------------------------------------------------------------
# Load Model and Tokenizer
# ---------------------------------------------------------------------------

print(f"Loading model from {MODEL_PATH}...")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load config
config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
print(f"Model config: {config.model_type}")
print(f"Hidden size: {config.text_config.hidden_size}")
print(f"Layers: {config.text_config.num_hidden_layers}")
print(f"Vocab size: {config.text_config.vocab_size}")

# Load model with appropriate dtype for Mac
if device_type == "mps":
    # MPS works best with float32 for stability during training
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        config=config,
        trust_remote_code=True,
        torch_dtype=torch.float32,
        device_map="cpu"  # Load to CPU first, then move
    )
else:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        config=config,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if device_type == "cuda" else torch.float32,
    )

# Move to device
model = model.to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params / 1e6:.1f}M")
print(f"Trainable parameters: {trainable_params / 1e6:.1f}M")

# Freeze/unfreeze components
if FREEZE_VISION and hasattr(model, 'visual'):
    print("Freezing vision encoder...")
    for param in model.visual.parameters():
        param.requires_grad = False

if FREEZE_EMBEDDINGS:
    print("Freezing embeddings...")
    if hasattr(model, 'model') and hasattr(model.model, 'embed_tokens'):
        for param in model.model.embed_tokens.parameters():
            param.requires_grad = False

# Recalculate trainable after freezing
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters after freezing: {trainable_params / 1e6:.1f}M")

# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

# Separate parameters for different learning rates
embedding_params = []
layer_params = []
head_params = []

for name, param in model.named_parameters():
    if not param.requires_grad:
        continue
    if 'embed' in name or 'lm_head' in name:
        embedding_params.append(param)
    elif 'layers' in name:
        layer_params.append(param)
    else:
        head_params.append(param)

param_groups = [
    {'params': embedding_params, 'lr': LEARNING_RATE * 0.1, 'name': 'embedding'},
    {'params': layer_params, 'lr': LEARNING_RATE, 'name': 'layers'},
    {'params': head_params, 'lr': LEARNING_RATE, 'name': 'head'},
]

optimizer = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
print(f"Optimizer: AdamW with {len(param_groups)} parameter groups")

# Store initial LRs
for group in optimizer.param_groups:
    group["initial_lr"] = group["lr"]

# ---------------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------------

# Create a simple tokenizer wrapper for compatibility
class TokenizerWrapper:
    def __init__(self, hf_tokenizer):
        self.hf_tokenizer = hf_tokenizer
        self.bos_token_id = hf_tokenizer.bos_token_id if hf_tokenizer.bos_token_id else hf_tokenizer.eos_token_id
    
    def get_vocab_size(self):
        return self.hf_tokenizer.vocab_size
    
    def get_bos_token_id(self):
        return self.bos_token_id
    
    def encode(self, text, prepend=None, num_threads=8):
        if isinstance(text, str):
            # Simple encoding for single string
            ids = self.hf_tokenizer.encode(text, add_special_tokens=False)
            if prepend is not None:
                prepend_id = prepend if isinstance(prepend, int) else self.bos_token_id
                ids.insert(0, prepend_id)
            return ids
        elif isinstance(text, list):
            # Batch encoding
            results = []
            for t in text:
                ids = self.hf_tokenizer.encode(t, add_special_tokens=False)
                if prepend is not None:
                    prepend_id = prepend if isinstance(prepend, int) else self.bos_token_id
                    ids.insert(0, prepend_id)
                results.append(ids)
            return results
    
    def decode(self, ids):
        return self.hf_tokenizer.decode(ids, skip_special_tokens=True)

# Wrap tokenizer
wrapped_tokenizer = TokenizerWrapper(tokenizer)

# Create dataloader using existing prepare.py infrastructure
train_loader = make_dataloader(wrapped_tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "train")
x, y, epoch = next(train_loader)  # Prefetch first batch

# ---------------------------------------------------------------------------
# Training Setup
# ---------------------------------------------------------------------------

tokens_per_fwdbwd = DEVICE_BATCH_SIZE * MAX_SEQ_LEN
assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0, f"TOTAL_BATCH_SIZE ({TOTAL_BATCH_SIZE}) must be divisible by tokens_per_fwdbwd ({tokens_per_fwdbwd})"
grad_accum_steps = TOTAL_BATCH_SIZE // tokens_per_fwdbwd

print(f"Time budget: {TIME_BUDGET}s")
print(f"Gradient accumulation steps: {grad_accum_steps}")
print(f"Effective batch size: {TOTAL_BATCH_SIZE} tokens")

# Schedules
def get_lr_multiplier(progress):
    if progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO if WARMUP_RATIO > 0 else 1.0
    elif progress < 1.0 - WARMDOWN_RATIO:
        return 1.0
    else:
        cooldown = (1.0 - progress) / WARMDOWN_RATIO
        return cooldown * 1.0 + (1 - cooldown) * FINAL_LR_FRAC

# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def sync_device(device_type):
    if device_type == "cuda":
        torch.cuda.synchronize()
    elif device_type == "mps":
        torch.mps.synchronize()

t_start_training = time.time()
smooth_train_loss = 0
total_training_time = 0
step = 0

model.train()

print("\nStarting training...\n")

while True:
    sync_device(device_type)
    t0 = time.time()
    
    for micro_step in range(grad_accum_steps):
        # Move data to device
        x_batch = x.to(device)
        y_batch = y.to(device)
        
        with autocast_ctx:
            # Forward pass
            outputs = model(input_ids=x_batch, labels=y_batch)
            loss = outputs.loss / grad_accum_steps
        
        train_loss = loss.detach()
        loss.backward()
        
        # Get next batch
        x, y, epoch = next(train_loader)
    
    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
    
    # Update learning rates
    progress = min(total_training_time / TIME_BUDGET, 1.0)
    lrm = get_lr_multiplier(progress)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
    
    # Optimizer step
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    
    train_loss_f = train_loss.item() * grad_accum_steps  # Scale back up for logging
    
    # Fast fail
    if train_loss_f > 100 or math.isnan(train_loss_f):
        print("FAIL: Loss exploding or NaN")
        exit(1)
    
    sync_device(device_type)
    t1 = time.time()
    dt = t1 - t0
    
    if step > 10:
        total_training_time += dt
    
    # Logging
    ema_beta = 0.9
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1))
    pct_done = 100 * progress
    tok_per_sec = int(TOTAL_BATCH_SIZE / dt) if dt > 0 else 0
    remaining = max(0, TIME_BUDGET - total_training_time)
    
    print(f"\rstep {step:05d} ({pct_done:.1f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt*1000:.0f}ms | tok/sec: {tok_per_sec:,} | epoch: {epoch} | remaining: {remaining:.0f}s    ", end="", flush=True)
    
    # GC management
    if step == 0:
        gc.collect()
        gc.freeze()
        gc.disable()
    elif (step + 1) % 5000 == 0:
        gc.collect()
    
    step += 1
    
    # Time's up
    if step > 10 and total_training_time >= TIME_BUDGET:
        break

print()  # Newline

total_tokens = step * TOTAL_BATCH_SIZE

# ---------------------------------------------------------------------------
# Final Evaluation
# ---------------------------------------------------------------------------

print("\nRunning final evaluation...")

model.eval()

# Simple BPB evaluation using model
def evaluate_qwen_bpb(model, tokenizer, device, max_tokens=10000):
    """Evaluate bits per byte on validation set."""
    from prepare import make_dataloader, get_token_bytes
    
    val_loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "val")
    token_bytes = get_token_bytes(device=device_type)
    
    steps = max_tokens // (DEVICE_BATCH_SIZE * MAX_SEQ_LEN)
    total_nats = 0.0
    total_bytes = 0
    
    with torch.no_grad():
        for _ in range(steps):
            x, y, _ = next(val_loader)
            x = x.to(device)
            y = y.to(device)
            
            outputs = model(input_ids=x, labels=y)
            loss_flat = outputs.loss.view(-1).expand(x.size(0) * x.size(1))
            
            y_flat = y.view(-1)
            nbytes = token_bytes[y_flat.cpu()]
            mask = nbytes > 0
            
            total_nats += (loss_flat.cpu() * mask).sum().item() * x.size(0) * x.size(1)
            total_bytes += nbytes.sum().item()
    
    return total_nats / (math.log(2) * total_bytes)

with autocast_ctx:
    val_bpb = evaluate_qwen_bpb(model, wrapped_tokenizer, device)

# ---------------------------------------------------------------------------
# Save Checkpoint
# ---------------------------------------------------------------------------

checkpoint_dir = "qwen_checkpoint"
os.makedirs(checkpoint_dir, exist_ok=True)

# Save model
model.save_pretrained(checkpoint_dir)
# Save tokenizer
tokenizer.save_pretrained(checkpoint_dir)

print(f"\nCheckpoint saved to {checkpoint_dir}/")

# ---------------------------------------------------------------------------
# Final Summary
# ---------------------------------------------------------------------------

t_end = time.time()
startup_time = t_start_training - t_start

print("---")
print(f"val_bpb:          {val_bpb:.6f}")
print(f"training_seconds: {total_training_time:.1f}")
print(f"total_seconds:    {t_end - t_start:.1f}")
print(f"startup_seconds:  {startup_time:.1f}")
print(f"total_tokens_M:   {total_tokens / 1e6:.1f}")
print(f"num_steps:        {step}")
print(f"num_params_M:     {total_params / 1e6:.1f}")
print(f"trainable_M:      {trainable_params / 1e6:.1f}")
print(f"final_lr:         {optimizer.param_groups[0]['lr']:.2e}")
