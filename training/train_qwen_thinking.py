#!/usr/bin/env python3
"""Fine-tuning script for qwen-4B-thinking on RLC circuit transfer function reasoning.

Uses LoRA/QLoRA for parameter-efficient fine-tuning.
"""

import json
import argparse
from pathlib import Path
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    DataCollatorWithPadding
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset
import sys
import os


def load_jsonl_data(jsonl_file: Path):
    """Load training data from JSONL file."""
    data = []
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"Warning: Skipping invalid JSON line: {e}")
    return data


def format_for_qwen_thinking(example):
    """Format example for qwen-4B-thinking chat template."""
    user_msg = example['messages'][0]['content']
    assistant_msg = example['messages'][1]['content']
    
    # Qwen chat template format
    # Format: <|im_start|>role\ncontent<|im_end|>\n
    prompt = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n{assistant_msg}<|im_end|>"
    
    return {"text": prompt}


def tokenize_function(examples, tokenizer, max_length=2048):
    """Tokenize examples for training."""
    # When batched=True, examples["text"] is already a list
    texts = examples["text"]
    
    # Tokenize WITHOUT padding - let data collator handle dynamic padding
    # This saves memory by only padding to the longest sequence in each batch
    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=False,  # Dynamic padding will be done by data collator
        return_tensors=None
    )
    
    # Create labels (same as input_ids for causal LM)
    # The data collator will pad labels with -100 for padded positions
    tokenized["labels"] = tokenized["input_ids"]
    
    return tokenized


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune qwen-4B-thinking on RLC circuit reasoning"
    )
    parser.add_argument(
        "--data_file",
        type=Path,
        required=True,
        help="Path to JSONL training data file"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen3-4B-Thinking-2507",
        help="Model name or path. Default: Qwen/Qwen3-4B-Thinking-2507 (non-FP8, compatible with A6000). FP8 models require compute capability >= 8.9."
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default="outputs/qwen_thinking_rlc",
        help="Output directory for checkpoints and final model"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="Per-device batch size (use smaller value for small datasets)"
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=4,
        help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=2048,
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--use_4bit",
        action="store_true",
        help="Use 4-bit quantization (QLoRA)"
    )
    parser.add_argument(
        "--lora_r",
        type=int,
        default=16,
        help="LoRA rank"
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=32,
        help="LoRA alpha"
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.9,
        help="Ratio of data to use for training (rest for validation)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    print(f"Loading model: {args.model_name}")
    
    # Check GPU compute capability for FP8 models
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        compute_capability = torch.cuda.get_device_capability(0)
        compute_capability_float = compute_capability[0] + compute_capability[1] / 10.0
        print(f"GPU: {gpu_name}, Compute Capability: {compute_capability_float}")
        
        # FP8 models require compute capability >= 8.9
        if "FP8" in args.model_name and compute_capability_float < 8.9:
            print("\n" + "="*70)
            print("WARNING: FP8 quantized models require GPUs with compute capability >= 8.9")
            print(f"Your GPU ({gpu_name}) has compute capability {compute_capability_float}")
            print("="*70)
            print("\nPlease use one of the following options:")
            print("1. Use a non-FP8 version of Qwen3-4B-Thinking (if available)")
            print("2. Use a different base model compatible with A6000")
            print("3. Use --use_4bit flag with a non-FP8 base model for 4-bit quantization")
            print("\nExample with 4-bit quantization:")
            print("  --model_name <non-FP8-model> --use_4bit")
            raise ValueError(
                f"FP8 model {args.model_name} is not compatible with GPU compute capability {compute_capability_float}"
            )
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model
    model_kwargs = {
        "device_map": "auto",
        "torch_dtype": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        "trust_remote_code": True,  # Required for Qwen models
    }
    
    if args.use_4bit:
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["quantization_config"] = bnb_config
        print("Using 4-bit quantization (QLoRA)")
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        **model_kwargs
    )
    
    # Prepare for LoRA
    if args.use_4bit:
        model = prepare_model_for_kbit_training(model)
    
    # Configure LoRA
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTrainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}% of {total_params:,} total)")
    
    # Load and prepare dataset
    print(f"\nLoading training data from: {args.data_file}")
    data = load_jsonl_data(args.data_file)
    
    if not data:
        print(f"Error: No data loaded from {args.data_file}")
        return 1
    
    print(f"Loaded {len(data)} examples")
    
    # Format for qwen thinking
    formatted_data = [format_for_qwen_thinking(ex) for ex in data]
    
    # Create dataset
    dataset = Dataset.from_list(formatted_data)
    
    # Tokenize
    print("Tokenizing dataset...")
    tokenized_dataset = dataset.map(
        lambda x: tokenize_function(x, tokenizer, args.max_length),
        batched=True,
        remove_columns=dataset.column_names
    )
    
    # Split train/val
    split_idx = int(len(tokenized_dataset) * args.train_ratio)
    train_dataset = tokenized_dataset.select(range(split_idx))
    val_dataset = tokenized_dataset.select(range(split_idx, len(tokenized_dataset)))
    
    print(f"Train examples: {len(train_dataset)}")
    print(f"Validation examples: {len(val_dataset)}")
    
    # Data collator - handles dynamic padding (pads to longest in batch, not max_length)
    # Ensure pad_token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Use DataCollatorForLanguageModeling with dynamic padding
    # This pads each batch to its longest sequence, saving memory vs padding to max_length
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
        pad_to_multiple_of=8,  # Pad to multiple of 8 for efficiency (optional)
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=10,
        save_steps=500,
        eval_steps=500,
        eval_strategy="steps",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        warmup_steps=100,
        lr_scheduler_type="cosine",
        gradient_checkpointing=True,  # Enable gradient checkpointing to save memory
        dataloader_pin_memory=False,  # Disable pin_memory to save memory
        report_to="none",  # Disable wandb/tensorboard unless needed
        seed=args.seed,
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )
    
    # Train
    print("\nStarting training...")
    trainer.train()
    
    # Save final model
    final_model_dir = args.output_dir / "final_model"
    print(f"\nSaving final model to: {final_model_dir}")
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))
    
    print("\nTraining completed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())

