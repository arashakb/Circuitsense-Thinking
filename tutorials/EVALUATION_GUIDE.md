# Evaluation Guide for qwen-4B-thinking

Complete guide for evaluating base and fine-tuned models on RLC circuit transfer function questions.

## Prerequisites

```bash
# Install evaluation dependencies
pip install transformers accelerate peft bitsandbytes datasets torch sympy tqdm
```

## Step 1: Prepare Evaluation Dataset

Generate a separate test set (not used for training):

```bash
cd /home/arash/CircuitSense-thinking
source .venv/bin/activate

# Generate test set
PYTHONPATH=. python main.py \
    --note eval_test_set \
    --gen_num 100 \
    --difficulty easy \
    --num_components 3 \
    --symbolic \
    --rlc_only \
    --derive_equations \
    --max_equations 100 \
    --num_proc 4

# Create QA dataset for evaluation
PYTHONPATH=. python scripts/create_symbolic_equations_dataset.py \
    --input_dir datasets/eval_test_set \
    --difficulty easy
```

**Output**: `datasets/eval_test_set_QA/` with question folders (q1/, q2/, etc.)

## Step 2: Evaluate Base Model

Evaluate the pre-trained Qwen3-4B-Thinking-2507 model:

```bash
PYTHONPATH=. python evaluation/evaluate_qwen_thinking.py \
    --model_path Qwen/Qwen3-4B-Thinking-2507 \
    --dataset_dir datasets/eval_test_set_QA \
    --output results/base_model_eval.json \
    --use_4bit \
    --device_map auto
```

**Options**:
- `--use_4bit`: Use 4-bit quantization (recommended for A6000 GPUs)
- `--device_map auto`: Automatically distribute across multiple GPUs
- `--max_samples N`: Limit evaluation to first N samples (for quick testing)

## Step 3: Fine-tune Model

### Option A: Using accelerate (Recommended for Multi-GPU)

```bash
# Configure accelerate (first time only)
accelerate config
# Select: multi-GPU, no deepspeed, fp16/bf16, etc.

# Fine-tune with multi-GPU
accelerate launch --multi_gpu \
    training/train_qwen_thinking.py \
    --data_file datasets/easy_test_training.jsonl \
    --model_name Qwen/Qwen3-4B-Thinking-2507 \
    --output_dir outputs/qwen_thinking_rlc \
    --num_epochs 3 \
    --batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 2e-4 \
    --use_4bit \
    --max_length 1024 \
    --lora_r 16 \
    --lora_alpha 32
```

### Option B: Using torchrun (Explicit Multi-GPU)

```bash
# Fine-tune with torchrun (2 GPUs)
torchrun --nproc_per_node=2 \
    training/train_qwen_thinking.py \
    --data_file datasets/easy_test_training.jsonl \
    --model_name Qwen/Qwen3-4B-Thinking-2507 \
    --output_dir outputs/qwen_thinking_rlc \
    --num_epochs 3 \
    --batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 2e-4 \
    --use_4bit \
    --max_length 1024
```

**Output**: `outputs/qwen_thinking_rlc/final_model/` - Fine-tuned LoRA weights

## Step 4: Evaluate Fine-tuned Model

```bash
PYTHONPATH=. python evaluation/evaluate_qwen_thinking.py \
    --model_path outputs/qwen_thinking_rlc/final_model \
    --dataset_dir datasets/eval_test_set_QA \
    --output results/finetuned_model_eval.json \
    --use_4bit \
    --device_map auto
```

## Step 5: Compare Results

```bash
python3 << EOF
import json

with open('results/base_model_eval.json') as f:
    base = json.load(f)
with open('results/finetuned_model_eval.json') as f:
    finetuned = json.load(f)

print("="*70)
print("COMPARISON: Base vs Fine-tuned")
print("="*70)
print(f"Base Model Accuracy:      {base['accuracy']:.2%}")
print(f"Fine-tuned Accuracy:     {finetuned['accuracy']:.2%}")
print(f"Improvement:              {finetuned['accuracy'] - base['accuracy']:.2%}")
print("\nBy Difficulty:")
for diff in ['easy', 'medium', 'hard']:
    base_acc = base['by_difficulty'].get(diff, 0.0)
    ft_acc = finetuned['by_difficulty'].get(diff, 0.0)
    if base_acc > 0 or ft_acc > 0:
        print(f"  {diff}:")
        print(f"    Base:       {base_acc:.2%}")
        print(f"    Fine-tuned: {ft_acc:.2%}")
        print(f"    Improvement: {ft_acc - base_acc:.2%}")
EOF
```

## Evaluation Output Format

The evaluation script generates a JSON file with:

```json
{
  "total_questions": 100,
  "correct": 75,
  "total_evaluated": 98,
  "accuracy": 0.7653,
  "by_difficulty": {
    "easy": 0.85,
    "medium": 0.70,
    "hard": 0.60
  },
  "results": [
    {
      "question": "q1",
      "topology": "series",
      "difficulty": "easy",
      "predicted": "1/(s*C1*R1 + 1)",
      "correct": "1/(s*C1*R1 + 1)",
      "is_correct": true,
      "details": "Equal using Direct equality",
      "response": "..."
    },
    ...
  ]
}
```

## Notes for A6000 GPUs

1. **Memory**: Always use `--use_4bit` for 4-bit quantization to fit models in GPU memory
2. **Multi-GPU**: `device_map="auto"` automatically distributes model across available GPUs
3. **Batch Size**: Start with `batch_size=1` and increase `gradient_accumulation_steps` for effective batch size
4. **FP8 Models**: A6000 (compute capability 8.6) does NOT support FP8 quantization. Use `Qwen/Qwen3-4B-Thinking-2507` (non-FP8 version)

## Troubleshooting

### Out of Memory Errors

- Reduce `--max_length` (e.g., 1024 instead of 2048)
- Use `--use_4bit` flag
- Reduce batch size further
- Use gradient checkpointing (already enabled in training script)

### Slow Evaluation

- Use `--max_samples` to test on a subset first
- Ensure CUDA is properly configured: `nvidia-smi`
- Check GPU utilization: `watch -n 1 nvidia-smi`

### Model Loading Errors

- Ensure you have internet connection for downloading base model
- Check HuggingFace token if model is gated: `huggingface-cli login`
- Verify model name: `Qwen/Qwen3-4B-Thinking-2507` (not FP8 version)

## Quick Test Commands

```bash
# Quick test: Evaluate on 10 samples
PYTHONPATH=. python evaluation/evaluate_qwen_thinking.py \
    --model_path Qwen/Qwen3-4B-Thinking-2507 \
    --dataset_dir datasets/eval_test_set_QA \
    --output results/quick_test.json \
    --use_4bit \
    --max_samples 10
```

## Evaluation Script Improvements

The evaluation script includes robust answer extraction and validation:

- **Multi-step extraction**: Extracts from `<answer>` tags, `H(s) =` patterns, or mathematical expressions
- **Validation**: Filters out reasoning text, rejects generic ratio notation (e.g., "V3(s) / V1(s)")
- **Pre-parsing**: Validates expressions before expensive comparison operations
- **Error handling**: Provides clear error messages for debugging

See the code in `evaluation/evaluate_qwen_thinking.py` for implementation details.

