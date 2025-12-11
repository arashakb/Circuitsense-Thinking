# Fine-tuning qwen-4B-thinking for RLC Circuit Reasoning

This directory contains scripts for fine-tuning qwen-4B-thinking on RLC circuit transfer function reasoning tasks.

## Setup

Install training dependencies:

```bash
pip install transformers accelerate peft bitsandbytes datasets torch
```

## Workflow

### 1. Generate Training Data

```bash
# Generate RLC circuits with transfer functions
PYTHONPATH=. python main.py \
    --note rlc_training_data \
    --gen_num 1000 \
    --symbolic \
    --rlc_only \
    --derive_equations \
    --max_equations 1000 \
    --max_components 15 \
    --num_proc 4

# Convert to QA dataset format
PYTHONPATH=. python scripts/create_symbolic_equations_dataset.py \
    --input_dir datasets/rlc_training_data

# Prepare for qwen-4B-thinking (text-only format)
PYTHONPATH=. python scripts/prepare_qwen_thinking_data.py \
    --dataset_dir datasets/rlc_training_data_QA \
    --output_file datasets/qwen_thinking_training.jsonl
```

### 2. Fine-tune Model

```bash
PYTHONPATH=. python training/train_qwen_thinking.py \
    --data_file datasets/qwen_thinking_training.jsonl \
    --model_name Qwen/Qwen3-4B-Thinking-2507-FP8 \
    --output_dir outputs/qwen_thinking_rlc \
    --num_epochs 3 \
    --batch_size 4 \
    --use_4bit \
    --learning_rate 2e-4
```

### 3. Use Fine-tuned Model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load base model
base_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Thinking-2507-FP8")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Thinking-2507-FP8")

# Load LoRA weights
model = PeftModel.from_pretrained(base_model, "outputs/qwen_thinking_rlc/final_model")

# Inference
netlist = "V1 1 0 AC 1\nR1 1 2 1000\nC1 2 0 1e-6"
prompt = f"<|im_start|>user\nGiven the following SPICE netlist, determine the transfer function.\n\nNetlist:\n```\n{netlist}\n```\n\nQuestion: What is the transfer function from V1 to C1?<|im_end|>\n<|im_start|>assistant\n"

inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=512)
response = tokenizer.decode(outputs[0], skip_special_tokens=False)
print(response)
```

## Training Options

- `--use_4bit`: Enable 4-bit quantization (QLoRA) for memory efficiency
- `--lora_r`: LoRA rank (default: 16)
- `--lora_alpha`: LoRA alpha (default: 32)
- `--max_length`: Maximum sequence length (default: 2048)
- `--train_ratio`: Train/val split ratio (default: 0.9)

## Data Format

The training data JSONL file contains examples in this format:

```json
{
  "messages": [
    {
      "role": "user",
      "content": "Given the following SPICE netlist...\n\nNetlist:\n```\n...\n```\n\nQuestion: ...\n\nThis circuit has SERIES topology (difficulty: EASY).\n\nFollow these steps:\n..."
    },
    {
      "role": "assistant",
      "content": "<think>\nFollowing the series topology analysis steps:\n...\n</think>\n\n<answer>\nH(s) = ...\n</answer>"
    }
  ],
  "topology": "series",
  "difficulty": "easy",
  "circuit_id": "q1"
}
```

