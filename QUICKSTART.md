# Quick Start Guide: Generate Data & Fine-tune qwen-4B-thinking

## Complete Workflow

### Step 1: Setup Environment

```bash
cd /home/arash/CircuitSense-thinking
./setup_venv.sh
source .venv/bin/activate
```

### Step 2: Generate Synthetic RLC Circuit Data

```bash
# Generate circuits, visualize, and derive transfer functions
PYTHONPATH=. python main.py \
    --note rlc_training_data \
    --gen_num 1000 \
    --symbolic \
    --rlc_only \
    --derive_equations \
    --max_equations 1000 \
    --max_components 15 \
    --num_proc 4
```

**Output**: `datasets/rlc_training_data/symbolic_equations.json`

### Step 3: Convert to QA Dataset Format

```bash
# Create question folders (q1/, q2/, etc.) with netlist, question, answer
PYTHONPATH=. python scripts/create_symbolic_equations_dataset.py \
    --input_dir datasets/rlc_training_data
```

**Output**: `datasets/rlc_training_data_QA/` with folders:
- `q1/q1_netlist.txt` - SPICE netlist
- `q1/q1_question.txt` - Question text
- `q1/q1_ta.txt` - Transfer function answer

### Step 4: Prepare for qwen-4B-thinking Training

```bash
# Convert QA folders to JSONL format with topology-aware COT
PYTHONPATH=. python scripts/prepare_qwen_thinking_data.py \
    --dataset_dir datasets/rlc_training_data_QA \
    --output_file datasets/qwen_thinking_training.jsonl
```

**Output**: `datasets/qwen_thinking_training.jsonl` - Text-only training data with:
- Netlist input
- Topology classification (series/parallel/mesh)
- Difficulty-aware COT reasoning steps
- Transfer function output

### Step 5: Install Training Dependencies

```bash
pip install transformers accelerate peft bitsandbytes datasets torch
```

### Step 6: Fine-tune qwen-4B-thinking

```bash
PYTHONPATH=. python training/train_qwen_thinking.py \
    --data_file datasets/qwen_thinking_training.jsonl \
    --model_name Qwen/Qwen3-4B-Thinking-2507-FP8 \
    --output_dir outputs/qwen_thinking_rlc \
    --num_epochs 3 \
    --batch_size 4 \
    --gradient_accumulation_steps 4 \
    --learning_rate 2e-4 \
    --use_4bit \
    --max_length 2048
```

**Output**: `outputs/qwen_thinking_rlc/final_model/` - Fine-tuned LoRA weights

## Key Features

- **Automatic topology detection**: Circuits classified as series/parallel/mesh
- **Difficulty-aware COT**: Step-by-step reasoning guides based on topology
- **RLC-only filtering**: Only processes circuits with reactive components
- **Text-only format**: Optimized for qwen-4B-thinking (no images)

## File Structure

```
CircuitSense-thinking/
├── main.py                                    # Main pipeline
├── scripts/
│   ├── analyze_synthetic_circuits_robust.py  # Derives transfer functions
│   ├── create_symbolic_equations_dataset.py  # Creates QA folders
│   └── prepare_qwen_thinking_data.py         # NEW: Converts to JSONL
├── training/
│   ├── train_qwen_thinking.py                # NEW: Fine-tuning script
│   └── README.md                             # Training documentation
├── utils/
│   ├── circuit_classifier.py                 # Topology classification
│   └── cot_generator.py                      # COT step generation
└── datasets/
    └── qwen_thinking_training.jsonl           # Training data output
```

## Example Training Data Format

Each line in the JSONL file contains:

```json
{
  "messages": [
    {
      "role": "user",
      "content": "Given the following SPICE netlist...\n\nNetlist:\n```\nV1 1 0 AC 1\nR1 1 2 1000\nC1 2 0 1e-6\n```\n\nQuestion: What is the transfer function from V1 to C1?\n\nThis circuit has SERIES topology (difficulty: EASY).\n\nFollow these steps:\n**Step 1: Identify Circuit Topology**\n..."
    },
    {
      "role": "assistant",
      "content": "<think>\nFollowing the series topology analysis steps:\n...\n</think>\n\n<answer>\nH(s) = 1/(s*C1*R1 + 1)\n</answer>"
    }
  ],
  "topology": "series",
  "difficulty": "easy",
  "circuit_id": "q1"
}
```

