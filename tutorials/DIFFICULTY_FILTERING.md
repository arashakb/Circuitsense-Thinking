# Difficulty Filtering Guide

This guide explains how to filter and balance datasets by difficulty level (easy, medium, hard).

## Difficulty Classification

- **Easy (series)**: Linear chain topology, components connected sequentially
- **Medium (parallel)**: Multiple components share the same two nodes
- **Hard (mesh)**: Complex topologies requiring mesh/nodal analysis

## Commands

### 1. Check Current Distribution

Check the difficulty distribution in your dataset:

```bash
PYTHONPATH=. python scripts/balance_dataset_by_difficulty.py \
    --input_file datasets/test_rlc/symbolic_equations.json \
    --stats-only
```

**Output:**
```
Dataset: datasets/test_rlc/symbolic_equations.json
Total circuits: 8

Difficulty distribution:
  easy  :    0 (  0.0%)
  medium:    0 (  0.0%)
  hard  :    8 (100.0%)

Topology distribution:
  series  :    0 (  0.0%)
  parallel:    0 (  0.0%)
  mesh    :    8 (100.0%)
```

### 2. Filter During Analysis

Filter circuits by difficulty during the analysis step:

```bash
# Analyze only easy (series) circuits
PYTHONPATH=. python scripts/analyze_synthetic_circuits_robust.py \
    --input_dir datasets/test_rlc \
    --difficulty easy \
    --max_components 15

# Analyze only medium (parallel) circuits
PYTHONPATH=. python scripts/analyze_synthetic_circuits_robust.py \
    --input_dir datasets/test_rlc \
    --difficulty medium \
    --max_components 15

# Analyze only hard (mesh) circuits
PYTHONPATH=. python scripts/analyze_synthetic_circuits_robust.py \
    --input_dir datasets/test_rlc \
    --difficulty hard \
    --max_components 15

# Analyze all circuits (no filter)
PYTHONPATH=. python scripts/analyze_synthetic_circuits_robust.py \
    --input_dir datasets/test_rlc \
    --difficulty all \
    --max_components 15
```

### 3. Filter During QA Dataset Creation

Filter by difficulty when creating the QA dataset:

```bash
# Create QA dataset with only easy circuits
PYTHONPATH=. python scripts/create_symbolic_equations_dataset.py \
    --input_dir datasets/test_rlc \
    --difficulty easy

# Create QA dataset with only medium circuits
PYTHONPATH=. python scripts/create_symbolic_equations_dataset.py \
    --input_dir datasets/test_rlc \
    --difficulty medium

# Create QA dataset with only hard circuits
PYTHONPATH=. python scripts/create_symbolic_equations_dataset.py \
    --input_dir datasets/test_rlc \
    --difficulty hard
```

### 4. Filter During Training Data Preparation

Filter by difficulty when preparing training data:

```bash
# Prepare training data with only easy examples
PYTHONPATH=. python scripts/prepare_qwen_thinking_data.py \
    --dataset_dir datasets/test_rlc_QA \
    --output_file datasets/test_qwen_thinking_easy.jsonl \
    --difficulty easy

# Prepare training data with only medium examples
PYTHONPATH=. python scripts/prepare_qwen_thinking_data.py \
    --dataset_dir datasets/test_rlc_QA \
    --output_file datasets/test_qwen_thinking_medium.jsonl \
    --difficulty medium

# Prepare training data with only hard examples
PYTHONPATH=. python scripts/prepare_qwen_thinking_data.py \
    --dataset_dir datasets/test_rlc_QA \
    --output_file datasets/test_qwen_thinking_hard.jsonl \
    --difficulty hard
```

### 5. Balance Dataset by Difficulty

Create a balanced dataset with equal numbers from each difficulty level:

```bash
# Show statistics only
PYTHONPATH=. python scripts/balance_dataset_by_difficulty.py \
    --input_file datasets/test_rlc/symbolic_equations.json \
    --stats-only

# Filter to only easy circuits
PYTHONPATH=. python scripts/balance_dataset_by_difficulty.py \
    --input_file datasets/test_rlc/symbolic_equations.json \
    --output_file datasets/test_rlc/symbolic_equations_easy.json \
    --difficulty easy

# Create balanced dataset with 100 easy, 100 medium, 100 hard
PYTHONPATH=. python scripts/balance_dataset_by_difficulty.py \
    --input_file datasets/test_rlc/symbolic_equations.json \
    --output_file datasets/test_rlc/symbolic_equations_balanced.json \
    --easy_count 100 \
    --medium_count 100 \
    --hard_count 100

# Create dataset with custom distribution (e.g., 200 easy, 150 medium, 50 hard)
PYTHONPATH=. python scripts/balance_dataset_by_difficulty.py \
    --input_file datasets/test_rlc/symbolic_equations.json \
    --output_file datasets/test_rlc/symbolic_equations_custom.json \
    --easy_count 200 \
    --medium_count 150 \
    --hard_count 50
```

## Complete Workflow Examples

### Example 1: Generate Balanced Training Dataset

```bash
# Step 1: Generate many circuits (to get good distribution)
PYTHONPATH=. python main.py \
    --note balanced_rlc \
    --gen_num 3000 \
    --symbolic \
    --rlc_only \
    --derive_equations \
    --max_equations 3000 \
    --num_proc 8

# Step 2: Check distribution
PYTHONPATH=. python scripts/balance_dataset_by_difficulty.py \
    --input_file datasets/balanced_rlc/symbolic_equations.json \
    --stats-only

# Step 3: Create balanced dataset (e.g., 500 each)
PYTHONPATH=. python scripts/balance_dataset_by_difficulty.py \
    --input_file datasets/balanced_rlc/symbolic_equations.json \
    --output_file datasets/balanced_rlc/symbolic_equations_balanced.json \
    --easy_count 500 \
    --medium_count 500 \
    --hard_count 500

# Step 4: Create QA dataset from balanced data
# (Copy balanced JSON to replace original, or modify script to use different file)
cp datasets/balanced_rlc/symbolic_equations_balanced.json \
   datasets/balanced_rlc/symbolic_equations.json

PYTHONPATH=. python scripts/create_symbolic_equations_dataset.py \
    --input_dir datasets/balanced_rlc

# Step 5: Prepare training data
PYTHONPATH=. python scripts/prepare_qwen_thinking_data.py \
    --dataset_dir datasets/balanced_rlc_QA \
    --output_file datasets/qwen_thinking_balanced.jsonl
```

### Example 2: Train on Specific Difficulty Level

```bash
# Step 1: Generate circuits
PYTHONPATH=. python main.py \
    --note easy_rlc \
    --gen_num 1000 \
    --symbolic \
    --rlc_only \
    --derive_equations \
    --num_proc 8

# Step 2: Analyze with easy filter
PYTHONPATH=. python scripts/analyze_synthetic_circuits_robust.py \
    --input_dir datasets/easy_rlc \
    --difficulty easy \
    --max_components 15

# Step 3: Create QA dataset (will only contain easy circuits)
PYTHONPATH=. python scripts/create_symbolic_equations_dataset.py \
    --input_dir datasets/easy_rlc \
    --difficulty easy

# Step 4: Prepare training data
PYTHONPATH=. python scripts/prepare_qwen_thinking_data.py \
    --dataset_dir datasets/easy_rlc_QA \
    --output_file datasets/qwen_thinking_easy.jsonl \
    --difficulty easy

# Step 5: Train model
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python training/train_qwen_thinking.py \
    --data_file datasets/qwen_thinking_easy.jsonl \
    --model_name Qwen/Qwen3-4B-Thinking-2507 \
    --use_4bit \
    --output_dir outputs/qwen_thinking_easy \
    --num_epochs 3 \
    --batch_size 2 \
    --gradient_accumulation_steps 8 \
    --max_length 1024
```

### Example 3: Progressive Training (Easy → Medium → Hard)

```bash
# Train on easy first
PYTHONPATH=. python scripts/prepare_qwen_thinking_data.py \
    --dataset_dir datasets/balanced_rlc_QA \
    --output_file datasets/qwen_thinking_easy.jsonl \
    --difficulty easy

PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python training/train_qwen_thinking.py \
    --data_file datasets/qwen_thinking_easy.jsonl \
    --output_dir outputs/qwen_thinking_easy \
    --num_epochs 2

# Then fine-tune on medium
PYTHONPATH=. python scripts/prepare_qwen_thinking_data.py \
    --dataset_dir datasets/balanced_rlc_QA \
    --output_file datasets/qwen_thinking_medium.jsonl \
    --difficulty medium

PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python training/train_qwen_thinking.py \
    --data_file datasets/qwen_thinking_medium.jsonl \
    --model_name outputs/qwen_thinking_easy/final_model \
    --output_dir outputs/qwen_thinking_medium \
    --num_epochs 2

# Finally fine-tune on hard
PYTHONPATH=. python scripts/prepare_qwen_thinking_data.py \
    --dataset_dir datasets/balanced_rlc_QA \
    --output_file datasets/qwen_thinking_hard.jsonl \
    --difficulty hard

PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python training/train_qwen_thinking.py \
    --data_file datasets/qwen_thinking_hard.jsonl \
    --model_name outputs/qwen_thinking_medium/final_model \
    --output_dir outputs/qwen_thinking_hard \
    --num_epochs 2
```

## Notes

- **Topology is determined AFTER generation**: The circuit generator creates random topologies, and we classify them afterward. You cannot directly control topology during generation.

- **Filter early for efficiency**: Filtering during analysis saves time by skipping unwanted circuits early in the pipeline.

- **Balanced datasets**: Use `balance_dataset_by_difficulty.py` to create balanced datasets with equal representation from each difficulty level.

- **Custom distributions**: You can specify exact counts for each difficulty level to create custom training distributions.

