# Topology-Based Circuit Generation

This guide explains how to generate circuits with specific topologies (series, parallel, mesh) or difficulty levels (easy, medium, hard).

## Key Feature

**Guaranteed Count**: When you request 2000 circuits of a specific difficulty level, you will get exactly 2000 circuits matching that topology, not just generate 2000 random circuits and filter them.

## Usage

### Using `main.py` (Recommended)

```bash
# Generate 2000 easy (series) circuits
PYTHONPATH=. python main.py \
    --note easy_circuits \
    --gen_num 2000 \
    --symbolic \
    --rlc_only \
    --difficulty easy \
    --num_proc 8

# Generate 2000 medium (parallel) circuits
PYTHONPATH=. python main.py \
    --note medium_circuits \
    --gen_num 2000 \
    --symbolic \
    --rlc_only \
    --difficulty medium \
    --num_proc 8

# Generate 2000 hard (mesh) circuits
PYTHONPATH=. python main.py \
    --note hard_circuits \
    --gen_num 2000 \
    --symbolic \
    --rlc_only \
    --difficulty hard \
    --num_proc 8

# Or use topology directly
PYTHONPATH=. python main.py \
    --note series_circuits \
    --gen_num 2000 \
    --symbolic \
    --rlc_only \
    --topology series \
    --num_proc 8
```

### Using `generate.py` Directly

```bash
# Generate 2000 easy circuits
PYTHONPATH=. python ppm_construction/data_syn/generate.py \
    --note v11 \
    --gen_num 2000 \
    --save_path datasets/easy_circuits.json \
    --symbolic \
    --rlc \
    --difficulty easy \
    --num_proc 8

# Generate 2000 medium circuits
PYTHONPATH=. python ppm_construction/data_syn/generate.py \
    --note v11 \
    --gen_num 2000 \
    --save_path datasets/medium_circuits.json \
    --symbolic \
    --rlc \
    --difficulty medium \
    --num_proc 8

# Generate 2000 hard circuits
PYTHONPATH=. python ppm_construction/data_syn/generate.py \
    --note v11 \
    --gen_num 2000 \
    --save_path datasets/hard_circuits.json \
    --symbolic \
    --rlc \
    --difficulty hard \
    --num_proc 8
```

## How It Works

1. **Generate Circuit**: Creates a random circuit using the grid-based generator
2. **Classify Topology**: Immediately classifies the circuit as series, parallel, or mesh
3. **Filter**: If topology doesn't match the desired filter, discards and generates another
4. **Repeat**: Continues until exactly `gen_num` circuits matching the filter are generated
5. **Save**: Only saves circuits that match the desired topology

## Performance Notes

- **Generation Rate**: Expect ~30-40% of randomly generated circuits to match any given topology
- **Time**: Generating 2000 filtered circuits may require generating ~5000-7000 total circuits
- **Parallel Processing**: Use `--num_proc 8` or higher to speed up generation
- **Max Attempts**: Default is 200 attempts per circuit slot before giving up

## Complete Workflow Example

```bash
# Step 1: Generate balanced dataset (500 each difficulty)
PYTHONPATH=. python main.py \
    --note balanced_rlc \
    --gen_num 500 \
    --symbolic \
    --rlc_only \
    --difficulty easy \
    --num_proc 8

PYTHONPATH=. python main.py \
    --note balanced_rlc \
    --gen_num 500 \
    --symbolic \
    --rlc_only \
    --difficulty medium \
    --num_proc 8

PYTHONPATH=. python main.py \
    --note balanced_rlc \
    --gen_num 500 \
    --symbolic \
    --rlc_only \
    --difficulty hard \
    --num_proc 8

# Step 2: Analyze all circuits
PYTHONPATH=. python scripts/analyze_synthetic_circuits_robust.py \
    --input_dir datasets/balanced_rlc \
    --max_components 15

# Step 3: Create QA dataset
PYTHONPATH=. python scripts/create_symbolic_equations_dataset.py \
    --input_dir datasets/balanced_rlc

# Step 4: Prepare training data
PYTHONPATH=. python scripts/prepare_qwen_thinking_data.py \
    --dataset_dir datasets/balanced_rlc_QA \
    --output_file datasets/qwen_thinking_balanced.jsonl
```

## Arguments

### `--difficulty` (Recommended)
- `easy`: Generates only series topology circuits
- `medium`: Generates only parallel topology circuits  
- `hard`: Generates only mesh topology circuits

### `--topology` (Alternative)
- `series`: Same as `--difficulty easy`
- `parallel`: Same as `--difficulty medium`
- `mesh`: Same as `--difficulty hard`

**Note**: If both `--difficulty` and `--topology` are specified, `--difficulty` takes precedence.

## Troubleshooting

### "Topology classifier not available"
- Ensure `utils/circuit_classifier.py` exists and is importable
- Check that `PYTHONPATH=.` is set when running scripts

### Generation taking too long
- Some topologies (especially series) may be rarer in random generation
- Increase `--num_proc` for parallel processing
- Consider generating fewer circuits or using post-generation filtering

### Not getting exact count
- The generator will keep trying until it reaches the desired count
- If it fails after many attempts, check the error messages
- Verify that RLC mode (`--rlc` or `--rlc_only`) is enabled for proper classification

