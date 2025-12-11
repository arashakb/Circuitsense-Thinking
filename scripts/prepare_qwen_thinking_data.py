#!/usr/bin/env python3
"""Prepare training data for qwen-4B-thinking from QA dataset folders.

Converts question folders (q1/, q2/, etc.) to JSONL format suitable for
text-only language model fine-tuning with topology-aware COT reasoning.
"""

import json
import argparse
from pathlib import Path
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.circuit_classifier import classify_rlc_topology, get_difficulty_level
from utils.cot_generator import generate_difficulty_specific_steps


def create_training_examples(dataset_dir: Path, output_file: Path, include_cot: bool = True, difficulty_filter: str = 'all'):
    """Convert QA dataset folders to qwen-4B-thinking training format.
    
    Args:
        dataset_dir: Path to dataset directory containing q1/, q2/, etc. folders
        output_file: Path to output JSONL file
        include_cot: Whether to include COT reasoning steps in prompts
    """
    examples = []
    skipped = 0
    
    # Get all question folders
    question_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir() and d.name.startswith('q')])
    
    print(f"Found {len(question_dirs)} question folders in {dataset_dir}")
    
    for q_dir in question_dirs:
        # Load required files
        netlist_file = q_dir / f"{q_dir.name}_netlist.txt"
        question_file = q_dir / f"{q_dir.name}_question.txt"
        answer_file = q_dir / f"{q_dir.name}_ta.txt"
        
        # Skip if any required file is missing
        if not netlist_file.exists():
            print(f"Warning: Missing netlist file for {q_dir.name}")
            skipped += 1
            continue
        if not question_file.exists():
            print(f"Warning: Missing question file for {q_dir.name}")
            skipped += 1
            continue
        if not answer_file.exists():
            print(f"Warning: Missing answer file for {q_dir.name}")
            skipped += 1
            continue
        
        # Read files
        try:
            netlist = netlist_file.read_text(encoding='utf-8').strip()
            question = question_file.read_text(encoding='utf-8').strip()
            transfer_function = answer_file.read_text(encoding='utf-8').strip()
        except Exception as e:
            print(f"Error reading files for {q_dir.name}: {e}")
            skipped += 1
            continue
        
        # Skip if empty
        if not netlist or not question or not transfer_function:
            skipped += 1
            continue
        
        # Classify topology and generate COT steps
        try:
            topology = classify_rlc_topology(netlist)
            difficulty = get_difficulty_level(topology, netlist=netlist)
            
            # Filter by difficulty if specified
            if difficulty_filter != 'all' and difficulty != difficulty_filter:
                skipped += 1
                continue
            
            circuit_data = {
                'components': [],
                'voltage_sources': []
            }
            cot_steps = generate_difficulty_specific_steps(topology, circuit_data, netlist) if include_cot else ""
        except Exception as e:
            print(f"Warning: Could not classify topology for {q_dir.name}: {e}")
            topology = "mesh"
            difficulty = "hard"
            
            # Filter by difficulty if specified
            if difficulty_filter != 'all' and difficulty != difficulty_filter:
                skipped += 1
                continue
            
            cot_steps = ""
        
        # Format user message
        if include_cot and cot_steps:
            user_message = f"""Given the following SPICE netlist, determine the transfer function.

Netlist:
```
{netlist}
```

Question: {question}

This circuit has {topology.upper()} topology (difficulty: {difficulty.upper()}).

Follow these steps:
{cot_steps}"""
        else:
            user_message = f"""Given the following SPICE netlist, determine the transfer function.

Netlist:
```
{netlist}
```

Question: {question}"""
        
        # Format assistant message with COT reasoning
        if include_cot and cot_steps:
            assistant_message = f"""<think>
Following the {topology} topology analysis steps:

{cot_steps}

After applying the appropriate method for {topology} circuits, I derive:
</think>

<answer>
{transfer_function}
</answer>"""
        else:
            assistant_message = f"""<think>
Analyzing the circuit netlist and applying circuit analysis techniques to derive the transfer function.
</think>

<answer>
{transfer_function}
</answer>"""
        
        # Create training example
        example = {
            "messages": [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": assistant_message}
            ],
            "topology": topology,
            "difficulty": difficulty,
            "circuit_id": q_dir.name
        }
        
        examples.append(example)
    
    # Save as JSONL (one example per line)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + '\n')
    
    print(f"\nCreated {len(examples)} training examples")
    print(f"Skipped {skipped} examples due to missing files or errors")
    print(f"Output saved to: {output_file}")
    
    # Print statistics
    topology_counts = {}
    for ex in examples:
        topo = ex['topology']
        topology_counts[topo] = topology_counts.get(topo, 0) + 1
    
    print(f"\nTopology distribution:")
    for topo, count in sorted(topology_counts.items()):
        print(f"  {topo}: {count}")
    
    return examples


def main():
    parser = argparse.ArgumentParser(
        description="Prepare training data for qwen-4B-thinking from QA dataset folders"
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        required=True,
        help="Path to dataset directory containing q1/, q2/, etc. folders"
    )
    parser.add_argument(
        "--output_file",
        type=Path,
        default="datasets/qwen_thinking_training.jsonl",
        help="Path to output JSONL file"
    )
    parser.add_argument(
        "--no_cot",
        action="store_true",
        help="Disable COT reasoning steps in prompts"
    )
    parser.add_argument(
        "--difficulty",
        type=str,
        choices=['easy', 'medium', 'hard', 'all'],
        default='all',
        help="Filter examples by difficulty level (easy=series, medium=parallel, hard=mesh, all=no filter)"
    )
    
    args = parser.parse_args()
    
    if not args.dataset_dir.exists():
        print(f"Error: Dataset directory not found: {args.dataset_dir}")
        return 1
    
    create_training_examples(
        args.dataset_dir,
        args.output_file,
        include_cot=not args.no_cot,
        difficulty_filter=args.difficulty
    )
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

