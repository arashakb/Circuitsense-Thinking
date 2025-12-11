#!/usr/bin/env python3
"""Balance dataset by difficulty level.

Takes symbolic_equations.json and creates balanced subsets or filters by difficulty.
Can also show statistics about difficulty distribution.
"""

import json
import argparse
from pathlib import Path
from collections import Counter


def analyze_distribution(input_file):
    """Analyze difficulty distribution in dataset."""
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    results = data.get('results', [])
    
    # Count by difficulty
    difficulties = [r.get('difficulty_level', 'hard') for r in results]
    topologies = [r.get('topology', 'mesh') for r in results]
    
    diff_counts = Counter(difficulties)
    topo_counts = Counter(topologies)
    
    print(f"\nDataset: {input_file}")
    print(f"Total circuits: {len(results)}")
    print(f"\nDifficulty distribution:")
    for diff in ['easy', 'medium', 'hard']:
        count = diff_counts.get(diff, 0)
        pct = (count / len(results) * 100) if results else 0
        print(f"  {diff:6s}: {count:4d} ({pct:5.1f}%)")
    
    print(f"\nTopology distribution:")
    for topo in ['series', 'parallel', 'mesh']:
        count = topo_counts.get(topo, 0)
        pct = (count / len(results) * 100) if results else 0
        print(f"  {topo:8s}: {count:4d} ({pct:5.1f}%)")
    
    return diff_counts, topo_counts


def balance_dataset(input_file, output_file, 
                   easy_count=None, medium_count=None, hard_count=None,
                   difficulty_filter=None):
    """Balance or filter dataset by difficulty.
    
    Args:
        input_file: Path to input symbolic_equations.json
        output_file: Path to output balanced symbolic_equations.json
        easy_count: Number of easy examples to keep (None = keep all)
        medium_count: Number of medium examples to keep (None = keep all)
        hard_count: Number of hard examples to keep (None = keep all)
        difficulty_filter: Filter to single difficulty ('easy', 'medium', 'hard', or None)
    """
    
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    results = data.get('results', [])
    
    # Group by difficulty
    by_difficulty = {'easy': [], 'medium': [], 'hard': []}
    
    for result in results:
        difficulty = result.get('difficulty_level', 'hard')
        if difficulty in by_difficulty:
            by_difficulty[difficulty].append(result)
    
    print(f"\nOriginal distribution:")
    for diff, items in by_difficulty.items():
        print(f"  {diff}: {len(items)}")
    
    # Filter or balance
    if difficulty_filter and difficulty_filter != "all":
        filtered = by_difficulty.get(difficulty_filter, [])
        print(f"\nFiltered to {difficulty_filter}: {len(filtered)} examples")
        balanced_results = filtered
    else:
        # Balance to requested counts
        counts = {
            'easy': easy_count if easy_count is not None else len(by_difficulty['easy']),
            'medium': medium_count if medium_count is not None else len(by_difficulty['medium']),
            'hard': hard_count if hard_count is not None else len(by_difficulty['hard'])
        }
        
        balanced_results = []
        for diff in ['easy', 'medium', 'hard']:
            items = by_difficulty[diff][:counts[diff]]
            balanced_results.extend(items)
            print(f"Selected {len(items)} {diff} examples (requested: {counts[diff]})")
    
    # Save balanced dataset
    balanced_data = {
        'results': balanced_results,
        'metadata': {
            'original_count': len(results),
            'balanced_count': len(balanced_results),
            'distribution': dict(Counter([r.get('difficulty_level', 'hard') for r in balanced_results]))
        }
    }
    
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(balanced_data, f, indent=2)
    
    print(f"\nBalanced dataset saved to: {output_file}")
    print(f"Final distribution:")
    final_dist = Counter([r.get('difficulty_level', 'hard') for r in balanced_results])
    for diff in ['easy', 'medium', 'hard']:
        count = final_dist.get(diff, 0)
        print(f"  {diff}: {count}")
    
    return balanced_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Balance or filter dataset by difficulty level"
    )
    parser.add_argument(
        '--input_file',
        type=Path,
        required=True,
        help='Path to input symbolic_equations.json'
    )
    parser.add_argument(
        '--output_file',
        type=Path,
        help='Path to output balanced symbolic_equations.json (required unless --stats-only)'
    )
    parser.add_argument(
        '--stats-only',
        action='store_true',
        help='Only show statistics, do not create balanced dataset'
    )
    parser.add_argument(
        '--difficulty',
        type=str,
        choices=['easy', 'medium', 'hard', 'all'],
        default='all',
        help='Filter to single difficulty level (overrides count arguments)'
    )
    parser.add_argument(
        '--easy_count',
        type=int,
        help='Number of easy examples to keep (None = keep all)'
    )
    parser.add_argument(
        '--medium_count',
        type=int,
        help='Number of medium examples to keep (None = keep all)'
    )
    parser.add_argument(
        '--hard_count',
        type=int,
        help='Number of hard examples to keep (None = keep all)'
    )
    
    args = parser.parse_args()
    
    if not args.input_file.exists():
        print(f"Error: Input file not found: {args.input_file}")
        exit(1)
    
    # Show statistics
    analyze_distribution(args.input_file)
    
    # Balance/filter if requested
    if not args.stats_only:
        if not args.output_file:
            print("\nError: --output_file is required unless --stats-only is used")
            exit(1)
        
        balance_dataset(
            args.input_file,
            args.output_file,
            args.easy_count,
            args.medium_count,
            args.hard_count,
            args.difficulty
        )

