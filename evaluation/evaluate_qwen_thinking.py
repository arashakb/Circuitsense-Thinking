#!/usr/bin/env python3
"""Evaluate qwen-4B-thinking (base or fine-tuned) on RLC circuit transfer function questions.

Text-only evaluation - no images required.
"""

import json
import argparse
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import sys
import os
import re
from typing import Dict, List, Tuple, Optional
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.circuit_classifier import classify_rlc_topology, get_difficulty_level
from utils.cot_generator import generate_difficulty_specific_steps
from evaluation.benchmark_symbolic_equations import SymbolicEquationBenchmark


class QwenThinkingEvaluator:
    """Evaluator for qwen-4B-thinking models."""
    
    def __init__(self, model_path: str, use_4bit: bool = False, device_map: str = "auto"):
        self.model_path = model_path
        print(f"Loading model from: {model_path}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, 
            trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        model_kwargs = {
            "device_map": device_map,
            "dtype": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            "trust_remote_code": True,
        }
        
        if use_4bit:
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["quantization_config"] = bnb_config
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            **model_kwargs
        )
        self.model.eval()
        
        # Initialize equation comparator
        self.equation_benchmark = SymbolicEquationBenchmark(init_model=False)
        
        print("Model loaded successfully")
    
    def generate_response(self, prompt: str, max_new_tokens: int = 16000, temperature: float = 0.1) -> str:
        """Generate response from the model."""
        # Add system message to discourage filler words and guide behavior
        system_message = """You are an expert electrical engineer. Be direct and concise in your reasoning. 
Avoid filler words like "Hmm", "Wait", "Okay", "Let me", "So", "Well". 
Focus on mathematical steps and circuit analysis. Complete your reasoning and always provide the final answer."""
        
        # Format for Qwen chat template with system message
        formatted_prompt = (
            f"<|im_start|>system\n{system_message}<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        
        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048  # Keep input context reasonable
        ).to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,  # Increased from 512 to 2048
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.1,  # Discourage repetitive filler words
            )
        
        # Decode only the new tokens
        generated_text = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        
        return generated_text.strip()
    
    def validate_and_parse_expression(self, text: str) -> Tuple[Optional[sp.Expr], Optional[str]]:
        """Validate and parse expression, returning (expr, error_message)."""
        if not text or not text.strip():
            return None, "Empty expression"
        
        # Quick validation
        if not self._is_valid_expression(text):
            return None, "Invalid expression format"
        
        try:
            # Use the same preprocessing as benchmark
            preprocessed = self.equation_benchmark.preprocess_for_sympy(text)
            
            # Collect symbols
            token_pattern = re.compile(r"\b[A-Za-z][A-Za-z0-9_]*\b")
            reserved = {"s", "I", "E", "pi", "oo", "zoo", "nan", "O", "ComplexInfinity"}
            names = set()
            for tok in token_pattern.findall(preprocessed):
                if tok not in reserved:
                    names.add(tok)
            
            local_dict = {name: sp.Symbol(name) for name in names}
            
            # Parse with transformations
            transformations = standard_transformations + (
                implicit_multiplication_application,
                convert_xor,
            )
            
            expr = parse_expr(preprocessed, transformations=transformations, 
                             evaluate=False, local_dict=local_dict)
            
            # Validate that we got an expression, not a tuple
            if isinstance(expr, tuple):
                return None, f"Parser returned tuple instead of expression: {expr}"
            
            if not isinstance(expr, (sp.Expr, sp.Basic)):
                return None, f"Parser returned non-expression type: {type(expr)}"
            
            return expr, None
            
        except Exception as e:
            return None, f"Parsing error: {str(e)}"
    
    def _is_valid_expression(self, text: str) -> bool:
        """Check if text looks like a valid mathematical expression."""
        if not text or len(text) < 2:
            return False
        
        # Must contain some mathematical content
        if not re.search(r'[A-Za-z0-9+\-*/()s]', text):
            return False
        
        # Should not be just reasoning text
        reasoning_keywords = [
            'wait', 'hmm', 'maybe', 'perhaps', 'question', 'problem',
            'transfer function', 'output', 'input', 'voltage', 'current',
            'node', 'component', 'circuit', 'spice'
        ]
        text_lower = text.lower()
        if any(keyword in text_lower for keyword in reasoning_keywords):
            # Allow if it's part of a valid expression (e.g., "transfer function H(s) = ...")
            if '=' not in text or not re.search(r'[+\-*/()]', text):
                return False
        
        # Should have balanced parentheses
        if text.count('(') != text.count(')'):
            return False
        
        # Should not be just a variable name or ratio notation
        invalid_patterns = [
            r'^V_out\(s\)\s*/\s*V_in\(s\)$',
            r'^V_out\s*/\s*V_in$',
            r'^V\d+\(s\)\s*/\s*V\d+\(s\)$',  # V3(s) / V1(s) with spaces
            r'^H\(s\)$',
            r'^[A-Za-z]\w*\(s\)\s*/\s*[A-Za-z]\w*\(s\)$',  # Generic ratio notation with (s), allows digits
            r'^[A-Za-z]\w*\s*/\s*[A-Za-z]\w*$',  # Generic ratio notation without (s), allows digits
            r'^V\d+\s*/\s*V\d+$',  # V3 / V1 (without parentheses)
        ]
        for pattern in invalid_patterns:
            if re.match(pattern, text.strip(), re.IGNORECASE):
                return False
        
        # Try a quick SymPy parse test (without full evaluation)
        try:
            # Just check if it can be parsed, don't evaluate
            sp.sympify(text, evaluate=False)
            return True
        except:
            return False
    
    def extract_answer(self, response: str) -> str:
        """Extract transfer function from model response with validation."""
        # Step 1: Try to find <answer> tags (most reliable)
        answer_match = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL | re.IGNORECASE)
        if answer_match:
            answer = answer_match.group(1).strip()
            # Remove H(s) = prefix if present
            answer = re.sub(r"^H\(s\)\s*=\s*", "", answer, flags=re.IGNORECASE).strip()
            if self._is_valid_expression(answer):
                return answer
        
        # Step 2: Look for H(s) = pattern
        h_patterns = [
            r"H\(s\)\s*=\s*([^\n]+)",  # H(s) = expression
            r"transfer\s+function[:\s]*H\(s\)\s*=\s*([^\n]+)",  # "transfer function H(s) = ..."
            r"H\(s\)\s*=\s*([^=]+?)(?:\n|$)",  # H(s) = ... (until newline or end)
        ]
        for pattern in h_patterns:
            match = re.search(pattern, response, re.IGNORECASE | re.MULTILINE)
            if match:
                answer = match.group(1).strip()
                # Clean up common prefixes/suffixes
                answer = re.sub(r"^(?:is|equals?|:)\s*", "", answer, flags=re.IGNORECASE)
                answer = re.sub(r"\s*(?:where|given|assuming).*$", "", answer, flags=re.IGNORECASE | re.DOTALL)
                if self._is_valid_expression(answer):
                    return answer
        
        # Step 3: Look for common transfer function patterns
        # Pattern: fraction or ratio expressions
        fraction_patterns = [
            r"([+-]?\d*[A-Za-z]+\d*(?:\*[A-Za-z]+\d*)*\s*/\s*[A-Za-z]+\d*(?:\*[A-Za-z]+\d*)*)",  # Simple fraction
            r"\(([^)]+)\)\s*/\s*\(([^)]+)\)",  # (num)/(den)
            r"([+-]?[^/\n]+)\s*/\s*([^/\n]+)",  # num/den
        ]
        for pattern in fraction_patterns:
            matches = re.findall(pattern, response)
            if matches:
                # Take the last match (most likely the final answer)
                if isinstance(matches[-1], tuple):
                    answer = f"({matches[-1][0]})/({matches[-1][1]})"
                else:
                    answer = matches[-1]
                if self._is_valid_expression(answer):
                    return answer
        
        # Step 4: Last resort - find last line with mathematical content
        lines = [l.strip() for l in response.split('\n') if l.strip()]
        for line in reversed(lines):
            # Skip lines that are clearly reasoning/questions
            if any(skip in line.lower() for skip in ['wait', 'hmm', 'maybe', 'perhaps', 'question', 'problem says']):
                continue
            # Look for lines with = and mathematical symbols
            if '=' in line and re.search(r'[+\-*/()s]', line):
                # Extract RHS of equation
                parts = line.split('=', 1)
                if len(parts) == 2:
                    answer = parts[1].strip()
                    # Remove trailing punctuation/commentary
                    answer = re.sub(r'[;:.,]\s*$', '', answer)
                    if self._is_valid_expression(answer):
                        return answer
        
        # If nothing found, return empty string (will be marked as incorrect)
        return ""
    
    def evaluate_question(self, question_dir: Path) -> Dict:
        """Evaluate a single question."""
        question_num = question_dir.name
        
        # Load question data
        netlist_file = question_dir / f"{question_num}_netlist.txt"
        question_file = question_dir / f"{question_num}_question.txt"
        answer_file = question_dir / f"{question_num}_ta.txt"
        
        if not all(f.exists() for f in [netlist_file, question_file, answer_file]):
            return {"error": "Missing files"}
        
        netlist = netlist_file.read_text().strip()
        question = question_file.read_text().strip()
        correct_answer = answer_file.read_text().strip()
        
        # Classify topology and generate COT steps
        topology = classify_rlc_topology(netlist)
        difficulty = get_difficulty_level(topology, netlist=netlist)
        circuit_data = {'components': [], 'voltage_sources': []}
        cot_steps = generate_difficulty_specific_steps(topology, circuit_data, netlist)
        
        # Build prompt with more direct instructions
        prompt = f"""Given the following SPICE netlist, determine the transfer function.

        Netlist:
        ```
        {netlist}
        ```

        Question: {question}

        Circuit topology: {topology.upper()} (difficulty: {difficulty.upper()}).

        **Instructions:**
        - Be direct and mathematical. Avoid conversational filler words.
        - Show concise reasoning steps, then provide the final answer.
        - Use exact component labels from the netlist (e.g., C2, R3, L2).

        **Solution steps:**
        {cot_steps}

        **Response format (strictly follow this structure):**

        `<think>`
        [Concise mathematical reasoning - identify components, define impedances, apply circuit laws, solve equations]
        `</think>`

        <answer>
        H(s) = [your transfer function expression using component labels from netlist]
        </answer>

        **Important:**
        - Use * for multiplication, / for division
        - Use parentheses for grouping
        - Express impedances: R for resistors, 1/(s*C) for capacitors, s*L for inductors
        - Simplify to standard form
        - Complete your answer - do not leave it incomplete"""
        
        # Generate response
        response = self.generate_response(prompt)
        predicted_answer = self.extract_answer(response)
        
        # Validate extracted answer before comparison
        if not predicted_answer:
            return {
                "question": question_num,
                "topology": topology,
                "difficulty": difficulty,
                "predicted": "",
                "correct": correct_answer,
                "is_correct": False,
                "details": "No valid answer extracted from response",
                "response": response
            }
        
        # Try to parse the predicted answer first
        pred_expr, parse_error = self.validate_and_parse_expression(predicted_answer)
        if pred_expr is None:
            return {
                "question": question_num,
                "topology": topology,
                "difficulty": difficulty,
                "predicted": predicted_answer,
                "correct": correct_answer,
                "is_correct": False,
                "details": f"Failed to parse predicted answer: {parse_error}",
                "response": response
            }
        
        # Now compare with correct answer
        is_correct, details = self.equation_benchmark.compare_with_global_timeout(
            predicted_answer, 
            correct_answer
        )
        
        return {
            "question": question_num,
            "topology": topology,
            "difficulty": difficulty,
            "predicted": predicted_answer,
            "correct": correct_answer,
            "is_correct": is_correct,
            "details": details,
            "response": response  # Truncate for storage
        }
    
    def evaluate_dataset(self, dataset_dir: Path, max_samples: Optional[int] = None) -> Dict:
        """Evaluate on entire dataset."""
        if not dataset_dir.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {dataset_dir}\n"
                f"Please create the QA dataset first using:\n"
                f"  PYTHONPATH=. python scripts/create_symbolic_equations_dataset.py --input_dir <dataset_dir>"
            )
        
        question_dirs = sorted([
            d for d in dataset_dir.iterdir() 
            if d.is_dir() and d.name.startswith('q')
        ])
        
        if not question_dirs:
            raise ValueError(
                f"No question directories (q1/, q2/, etc.) found in {dataset_dir}\n"
                f"Please create the QA dataset first using:\n"
                f"  PYTHONPATH=. python scripts/create_symbolic_equations_dataset.py --input_dir <dataset_dir>"
            )
        
        if max_samples:
            question_dirs = question_dirs[:max_samples]
        
        results = []
        correct_count = 0
        total_count = 0
        
        for q_dir in tqdm(question_dirs, desc="Evaluating"):
            result = self.evaluate_question(q_dir)
            if "error" not in result:
                results.append(result)
                if result["is_correct"] is True:
                    correct_count += 1
                if result["is_correct"] is not None:
                    total_count += 1
        
        accuracy = correct_count / total_count if total_count > 0 else 0.0
        
        # Group by difficulty
        by_difficulty = {}
        for r in results:
            diff = r.get("difficulty", "unknown")
            if diff not in by_difficulty:
                by_difficulty[diff] = {"correct": 0, "total": 0}
            if r["is_correct"] is True:
                by_difficulty[diff]["correct"] += 1
            if r["is_correct"] is not None:
                by_difficulty[diff]["total"] += 1
        
        difficulty_accuracies = {
            k: v["correct"] / v["total"] if v["total"] > 0 else 0.0
            for k, v in by_difficulty.items()
        }
        
        return {
            "total_questions": len(results),
            "correct": correct_count,
            "total_evaluated": total_count,
            "accuracy": accuracy,
            "by_difficulty": difficulty_accuracies,
            "results": results
        }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate qwen-4B-thinking on RLC circuit questions"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to model (base model name or fine-tuned checkpoint)"
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        required=True,
        help="Path to evaluation dataset directory (containing q1/, q2/, etc.)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Path to save evaluation results JSON"
    )
    parser.add_argument(
        "--use_4bit",
        action="store_true",
        help="Use 4-bit quantization"
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        help="Limit number of samples to evaluate"
    )
    parser.add_argument(
        "--device_map",
        type=str,
        default="auto",
        help="Device map for multi-GPU (default: auto)"
    )
    
    args = parser.parse_args()
    
    # Evaluate
    evaluator = QwenThinkingEvaluator(
        args.model_path,
        use_4bit=args.use_4bit,
        device_map=args.device_map
    )
    
    results = evaluator.evaluate_dataset(args.dataset_dir, max_samples=args.max_samples)
    
    # Print summary
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    print(f"Total Questions: {results['total_questions']}")
    print(f"Correct: {results['correct']}")
    print(f"Total Evaluated: {results['total_evaluated']}")
    print(f"Overall Accuracy: {results['accuracy']:.2%}")
    print("\nBy Difficulty:")
    for diff, acc in results['by_difficulty'].items():
        print(f"  {diff}: {acc:.2%}")
    print("="*70)
    
    # Save results
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {args.output}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

