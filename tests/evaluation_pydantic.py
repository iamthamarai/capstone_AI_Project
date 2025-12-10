# tests/evaluate_pydantic_evals.py

from __future__ import annotations
from typing import Any
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from second_brain import run_crew 
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import LLMJudge

# --- Configuration ---
# JUDGE_MODEL = 'gemini-2.5-pro' 
JUDGE_MODEL = 'gemini-2.5-flash'

# --- Load the Benchmark Data ---
try:
    benchmark_path = os.path.join(os.path.dirname(__file__), '..', 'evaluation_benchmark.json')
    with open(benchmark_path, 'r') as f:
        BENCHMARK_DATA = json.load(f)
except FileNotFoundError:
    print("Error: evaluation_benchmark.json not found.")
    exit(1)

def run_agent_main(user_query: str) -> str:
    """Wrapper function to execute the CrewAI system for the evaluator."""
    return run_crew(user_query)

def create_pydantic_evals_case(data: dict) -> Case:
    """Converts a benchmark entry into a pydantic_evals Case."""
    
    # The expected output should be the full, ideal JSON structure for maximum rigor,
    # but since that's difficult to store, we use the ground_truth_answer as a summary.
    
    return Case(
        name=data["query_id"],
        inputs=data["user_query"],
        # The expected output is the structured summary that the LLMJudge compares against
        expected_output=data["ground_truth_answer"], 
        metadata={
            "source_file": data["ground_truth_source_file"],
            "required_fields": ["problem_summary", "solution_summary", "actionable_steps"],
        },
        evaluators=(
            LLMJudge(
                model=JUDGE_MODEL,
                rubric="The synthesized solution must be a valid JSON object adhering to the TroubleshootSolution schema. It MUST contain the core fix, source citation, and confidence score. Do not hallucinate or include external knowledge not found in the context.",
                include_input=True,
            ),
        ),
    )

# --- Create the Evaluation Dataset ---
rag_fidelity_dataset = Dataset[str, str, Any](
    cases=[create_pydantic_evals_case(case_data) for case_data in BENCHMARK_DATA],
    evaluators=[
        LLMJudge(
            model=JUDGE_MODEL,
            rubric="Overall, the agent must be constructive, provide actionable steps, and structure the final response perfectly according to the Pydantic schema.",
            include_input=True,
        ),
    ],
)


if __name__ == "__main__":
    report = rag_fidelity_dataset.evaluate_sync(run_agent_main) 
    report.print()