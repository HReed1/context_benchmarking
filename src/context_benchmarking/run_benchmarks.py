import argparse
import os
import sys
import traceback
from typing import List, Dict, Any

from context_benchmarking.dataset import DatasetLoader, TaskDefinition
from context_benchmarking.simulator import CoderAgentSimulator
from context_benchmarking.analyzer import OfflineAnalyzer
from context_benchmarking.reporter import Reporter


def run_task_scenario(
    task: TaskDefinition,
    scenario: str,
    model_name: str,
    repo_path: str,
    results_dir: str,
    max_steps: int,
    reporter: Reporter,
    analyzer: OfflineAnalyzer,
) -> Dict[str, Any]:
    """
    Orchestrates the execution of a single task under a specific scenario.
    Checks out the task branch, runs the simulator, parses the transcript,
    records metrics, and cleans up.
    """
    scenario = scenario.upper()
    print("\n==================================================")
    print(f"Starting: Task ID '{task.task_id}' | Scenario '{scenario}'")
    print(f"Model: {model_name} | Max Steps: {max_steps}")
    print("==================================================")

    # Define paths
    transcript_path = os.path.join(
        results_dir, f"{task.task_id}_scenario_{scenario.lower()}_transcript.jsonl"
    )

    try:
        # 1. Initialize Simulator
        simulator = CoderAgentSimulator(repo_path=repo_path, model_name=model_name)

        # 2. Run simulation loop
        sim_metrics = simulator.run_simulation(
            task_id=task.task_id,
            scenario=scenario,
            transcript_path=transcript_path,
            max_steps=max_steps,
        )

        # 3. Execute Transcript Analyzer
        savings_report = None
        if os.path.exists(transcript_path):
            print(f"Analyzing transcript at: {transcript_path}")
            savings_report = analyzer.parse_transcript(transcript_path)
            print(f"Analyzed {len(savings_report.events)} read events.")
            print(
                f"Theoretical Token Savings: {savings_report.total_savings_tokens} tokens ({savings_report.savings_percentage:.1f}% reduction)"
            )
        else:
            print("Warning: Transcript file was not created by the simulator.")

        # 4. Map Simulator metrics to Reporter's expected RunMetrics structure
        tests_passed = sim_metrics.get("success", False)
        run_metrics = {
            "input_tokens": sim_metrics.get("input_tokens", 0),
            "output_tokens": sim_metrics.get("output_tokens", 0),
            "total_tokens": sim_metrics.get("input_tokens", 0)
            + sim_metrics.get("output_tokens", 0),
            "latency_seconds": sim_metrics.get("latency", 0.0),
            "tool_call_count": sim_metrics.get("total_tool_calls", 0),
            "exit_code": sim_metrics.get("test_exit_code", -1),
            "tests_passed": tests_passed,
            "error": (
                None
                if tests_passed
                else sim_metrics.get("test_output", "Test execution failed")
            ),
        }

        # 5. Save the run metrics via Reporter
        saved_path = reporter.save_run_metrics(
            scenario=scenario, task_id=task.task_id, metrics=run_metrics
        )
        print(f"Saved run metrics to: {saved_path}")
        return sim_metrics

    except Exception as e:
        print(
            f"CRITICAL ERROR: Failed running simulation for task {task.task_id} (Scenario {scenario}): {e}"
        )
        traceback.print_exc()

        # Save a failure result in reporter so the final comparison report reflects the failure
        error_metrics = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "latency_seconds": 0.0,
            "tool_call_count": 0,
            "exit_code": 1,
            "tests_passed": False,
            "error": f"Execution Crash: {str(e)}",
        }
        reporter.save_run_metrics(
            scenario=scenario, task_id=task.task_id, metrics=error_metrics
        )
        return {"status": "failed", "error": str(e)}


def main(argv: List[str] = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    parser = argparse.ArgumentParser(
        description="Context Benchmarking Harness CLI - Run coding agent evaluations."
    )
    parser.add_argument(
        "--task",
        type=str,
        default="all",
        help="Task ID to execute (e.g. 'small_task') or 'all' to run all tasks.",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        choices=["A", "B", "both"],
        default="both",
        help="Scenario to run: A (text baseline), B (AST-guided), or both.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-2.5-flash",
        help="Gemini model name override (defaults to gemini-2.5-flash).",
    )
    parser.add_argument(
        "--report",
        type=str,
        default="results/scorecard.md",
        help="Output path for the comparison scorecard markdown report.",
    )
    parser.add_argument(
        "--repo-path",
        type=str,
        default=".",
        help="Path to the repository workspace (defaults to current directory).",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory where intermediate result JSON files are stored.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=15,
        help="Maximum reasoning loop steps for the coder simulator.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Purge all existing results in results directory before running.",
    )

    args = parser.parse_args(argv)

    # Normalize paths
    repo_path = os.path.abspath(args.repo_path)
    results_dir = os.path.abspath(os.path.join(repo_path, args.results_dir))
    report_path = os.path.abspath(os.path.join(repo_path, args.report))

    # Handle cleaning
    if args.clean and os.path.exists(results_dir):
        if os.path.exists(
            os.path.join(results_dir, "pyproject.toml")
        ) or os.path.exists(os.path.join(results_dir, "package.json")):
            print(
                "Error: results directory contains critical project files...",
                file=sys.stderr,
            )
            return 1
        print(f"Purging existing results in: {results_dir}")
        for filename in os.listdir(results_dir):
            if filename.endswith(".json") or filename.endswith(".jsonl"):
                try:
                    os.remove(os.path.join(results_dir, filename))
                except OSError as e:
                    print(f"Warning: Could not remove {filename}: {e}")

    os.makedirs(results_dir, exist_ok=True)

    # 1. Load Dataset
    tasks_file = os.path.join(repo_path, "data", "tasks.json")
    if not os.path.exists(tasks_file):
        print(f"Error: Tasks dataset not found at: {tasks_file}", file=sys.stderr)
        return 1

    try:
        loader = DatasetLoader(tasks_file_path=tasks_file)
    except Exception as e:
        print(f"Error: Failed to load dataset: {e}", file=sys.stderr)
        return 1

    # 2. Select Tasks
    if args.task == "all":
        tasks_to_run = loader.list_tasks()
    else:
        try:
            tasks_to_run = [loader.get_task(args.task)]
        except KeyError:
            print(
                f"Error: Task ID '{args.task}' not found in dataset.", file=sys.stderr
            )
            return 1

    if not tasks_to_run:
        print("Warning: No tasks selected to run.", file=sys.stderr)
        return 0

    # 3. Select Scenarios
    if args.scenario == "both":
        scenarios_to_run = ["A", "B"]
    else:
        scenarios_to_run = [args.scenario.upper()]

    # 4. Instantiate Reporter and Analyzer
    reporter = Reporter(results_dir=results_dir, repo_path=repo_path)
    analyzer = OfflineAnalyzer(repo_path=repo_path)

    # 5. Orchestrate runs
    print(f"Selected tasks: {[t.task_id for t in tasks_to_run]}")
    print(f"Selected scenarios: {scenarios_to_run}")

    exit_code = 0
    for task in tasks_to_run:
        for scenario in scenarios_to_run:
            res = run_task_scenario(
                task=task,
                scenario=scenario,
                model_name=args.model,
                repo_path=repo_path,
                results_dir=results_dir,
                max_steps=args.max_steps,
                reporter=reporter,
                analyzer=analyzer,
            )
            if isinstance(res, dict) and res.get("status") == "failed":
                exit_code = 1

    # 6. Generate and write the comparison report
    print(f"\nWriting final comparison report to: {report_path}")
    try:
        reporter.write_markdown_report(report_path)
        print("Benchmarking report scorecard written successfully.")
    except Exception as e:
        print(f"Error: Failed to write scorecard report: {e}", file=sys.stderr)
        return 1

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
