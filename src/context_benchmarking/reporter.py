import os
import json
import glob
from typing import Dict, Any, Optional
from pydantic import BaseModel
from context_benchmarking.analyzer import OfflineAnalyzer


class RunMetrics(BaseModel):
    task_id: str
    scenario: str  # "A" or "B"
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_seconds: float = 0.0
    tool_call_count: int = 0
    exit_code: int = 0
    tests_passed: bool = False
    error: Optional[str] = None


class TaskResultEnvelope(BaseModel):
    task_id: str
    scenario_a: Optional[RunMetrics] = None
    scenario_b: Optional[RunMetrics] = None

    @property
    def is_complete(self) -> bool:
        return self.scenario_a is not None and self.scenario_b is not None

    @property
    def token_savings(self) -> int:
        if self.is_complete:
            return self.scenario_a.total_tokens - self.scenario_b.total_tokens
        return 0

    @property
    def token_savings_pct(self) -> float:
        if self.is_complete and self.scenario_a.total_tokens > 0:
            return (self.token_savings / self.scenario_a.total_tokens) * 100.0
        return 0.0

    @property
    def latency_reduction(self) -> float:
        if self.is_complete:
            return self.scenario_a.latency_seconds - self.scenario_b.latency_seconds
        return 0.0

    @property
    def latency_reduction_pct(self) -> float:
        if self.is_complete and self.scenario_a.latency_seconds > 0:
            return (self.latency_reduction / self.scenario_a.latency_seconds) * 100.0
        return 0.0

    @property
    def tool_call_reduction(self) -> int:
        if self.is_complete:
            return self.scenario_a.tool_call_count - self.scenario_b.tool_call_count
        return 0

    @property
    def tool_call_reduction_pct(self) -> float:
        if self.is_complete and self.scenario_a.tool_call_count > 0:
            return (self.tool_call_reduction / self.scenario_a.tool_call_count) * 100.0
        return 0.0


class Reporter:
    """
    Collects, saves, and aggregates run metrics to generate markdown scorecard reports.
    """

    def __init__(self, results_dir: str = "results", repo_path: str = "."):
        self.results_dir = os.path.abspath(results_dir)
        self.repo_path = os.path.abspath(repo_path)
        os.makedirs(self.results_dir, exist_ok=True)

    def save_run_metrics(
        self, scenario: str, task_id: str, metrics: Dict[str, Any]
    ) -> str:
        """
        Saves the metrics for a given task run to a JSON file.

        Args:
            scenario: "A" or "B"
            task_id: Unique task identifier (e.g. "small_task")
            metrics: Dict containing input_tokens, output_tokens, total_tokens, latency_seconds,
                     tool_call_count, exit_code, tests_passed, error.

        Returns:
            str: Path to the saved file.
        """
        scenario = scenario.upper()
        if scenario not in ("A", "B"):
            raise ValueError(f"Scenario must be 'A' or 'B', got '{scenario}'")

        input_tokens = metrics.get("input_tokens", 0)
        output_tokens = metrics.get("output_tokens", 0)
        total_tokens = metrics.get("total_tokens", input_tokens + output_tokens)

        run_metrics = RunMetrics(
            task_id=task_id,
            scenario=scenario,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_seconds=metrics.get("latency_seconds", 0.0),
            tool_call_count=metrics.get("tool_call_count", 0),
            exit_code=metrics.get("exit_code", 1),
            tests_passed=metrics.get("tests_passed", False),
            error=metrics.get("error"),
        )

        filename = f"{task_id}_scenario_{scenario.lower()}.json"
        filepath = os.path.join(self.results_dir, filename)

        with open(filepath, "w") as f:
            f.write(run_metrics.model_dump_json(indent=2))

        return filepath

    def load_all_results(self) -> Dict[str, TaskResultEnvelope]:
        """
        Scans the results directory and groups Scenario A and B metrics by task_id.
        """
        pattern = os.path.join(self.results_dir, "*_scenario_*.json")
        files = glob.glob(pattern)

        envelopes: Dict[str, TaskResultEnvelope] = {}

        for file_path in files:
            try:
                with open(file_path, "r") as f:
                    data = json.load(f)

                run_metrics = RunMetrics(**data)
                task_id = run_metrics.task_id

                if task_id not in envelopes:
                    envelopes[task_id] = TaskResultEnvelope(task_id=task_id)

                if run_metrics.scenario == "A":
                    envelopes[task_id].scenario_a = run_metrics
                elif run_metrics.scenario == "B":
                    envelopes[task_id].scenario_b = run_metrics
            except Exception as e:
                print(f"Warning: Failed to load/parse results file '{file_path}': {e}")

        return envelopes

    def generate_markdown_report(self) -> str:
        """
        Generates a summary markdown report comparing Scenario A and Scenario B.
        """
        envelopes = self.load_all_results()
        if not envelopes:
            return (
                "# Context Benchmarking Scorecard\n\n"
                "No benchmark results found in results directory.\n"
            )

        # Separate complete comparison tasks from incomplete ones
        complete_tasks = {tid: env for tid, env in envelopes.items() if env.is_complete}
        incomplete_tasks = {
            tid: env for tid, env in envelopes.items() if not env.is_complete
        }

        # Global aggregate metrics (only for completed comparisons)
        total_a_input = 0
        total_a_output = 0
        total_a_total = 0
        total_a_latency = 0.0
        total_a_tools = 0
        total_a_passed = 0
        total_a_runs = 0

        total_b_input = 0
        total_b_output = 0
        total_b_total = 0
        total_b_latency = 0.0
        total_b_tools = 0
        total_b_passed = 0
        total_b_runs = 0

        for env in complete_tasks.values():
            a = env.scenario_a
            b = env.scenario_b

            total_a_input += a.input_tokens
            total_a_output += a.output_tokens
            total_a_total += a.total_tokens
            total_a_latency += a.latency_seconds
            total_a_tools += a.tool_call_count
            total_a_runs += 1
            if a.tests_passed:
                total_a_passed += 1

            total_b_input += b.input_tokens
            total_b_output += b.output_tokens
            total_b_total += b.total_tokens
            total_b_latency += b.latency_seconds
            total_b_tools += b.tool_call_count
            total_b_runs += 1
            if b.tests_passed:
                total_b_passed += 1

        lines = []
        lines.append("# Context Benchmarking Scorecard")
        lines.append("")

        if complete_tasks:
            # Summary Table
            lines.append("## Executive Summary (Actual Runs)")
            lines.append("")
            lines.append(
                "| Metric | Scenario A (Text Baseline) | Scenario B (AST-Guided) | Savings / Reduction | % Change |"
            )
            lines.append("| --- | --- | --- | --- | --- |")

            def format_change_row(label, val_a, val_b, is_time=False):
                diff = val_a - val_b
                pct = (diff / val_a * 100.0) if val_a > 0 else 0.0
                sign = "-" if diff >= 0 else "+"
                abs_diff = abs(diff)

                if is_time:
                    a_str = f"{val_a:.2f}s"
                    b_str = f"{val_b:.2f}s"
                    diff_str = f"{abs_diff:.2f}s"
                else:
                    a_str = f"{val_a:,}"
                    b_str = f"{val_b:,}"
                    diff_str = f"{abs_diff:,}"

                pct_str = f"{sign}{abs(pct):.1f}%" if val_a > 0 else "0.0%"
                return f"| **{label}** | {a_str} | {b_str} | {diff_str} | {pct_str} |"

            lines.append(
                format_change_row("Total Input Tokens", total_a_input, total_b_input)
            )
            lines.append(
                format_change_row("Total Output Tokens", total_a_output, total_b_output)
            )
            lines.append(
                format_change_row("Total Tokens", total_a_total, total_b_total)
            )
            lines.append(
                format_change_row(
                    "Total API Latency", total_a_latency, total_b_latency, is_time=True
                )
            )
            lines.append(
                format_change_row("Total Tool Calls", total_a_tools, total_b_tools)
            )

            success_rate_a = (
                (total_a_passed / total_a_runs * 100.0) if total_a_runs > 0 else 0.0
            )
            success_rate_b = (
                (total_b_passed / total_b_runs * 100.0) if total_b_runs > 0 else 0.0
            )
            lines.append(
                f"| **Success Rate (Correctness)** | {total_a_passed}/{total_a_runs} ({success_rate_a:.1f}%) | {total_b_passed}/{total_b_runs} ({success_rate_b:.1f}%) | - | - |"
            )
            lines.append("")

        # Theoretical Context Read Savings
        if complete_tasks:
            lines.append("## Theoretical Context Read Savings")
            lines.append("")
            for tid in sorted(complete_tasks.keys()):
                lines.append(f"### Task: `{tid}` — File Read Optimization Details")
                lines.append("")
                transcript_name = f"{tid}_scenario_a_transcript.jsonl"
                transcript_path = os.path.join(self.results_dir, transcript_name)
                if os.path.exists(transcript_path):
                    analyzer = OfflineAnalyzer(repo_path=self.repo_path)
                    savings_report = analyzer.parse_transcript(transcript_path)
                    lines.append(savings_report.to_markdown())
                else:
                    lines.append(
                        f"Warning: Transcript file '{transcript_name}' not found."
                    )
                lines.append("")

        # Detailed Task Comparison Table
        lines.append("## Task Comparison Breakdown")
        lines.append("")
        lines.append(
            "| Task ID | Scenario | Success | Input Tokens | Output Tokens | Total Tokens | API Latency | Tool Calls |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")

        for tid in sorted(envelopes.keys()):
            env = envelopes[tid]

            if env.scenario_a:
                a = env.scenario_a
                status_a = "✅ (0)" if a.tests_passed else f"❌ ({a.exit_code})"
                lines.append(
                    f"| `{tid}` | Scenario A | {status_a} | {a.input_tokens:,} | {a.output_tokens:,} | {a.total_tokens:,} | {a.latency_seconds:.2f}s | {a.tool_call_count} |"
                )
            else:
                lines.append(f"| `{tid}` | Scenario A | N/A | - | - | - | - | - |")

            if env.scenario_b:
                b = env.scenario_b
                status_b = "✅ (0)" if b.tests_passed else f"❌ ({b.exit_code})"
                lines.append(
                    f"| | Scenario B | {status_b} | {b.input_tokens:,} | {b.output_tokens:,} | {b.total_tokens:,} | {b.latency_seconds:.2f}s | {b.tool_call_count} |"
                )
            else:
                lines.append("| | Scenario B | N/A | - | - | - | - | - |")

        lines.append("")

        # Task Details Section
        lines.append("## Task Details")
        lines.append("")
        for tid in sorted(complete_tasks.keys()):
            env = complete_tasks[tid]
            lines.append(f"### Task: `{tid}`")
            lines.append(
                f"- **Scenario A (Baseline):** {'Passed ✅' if env.scenario_a.tests_passed else 'Failed ❌'} (Exit code: {env.scenario_a.exit_code})"
            )
            lines.append(
                f"- **Scenario B (AST-Guided):** {'Passed ✅' if env.scenario_b.tests_passed else 'Failed ❌'} (Exit code: {env.scenario_b.exit_code})"
            )
            lines.append(
                f"- **Token Savings:** {env.token_savings:,} tokens ({env.token_savings_pct:.1f}% reduction)"
            )
            lines.append(
                f"- **API Latency Reduction:** {env.latency_reduction:.2f}s ({env.latency_reduction_pct:.1f}% reduction)"
            )
            lines.append(
                f"- **Tool Call Reduction:** {env.tool_call_reduction} calls ({env.tool_call_reduction_pct:.1f}% reduction)"
            )
            if env.scenario_a.error or env.scenario_b.error:
                lines.append("- **Errors:**")
                if env.scenario_a.error:
                    lines.append(f"  - Scenario A: {env.scenario_a.error}")
                if env.scenario_b.error:
                    lines.append(f"  - Scenario B: {env.scenario_b.error}")
            lines.append("")

        if incomplete_tasks:
            lines.append("## Incomplete Tasks")
            lines.append("")
            for tid in sorted(incomplete_tasks.keys()):
                env = incomplete_tasks[tid]
                scenarios_present = []
                if env.scenario_a:
                    scenarios_present.append("Scenario A")
                if env.scenario_b:
                    scenarios_present.append("Scenario B")
                lines.append(
                    f"- `{tid}`: Missing { 'Scenario B' if 'Scenario A' in scenarios_present else 'Scenario A' } (only {', '.join(scenarios_present)} run)"
                )
            lines.append("")

        return "\n".join(lines)

    def write_markdown_report(self, output_path: str) -> None:
        """
        Generates the markdown report and writes it to the specified output file.
        """
        report_content = self.generate_markdown_report()
        dir_name = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(dir_name, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(report_content)
