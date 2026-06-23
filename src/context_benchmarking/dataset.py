import json
import os
from typing import List, Dict, Optional
from pydantic import BaseModel, Field, ValidationError


class DatasetError(Exception):
    """Base exception for dataset loading and validation errors."""

    pass


class TaskValidationError(DatasetError):
    """Raised when task data fails schema validation."""

    pass


class TaskDefinition(BaseModel):
    task_id: str = Field(..., description="Unique identifier for the task.")
    name: str = Field(..., description="Name of the task.")
    size: str = Field(
        ..., description="Size classification (e.g., small, medium, large)."
    )
    difficulty: str = Field(
        ..., description="Difficulty level (e.g., easy, medium, hard)."
    )
    description: str = Field(
        ..., description="Detailed description of the task requirements."
    )
    branch_name: str = Field(
        ..., description="Git branch name associated with the task."
    )
    files_to_modify: List[str] = Field(
        default_factory=list, description="List of files that need modification."
    )
    test_commands: List[str] = Field(
        default_factory=list,
        description="List of commands to execute tests for this task.",
    )
    instructions: str = Field(
        ..., description="Instructions provided to the agent for completing the task."
    )


class DatasetLoader:
    """
    Loads, parses, and validates the benchmarking tasks dataset from a tasks.json file.
    """

    def __init__(self, tasks_file_path: Optional[str] = None):
        """
        Initializes the DatasetLoader with a path to tasks.json.
        If no path is provided, looks in standard locations.
        """
        if tasks_file_path is None:
            # Default to the expected location relative to the project root
            self.tasks_file_path = os.path.abspath(
                os.path.join(
                    os.path.dirname(__file__), "..", "..", "data", "tasks.json"
                )
            )
        else:
            self.tasks_file_path = os.path.abspath(tasks_file_path)

        self.tasks: Dict[str, TaskDefinition] = {}
        self.load()

    def load(self) -> None:
        """
        Loads the JSON file and validates all task definitions.
        """
        if not os.path.exists(self.tasks_file_path):
            raise FileNotFoundError(
                f"Tasks dataset file not found at: {self.tasks_file_path}"
            )

        try:
            with open(self.tasks_file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise DatasetError(f"Invalid JSON syntax in {self.tasks_file_path}: {e}")
        except Exception as e:
            raise DatasetError(f"Failed to read file at {self.tasks_file_path}: {e}")

        if not isinstance(data, dict):
            raise TaskValidationError(
                "Root elements in tasks.json must be a JSON object."
            )

        tasks_list = data.get("tasks")
        if tasks_list is None:
            raise TaskValidationError("Root object must contain a 'tasks' key.")

        if not isinstance(tasks_list, list):
            raise TaskValidationError("The 'tasks' field must be a JSON array.")

        loaded_tasks = {}
        for idx, task_raw in enumerate(tasks_list):
            if not isinstance(task_raw, dict):
                raise TaskValidationError(
                    f"Task at index {idx} is not a valid JSON object."
                )
            try:
                task_def = TaskDefinition.model_validate(task_raw)
                if task_def.task_id in loaded_tasks:
                    raise TaskValidationError(
                        f"Duplicate task_id '{task_def.task_id}' found at index {idx}."
                    )
                loaded_tasks[task_def.task_id] = task_def
            except ValidationError as e:
                raise TaskValidationError(
                    f"Validation failed for task at index {idx}: {e}"
                )

        self.tasks = loaded_tasks

    def get_task(self, task_id: str) -> TaskDefinition:
        """
        Retrieves a specific task definition by its task_id.
        """
        if task_id not in self.tasks:
            raise KeyError(f"Task with ID '{task_id}' not found in the dataset.")
        return self.tasks[task_id]

    def list_tasks(
        self, size: Optional[str] = None, difficulty: Optional[str] = None
    ) -> List[TaskDefinition]:
        """
        Lists all task definitions, optionally filtering by size or difficulty.
        """
        filtered = list(self.tasks.values())
        if size is not None:
            filtered = [t for t in filtered if t.size.lower() == size.lower()]
        if difficulty is not None:
            filtered = [
                t for t in filtered if t.difficulty.lower() == difficulty.lower()
            ]
        return filtered
