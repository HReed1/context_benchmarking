import json
import os
import shlex
import subprocess
from typing import Dict, Any, List

class GitManagerError(Exception):
    """Base exception for GitManager errors."""
    pass

class GitError(GitManagerError):
    """Raised when a Git command fails."""
    pass

class GitManager:
    """
    Manages git operations and test execution for tasks in the Context Benchmarking Harness.
    """
    def __init__(self, repo_path: str = "."):
        """
        Initializes the GitManager and detects the base branch.
        
        Args:
            repo_path: Path to the target git repository.
        """
        self.repo_path = os.path.abspath(repo_path)
        
        # Verify the directory exists
        if not os.path.isdir(self.repo_path):
            raise GitManagerError(f"Provided repo_path '{repo_path}' is not a directory.")
            
        # Verify it is a git repository
        try:
            self._run_git(["rev-parse", "--is-inside-work-tree"])
        except GitError as e:
            raise GitManagerError(f"Directory '{repo_path}' is not a valid Git repository: {e}")
            
        # Store original branch to return to during cleanup
        self.base_branch = self._get_current_branch()
        if self.base_branch == "HEAD":
            # Resolve to commit hash
            res = self._run_git(["rev-parse", "HEAD"])
            self.base_branch = res.stdout.strip()
        self.task_branch = None

    def _run_git(self, args: List[str]) -> subprocess.CompletedProcess:
        """
        Executes a git command.
        
        Args:
            args: Git command arguments.
            
        Returns:
            subprocess.CompletedProcess: The completed process object.
            
        Raises:
            GitError: If the git command returns a non-zero exit code.
            GitManagerError: If git is not installed or another system error occurs.
        """
        cmd = ["git"] + args
        try:
            # shell=False is used for command injection protection.
            res = subprocess.run(
                cmd,
                cwd=self.repo_path,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                shell=False,
                check=False
            )
            if res.returncode != 0:
                raise GitError(
                    f"Git command failed: {' '.join(cmd)}\n"
                    f"Exit code: {res.returncode}\n"
                    f"Stdout: {res.stdout.strip()}\n"
                    f"Stderr: {res.stderr.strip()}"
                )
            return res
        except FileNotFoundError:
            raise GitManagerError("git command not found on the system PATH.")
        except GitError:
            raise
        except Exception as e:
            raise GitManagerError(f"Error executing git command: {e}")

    def _get_current_branch(self) -> str:
        """
        Returns the active git branch name.
        """
        res = self._run_git(["rev-parse", "--abbrev-ref", "HEAD"])
        return res.stdout.strip()

    def setup_branch(self, task_id: str) -> str:
        """
        Loads the task from data/tasks.json, checks out a fresh isolated branch
        for the task, and returns the branch name.
        
        Args:
            task_id: The ID of the task to setup.
            
        Returns:
            str: The branch name of the checked out branch.
            
        Raises:
            ValueError: If task_id is not found in data/tasks.json.
            GitManagerError: If Git operations fail.
        """
        # Check if workspace is dirty to avoid data destruction
        status_res = self._run_git(["status", "--porcelain"])
        if status_res.stdout.strip():
            raise GitManagerError("Workspace is dirty. Changes must be stashed or committed first.")

        tasks_file = os.path.join(self.repo_path, "data", "tasks.json")
        if not os.path.exists(tasks_file):
            raise GitManagerError(f"Tasks file not found at '{tasks_file}'.")
            
        try:
            with open(tasks_file, "r") as f:
                data = json.load(f)
        except Exception as e:
            raise GitManagerError(f"Failed to read/parse '{tasks_file}': {e}")
            
        tasks = data.get("tasks", [])
        selected_task = None
        for task in tasks:
            if task.get("task_id") == task_id:
                selected_task = task
                break
                
        if not selected_task:
            raise ValueError(f"Task with ID '{task_id}' not found in tasks database.")
            
        branch_name = selected_task.get("branch_name")
        if not branch_name:
            raise ValueError(f"Task '{task_id}' is missing branch_name field.")
            
        if branch_name.startswith("-"):
            raise ValueError("Branch name cannot start with '-' to prevent option injection.")
            
        # Revert any uncommitted changes to ensure we can switch branch clean
        self._run_git(["reset", "--hard", "HEAD"])
        self._run_git(["clean", "-fd"])
        
        # Checkout base branch first
        self._run_git(["checkout", self.base_branch])
        
        # Checkout fresh isolated task branch (-B will reset if branch already exists)
        self._run_git(["checkout", "-B", branch_name, self.base_branch])
        
        self.task_branch = branch_name
        return branch_name

    def run_tests(self, task_id: str) -> Dict[str, Any]:
        """
        Runs the test commands defined for the task using subprocess module.
        
        Args:
            task_id: The ID of the task.
            
        Returns:
            dict: Combined exit code, stdout, and stderr.
        """
        tasks_file = os.path.join(self.repo_path, "data", "tasks.json")
        if not os.path.exists(tasks_file):
            raise GitManagerError(f"Tasks file not found at '{tasks_file}'.")
            
        try:
            with open(tasks_file, "r") as f:
                data = json.load(f)
        except Exception as e:
            raise GitManagerError(f"Failed to read/parse '{tasks_file}': {e}")
            
        tasks = data.get("tasks", [])
        selected_task = None
        for task in tasks:
            if task.get("task_id") == task_id:
                selected_task = task
                break
                
        if not selected_task:
            raise ValueError(f"Task with ID '{task_id}' not found in tasks database.")
            
        # Verify that we are on the expected task branch
        current_branch = self._get_current_branch()
        if not self.task_branch or current_branch != self.task_branch:
            raise GitManagerError(f"Repository is not on the expected task branch '{self.task_branch}'. Current branch is '{current_branch}'.")

        test_commands = selected_task.get("test_commands", [])
        if not isinstance(test_commands, list):
            raise ValueError("test_commands must be a list of strings.")
        
        overall_exit_code = 0
        accumulated_stdout = []
        accumulated_stderr = []
        
        # Setup environment by prepending virtual environment's bin to PATH.
        # This resolves local pytest binary if present.
        env = os.environ.copy()
        venv_bin = os.path.abspath(os.path.join(self.repo_path, ".venv", "bin"))
        if os.path.exists(venv_bin):
            env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
            
        # Also set PYTHONPATH to repo_path so pytest finds mock_codebase properly
        pythonpath = env.get("PYTHONPATH", "")
        if pythonpath:
            env["PYTHONPATH"] = self.repo_path + os.pathsep + pythonpath
        else:
            env["PYTHONPATH"] = self.repo_path
        
        for cmd_str in test_commands:
            # Use shlex.split to parse command safely for subprocess.run
            args = shlex.split(cmd_str)
            if not args:
                continue
                
            try:
                # shell=False to prevent command injection
                res = subprocess.run(
                    args,
                    cwd=self.repo_path,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    shell=False,
                    env=env,
                    check=False
                )
                
                accumulated_stdout.append(f"--- Command: {cmd_str} ---\n{res.stdout}")
                if res.stderr:
                    accumulated_stderr.append(f"--- Command: {cmd_str} ---\n{res.stderr}")
                    
                if res.returncode != 0 and overall_exit_code == 0:
                    overall_exit_code = res.returncode
            except FileNotFoundError as e:
                # If command binary not found (e.g. npm not installed)
                err_msg = f"Command execution failed: {cmd_str} (Executable not found)"
                accumulated_stderr.append(err_msg)
                if overall_exit_code == 0:
                    overall_exit_code = 127
            except Exception as e:
                err_msg = f"Error executing command: {cmd_str} - {str(e)}"
                accumulated_stderr.append(err_msg)
                if overall_exit_code == 0:
                    overall_exit_code = 1
                    
        return {
            "exit_code": overall_exit_code,
            "stdout": "\n".join(accumulated_stdout),
            "stderr": "\n".join(accumulated_stderr)
        }

    def cleanup(self) -> None:
        """
        Reverts changes, stashes or cleans untracked/modified files, checkouts
        the original base branch, and deletes the task branch.
        """
        # 1. Hard reset to remove modifications to tracked files
        try:
            self._run_git(["reset", "--hard", "HEAD"])
        except Exception:
            pass
            
        # 2. Clean untracked files and directories
        try:
            self._run_git(["clean", "-fd"])
        except Exception:
            pass
            
        # 3. Checkout base branch
        if self.base_branch:
            try:
                self._run_git(["checkout", self.base_branch])
            except Exception:
                pass
                
        # 4. Delete the task branch if it was created
        if self.task_branch:
            try:
                # Try to delete safely
                self._run_git(["branch", "-D", self.task_branch])
            except Exception:
                pass
            self.task_branch = None
