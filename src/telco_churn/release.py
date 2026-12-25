"""Publish the exported champion as a GitHub release, which triggers deployment."""

import json
import subprocess
from pathlib import Path

WORKFLOW = "deploy.yml"


class ReleaseError(RuntimeError):
    """The champion cannot be released."""


def _run(*command: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(command, capture_output=True, text=True)
    except FileNotFoundError as error:
        raise ReleaseError(f"{command[0]} is not installed") from error


def _must(*command: str) -> str:
    done = _run(*command)
    if done.returncode:
        raise ReleaseError(f"`{' '.join(command[:3])}` failed: {done.stderr.strip()}")
    return done.stdout.strip()


def check_reproducible(metadata: dict) -> None:
    """Require that the model came from committed code on main that can deploy itself.

    The image is built from the commit that trained the model, so the feature
    code it runs is the code the model was fitted with.
    """
    commit = metadata["git_commit"]
    retrain = "commit, merge to main, then train and promote again"
    if metadata["uncommitted_changes"]:
        raise ReleaseError(f"the champion was trained with uncommitted changes: {retrain}")
    _must("git", "fetch", "--quiet", "origin", "main")
    if _run("git", "merge-base", "--is-ancestor", commit, "origin/main").returncode:
        raise ReleaseError(f"the champion's commit {commit[:7]} is not on main: {retrain}")
    if _run("git", "cat-file", "-e", f"{commit}:.github/workflows/{WORKFLOW}").returncode:
        raise ReleaseError(f"the champion's commit {commit[:7]} predates {WORKFLOW}: {retrain}")


def release(model_dir: str | Path) -> tuple[str, bool]:
    """Release the exported model. Return its tag and whether the release is new.

    If the release exists, this is a rollback: deploy that version again.
    """
    model_dir = Path(model_dir)
    metadata = json.loads((model_dir / "metadata.json").read_text())
    check_reproducible(metadata)
    tag = f"model-{metadata['model_version']}"

    # List rather than look up one tag, so that a network error is not mistaken for "not found".
    listed = _must("gh", "release", "list", "--limit", "1000", "--json", "tagName")
    if tag in {r["tagName"] for r in json.loads(listed)}:
        _must("gh", "workflow", "run", WORKFLOW, "-f", f"tag={tag}")
        return tag, False

    scores = "\n".join(f"- {k}: {v:.4f}" for k, v in sorted(metadata["metrics"].items()))
    notes = f"MLflow run `{metadata['run_id']}`\n\n{scores}"
    files = [str(model_dir / "model.joblib"), str(model_dir / "metadata.json")]
    _must(
        *("gh", "release", "create", tag, *files),
        *("--target", metadata["git_commit"], "--title", tag, "--notes", notes),
    )
    return tag, True
