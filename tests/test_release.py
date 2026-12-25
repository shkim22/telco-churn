import json
import subprocess

import pytest

from telco_churn import release as module
from telco_churn.release import ReleaseError, check_reproducible, release


def git(*args, cwd):
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args]
    return subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True).stdout


def commit_file(repo, name):
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(name)
    git("add", "-A", cwd=repo)
    git("commit", "-qm", name, cwd=repo)
    return git("rev-parse", "HEAD", cwd=repo).strip()


@pytest.fixture
def commits(tmp_path, monkeypatch):
    """A repo whose main gained the workflow in its second commit, plus an unmerged branch."""
    git("init", "-q", "--bare", "-b", "main", "origin.git", cwd=tmp_path)
    git("clone", "-q", "origin.git", "repo", cwd=tmp_path)
    repo = tmp_path / "repo"
    git("switch", "-qc", "main", cwd=repo)
    before = commit_file(repo, "a.txt")
    good = commit_file(repo, ".github/workflows/deploy.yml")
    git("push", "-q", "origin", "main", cwd=repo)
    git("switch", "-qc", "feature", cwd=repo)
    unmerged = commit_file(repo, "b.txt")
    monkeypatch.chdir(repo)
    return {"before workflow": before, "good": good, "unmerged": unmerged}


def metadata(commit, dirty=False):
    return {
        "model_version": "3-abcdef12",
        "run_id": "abcdef1234",
        "git_commit": commit,
        "uncommitted_changes": dirty,
        "metrics": {"test_roc_auc": 0.85},
    }


def test_only_merged_committed_code_can_be_released(commits):
    check_reproducible(metadata(commits["good"]))
    with pytest.raises(ReleaseError, match="uncommitted"):
        check_reproducible(metadata(commits["good"], dirty=True))
    with pytest.raises(ReleaseError, match="not on main"):
        check_reproducible(metadata(commits["unmerged"]))
    with pytest.raises(ReleaseError, match="predates"):
        check_reproducible(metadata(commits["before workflow"]))


@pytest.mark.parametrize("already_released", [False, True])
def test_new_model_is_released_and_old_one_is_redeployed(
    commits, tmp_path, monkeypatch, already_released
):
    calls = []
    real_run = module._run

    def fake_run(*command):
        if command[0] != "gh":
            return real_run(*command)
        calls.append(command)
        listed = [{"tagName": "model-3-abcdef12"}] if already_released else []
        return subprocess.CompletedProcess(command, 0, json.dumps(listed), "")

    monkeypatch.setattr(module, "_run", fake_run)
    models = tmp_path / "models"
    models.mkdir()
    (models / "metadata.json").write_text(json.dumps(metadata(commits["good"])))

    assert release(models) == ("model-3-abcdef12", not already_released)
    action = calls[-1]
    if already_released:
        assert action[1:4] == ("workflow", "run", "deploy.yml")
        assert "tag=model-3-abcdef12" in action
    else:
        assert action[1:4] == ("release", "create", "model-3-abcdef12")
        assert action[action.index("--target") + 1] == commits["good"]


def test_failed_github_call_is_an_error_not_a_new_release(commits, tmp_path, monkeypatch):
    real_run = module._run
    failed = subprocess.CompletedProcess(("gh",), 1, "", "network down")
    monkeypatch.setattr(module, "_run", lambda *c: failed if c[0] == "gh" else real_run(*c))
    (tmp_path / "metadata.json").write_text(json.dumps(metadata(commits["good"])))
    with pytest.raises(ReleaseError, match="network down"):
        release(tmp_path)
