import pytest

from hoppers import installer
from hoppers.installer import AGENTS, InstallError, install, main, uninstall


def test_guide_is_bundled():
    assert "hop.Agent" in installer.guide_text()


@pytest.mark.parametrize("agent", list(AGENTS))
def test_install_is_idempotent(agent, tmp_path):
    first = install(agent, root=tmp_path)
    assert first.startswith("wrote")
    path = installer.target_path(agent, root=tmp_path, global_=False)
    assert "Building with Hoppers" in path.read_text()
    assert install(agent, root=tmp_path).startswith("up to date")


def test_block_keeps_user_content_and_updates_in_place(tmp_path):
    f = tmp_path / "AGENTS.md"
    f.write_text("# My rules\n\nUse tabs.\n")
    install("codex", root=tmp_path)
    text = f.read_text()
    assert text.startswith("# My rules") and "Use tabs." in text and installer.BEGIN in text
    # an older managed block is replaced, not duplicated
    f.write_text(text.replace("Building with Hoppers", "Old title"))
    install("codex", root=tmp_path)
    assert f.read_text().count(installer.BEGIN) == 1 and "Old title" not in f.read_text()
    uninstall("codex", root=tmp_path)
    assert f.read_text().strip() == "# My rules\n\nUse tabs.".strip()


def test_file_not_made_by_hoppers_is_not_overwritten(tmp_path):
    f = tmp_path / ".cursor" / "rules" / "hoppers.mdc"
    f.parent.mkdir(parents=True)
    f.write_text("mine")
    assert install("cursor", root=tmp_path).startswith("skipped")
    assert f.read_text() == "mine"
    assert install("cursor", root=tmp_path, force=True).startswith("wrote")
    assert uninstall("cursor", root=tmp_path).startswith("removed") and not f.exists()


def test_dry_run_writes_nothing(tmp_path):
    assert install("claude-code", root=tmp_path, dry_run=True).startswith("would write")
    assert list(tmp_path.iterdir()) == []


def test_global_install(tmp_path, monkeypatch):
    monkeypatch.setattr(installer.Path, "home", classmethod(lambda cls: tmp_path))
    install("claude-code", root=tmp_path / "proj", global_=True)
    assert (tmp_path / ".claude" / "skills" / "hoppers" / "SKILL.md").exists()
    with pytest.raises(InstallError):
        install("cursor", root=tmp_path, global_=True)


def test_cli_needs_agent_when_not_interactive(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    assert main(["--dir", str(tmp_path)]) == 1
    assert main(["--agent", "all", "--dir", str(tmp_path)]) == 0
    assert (tmp_path / "GEMINI.md").exists() and (tmp_path / ".github" / "copilot-instructions.md").exists()


@pytest.mark.parametrize("agent", ["claude-code", "cursor", "windsurf"])
def test_front_matter_is_valid_yaml(agent, tmp_path):
    import yaml

    install(agent, root=tmp_path)
    text = installer.target_path(agent, root=tmp_path, global_=False).read_text()
    meta = yaml.safe_load(text.split("---")[1])
    assert "Hoppers" in meta["description"]
