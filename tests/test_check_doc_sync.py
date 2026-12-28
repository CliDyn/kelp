import importlib.util
import pathlib

import pytest

_SCRIPT = (pathlib.Path(__file__).resolve().parents[1]
           / "docs" / "check_doc_sync.py")
_spec = importlib.util.spec_from_file_location("check_doc_sync", _SCRIPT)
cds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cds)


def _write_map(tmp_path, body):
    p = tmp_path / "doc_map.yaml"
    p.write_text(body)
    return p


def test_load_map_parses_entries(tmp_path):
    p = _write_map(tmp_path, """
localization:
  doc: docs/localization.md
  code:
    - src/kelp/core/mesh.py
    - src/kelp/numerics/interpolate.py:_interp_leastsq_core
  verified_at: abc1234
""")
    m = cds.load_map(p)
    assert set(m) == {"localization"}
    assert m["localization"]["doc"] == "docs/localization.md"
    assert m["localization"]["verified_at"] == "abc1234"
    assert len(m["localization"]["code"]) == 2


def test_validate_structure_flags_missing_doc_and_code(tmp_path):
    m = {"x": {"doc": "docs/x.md",
               "code": ["src/missing.py"],
               "verified_at": "abc1234"}}
    problems = cds.validate_structure(m, root=tmp_path)
    joined = " ".join(problems)
    assert "docs/x.md" in joined
    assert "src/missing.py" in joined
    assert len(problems) == 2


def test_validate_structure_passes_when_present(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "x.md").write_text("# x")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("def foo():\n    pass\n")
    m = {"x": {"doc": "docs/x.md",
               "code": ["src/a.py"],
               "verified_at": "abc1234"}}
    assert cds.validate_structure(m, root=tmp_path) == []


def test_check_anchors_detects_missing_symbol(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text(
        "def present():\n    pass\n")
    m = {"x": {"doc": "docs/x.md",
               "code": ["src/a.py:present", "src/a.py:absent"],
               "verified_at": "abc1234"}}
    problems = cds.check_anchors(m, root=tmp_path)
    assert len(problems) == 1
    assert "absent" in problems[0] and "src/a.py" in problems[0]


def test_check_anchors_accepts_class_and_def(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text(
        "class Mesh:\n    pass\n\ndef build_search(m):\n    return m\n")
    m = {"x": {"doc": "docs/x.md",
               "code": ["src/a.py:Mesh", "src/a.py:build_search"],
               "verified_at": "abc1234"}}
    assert cds.check_anchors(m, root=tmp_path) == []


def test_find_drift_uses_injected_counter():
    m = {"loc": {"doc": "docs/loc.md",
                 "code": ["src/a.py", "src/b.py:Sym"],
                 "verified_at": "base"}}

    def fake_commits_since(path, ref):
        return ["c1 changed"] if path == "src/a.py" else []

    drift = cds.find_drift(m, commits_since=fake_commits_since)
    assert len(drift) == 1
    assert drift[0].subsystem == "loc"
    assert drift[0].path == "src/a.py"
    assert drift[0].commits == ["c1 changed"]


def test_find_drift_empty_when_nothing_changed():
    m = {"loc": {"doc": "d", "code": ["src/a.py"], "verified_at": "base"}}
    drift = cds.find_drift(m, commits_since=lambda p, r: [])
    assert drift == []


def test_bless_sets_verified_at_for_one_subsystem():
    m = {"a": {"doc": "da", "code": ["x"], "verified_at": "old"},
         "b": {"doc": "db", "code": ["y"], "verified_at": "old"}}
    out = cds.bless(m, "a", "newsha")
    assert out["a"]["verified_at"] == "newsha"
    assert out["b"]["verified_at"] == "old"


def test_bless_unknown_subsystem_raises():
    m = {"a": {"doc": "da", "code": ["x"], "verified_at": "old"}}
    with pytest.raises(KeyError):
        cds.bless(m, "nope", "newsha")


def test_commits_since_real_git(tmp_path):
    import subprocess as sp
    def git(*args):
        sp.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (tmp_path / "a.py").write_text("v1\n")
    (tmp_path / "b.py").write_text("v1\n")
    git("add", "."); git("commit", "-qm", "base")
    base = sp.run(["git", "rev-parse", "HEAD"], cwd=tmp_path,
                  capture_output=True, text=True).stdout.strip()
    (tmp_path / "a.py").write_text("v2\n")
    git("add", "."); git("commit", "-qm", "change a")
    changed = cds.commits_since("a.py", base, root=tmp_path)
    unchanged = cds.commits_since("b.py", base, root=tmp_path)
    assert len(changed) == 1 and "change a" in changed[0]
    assert unchanged == []


def test_run_report_returns_nonzero_on_problems(tmp_path, capsys):
    (tmp_path / "docs").mkdir()
    p = tmp_path / "docs" / "doc_map.yaml"
    p.write_text("""
x:
  doc: docs/missing.md
  code: [src/missing.py]
  verified_at: HEAD
""")
    rc = cds.run_report(map_path=p, root=tmp_path)
    assert rc != 0
    assert "doc not found" in capsys.readouterr().out


def test_run_report_clean_returns_zero(tmp_path, capsys):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "x.md").write_text("# x")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("def foo():\n    pass\n")
    p = tmp_path / "docs" / "doc_map.yaml"
    p.write_text("""
x:
  doc: docs/x.md
  code: [src/a.py:foo]
  verified_at: HEAD
""")
    rc = cds.run_report(map_path=p, root=tmp_path,
                        commits_since=lambda path, ref: [])
    assert rc == 0
    assert "OK" in capsys.readouterr().out


def test_validate_structure_flags_missing_verified_at(tmp_path):
    # An entry without verified_at must be flagged — otherwise find_drift
    # cannot key its git query and drift goes silently undetected.
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "x.md").write_text("# x")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("def foo():\n    pass\n")
    m = {"x": {"doc": "docs/x.md", "code": ["src/a.py:foo"]}}   # no verified_at
    assert cds.validate_structure(m, root=tmp_path) == ["[x] missing verified_at"]


def test_run_report_notes_unverifiable_stamp(tmp_path, capsys):
    # A verified_at that does not resolve in THIS repository (a fresh-history
    # clone, a squashed export) makes `git log ref..HEAD` fail, and the drift
    # query then silently finds nothing.  The report must say so instead of
    # printing a bare OK.  The literal "HEAD" is the same trap: HEAD..HEAD is
    # always empty.
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "x.md").write_text("# x")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("def foo():\n    pass\n")
    p = tmp_path / "docs" / "doc_map.yaml"
    p.write_text("""
x:
  doc: docs/x.md
  code: [src/a.py:foo]
  verified_at: deadbee
""")
    rc = cds.run_report(map_path=p, root=tmp_path,
                        commits_since=lambda path, ref: [])
    out = capsys.readouterr().out
    assert rc == 0                      # a note, not a failure
    assert "NOTE" in out and "deadbee" in out


def test_ref_resolves_true_for_head_in_a_real_repo(tmp_path):
    import subprocess
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@e.st"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True)
    (tmp_path / "f").write_text("x")
    subprocess.run(["git", "add", "f"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "c"], cwd=tmp_path, check=True)
    assert cds.ref_resolves("HEAD", root=tmp_path) is True
    assert cds.ref_resolves("deadbee", root=tmp_path) is False


def _repo_with_drift(repo):
    """A git repo whose doc map is verified at `base`, with a later commit
    changing the anchored file."""
    import subprocess as sp
    def git(*args):
        sp.run(["git", *args], cwd=repo, check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (repo / "docs").mkdir()
    (repo / "docs" / "x.md").write_text("# x")
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("def foo():\n    pass\n")
    git("add", "."); git("commit", "-qm", "base")
    base = sp.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo,
                  capture_output=True, text=True).stdout.strip()
    (repo / "src" / "a.py").write_text("def foo():\n    return 1\n")
    git("add", "."); git("commit", "-qm", "change a")
    p = repo / "docs" / "doc_map.yaml"
    p.write_text(f"""
x:
  doc: docs/x.md
  code: [src/a.py:foo]
  verified_at: {base}
""")
    return p


def test_run_report_finds_drift_from_any_working_directory(tmp_path, monkeypatch, capsys):
    """Audit 2026-10-04 (F-062): the drift query ran `git log` in the CURRENT
    directory, so the checker reported 'all docs in sync' whenever it was
    started outside the repository root."""
    repo = tmp_path / "repo"
    repo.mkdir()
    p = _repo_with_drift(repo)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    rc = cds.run_report(map_path=p, root=repo)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "DRIFT" in out and "src/a.py" in out


@pytest.mark.parametrize("stamp", ["1234567", "0123456", "12345e7"])
def test_a_commit_that_looks_like_a_number_stays_text(tmp_path, stamp):
    """One short hash in thirty has no letter; YAML made a number of it, and the report stopped."""
    p = tmp_path / "doc_map.yaml"
    p.write_text(f"x:\n  doc: x.md\n  code: [a.py]\n  verified_at: {stamp}\n")
    assert cds.load_map(p)["x"]["verified_at"] == stamp


def test_bless_stamps_the_repository_head_not_the_cwd(tmp_path, monkeypatch):
    import subprocess as sp
    repo = tmp_path / "repo"
    repo.mkdir()
    p = _repo_with_drift(repo)
    head = sp.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo,
                  capture_output=True, text=True).stdout.strip()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert cds.main(["--map", str(p), "--root", str(repo), "--bless", "x"]) == 0
    assert cds.load_map(p)["x"]["verified_at"] == head


def test_find_drift_queries_the_given_root(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    p = _repo_with_drift(repo)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    drift = cds.find_drift(cds.load_map(p), root=repo)
    assert [d.path for d in drift] == ["src/a.py"]


# --- the pages: links, sections, indexes, sizes ---


def _guide(tmp_path, index="# T\n\n[One](t/one.md)\n", one="# One\n\n## 2. Two\n"):
    (tmp_path / "docs" / "t").mkdir(parents=True)
    (tmp_path / "docs" / "t.md").write_text(index)
    (tmp_path / "docs" / "t" / "one.md").write_text(one)
    return {"t": {"doc": "docs/t.md"}, "t_one": {"doc": "docs/t/one.md"}}


def test_pages_in_order(tmp_path):
    m = _guide(tmp_path, "# T\n\n[One](t/one.md) \u00a72, `t/one.md` \u00a72, [\u00a72](t/one.md), "
                         "docs/t/one.md \u00a72; CF \u00a79.3 and RFC 7946 \u00a73.1.9\n\n"
                         "```\n[in a code block](nowhere.md)\n```\n")
    assert cds.check_links(tmp_path) == []
    assert cds.check_pages(tmp_path, m) == []


@pytest.mark.parametrize("text, problem", [
    ("[x](t/two.md)", "docs/t.md:3: t/two.md does not exist"),
    ("`docs/gone.md`", "docs/t.md:3: docs/gone.md does not exist"),
    ("see docs/gone.md", "docs/t.md:3: docs/gone.md does not exist"),
    ("`t/one.md` \u00a75", "docs/t.md:3: t/one.md has no section 5"),
    ("[One](t/one.md) \u00a72, \u00a77", "docs/t.md:3: t/one.md has no section 7"),
    ("[\u00a78](t/one.md)", "docs/t.md:3: t/one.md has no section 8"),
])
def test_link_or_section_that_leads_nowhere(tmp_path, text, problem):
    _guide(tmp_path, f"# T\n\n{text}\n")
    assert cds.check_links(tmp_path) == [problem]


def test_reference_to_a_section_that_the_page_does_not_have(tmp_path):
    _guide(tmp_path, one="# One\n\n## 2. Two\n\nas in \u00a72 and \u00a73\n")
    assert cds.check_links(tmp_path) == ["docs/t/one.md:5: the page has no section 3"]


def test_page_missing_in_the_index_or_the_map(tmp_path):
    m = _guide(tmp_path, "# T\n")
    del m["t_one"]
    assert cds.check_pages(tmp_path, m) == ["docs/t/one.md: no entry in docs/doc_map.yaml",
                                            "docs/t/one.md: not in the index docs/t.md"]


def test_page_too_long(tmp_path, monkeypatch):
    m = _guide(tmp_path)
    long = tmp_path / "docs" / "t" / "one.md"
    long.write_text("x" * (cds.MAX_PAGE + 1))
    assert cds.check_pages(tmp_path, m) == [
        f"docs/t/one.md: {cds.MAX_PAGE + 1} bytes, more than {cds.MAX_PAGE}: split it"]
    monkeypatch.setitem(cds.OVERSIZE, "docs/t/one.md", cds.MAX_PAGE + 1)
    assert cds.check_pages(tmp_path, m) == []
    long.write_text("x" * (cds.MAX_PAGE + 2))
    assert len(cds.check_pages(tmp_path, m)) == 1


def test_skill_pages(tmp_path):
    skill = tmp_path / ".claude" / "skills" / "s"
    (skill / "references").mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    (skill / "SKILL.md").write_text("[a](references/a.md)\n" + "x" * cds.MAX_SKILL)
    (skill / "references" / "a.md").write_text("[b](b.md)\n" + "x" * cds.MAX_SKILL)
    for name in ("b", "c"):
        (skill / "references" / f"{name}.md").write_text("# T\n")
    assert cds.check_pages(tmp_path, {}) == [
        f".claude/skills/s/SKILL.md: {cds.MAX_SKILL + 21} bytes, more than {cds.MAX_SKILL}: split it",
        ".claude/skills/s/references/c.md: no page of the skill links it"]


def test_the_pages_of_this_repository():
    root = _SCRIPT.parents[1]
    assert cds.check_links(root) == []
    assert cds.check_pages(root, cds.load_map(root / "docs" / "doc_map.yaml")) == []


def test_history_gives_what_commits_since_gives(tmp_path):
    import subprocess

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
                       cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "src").mkdir()
    for name in ("a", "b", "a"):
        (tmp_path / "src" / f"{name}.py").write_text(name + str(len(list(tmp_path.rglob("*")))))
        git("add", "-A")
        git("commit", "-q", "--allow-empty", "-m", f"change {name}")
        if name == "a" and "ref" not in locals():
            ref = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True,
                                 text=True).stdout.strip()
    since = cds._history(tmp_path)
    for path in ("src/a.py", "src/b.py", "src", "src/c.py"):
        assert since(path, ref) == cds.commits_since(path, ref, root=tmp_path), path
    assert len(since("src", ref)) == 2
