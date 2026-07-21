from pathlib import Path


ROOT = Path(__file__).resolve().parent


def test_kaggle_is_installed_as_project_dependency():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")

    assert any(
        line.strip().split("#", 1)[0].strip() == "kaggle"
        for line in requirements.splitlines()
    )


def test_kaggle_downloader_detects_virtualenv_without_activation():
    script = (ROOT / "scripts" / "download_kaggle_datasets.sh").read_text(
        encoding="utf-8"
    )

    assert "sys.prefix != getattr(sys, \"base_prefix\", sys.prefix)" in script
    assert '[[ -n "${VIRTUAL_ENV:-}" ]]' not in script


def test_kaggle_downloader_checks_package_without_import_side_effects():
    script = (ROOT / "scripts" / "download_kaggle_datasets.sh").read_text(
        encoding="utf-8"
    )

    assert "importlib.util.find_spec(\"kaggle\")" in script
    assert 'python -c "import kaggle"' not in script


def test_kaggle_downloader_uses_console_script_not_python_module():
    script = (ROOT / "scripts" / "download_kaggle_datasets.sh").read_text(
        encoding="utf-8"
    )

    assert "KAGGLE_CMD=" in script
    assert '"${KAGGLE_CMD[@]}" datasets download' in script
    assert "python -m kaggle" not in script


def test_kaggle_downloader_accepts_current_access_token_auth():
    script = (ROOT / "scripts" / "download_kaggle_datasets.sh").read_text(
        encoding="utf-8"
    )

    assert '"${HOME}/.kaggle/access_token"' in script
    assert '"${HOME}/.kaggle/kaggle.json"' in script
    assert "Missing Kaggle API credentials" in script


def test_kaggle_downloader_includes_supplemental_cs2_sources():
    script = (ROOT / "scripts" / "download_kaggle_datasets.sh").read_text(
        encoding="utf-8"
    )

    # Pro-match CSVs stay in the default list; multi-GB telemetry is opt-in only.
    assert "ektarr/counter-strike-pro-matches" in script
    assert "CS2_KAGGLE_INCLUDE_TELEMETRY" in script
    assert "billpureskillgg/cs2-2023-11-23" in script


def test_kaggle_downloader_guards_disk_and_prunes_archives():
    script = (ROOT / "scripts" / "download_kaggle_datasets.sh").read_text(
        encoding="utf-8"
    )

    assert "CS2_MIN_FREE_DISK_GB" in script
    assert "require_free_disk" in script
    assert "prune_non_tabular_datasets" in script
    # Telemetry must only be appended inside the opt-in branch, not the base array.
    base_array, _, rest = script.partition("KAGGLE_DATASETS=(")
    array_body, _, after = rest.partition("\n)")
    assert "billpureskillgg/cs2-2023-11-23" not in array_body
    assert "KAGGLE_DATASETS+=(\"billpureskillgg/cs2-2023-11-23\")" in after
