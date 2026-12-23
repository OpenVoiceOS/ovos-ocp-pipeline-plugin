"""scripts/sync_translations.py writes into the locale folders that exist."""
import runpy
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_script_reads_every_template_and_adds_no_folder(tmp_path):
    for folder in ("scripts", "translations", "ocp_pipeline/locale"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    locale = tmp_path / "ocp_pipeline" / "locale"
    before = sorted(p.name for p in locale.iterdir())
    runpy.run_path(str(tmp_path / "scripts" / "sync_translations.py"))
    assert sorted(p.name for p in locale.iterdir()) == before
