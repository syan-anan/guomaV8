import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASH = Path("H:/Git/bin/bash.exe") if os.name == "nt" else shutil.which("bash")


@unittest.skipUnless(BASH and Path(BASH).is_file(), "bash is unavailable")
class DeploymentTests(unittest.TestCase):
    def test_shell_syntax(self):
        scripts = [str(path) for path in (ROOT / "deploy/linux").glob("*.sh")]
        result = subprocess.run([str(BASH), "-n", *scripts], capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_interrupted_dependency_install_is_retried(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "logs") as folder:
            root = Path(folder)
            (root / "bin").mkdir()
            (root / "venv/bin").mkdir(parents=True)
            launcher = root / "bin/python"
            launcher.write_text("#!/usr/bin/env bash\necho test-requirements-hash\n", encoding="utf-8")
            fake_python = root / "venv/bin/python"
            fake_python.write_text('''#!/usr/bin/env bash
set -eu
if [ "$1" = "-m" ]; then
  echo install >> "$APP_ROOT/install.log"
  if [ ! -f "$APP_ROOT/failed-once" ]; then
    touch "$APP_ROOT/failed-once"
    exit 9
  fi
  touch "$APP_ROOT/installed"
elif [[ "$1" == */check_dependencies.py ]]; then
  test -f "$APP_ROOT/installed"
elif [[ "$1" == */run.py ]]; then
  echo started >> "$APP_ROOT/started.log"
fi
''', encoding="utf-8")
            os.chmod(launcher, 0o755)
            os.chmod(fake_python, 0o755)
            (root / "requirements-linux.txt").write_text("test==1\n", encoding="utf-8")
            script = ROOT / "deploy/linux/entrypoint.sh"
            env = dict(os.environ, APP_ROOT=root.as_posix(), VENV=(root / "venv").as_posix(), FAKE_BIN=(root / "bin").as_posix())
            command = 'export PATH="$(cygpath -u "$FAKE_BIN"):/usr/bin:/bin"; ' if os.name == "nt" else 'export PATH="$FAKE_BIN:/usr/bin:/bin"; '
            command += f'bash "{script.as_posix()}"'
            first = subprocess.run([str(BASH), "-c", command], env=env, capture_output=True, text=True, timeout=5)
            self.assertNotEqual(first.returncode, 0)
            self.assertFalse((root / "venv/.dependencies-ready").exists())
            second = subprocess.run([str(BASH), "-c", command], env=env, capture_output=True, text=True, timeout=5)
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertTrue((root / "venv/.dependencies-ready").exists())
            installs_before = (root / "install.log").read_text().count("install")
            third = subprocess.run([str(BASH), "-c", command], env=env, capture_output=True, text=True, timeout=5)
            self.assertEqual(third.returncode, 0, third.stderr)
            self.assertEqual((root / "install.log").read_text().count("install"), installs_before)


class RegressionManifestTests(unittest.TestCase):
    def test_fixed_corpus_retains_known_failures_and_hashes(self):
        import hashlib
        base = ROOT / "tests/fixtures/synthetic_ocr"
        manifest = json.loads((base / "cases.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["cases"]), 8)
        self.assertEqual(sum(case["known_failure"] for case in manifest["cases"]), 2)
        self.assertLess(sum(path.stat().st_size for path in base.iterdir()), 100_000)
        for case in manifest["cases"]:
            self.assertEqual(hashlib.sha256((base / case["image"]).read_bytes()).hexdigest(), case["sha256"])


if __name__ == "__main__":
    unittest.main()
