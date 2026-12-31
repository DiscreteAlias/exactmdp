"""Check the verifier's imports and run the example without the solver files."""

import ast
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class IndependenceTests(unittest.TestCase):
    def test_no_direct_solver_imports(self):
        tree = ast.parse((ROOT / "exact" / "certify.py").read_text(encoding="utf-8"))
        modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(item.name for item in node.names)
            elif isinstance(node, ast.ImportFrom):
                modules.add(node.module or "")
                if node.module in (None, "exact"):
                    modules.update(item.name for item in node.names)
        banned = {"emit", "linalg", "solve"}
        self.assertFalse({name.removeprefix("exact.") for name in modules} & banned)

    def test_verification_only_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("verify_example.py", "examples/threshold.json",
                         "exact/__init__.py", "exact/mdp.py", "exact/props.py",
                         "exact/certify.py"):
                target = Path(directory) / name
                target.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(ROOT / name, target)
            # Ignore PYTHON* settings and skip site packages in the child.
            result = subprocess.run(
                [sys.executable, "-E", "-S", "verify_example.py"],
                cwd=directory, capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("CERTIFICATE VERIFIED", result.stdout)
            self.assertIn("All 5 threshold policies fall short at state 0.", result.stdout)
            self.assertIn("Altered certificate (+1/1000 at state 0) rejected.", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
