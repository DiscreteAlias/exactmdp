"""The verifier must not be able to solve. Structural, not aspirational."""
import ast, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1] / "exact"

def imports_of(fname):
    tree = ast.parse((ROOT / fname).read_text())
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            out.add(n.module or "")
    return out

def test_certify_is_solver_free():
    imp = imports_of("certify.py")
    banned = {"solve", ".solve", "exact.solve", "emit", "exact.emit", "linalg", ".linalg"}
    hit = imp & banned
    assert not hit, f"certify.py imports a solver: {hit}"
    print("  certify.py imports:", sorted(imp))
    print("  OK -- verification cannot call the solver")

if __name__ == "__main__":
    test_certify_is_solver_free()
