"""Keep the dependency boundaries in docs/architecture.md executable."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTTP = {"fastapi", "starlette", "uvicorn"}


def test_package_boundaries():
    forbidden = {
        "adapters": {"torch", "lfm3", "runtime"},
        "app": HTTP | {"adapters"},
        "inference": HTTP | {"adapters", "app", "runtime"},
        "lfm3": HTTP | {"adapters", "app", "inference", "runtime"},
        "runtime": HTTP | {"adapters", "app", "inference"},
    }
    violations = []
    for package, blocked in forbidden.items():
        for source in (ROOT / package).rglob("*.py"):
            tree = ast.parse(source.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    names = [node.module]
                else:
                    continue
                for name in names:
                    if name.split(".")[0] in blocked:
                        violations.append(
                            f"{source.relative_to(ROOT)}:{node.lineno} imports {name}"
                        )
    assert not violations, "\n".join(violations)
