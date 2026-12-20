import ast
import unittest
from pathlib import Path


class RuntimeModuleAliasTests(unittest.TestCase):
    def test_script_entrypoint_aliases_live_module_before_admin_import(self):
        source_path = Path(__file__).resolve().parents[1] / "whatsapp_agent.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"))

        alias_line = None
        admin_import_line = None
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                guard = node.test
                if (
                    isinstance(guard, ast.Compare)
                    and isinstance(guard.left, ast.Name)
                    and guard.left.id == "__name__"
                    and len(guard.comparators) == 1
                    and isinstance(guard.comparators[0], ast.Constant)
                    and guard.comparators[0].value == "__main__"
                ):
                    for child in node.body:
                        if isinstance(child, ast.Assign):
                            target = child.targets[0]
                            if (
                                isinstance(target, ast.Subscript)
                                and isinstance(target.value, ast.Attribute)
                                and isinstance(target.value.value, ast.Name)
                                and target.value.value.id == "sys"
                                and target.value.attr == "modules"
                                and isinstance(target.slice, ast.Constant)
                                and target.slice.value == "whatsapp_agent"
                            ):
                                alias_line = child.lineno
            if isinstance(node, ast.Import):
                if any(alias.name == "admin_commands" for alias in node.names):
                    admin_import_line = node.lineno

        self.assertIsNotNone(alias_line, "script entrypoint must alias itself as whatsapp_agent")
        self.assertIsNotNone(admin_import_line, "whatsapp_agent must import admin_commands")
        self.assertLess(alias_line, admin_import_line, "alias must exist before admin handlers can import it")


if __name__ == "__main__":
    unittest.main()
