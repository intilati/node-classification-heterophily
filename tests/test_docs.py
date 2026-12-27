"""Check that a reader can follow local links and execute a valid notebook."""

import ast
import json
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class DocumentationTests(unittest.TestCase):
    def test_links(self):
        for path in [
            ROOT / "README.md",
            *ROOT.glob("docs/*.md"),
            *ROOT.glob("results/*.md"),
            ROOT / "traffic/README.md",
        ]:
            for target in re.findall(
                r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")
            ):
                if target.startswith(("https://", "#")):
                    continue
                self.assertTrue(
                    (path.parent / target).exists(),
                    f"{path.name} links to missing {target}",
                )

    def test_standalone_notebook(self):
        path = ROOT / "notebooks/When_Do_Neighbours_Help.ipynb"
        doc = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(doc["nbformat"], 4)
        code = [cell for cell in doc["cells"] if cell["cell_type"] == "code"]
        self.assertTrue(code)
        for cell in code:
            source = "".join(cell["source"])
            compile(source, "notebook", "exec")
            self.assertNotRegex(
                source, r"(?m)^from (models|graph_data|study|summarize) import"
            )
            self.assertFalse(
                any(output["output_type"] == "error" for output in cell["outputs"])
            )

    def test_notebook_functions_match_source(self):
        def definitions(source):
            return {
                item.name: ast.dump(item)
                for item in ast.parse(source).body
                if isinstance(item, (ast.FunctionDef, ast.ClassDef))
            }

        doc = json.loads(
            (ROOT / "notebooks/When_Do_Neighbours_Help.ipynb").read_text(
                encoding="utf-8"
            )
        )
        notebook = {}
        for cell in doc["cells"]:
            if cell["cell_type"] == "code":
                notebook.update(definitions("".join(cell["source"])))
        for module in ("graph_data.py", "models.py", "study.py", "summarize.py"):
            for key, body in definitions(
                (ROOT / module).read_text(encoding="utf-8")
            ).items():
                with self.subTest(module=module, name=key):
                    self.assertEqual(notebook[key], body)

    def test_figures(self):
        for figure in (ROOT / "docs").glob("*.svg"):
            root = ET.parse(figure).getroot()
            self.assertIsNotNone(root.find("{http://www.w3.org/2000/svg}title"))
