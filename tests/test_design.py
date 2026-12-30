import re
import unittest
from pathlib import Path
from xml.etree import ElementTree

class DesignTests(unittest.TestCase):
    def test_views(self):
        root = Path("diagrams")
        views = sorted(root.glob("[0-9][0-9]_*"))
        self.assertEqual([v.name[:2] for v in views], [f"{i:02}" for i in range(1,11)])
        index = (root/"README.md").read_text(encoding="utf8")
        for view in views:
            self.assertIn(view.name, index)
            content = view.read_text(encoding="utf8")
            if view.suffix == ".svg":
                svg = ElementTree.fromstring(content)
                self.assertTrue(svg.tag.endswith("svg"))
                self.assertTrue(svg.findtext("{*}title"))
            else:
                self.assertEqual(content.count("```mermaid"), 1)
                self.assertEqual(content.count("```"), 2)

    def test_links(self):
        for doc in [*Path("diagrams").glob("*.md"), *Path("docs").glob("*.md"), Path("SPEC.md"), Path("README.md")]:
            for link in re.findall(r"\]\(([^)]+)\)",doc.read_text(encoding="utf8")):
                if not link.startswith(("https://","http://","#")):
                    self.assertTrue((doc.parent/link.split("#")[0]).exists(),link)
