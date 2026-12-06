import json
import tempfile
import unittest
from pathlib import Path
from expert_sushi.collect import report

class Reporting(unittest.TestCase):
    def row(self,name,steps,ok):
        return dict(episode=name,sha256=name,verified=ok,steps=steps)
    def test_boundary_and_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            rows=[self.row('a',99000,True),self.row('failed',6000,False)]
            self.assertEqual(report(root,rows,300000),99000)
            self.assertFalse((root/'quality_100000.json').exists())
            rows.append(self.row('b',6000,True))
            self.assertEqual(report(root,rows,300000),105000)
            evidence=(root/'quality_100000.json').read_bytes()
            report(root,rows+[self.row('c',100,True)],300000)
            self.assertEqual((root/'quality_100000.json').read_bytes(),evidence)
            self.assertEqual(json.loads(evidence)['valid'],105000)
    def test_reject_duplicate(self):
        with tempfile.TemporaryDirectory() as temp:
            row=self.row('a',100,True)
            with self.assertRaises(ValueError):report(Path(temp),[row,row],300000)
