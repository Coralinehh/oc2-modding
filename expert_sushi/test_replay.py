"""Regression checks on the retained live failure frames, offline only."""
import gzip
import json
import unittest
from pathlib import Path
from .scheduler import Expert

ROOT=Path(__file__).resolve().parents[1]/'data'/'expert_sushi_pilot'

def failed_snapshot(seed, deliveries):
    for path in ROOT.glob(f'fixed_{seed}_*/result.json'):
        r=json.loads(path.read_text())
        if r['score']['deliveries']!=deliveries:continue
        with gzip.open(Path(r['raw'])/'steps.jsonl.gz','rt') as f:
            for line in f:
                s=json.loads(line)['snapshot']
                if s['flow']['timeRemaining']<55 and s['flow']['inRound']:
                    yield s

class ReplayRegression(unittest.TestCase):
    def test_return_stack_is_accessible(self):
        s=next(failed_snapshot(42,4),None)
        if s is None:self.skipTest('requires retained fixed_42 pilot')
        self.assertTrue(any(i.get('stackSize',0)>0 for i in s['items']))
        p=Expert('fixed',42)
        p.act(s)
        self.assertIn('take_stack',[x[0] for x in p.tasks])

    def test_split_dish_recovery(self):
        s=next(failed_snapshot(43,0),None)
        if s is None:self.skipTest('requires retained fixed_43 pilot')
        plates=[i for i in s['items'] if i.get('isPlate') and i['contents']]
        self.assertGreaterEqual(len(plates),2)
        p=Expert('fixed',43);p.act(s)
        self.assertIn('take_merge_plate',[x[0] for x in p.tasks])

    def test_schedule_previous_action_and_delivery(self):
        from .diagnostics import inspect
        if not any(ROOT.glob('*/result.json')):self.skipTest('requires local pilot recordings')
        for path in ROOT.glob('*/result.json'):
            r=json.loads(path.read_text())
            d=inspect(path.parent)
            self.assertEqual(d['first_delivery'] is None,r['score']['deliveries']==0)
            self.assertEqual(sum(x[1] for x in r['deliveries']),r['score']['deliveries'])

if __name__=='__main__':
    unittest.main()
