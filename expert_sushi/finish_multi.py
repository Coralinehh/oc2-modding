"""Complete the two multi-order pilot seeds, reusing only full natural results."""
from pathlib import Path
import json
from .trial import run
from .summary import summarize

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]/'data'/'expert_sushi_pilot'
    for seed in (42,43):
        previous=[json.loads(f.read_text()) for f in root.glob(f'multi_{seed}_*/result.json')]
        if any(r['natural'] and r['score']['deliveries']>=2 for r in previous):continue
        run(root,'multi',seed,24000)
    summarize(root)
