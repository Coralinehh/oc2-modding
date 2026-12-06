"""Write a per-episode summary alongside the raw recordings."""
import csv
import json
from pathlib import Path
from .audit import audit
from .attempts import inspect as attempts
from .diagnostics import inspect as diagnose

def summarize(root):
    rows=[]
    for path in sorted(root.glob('*/result.json')):
        folder=path.parent
        r=json.loads(path.read_text())
        a=audit(folder)
        d=diagnose(folder)
        j=attempts(folder)
        for name,data in [('efficiency',a),('diagnostics',d),('attempts',j)]:
            (folder/(name+'.json')).write_text(json.dumps(data,indent=2))
        times=a['deliveries_sim_seconds']
        row=dict(episode=folder.name,seed=r['seed'],strategy=r['mode'],natural=r['natural'],
            score=r['score']['total'],deliveries=r['score']['deliveries'],expire_deductions=r['score']['expireDeductions'],
            expiration_deduction_windows=r['events'].get('timeout_deduction',0),native_wrong_deliveries=None,
            steps=r['steps'],sim_seconds=r['sim_seconds'],wall_seconds=r['wall_seconds'],
            first_delivery=times[0] if times else None,mean_interval=a['mean_delivery_interval'],deliveries_per_sim_min=a['per_minute'],
            both_active=a['both_active_fraction'],same_target_steps=j['concurrent_same_planned_target_steps'],
            same_target_interactions=d['events'].get('concurrent_j_same_native_target',0),burnt=d['events'].get('burnt_batches',0),
            bin_disposals=d['events'].get('confirmed_disposals',0),bc_approved=r['bc_approved'],recording=r['raw'])
        for c in range(2):
            prefix='chef'+str(c+1)+'_'
            row[prefix+'wait_fraction']=a['wait_fraction'][c]
            row[prefix+'plate_wait_s']=a['plate_wait_during_cooking_seconds'][c]
            row[prefix+'unassigned_with_spare_hob_and_uncovered_rice_s']=d['idle_seconds_by_context'][c].get('empty_hand_and_spare_rice_capacity',0)
            row[prefix+'interaction_subtasks']=sum(a['observed_task_completions'][c].values())
            for key in ('native_expected_result','unconfirmed_expected_result','distinct_failed_runs','recovered_same_task_target'):
                row[prefix+key]=j['by_chef'][c].get(key,0)
        rows.append(row)
    with (root/'episodes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for row in rows:
        print(row['episode'],row['score'],row['deliveries'],round(row['deliveries_per_sim_min'],2),
            round(row['chef1_wait_fraction'],3),round(row['chef2_wait_fraction'],3), round(row['both_active'],3))
if __name__=='__main__':
    summarize(Path(__file__).resolve().parents[1]/'data'/'expert_sushi_pilot')
