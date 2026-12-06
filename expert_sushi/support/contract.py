import math

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def validate_rows(rows, meta):
    require(meta['source'] in ('policy','human') and meta['framesPerStep']==6 and meta['chefs']==2,'contract')
    require(meta['end'] in ('done','stopped','truncated','left'),'unconfirmed end')
    require(len(rows)>=2,'no transitions')
    for i,r in enumerate(rows):
        s=r['snapshot'];lv=s['level']
        require((lv['levelId'],lv['gameMode'],lv['playerCount'])==(2,'Survival',2),'wrong level')
        require(r['step']==i and r['frame']==s['frame'] and math.isfinite(r['time']),'boundary identity')
        require(not s['errors'],'snapshot errors')
        require([c['player'] for c in s['chefs']]==[0,1],'chef order')
        items=[x['entityId'] for x in s['items']];stations=[x['entityId'] for x in s['stations']['list']]
        require(len(items)==len(set(items)) and len(stations)==len(set(stations)),'duplicate entities')
        for chef in s['chefs']:
            for key in ('jTarget','kTarget'):
                target=chef[key]
                if target:require(target['entityId'] in set(items+stations),'unresolved target')
        owners=[it['heldBy'] for it in s['items'] if it.get('heldBy') is not None]
        require(len(set(owners))==len(owners) and set(owners)<={0,1},'invalid heldBy')
        for st in s['stations']['list']:
            if st.get('item'):require(st['item']['entityId'] in items,'dangling station item')
        for it in s['items']:
            if it.get('onStation'):require(it['onStation']['entityId'] in stations,'dangling station')
            require(all(k in items for k in it.get('stackItems',[])), 'dangling stack member')
        if i+1==len(rows):break
        n=rows[i+1];a=r['actions']
        require(isinstance(a,list) and len(a)==2 and all(len(v)==4 and all(type(k) is int and 0<=k<=mx for k,mx in zip(v,(8,1,1,1))) for v in a),'invalid action')
        require(n['frames']-r['frames']==6 and n['frame']>r['frame'] and n['time']>r['time'],'discontinuous boundary')
        if meta['source']=='policy':require(n['frame']-r['frame']==6,'native frame gap')
        for chef,expected in zip(n['snapshot']['chefs'],a,strict=True):
            inp=chef['rlInput'];require([inp[k] for k in ('direction','j','k','l')]==expected,'action readback')
        require(s['flow']['inRound'],'transition after end')
    if meta['end']=='done':require(rows[-1]['actions'] is None and not rows[-1]['snapshot']['flow']['inRound'],'terminal evidence')
