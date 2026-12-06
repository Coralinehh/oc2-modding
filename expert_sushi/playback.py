"""Build one self-contained browser replay of the selected natural episode."""
import base64
import gzip
import io
import json
from pathlib import Path

def keep(data,keys):
    return {k:data[k] for k in keys if k in data}

def build(folder):
    source=Path(json.loads((folder/'result.json').read_text())['raw'])/'steps.jsonl.gz'
    buffer=io.BytesIO()
    with gzip.open(source,'rt',encoding='utf8') as raw,gzip.GzipFile(fileobj=buffer,mode='wb') as slim:
        for line in raw:
            row=json.loads(line)
            s=row['snapshot']
            frame=keep(s,['unityTime','score','flow'])
            frame['stations']={'list':[keep(x,['center','onFire','kind','dispenses','item']) for x in s['stations']['list']]}
            frame['items']=[keep(x,['entityId','isPlate','contents','cooking','stackSize','object','pos','attached','heldBy','onStation']) for x in s['items']]
            frame['chefs']=[keep(x,['pos','facing']) for x in s['chefs']]
            slim.write((json.dumps(dict(actions=row['actions'],snapshot=frame),separators=(',',':'))+'\n').encode())
    html=(Path(__file__).parent/'replay.html').read_text(encoding='utf8')
    encoded=base64.b64encode(buffer.getvalue()).decode()
    js="""<script>
(async()=>{const bytes=Uint8Array.from(atob(document.getElementById('packed').textContent),ch=>ch.charCodeAt(0));
const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip')).pipeThrough(new TextDecoderStream());
let tail='';for await(const chunk of stream){const lines=(tail+chunk).split('\\n');tail=lines.pop();for(const line of lines)if(line)rows.push(JSON.parse(line))}
if(tail)rows.push(JSON.parse(tail));el('frame').max=rows.length-1;draw()})().catch(err=>el('info').textContent=String(err))
</script>"""
    html=html.replace('</html>','<script id="packed" type="application/octet-stream">'+encoded+'</script>'+js+'</html>')
    path=folder/'full_replay.html'
    path.write_text(html,encoding='utf8')
    return path

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]/'data'/'expert_sushi_pilot'
    for mode in ('fixed','dynamic','multi'):
        eligible=[]
        for p in root.glob(mode+'_*/result.json'):
            r=json.loads(p.read_text())
            if r['natural']:eligible.append((r['score']['total'],p.parent))
        if eligible:print(build(max(eligible)[1]))
