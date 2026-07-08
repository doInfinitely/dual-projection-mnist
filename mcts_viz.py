"""Zero-dependency live dashboard for mcts_mutants: stdlib HTTP thread with
two canvas layouts — 'tidy' (depth columns) and 'force' (force-directed, a la
The_Monte's d3 view, hand-rolled). Node radius ~ sqrt(N), color ~ Q
percentile, gold path = best line. Poll /state.json every 2s; positions
persist across polls so the tree grows instead of re-jiggling."""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {"json": json.dumps({"nodes": [], "stats": {}})}
PARAMS = {}  # live-tunable knobs: POST /params writes, the runner reads
DASH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "mcts_dashboard.html")

PAGE = """<!doctype html><html><head><title>MCTS mutants</title><style>
body{margin:0;background:#15171b;color:#edeef0;overflow:hidden;
font:13px ui-monospace,Menlo,monospace}
#hdr{padding:10px 16px;border-bottom:1px solid #2e323a;display:flex;gap:22px;
flex-wrap:wrap;align-items:center}
#hdr b{color:#4d8fe0}
#mode{background:#262a31;color:#edeef0;border:1px solid #2e323a;
padding:3px 10px;cursor:pointer;font:inherit;border-radius:4px}
canvas{display:block}
</style></head><body>
<div id="hdr"><button id="mode">layout: force</button><span id="stats"></span></div>
<canvas id="cv"></canvas><script>
const cv=document.getElementById('cv'),stats=document.getElementById('stats'),
btn=document.getElementById('mode');
let layout='force';
btn.onclick=()=>{layout=layout==='force'?'tidy':'force';
btn.textContent='layout: '+layout;};
let data={nodes:[],stats:{}};
const pos=new Map(); // id -> {x,y,vx,vy} persists across polls

function ensurePos(n,byId){
  if(pos.has(n.id))return;
  const p=n.pid&&pos.get(n.pid);
  const W=innerWidth,H=innerHeight-60;
  pos.set(n.id,{x:p?p.x+(Math.random()-.5)*30:W/2+(Math.random()-.5)*60,
                y:p?p.y+(Math.random()-.5)*30:H/2+(Math.random()-.5)*60,
                vx:0,vy:0});
}

function forceStep(nodes,byId){
  const W=innerWidth,H=innerHeight-60;
  const CH=-45,LD=22,LS=.5,CE=.02,DAMP=.85;
  // repulsion via coarse grid binning
  const cell=60,grid=new Map();
  nodes.forEach(n=>{const p=pos.get(n.id);
    const k=(p.x/cell|0)+':'+(p.y/cell|0);
    (grid.get(k)||grid.set(k,[]).get(k)).push(n);});
  nodes.forEach(n=>{const p=pos.get(n.id);
    const gx=p.x/cell|0,gy=p.y/cell|0;
    for(let dx=-1;dx<2;dx++)for(let dy=-1;dy<2;dy++){
      const bin=grid.get((gx+dx)+':'+(gy+dy));if(!bin)continue;
      for(const m of bin){if(m.id===n.id)continue;
        const q=pos.get(m.id);let ddx=p.x-q.x,ddy=p.y-q.y;
        let d2=ddx*ddx+ddy*ddy||1;if(d2>3600)continue;
        const f=CH/d2;p.vx-=f*ddx;p.vy-=f*ddy;}}
    // centering
    p.vx+=(W/2-p.x)*CE;p.vy+=(H/2-p.y)*CE;});
  // springs
  nodes.forEach(n=>{if(!n.pid||!byId[n.pid])return;
    const p=pos.get(n.id),q=pos.get(n.pid);
    const dx=q.x-p.x,dy=q.y-p.y,d=Math.sqrt(dx*dx+dy*dy)||1;
    const f=LS*(d-LD)/d;
    p.vx+=dx*f;p.vy+=dy*f;q.vx-=dx*f*.3;q.vy-=dy*f*.3;});
  nodes.forEach(n=>{const p=pos.get(n.id);
    p.vx*=DAMP;p.vy*=DAMP;p.x+=p.vx;p.y+=p.vy;});
}

function tidyPlace(nodes){
  const W=innerWidth,H=innerHeight-60;
  const depths={};nodes.forEach(n=>{(depths[n.d]=depths[n.d]||[]).push(n)});
  const maxD=Math.max(...Object.keys(depths).map(Number));
  Object.entries(depths).forEach(([d,ns])=>{
    ns.sort((a,b)=>(a.pid||'').localeCompare(b.pid||'')||b.N-a.N);
    ns.forEach((n,i)=>{const p=pos.get(n.id);
      p.x=40+(W-80)*d/Math.max(maxD,1);
      p.y=20+(H-40)*(i+0.5)/ns.length;p.vx=0;p.vy=0;});});
}

function draw(){
  requestAnimationFrame(draw); // schedule FIRST so an empty frame can't kill the loop
  const W=innerWidth,H=innerHeight-60;cv.width=W;cv.height=H;
  const ctx=cv.getContext('2d');ctx.clearRect(0,0,W,H);
  const nodes=data.nodes;if(!nodes.length)return;
  const byId={};nodes.forEach(n=>byId[n.id]=n);
  nodes.forEach(n=>ensurePos(n,byId));
  if(layout==='force')forceStep(nodes,byId);else tidyPlace(nodes);
  const qs=nodes.map(n=>n.Q).sort((a,b)=>a-b);
  const qlo=qs[Math.floor(qs.length*.05)],qhi=qs[Math.floor(qs.length*.95)];
  ctx.strokeStyle='#2e323a';
  nodes.forEach(n=>{const p=byId[n.pid];if(!p)return;
    const a=pos.get(n.id),b=pos.get(n.pid);
    ctx.beginPath();ctx.moveTo(b.x,b.y);ctx.lineTo(a.x,a.y);ctx.stroke();});
  // gold path: to best-R leaf if R present, else most-visited chain
  const hasR=nodes.some(n=>n.R!==undefined);
  ctx.strokeStyle='#eda100';ctx.lineWidth=2;
  if(hasR){
    let best=nodes.reduce((a,b)=>((b.R??-1e9)>(a.R??-1e9)?b:a));
    let cur=best;
    while(cur&&byId[cur.pid]){const a=pos.get(cur.id),b=pos.get(cur.pid);
      ctx.beginPath();ctx.moveTo(b.x,b.y);ctx.lineTo(a.x,a.y);ctx.stroke();
      cur=byId[cur.pid];}
  }else{
    let cur=nodes.find(n=>!byId[n.pid]);
    while(cur){const kids=nodes.filter(n=>n.pid===cur.id);
      if(!kids.length)break;const nx=kids.reduce((a,b)=>a.N>=b.N?a:b);
      const a=pos.get(cur.id),b=pos.get(nx.id);
      ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();
      cur=nx;}
  }
  ctx.lineWidth=1;
  nodes.forEach(n=>{const t=Math.max(0,Math.min(1,(n.Q-qlo)/(qhi-qlo+1e-9)));
    const p=pos.get(n.id);
    ctx.fillStyle=`rgb(${40+40*(1-t)},${80+120*t},${230-90*t})`;
    ctx.beginPath();ctx.arc(p.x,p.y,2+2.2*Math.sqrt(n.N),0,7);ctx.fill();});
}

async function poll(){try{
  data=await(await fetch('/state.json')).json();
  const st=data.stats;
  stats.innerHTML=`<span>iter <b>${st.iter||0}</b></span>
  <span>commits <b>${st.commits||0}</b></span>
  <span>nodes <b>${st.nodes||0}</b></span>
  <span>depth <b>${st.maxdepth||0}</b></span>
  <span>Q_root <b>${(st.q_root||0).toFixed(3)}</b></span>
  <span>val <b>${(st.val_acc||0).toFixed(4)}</b></span>
  <span>best <b>${(st.best||0).toFixed(4)}</b></span>
  <span>${st.flops||''} flops</span>`;
  // drop positions of vanished nodes (pruned/committed away)
  const live=new Set(data.nodes.map(n=>n.id));
  for(const id of pos.keys())if(!live.has(id))pos.delete(id);
}catch(e){}}
setInterval(poll,2000);poll();requestAnimationFrame(draw);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/state.json"):
            body = STATE["json"].encode()
            ctype = "application/json"
        elif self.path.startswith("/params"):
            body = json.dumps(PARAMS).encode()
            ctype = "application/json"
        else:
            try:  # read from disk each request: dashboard edits need no restart
                with open(DASH) as f:
                    body = f.read().encode()
            except OSError:
                body = PAGE.encode()
            ctype = "text/html"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path.startswith("/params"):
            n = int(self.headers.get("Content-Length", 0))
            try:
                PARAMS.update(json.loads(self.rfile.read(n)))
            except (json.JSONDecodeError, TypeError):
                pass
        body = json.dumps(PARAMS).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def publish(tree, stats, scores=None, max_nodes=1200):
    """Snapshot the current root's subtree (top nodes by visits).
    scores: optional node_id -> best-descendant-reward (global mode)."""
    root_id = tree.root_id
    keep = []
    stack = [root_id]
    while stack:
        nid = stack.pop()
        n = tree.nodes[nid]
        keep.append(n)
        stack.extend(n.children)
    keep.sort(key=lambda n: -n.N)
    keep = keep[:max_nodes]
    ids = {n.node_id for n in keep}
    base = tree.nodes[root_id].depth
    nodes = []
    for n in keep:
        d = {"id": n.node_id,
             "pid": n.parent_id if n.parent_id in ids else None,
             "N": n.N, "Q": round(n.Q, 4), "d": n.depth - base}
        if scores is not None and n.node_id in scores:
            d["R"] = round(scores[n.node_id], 4)
        nodes.append(d)
    STATE["json"] = json.dumps({"nodes": nodes, "stats": stats})


def serve(port):
    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
