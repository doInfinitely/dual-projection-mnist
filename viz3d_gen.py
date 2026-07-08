"""Generate network_3d.html: interactive 3D view of the dual-projection net.
W = P - N summed per edge; blue = net excitatory, red = net inhibitory;
opacity/width ~ |W|. Top-k slider, hover cones, click a neuron to see its
full weight row as a 2D image (hidden: 28x28; output: 8x8 + composed 28x28
linearized receptive field). Full matrices embedded, rounded to 4 dp."""
import json
import numpy as np

MODELS = [("model_bp64.npz", "backprop"),
          ("model_func.npz", "annealed func-graph"),
          ("model_lat_0.05.npz", "lattice δ=0.05")]
K_MAX = 32   # edges embedded per neuron; slider filters below this


def extract(path):
    d = np.load(path)
    W0 = (d["P0"] - d["N0"])[:, :784]
    W1 = (d["P1"] - d["N1"])[:, :64]
    edges = []
    for h in range(64):
        idx = np.argsort(-np.abs(W0[h]))[:K_MAX]
        for rank, j in enumerate(idx):
            edges.append([0, int(j), h, round(float(W0[h, j]), 5), rank])
    for o in range(10):
        idx = np.argsort(-np.abs(W1[o]))[:K_MAX]
        for rank, j in enumerate(idx):
            edges.append([1, int(j), o, round(float(W1[o, j]), 5), rank])
    return {"edges": edges,
            "W0": np.round(W0, 4).tolist(),
            "W1": np.round(W1, 4).tolist()}


data = {name: extract(path) for path, name in MODELS}

html = """<title>Dual-Projection Network in 3D</title>
<style>
body{margin:0;background:#101216;color:#edeef0;overflow:hidden;
font:13px ui-monospace,Menlo,monospace}
#hdr{position:fixed;top:0;left:0;right:0;padding:10px 16px;display:flex;
gap:14px;align-items:center;z-index:2;flex-wrap:wrap}
button{background:#1c1f24;color:#edeef0;border:1px solid #2e323a;
padding:4px 12px;cursor:pointer;font:inherit;border-radius:4px}
button.on{border-color:#4d8fe0;color:#4d8fe0}
#legend{margin-left:auto;display:flex;gap:16px;color:#858b96;flex-wrap:wrap}
.sw{display:inline-block;width:18px;height:3px;border-radius:2px;
vertical-align:middle;margin-right:6px}
#kwrap{display:flex;align-items:center;gap:8px;color:#858b96}
#kwrap input{width:120px;accent-color:#4d8fe0}
canvas#cv{display:block;cursor:grab}
#panel{position:fixed;right:16px;top:56px;background:#1c1f24;
border:1px solid #2e323a;border-radius:6px;padding:14px;display:none;
z-index:3;max-width:260px}
#panel h3{margin:0 0 8px;font-size:13px;font-weight:600;color:#edeef0}
#panel .cap{color:#858b96;font-size:11.5px;margin:8px 0 4px}
#panel canvas{display:block;image-rendering:pixelated;border-radius:3px}
#pclose{position:absolute;top:8px;right:10px;cursor:pointer;color:#858b96}
</style>
<div id="hdr">
  <span id="btns"></span>
  <span id="kwrap">top-k <input id="kslider" type="range" min="4" max="32"
    value="16"><b id="kval">16</b></span>
  <span id="legend">
    <span><span class="sw" style="background:#4d8fe0"></span>net excitatory</span>
    <span><span class="sw" style="background:#e05c5c"></span>net inhibitory</span>
    <span>hover: cone &middot; click: weight image &middot; drag/wheel: orbit</span>
  </span>
</div>
<div id="panel"><span id="pclose">&times;</span><h3 id="ptitle"></h3>
<div id="pbody"></div></div>
<canvas id="cv"></canvas>
<script>
const DATA=__DATA__;
const names=Object.keys(DATA);let cur=names[0];
const btns=document.getElementById('btns');
names.forEach(n=>{const b=document.createElement('button');
  b.textContent=n;b.className=n===cur?'on':'';
  b.onclick=()=>{cur=n;[...btns.children].forEach(x=>x.className='');
    b.className='on';if(sel)showPanel(sel);};btns.appendChild(b);});
const ks=document.getElementById('kslider'),kv=document.getElementById('kval');
let K=16;ks.oninput=()=>{K=+ks.value;kv.textContent=K;};

function posInput(j){const x=j%28,y=(j/28|0);
  return [(x-13.5)/13.5*1.15,(y-13.5)/13.5*1.15,-1.35];}
function posHidden(h){const x=h%8,y=(h/8|0);
  return [(x-3.5)/3.5*.62,(y-3.5)/3.5*.62,0];}
function posOut(o){return [(o-4.5)/4.5*.95,0,1.35];}

const cv=document.getElementById('cv'),ctx=cv.getContext('2d');
let rx=-.42,ry=.6,zoom=1,drag=false,moved=false,px=0,py=0,spin=true;
let hover=null,sel=null;
cv.onmousedown=e=>{drag=true;moved=false;spin=false;px=e.clientX;py=e.clientY;
  cv.style.cursor='grabbing';};
onmouseup=e=>{if(drag&&!moved){ // click
    if(hover){sel=hover;showPanel(sel);}
    else{sel=null;document.getElementById('panel').style.display='none';}}
  drag=false;cv.style.cursor='grab';};
onmousemove=e=>{
  if(drag){if(Math.abs(e.clientX-px)+Math.abs(e.clientY-py)>3)moved=true;
    ry+=(e.clientX-px)*.006;rx+=(e.clientY-py)*.006;
    rx=Math.max(-1.5,Math.min(1.5,rx));px=e.clientX;py=e.clientY;return;}
  mouse=[e.clientX,e.clientY];};
let mouse=[0,0];
cv.addEventListener('wheel',e=>{e.preventDefault();
  zoom=Math.max(.4,Math.min(4,zoom*Math.exp(-e.deltaY*.001)));},
  {passive:false});

function project(p,W,H){
  const cy=Math.cos(ry),sy=Math.sin(ry),cx=Math.cos(rx),sx=Math.sin(rx);
  let x=p[0]*cy+p[2]*sy, z=-p[0]*sy+p[2]*cy, y=p[1];
  let y2=y*cx-z*sx, z2=y*sx+z*cx;
  const f=3.2, s=Math.min(W,H)*.42*zoom*f/(f+z2);
  return [W/2+x*s, H/2+y2*s, z2, s/(Math.min(W,H)*.42*zoom)];
}
function nodeKey(layer,t){return layer+':'+t;}
function touches(e,k){ // does edge touch selected/hovered node key?
  const [layer,j,t]=e;
  if(k[0]==='h')return (layer===0&&t===k[1])||(layer===1&&j===k[1]);
  if(k[0]==='o')return layer===1&&t===k[1];
  if(k[0]==='i')return layer===0&&j===k[1];
  return false;}

function draw(){
  requestAnimationFrame(draw);
  if(spin)ry+=.0035;
  const W=innerWidth,H=innerHeight;cv.width=W;cv.height=H;
  ctx.clearRect(0,0,W,H);
  const edges=DATA[cur].edges.filter(e=>e[4]<K);
  let wmax=0;for(const e of edges)wmax=Math.max(wmax,Math.abs(e[3]));
  // hover hit-test on hidden + output nodes
  hover=null;let hd=14;
  for(let h=0;h<64;h++){const P=project(posHidden(h),W,H);
    const d=Math.hypot(P[0]-mouse[0],P[1]-mouse[1]);
    if(d<hd){hd=d;hover=['h',h];}}
  for(let o=0;o<10;o++){const P=project(posOut(o),W,H);
    const d=Math.hypot(P[0]-mouse[0],P[1]-mouse[1]);
    if(d<hd){hd=d;hover=['o',o];}}
  const focus=hover||sel;
  const order=[...edges].sort((a,b)=>Math.abs(a[3])-Math.abs(b[3]));
  const seen=new Set();
  for(const e of order){
    const [layer,j,t,w]=e;
    const a=layer===0?posInput(j):posHidden(j);
    const b=layer===0?posHidden(t):posOut(t);
    const A=project(a,W,H),B=project(b,W,H);
    const m=Math.abs(w)/wmax;
    let al=.06+.8*Math.pow(m,.65);
    if(focus)al*= touches(e,focus)?1.0:0.08;
    ctx.strokeStyle=w>=0?`rgba(77,143,224,${al})`:`rgba(224,92,92,${al})`;
    ctx.lineWidth=.4+2.4*m+(focus&&touches(e,focus)?.6:0);
    ctx.beginPath();ctx.moveTo(A[0],A[1]);ctx.lineTo(B[0],B[1]);ctx.stroke();
    if(layer===0)seen.add(j);
  }
  ctx.fillStyle='rgba(160,165,175,.75)';
  for(const j of seen){const P=project(posInput(j),W,H);
    ctx.beginPath();ctx.arc(P[0],P[1],1.6*P[3]+.6,0,7);ctx.fill();}
  ctx.strokeStyle='rgba(120,125,135,.25)';ctx.lineWidth=1;
  const c=[[-1.15,-1.15],[1.15,-1.15],[1.15,1.15],[-1.15,1.15]];
  ctx.beginPath();
  c.forEach((q,i)=>{const P=project([q[0],q[1],-1.35],W,H);
    i?ctx.lineTo(P[0],P[1]):ctx.moveTo(P[0],P[1]);});
  ctx.closePath();ctx.stroke();
  for(let h=0;h<64;h++){const P=project(posHidden(h),W,H);
    const isF=focus&&focus[0]==='h'&&focus[1]===h;
    ctx.fillStyle=isF?'#eda100':'#e8eae4';
    ctx.beginPath();ctx.arc(P[0],P[1],(isF?4.5:3.2)*P[3]+1,0,7);ctx.fill();}
  for(let o=0;o<10;o++){const P=project(posOut(o),W,H);
    const isF=focus&&focus[0]==='o'&&focus[1]===o;
    ctx.fillStyle='#eda100';
    ctx.beginPath();ctx.arc(P[0],P[1],(isF?6:4.5)*P[3]+1.2,0,7);ctx.fill();
    ctx.fillStyle='#edeef0';ctx.font=`${Math.round(12*P[3]+7)}px ui-monospace`;
    ctx.textAlign='center';ctx.fillText(o,P[0],P[1]-8*P[3]-6);}
  ctx.fillStyle='rgba(160,165,175,.8)';ctx.font='12px ui-monospace';
  const L1=project([0,1.45,-1.35],W,H);ctx.fillText('input 28×28',L1[0],L1[1]);
  const L2=project([0,.95,0],W,H);ctx.fillText('hidden 8×8',L2[0],L2[1]);
  const L3=project([0,.5,1.35],W,H);ctx.fillText('output',L3[0],L3[1]);
  cv.style.cursor=hover?'pointer':(drag?'grabbing':'grab');
}
requestAnimationFrame(draw);

// ---- weight-image panel ----
function paintGrid(canvas,vals,side,cell){
  canvas.width=side*cell;canvas.height=side*cell;
  const g=canvas.getContext('2d');
  let m=0;for(const v of vals)m=Math.max(m,Math.abs(v));
  for(let i=0;i<vals.length;i++){
    const v=vals[i]/(m+1e-12),x=i%side,y=(i/side|0);
    const t=Math.pow(Math.abs(v),.7);
    g.fillStyle=v>=0?`rgb(${16+61*t},${18+125*t},${22+202*t})`
                    :`rgb(${16+208*t},${18+74*t},${22+70*t})`;
    g.fillRect(x*cell,y*cell,cell,cell);}
}
function showPanel(k){
  const panel=document.getElementById('panel'),
        body=document.getElementById('pbody'),
        title=document.getElementById('ptitle');
  body.innerHTML='';
  const D=DATA[cur];
  if(k[0]==='h'){
    const h=k[1];
    title.textContent=`hidden neuron ${h}  (grid ${h%8},${h/8|0})`;
    const cap=document.createElement('div');cap.className='cap';
    cap.textContent='input weights P−N (28×28)';body.appendChild(cap);
    const c1=document.createElement('canvas');body.appendChild(c1);
    paintGrid(c1,D.W0[h],28,8);
  }else if(k[0]==='o'){
    const o=k[1];
    title.textContent=`output neuron — digit ${o}`;
    const cap1=document.createElement('div');cap1.className='cap';
    cap1.textContent='hidden weights P−N (8×8)';body.appendChild(cap1);
    const c1=document.createElement('canvas');body.appendChild(c1);
    paintGrid(c1,D.W1[o],8,28);
    const cap2=document.createElement('div');cap2.className='cap';
    cap2.textContent='composed receptive field W1·W0 (28×28, linearized)';
    body.appendChild(cap2);
    const comp=new Array(784).fill(0);
    for(let h=0;h<64;h++){const w=D.W1[o][h];if(!w)continue;
      const row=D.W0[h];for(let j=0;j<784;j++)comp[j]+=w*row[j];}
    const c2=document.createElement('canvas');body.appendChild(c2);
    paintGrid(c2,comp,28,8);
  }
  panel.style.display='block';
}
document.getElementById('pclose').onclick=()=>{sel=null;
  document.getElementById('panel').style.display='none';};
</script>"""

html = html.replace("__DATA__", json.dumps(data))
open("network_3d.html", "w").write(html)
import os
print("wrote network_3d.html:",
      round(os.path.getsize("network_3d.html") / 1e6, 2), "MB,",
      {k: len(v["edges"]) for k, v in data.items()}, "edges")
