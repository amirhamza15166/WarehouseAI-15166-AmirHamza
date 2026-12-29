"""Dashboard HTML template. build_dashboard() in make_outputs.py injects
the real trained weights, layouts, results and curves as JSON, producing
a single self-contained dashboard.html that runs offline."""
TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>WarehouseAI - Smart Warehouse Delivery Robot · 15166 AMIR HAMZA</title>
<style>
:root{--ink:#182630;--muted:#5b6d78;--line:#dde5e7;--bg:#f4f7f7;--green:#087f71;--soft:#e6f5ef;--blue:#2879bd;--orange:#db9437;--red:#cb4a45}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
button,select,input{font:inherit}button,select{border:1px solid var(--line);background:#fff;color:var(--ink);border-radius:8px;padding:9px 14px;cursor:pointer;min-height:40px}
button:hover{border-color:var(--green)}button:disabled{opacity:.45;cursor:not-allowed}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #81c8ba;outline-offset:2px}
button.primary{background:var(--green);color:#fff;border-color:var(--green);font-weight:650}
button.on{background:var(--soft);border-color:var(--green);color:var(--green);font-weight:650}
header{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid var(--line);padding:12px 28px;display:flex;align-items:center;gap:18px;flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:11px;font-weight:800;font-size:19px;letter-spacing:-.5px}
.brand-icon{background:var(--green);color:#fff;border-radius:9px;width:36px;height:36px;display:grid;place-items:center}
nav{display:flex;gap:4px;margin-left:auto}nav a{color:var(--muted);text-decoration:none;padding:7px 11px;border-radius:7px;font-weight:600}
nav a:hover{background:var(--soft);color:var(--green)}
.shell{max-width:1480px;margin:auto;padding:24px 28px 40px}
.eyebrow{font-size:11px;letter-spacing:.12em;font-weight:750;color:var(--muted);text-transform:uppercase}
h1{font-size:30px;letter-spacing:-1px;margin:4px 0 3px;line-height:1.2}h2{font-size:17px;letter-spacing:-.3px;margin:0 0 4px}
h3{font-size:14px;margin:18px 0 8px}p{margin:0;color:var(--muted)}.mini{font-size:12px;color:var(--muted)}
.headrow,.between{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
.chip{padding:5px 10px;border-radius:6px;background:var(--soft);color:var(--green);font-size:12px;font-weight:700}
.chip.bad{background:#fbe9e8;color:var(--red)}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0 14px}
.metric,.panel{background:#fff;border:1px solid var(--line);border-radius:13px}
.metric{padding:14px 17px}.metric label{display:block;color:var(--muted);font-size:12px}
.metric strong{font-size:27px;letter-spacing:-1px;display:block;line-height:1.3;font-variant-numeric:tabular-nums}
.metric small{color:var(--muted)}
.layout{display:grid;grid-template-columns:minmax(0,1.62fr) minmax(300px,1fr);gap:14px;align-items:start}
.panel{padding:18px;min-width:0;margin-bottom:14px}
.mapwrap{background:#f8faf9;border:1px solid var(--line);border-radius:10px;display:flex;justify-content:center;padding:10px}
.mapwrap svg{width:100%;max-width:620px;display:block}
#robotG{transition:transform .28s ease}
@media(prefers-reduced-motion:reduce){#robotG{transition:none}}
.legend{display:flex;gap:13px;flex-wrap:wrap;margin-top:12px;color:var(--muted);font-size:12px}
.legend span{display:flex;align-items:center;gap:5px}.sw{width:12px;height:12px;border-radius:3px;display:inline-block}
.controls{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0 4px}
.controlrow{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:12px 0}
.field{display:flex;flex-direction:column;gap:5px;color:var(--muted);font-size:12px}.field select{width:100%}
.detail{display:flex;justify-content:space-between;gap:10px;padding:8px 0;border-bottom:1px solid #eef1f2;font-size:13px}
.detail span:first-child{color:var(--muted)}.detail strong{font-variant-numeric:tabular-nums;text-align:right}
.bar{height:9px;background:#e9efef;border-radius:9px;overflow:hidden;margin:9px 0 5px}.bar>div{height:100%;background:var(--green);transition:width .25s}
.phase{display:flex;align-items:center;gap:9px;padding:8px 0}.dot{width:11px;height:11px;border-radius:50%;background:#dce4e4;flex:none}
.phase.active{font-weight:700;color:var(--green)}.phase.active .dot{background:var(--green);box-shadow:0 0 0 4px #dff1ec}
.phase.done .dot{background:var(--green)}
.log{height:168px;overflow:auto;margin-top:6px}.logitem{display:flex;gap:10px;border-bottom:1px solid #edf0f1;padding:7px 0;font-size:12px}
.logitem time{color:var(--muted);font-variant-numeric:tabular-nums;min-width:52px}
.hint{background:#f2f6f5;padding:9px 11px;border-radius:7px;font-size:12px;color:#51666a;margin-top:10px}
.qrow{display:grid;grid-template-columns:52px 1fr 64px;align-items:center;gap:9px;padding:5px 0;font-size:13px}
.qtrack{position:relative;height:14px;background:#eef3f2;border-radius:4px}
.qfill{position:absolute;top:0;bottom:0;background:#9ccfc3;border-radius:4px}
.qrow.best{font-weight:750;color:var(--green)}.qrow.best .qfill{background:var(--green)}
.qval{text-align:right;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;font-size:13px;margin-top:8px}
th,td{padding:8px 10px;border-bottom:1px solid #e8eeee;text-align:right;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-size:12px}
tr.hl td{background:var(--soft);font-weight:650}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
canvas.chart{width:100%;height:250px;display:block}
.policy{display:grid;gap:3px;max-width:330px}
.pcell{aspect-ratio:1;display:grid;place-items:center;background:#f4f8f7;border:1px solid var(--line);border-radius:5px;font-size:16px}
.pcell.shelf{background:#596b76;color:#fff}.pcell.pick{background:#f7e3c3}.pcell.drop{background:#d3e7f5}
code{background:#eef3f2;padding:1px 6px;border-radius:5px;font-size:12.5px}
.foot{margin-top:16px;font-size:12px;color:var(--muted)}
.maptile{cursor:pointer}.maptile:hover{stroke:var(--green);stroke-width:2}
@media(max-width:900px){.layout,.grid2{grid-template-columns:1fr}.shell{padding:18px 14px}header{padding:12px 14px}.metrics{grid-template-columns:repeat(2,1fr)}nav{margin-left:0}}
@media(max-width:430px){h1{font-size:24px}.controlrow{grid-template-columns:1fr}.metric strong{font-size:22px}}
</style></head><body>
<header>
  <div class="brand"><div class="brand-icon"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><rect x="4" y="6" width="16" height="13" rx="3"/><path d="M12 6V3m-3 19h6M2 11v4m20-4v4"/><circle cx="9" cy="12" r="1" fill="currentColor"/><circle cx="15" cy="12" r="1" fill="currentColor"/></svg></div>WarehouseAI</div>
  <span class="mini">CSC-342(L) · AMIR HAMZA · 15166 · seed S=166</span>
  <nav><a href="#live">Live simulation</a><a href="#results">Results</a><a href="#training">Training</a><a href="#viva">How it works</a></nav>
</header>
<main class="shell">
<div class="headrow"><div>
  <div class="eyebrow">Smart Warehouse Delivery Robot - Q-Table to Deep Q-Network</div>
  <h1>Robot control center</h1>
  <p>Real trained agents running live in your browser - Q-Learning, DQN and Double DQN weights are embedded in this page. No pathfinding, no fake scores.</p>
</div><span class="chip" id="status">Ready</span></div>

<section class="metrics">
  <div class="metric"><label>Robot battery</label><strong id="battery">100%</strong><small>−2% per action · charger refills</small></div>
  <div class="metric"><label>Episode steps</label><strong id="steps">0</strong><small id="limit">Limit 200</small></div>
  <div class="metric"><label>Cumulative reward</label><strong id="reward">0</strong><small>−1 step · −5 collision · +10 pickup · +20 delivery</small></div>
  <div class="metric"><label>Collisions</label><strong id="collisions">0</strong><small>Walls and shelves</small></div>
</section>

<div class="layout" id="live">
<div>
  <section class="panel">
    <div class="between"><div><h2>Live warehouse map</h2><p class="mini" id="mapdescription"></p></div><span class="chip" id="modebadge"></span></div>
    <div class="mapwrap"><svg id="map" viewBox="0 0 560 520" role="img" aria-label="Warehouse grid with robot, shelves, pickup, drop-off and charger"></svg></div>
    <div class="legend">
      <span><i class="sw" style="background:#087f71"></i>Robot</span>
      <span><i class="sw" style="background:#596b76"></i>Shelf</span>
      <span><i class="sw" style="background:#fff;border:2px solid #cb4a45"></i>Extra stress shelf</span>
      <span><i class="sw" style="background:#db9437"></i>Pickup</span>
      <span><i class="sw" style="background:#2879bd"></i>Drop-off</span>
      <span><i class="sw" style="background:#80bd68"></i>Charger</span>
      <span><i class="sw" style="background:#b5dcd4"></i>Travel history</span>
    </div>
    <div class="controls">
      <button class="primary" id="run">▶ Run mission</button>
      <button id="step">Step</button>
      <button id="reset">↺ Reset</button>
      <button id="newmission">🎲 New random mission</button>
      <button id="stress">+3 shelves (stress test)</button>
    </div>
    <div class="controlrow">
      <label class="field">Warehouse
        <select id="size"><option value="10">Large · 10 × 10 · 15 shelves · battery</option>
        <option value="6">Small · 6 × 6 · 5 shelves · fixed targets</option></select></label>
      <label class="field">Agent (trained model)<select id="agent"></select></label>
      <label class="field">Map interaction - instructor demo
        <select id="edit"><option value="none">View only</option>
        <option value="pickup">Move pickup - click a free cell</option>
        <option value="drop">Move drop-off - click a free cell</option></select></label>
      <label class="field">Playback speed <span id="speedlabel"></span>
        <input id="speed" type="range" min="1" max="12" value="5" aria-label="Playback speed"></label>
    </div>
    <div class="hint" id="hint"></div>
  </section>

  <section class="panel" id="results">
    <h2>Measured results - held-out test set</h2>
    <p class="mini" id="resultsnote"></p>
    <div id="resultstable"></div>
    <h3>Per-seed comparison (training seeds 166, 167, 168)</h3>
    <div id="seedtable"></div>
    <h3>Controlled experiments</h3>
    <div id="exptable"></div>
  </section>
</div>

<aside>
  <section class="panel">
    <div class="between"><h2>Robot telemetry</h2><span class="chip">RB-01</span></div>
    <div class="bar"><div id="batterybar" style="width:100%"></div></div>
    <p class="mini" id="batterytext"></p>
    <div class="detail"><span>Position (x, y)</span><strong id="position"></strong></div>
    <div class="detail"><span>Current action</span><strong id="action">Idle</strong></div>
    <div class="detail"><span>Carrying parcel</span><strong id="carrying">No</strong></div>
    <div class="detail"><span>Active target</span><strong id="target"></strong></div>
    <div class="detail"><span>Last reward</span><strong id="lastreward">0</strong></div>
    <div class="detail"><span>Deliveries this session</span><strong id="delivered">0</strong></div>
  </section>

  <section class="panel">
    <h2>AI decision inspector</h2>
    <p class="mini" id="qnote"></p>
    <div id="qvalues"></div>
    <p class="mini" id="obsnote" style="margin-top:8px;word-break:break-all"></p>
  </section>

  <section class="panel"><h2>Mission workflow</h2><div id="phases"></div></section>

  <section class="panel">
    <div class="between"><h2>Event stream</h2><button id="clear" style="padding:4px 10px;min-height:30px;font-size:12px">Clear</button></div>
    <div class="log" id="log" aria-live="polite"></div>
  </section>
</aside>
</div>

<section class="panel" id="training">
  <h2>Training evidence</h2>
  <p class="mini">Curves are plotted from the actual training logs saved by the pipeline (<code>results/data/train_*.csv</code>).</p>
  <div class="grid2">
    <div><h3>Q-Learning - episode reward (small warehouse, seed 166)</h3><canvas class="chart" id="qchart"></canvas></div>
    <div><h3>DQN vs Double DQN - validation success % (mean of 3 seeds)</h3><canvas class="chart" id="dchart"></canvas></div>
  </div>
  <div class="grid2">
    <div><h3>Learned Q-Learning policy - before pickup</h3><div class="policy" id="policy0"></div></div>
    <div><h3>Learned Q-Learning policy - after pickup (carrying)</h3><div class="policy" id="policy1"></div></div>
  </div>
  <p class="mini" style="margin-top:10px">Arrows = greedy action <code>argmax Q[x, y, carrying]</code> in every free cell. P = pickup (5,0), D = drop-off (5,5).</p>
</section>

<section class="panel" id="viva">
  <h2>How it works - viva notes</h2>
  <div id="vivanotes"></div>
</section>
<p class="foot">WarehouseAI · CSC-342(L) Major Assignment · AMIR HAMZA (15166) · City University of Science and Information Technology, Peshawar · Layout seed S=166, training seeds 166/167/168 · This page runs the saved trained weights locally; the Python project in the ZIP retrains and re-evaluates everything from scratch.</p>
</main>
<script>
const DATA = __DATA_JSON__;
const $=id=>document.getElementById(id);
const DIRS=[[0,-1,'Up'],[0,1,'Down'],[-1,0,'Left'],[1,0,'Right']];
const key=p=>p.join(','), eq=(a,b)=>a&&b&&key(a)===key(b);
let n=10, shelves=[], baseShelves=[], extraShelves=DATA.extraShelves, stressed=false;
let robot,pickup,drop,charger,carrying,batteryTicks,steps,reward,collisions,lastReward,actionName,done,trail,timer=null,deliveries=0,missionSeed=2166,lastQ=null,decisionStep=0;
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
const blocked=p=>p[0]<0||p[1]<0||p[0]>=n||p[1]>=n||shelves.some(s=>eq(s,p));
function freeCells(){const out=[];for(let y=0;y<n;y++)for(let x=0;x<n;x++){const p=[x,y];if(!blocked(p)&&!eq(p,charger))out.push(p)}return out}
function log(t){const d=document.createElement('div');d.className='logitem';
  const a=document.createElement('time');a.textContent='S'+String(steps).padStart(3,'0');
  const b=document.createElement('span');b.textContent=t;d.append(a,b);$('log').prepend(d);
  while($('log').children.length>80)$('log').lastChild.remove()}
function stop(){clearInterval(timer);timer=null;$('run').textContent=done?'▶ New mission':'▶ Run mission'}
function agentOptions(){
  const sel=$('agent');sel.replaceChildren();
  const add=(v,t)=>{const o=document.createElement('option');o.value=v;o.textContent=t;sel.append(o)};
  if(n===6){add('qlearning','Q-Learning table (seed 166) - trained');}
  else{for(const m of DATA.models)add(m.id,m.label);}
  add('random','Random baseline');
  if(n===10&&DATA.bestModelId)sel.value=DATA.bestModelId;
}
function observation(){
  if(n===6)return[robot[0],robot[1],carrying?1:0];
  return[robot[0]/9,robot[1]/9,pickup[0]/9,pickup[1]/9,drop[0]/9,drop[1]/9,batteryTicks/50,carrying?1:0];
}
function featurize(obs){
  const rx=Math.round(obs[0]*9),ry=Math.round(obs[1]*9),px=Math.round(obs[2]*9),py=Math.round(obs[3]*9),dx=Math.round(obs[4]*9),dy=Math.round(obs[5]*9);
  const tx=obs[7]>0.5?dx:px, ty=obs[7]>0.5?dy:py;
  const sensors=DIRS.map(d=>blocked([rx+d[0],ry+d[1]])?1:0);
  return obs.concat([(px-rx)/9,(py-ry)/9,(dx-rx)/9,(dy-ry)/9,(tx-rx)/9,(ty-ry)/9,
    (Math.abs(tx-rx)+Math.abs(ty-ry))/18,(charger[0]-rx)/9,(charger[1]-ry)/9],sensors);
}
function mlpForward(w,x){
  const layer=(inp,W,b,relu)=>W[0].map((_,j)=>{let s=b[j];for(let i=0;i<inp.length;i++)s+=inp[i]*W[i][j];return relu?Math.max(0,s):s});
  return layer(layer(layer(x,w[0],w[3],true),w[1],w[4],true),w[2],w[5],false);
}
function decide(){
  const kind=$('agent').value, obs=observation();
  if(kind==='random'){lastQ=null;return Math.floor(Math.random()*4)}
  if(kind==='qlearning'){lastQ=DATA.qTable[robot[0]][robot[1]][carrying?1:0].slice();}
  else{const m=DATA.models.find(m=>m.id===kind);lastQ=mlpForward(m.weights,featurize(obs));}
  decisionStep=steps;
  return lastQ.indexOf(Math.max(...lastQ));
}
function reset(newMission){
  stop(); n=+$('size').value;
  const layout=n===10?DATA.layouts.large:DATA.layouts.small;
  baseShelves=layout.shelves; charger=layout.charger;
  shelves=stressed&&n===10?baseShelves.concat(extraShelves):baseShelves.slice();
  if(n===6){robot=[0,0];pickup=[5,0];drop=[5,5];}
  else{
    if(newMission)missionSeed++;
    const rng=mulberry32(missionSeed), free=freeCells(), picked=[];
    while(picked.length<3){const c=free[Math.floor(rng()*free.length)];if(!picked.some(p=>eq(p,c)))picked.push(c)}
    robot=picked[0];pickup=picked[1];drop=picked[2];
  }
  carrying=false;batteryTicks=50;steps=reward=collisions=lastReward=0;
  actionName='Idle';done='';trail=[robot.slice()];lastQ=null;
  $('log').replaceChildren();
  log('Mission initialized · robot ('+robot+') pickup ('+pickup+') drop ('+drop+')'+(stressed?' · STRESS layout (+3 shelves)':''));
  previewQ();draw();
}
function previewQ(){ if(!done && $('agent').value!=='random'){const keep=steps;decide();decisionStep=keep;} }
function tick(){
  if(done)return;
  const a=decide(), d=DIRS[a]; actionName=d[2]; steps++;
  const next=[robot[0]+d[0],robot[1]+d[1]], hit=blocked(next);
  lastReward=hit?-5:-1;
  if(hit){collisions++;log('Collision moving '+d[2]+' (−5)')}else{robot=next;trail.push(robot.slice())}
  let empty=false;
  if(n===10){
    batteryTicks--;
    if(!hit&&eq(robot,charger)&&batteryTicks<50){batteryTicks=50;log('Battery recharged at charger')}
    if(batteryTicks<=0){empty=true;lastReward=-20;done='Battery depleted';log('Battery empty (−20) - episode failed')}
  }
  if(!empty){
    if(!carrying&&eq(robot,pickup)){carrying=true;lastReward=10;log('Parcel collected (+10)')}
    else if(carrying&&eq(robot,drop)){carrying=false;lastReward=20;deliveries++;done='Delivered ✓';log('Parcel delivered (+20)')}
  }
  if(!done&&steps>=(n===10?200:100)){done='Step limit reached';log(done+' - episode failed')}
  reward+=lastReward;
  if(done)stop(); else previewQ();
  draw();
}
function run(){
  if(timer){stop();draw();return}
  if(done)reset(true);
  timer=setInterval(tick,Math.max(60,1000/+$('speed').value));
  $('run').textContent='⏸ Pause';draw();
}
function draw(){
  const s=Math.min(46,460/n),x0=(560-s*n)/2,y0=(520-s*n)/2,center=p=>[x0+(p[0]+.5)*s,y0+(p[1]+.5)*s];
  let out='';
  for(let j=0;j<n;j++){
    out+='<text x="'+(x0+(j+.5)*s)+'" y="'+(y0-10)+'" text-anchor="middle" fill="#819093" font-size="11">'+j+'</text>'
        +'<text x="'+(x0-13)+'" y="'+(y0+(j+.5)*s+4)+'" text-anchor="middle" fill="#819093" font-size="11">'+j+'</text>';
    for(let i=0;i<n;i++){const p=[i,j],isShelf=shelves.some(q=>eq(q,p)),isExtra=stressed&&extraShelves.some(q=>eq(q,p));
      out+='<rect class="maptile" data-x="'+i+'" data-y="'+j+'" x="'+(x0+i*s+1)+'" y="'+(y0+j*s+1)+'" width="'+(s-2)+'" height="'+(s-2)+'" rx="5" fill="'+(isShelf?'#596b76':'#fff')+'" stroke="'+(isExtra?'#cb4a45':'#e3e9e8')+'" stroke-width="'+(isExtra?2.5:1)+'"/>';
      if(isShelf)out+='<path pointer-events="none" d="M'+(x0+i*s+9)+' '+(y0+j*s+s*.32)+'h'+(s-18)+'m-'+(s-18)+' '+(s*.2)+'h'+(s-18)+'m-'+(s-18)+' '+(s*.2)+'h'+(s-18)+'" stroke="#a5b0b5" stroke-width="2" stroke-linecap="round"/>';
    }
  }
  if(trail.length>1)out+='<polyline pointer-events="none" points="'+trail.map(p=>center(p).join(',')).join(' ')+'" fill="none" stroke="#9ccfc3" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" opacity=".85"/>';
  const marks=[[pickup,'#db9437','P'],[drop,'#2879bd','D'],[charger,'#80bd68','C']];
  for(const mark of marks){const p=mark[0];if(!p)continue;const c=center(p);
    out+='<rect pointer-events="none" x="'+(c[0]-14)+'" y="'+(c[1]-14)+'" width="28" height="28" rx="7" fill="'+mark[1]+'"/>'
        +'<text pointer-events="none" x="'+c[0]+'" y="'+(c[1]+5)+'" font-size="14" font-weight="700" fill="#fff" text-anchor="middle">'+mark[2]+'</text>';
  }
  const rc=center(robot);
  out+='<g id="robotG" pointer-events="none" transform="translate('+rc[0]+' '+rc[1]+')">'
    +'<circle r="21" fill="#d5f0e8"/><rect x="-15" y="-13" width="30" height="26" rx="7" fill="#087f71" stroke="#fff" stroke-width="2"/>'
    +'<rect x="-9" y="-6" width="18" height="10" rx="3" fill="#e0f7f0"/>'
    +'<circle cx="-5" cy="-1" r="2" fill="#087f71"/><circle cx="5" cy="-1" r="2" fill="#087f71"/>'
    +(carrying?'<rect x="-7" y="8" width="14" height="8" rx="2" fill="#e8a64c"/>':'')+'</g>';
  $('map').innerHTML=out;
  const batt=n===10?batteryTicks*2:null;
  $('battery').textContent=n===10?batt+'%':'N/A';
  $('batterybar').style.width=n===10?batt+'%':'0';
  $('batterybar').style.background=batt!==null&&batt<20?'#cb4a45':'#087f71';
  $('batterytext').textContent=n===10?'Battery '+batt+'%':'Battery disabled on the small grid';
  $('steps').textContent=steps;$('reward').textContent=reward;$('collisions').textContent=collisions;
  $('limit').textContent='Limit '+(n===10?200:100);
  $('position').textContent='('+robot.join(', ')+')';$('action').textContent=actionName;
  $('carrying').textContent=carrying?'Yes':'No';
  $('target').textContent=done?'-':carrying?'Drop-off ('+drop+')':'Pickup ('+pickup+')';
  $('lastreward').textContent=(lastReward>0?'+':'')+lastReward;$('delivered').textContent=deliveries;
  const st=$('status');st.textContent=done||(timer?'Running':steps?'Paused':'Ready');
  st.className='chip'+(done&&!done.startsWith('Delivered')?' bad':'');
  $('modebadge').textContent=$('agent').selectedOptions[0]?$('agent').selectedOptions[0].textContent:'';
  $('mapdescription').textContent=n+' × '+n+' grid · '+shelves.length+' shelves · layout seed 166'+(stressed?' · stress layout':'');
  $('stress').disabled=n!==10;$('stress').className=stressed?'on':'';
  $('stress').textContent=stressed?'Restore original layout':'+3 shelves (stress test)';
  $('edit').disabled=n!==10;$('step').disabled=!!done||!!timer;
  $('speedlabel').textContent='· '+$('speed').value+' steps/sec';
  $('hint').textContent=n===10
    ?'Instructor demo: choose “Move pickup / Move drop-off”, then click any free cell - the trained model replans from its Q-values. The stress button adds exactly 3 shelves without retraining.'
    :'Small warehouse: fixed pickup (5,0) and drop-off (5,5). The Q-table state is (x, y, carrying), so targets cannot move here.';
  $('phases').innerHTML=['Navigate to pickup','Collect parcel','Navigate to drop-off','Delivery complete'].map((t,i)=>{
    const k=done.startsWith('Delivered')?4:carrying?2:0;
    return '<div class="phase '+(i<k?'done':i===k&&!done?'active':'')+'"><i class="dot"></i>'+t+'</div>'}).join('');
  drawQ();
}
function drawQ(){
  const kind=$('agent').value;
  if(kind==='random'||!lastQ){
    $('qnote').textContent='Random baseline - no Q-values exist, so none are shown.';
    $('qvalues').innerHTML='';$('obsnote').textContent='';return;
  }
  $('qnote').textContent='Real Q-values from the selected trained model for the state at step '+decisionStep+'. Highlighted = greedy action.';
  const mx=Math.max.apply(null,lastQ.map(Math.abs).concat([1e-9])), best=lastQ.indexOf(Math.max.apply(null,lastQ));
  $('qvalues').innerHTML=lastQ.map((q,i)=>{
    const w=Math.abs(q)/mx*50, left=q<0?50-w:50;
    return '<div class="qrow '+(i===best?'best':'')+'"><span>'+DIRS[i][2]+'</span>'
      +'<div class="qtrack"><div class="qfill" style="left:'+left+'%;width:'+w+'%"></div></div>'
      +'<span class="qval">'+q.toFixed(2)+'</span></div>'}).join('');
  $('obsnote').textContent='Observation: ['+observation().map(v=>v.toFixed(2)).join(', ')+']'+(n===10?' → 21 enhanced features':'');
}
function table(headers,rows,hl){
  return '<table><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr>'
    +rows.map((r,i)=>'<tr'+(i===hl?' class="hl"':'')+'>'+r.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</table>';
}
function buildResults(){
  const R=DATA.results;
  $('resultsnote').textContent='100 greedy episodes per agent on held-out scenarios (seed 2166) that were never used in training or checkpoint selection. Deep agents: mean ± std over training seeds 166/167/168.';
  const f=v=>v.mean.toFixed(1)+' ± '+v.std.toFixed(1), f2=v=>v.mean.toFixed(2)+' ± '+v.std.toFixed(2);
  $('resultstable').innerHTML=table(['Method','Warehouse','Success rate (%)','Mean steps','Collisions / episode'],[
    ['Random agent','Small',R.random_small.success_rate.toFixed(1),R.random_small.mean_steps.toFixed(1),R.random_small.collisions_per_episode.toFixed(2)],
    ['Q-Learning','Small',f(R.qlearning.success_rate),f(R.qlearning.mean_steps),f2(R.qlearning.collisions_per_episode)],
    ['Random agent','Large',R.random_large.success_rate.toFixed(1),R.random_large.mean_steps.toFixed(1),R.random_large.collisions_per_episode.toFixed(2)],
    ['DQN','Large',f(R.dqn.success_rate),f(R.dqn.mean_steps),f2(R.dqn.collisions_per_episode)],
    ['Double DQN','Large',f(R.double_dqn.success_rate),f(R.double_dqn.mean_steps),f2(R.double_dqn.collisions_per_episode)],
    ['Best model, 3 new shelves','Large',R.stress_test.stress.success_rate.toFixed(1),R.stress_test.stress.mean_steps.toFixed(1),R.stress_test.stress.collisions_per_episode.toFixed(2)],
  ],5);
  const seedRows=[];
  for(const pair of [['dqn','DQN'],['double_dqn','Double DQN']])
    for(const r of R[pair[0]].per_seed)seedRows.push([pair[1],r.seed,r.validation.success_rate.toFixed(0)+'%',r.success_rate.toFixed(0)+'%',r.mean_steps.toFixed(1),r.collisions_per_episode.toFixed(2),r.battery_failure_rate.toFixed(0)+'%',r.timeout_rate.toFixed(0)+'%']);
  $('seedtable').innerHTML=table(['Algorithm','Seed','Validation %','Test %','Steps','Collisions','Battery fail','Timeout'],seedRows);
  $('exptable').innerHTML=table(['Experiment','Change','Success (%)','Mean steps','Collisions / ep.','Pickup rate'],[
    ['Reward ablation','Pickup reward +10 → 0 (Double DQN, 3 seeds)',f(R.reward_ablation_pickup0.success_rate),f(R.reward_ablation_pickup0.mean_steps),f2(R.reward_ablation_pickup0.collisions_per_episode),f(R.reward_ablation_pickup0.pickup_rate)],
    ['State ablation','Enhanced 21 features → baseline 8 (Double DQN, 3 seeds)',f(R.state_ablation_baseline8.success_rate),f(R.state_ablation_baseline8.mean_steps),f2(R.state_ablation_baseline8.collisions_per_episode),f(R.state_ablation_baseline8.pickup_rate)],
    ['Stress test (paired)','Best model, original layout, same 100 scenarios',R.stress_test.original.success_rate.toFixed(1),R.stress_test.original.mean_steps.toFixed(1),R.stress_test.original.collisions_per_episode.toFixed(2),R.stress_test.original.pickup_rate.toFixed(1)],
    ['Stress test (paired)','+3 shelves at '+DATA.extraShelves.map(c=>'('+c+')').join(' ')+', no retraining',R.stress_test.stress.success_rate.toFixed(1),R.stress_test.stress.mean_steps.toFixed(1),R.stress_test.stress.collisions_per_episode.toFixed(2),R.stress_test.stress.pickup_rate.toFixed(1)],
  ]);
  $('vivanotes').innerHTML=DATA.vivaNotes.map(t=>'<p style="margin-bottom:9px;color:var(--ink)">'+t+'</p>').join('');
}
function lineChart(id,series,xlabel,ylabel){
  const c=$(id),dpr=window.devicePixelRatio||1,W=c.clientWidth,H=250;
  c.width=W*dpr;c.height=H*dpr;const g=c.getContext('2d');g.scale(dpr,dpr);
  const pad={l:44,r:10,t:12,b:30};
  const xs=series.flatMap(s=>s.points.map(p=>p[0])),ys=series.flatMap(s=>s.points.map(p=>p[1]));
  const x0=Math.min.apply(null,xs),x1=Math.max.apply(null,xs);
  let y0=Math.min.apply(null,ys),y1=Math.max.apply(null,ys);if(y0===y1){y0-=1;y1+=1}
  const X=v=>pad.l+(v-x0)/(x1-x0)*(W-pad.l-pad.r),Y=v=>H-pad.b-(v-y0)/(y1-y0)*(H-pad.t-pad.b);
  g.strokeStyle='#dde5e7';g.fillStyle='#5b6d78';g.font='11px system-ui';
  for(let i=0;i<=4;i++){const v=y0+(y1-y0)*i/4,y=Y(v);g.beginPath();g.moveTo(pad.l,y);g.lineTo(W-pad.r,y);g.stroke();g.fillText(v.toFixed(0),8,y+4)}
  g.fillText(xlabel,W/2-30,H-6);g.save();g.translate(12,H/2);g.rotate(-Math.PI/2);g.fillText(ylabel,-30,0);g.restore();
  series.forEach((s,si)=>{
    g.strokeStyle=s.color;g.lineWidth=2;g.beginPath();
    s.points.forEach((p,i)=>i?g.lineTo(X(p[0]),Y(p[1])):g.moveTo(X(p[0]),Y(p[1])));g.stroke();
    g.fillStyle=s.color;g.fillRect(pad.l+si*190,pad.t,14,4);g.fillStyle='#182630';g.fillText(s.label,pad.l+si*190+19,pad.t+5);
  });
}
function buildCharts(){
  lineChart('qchart',[{label:'Reward (200-ep moving avg)',color:'#087f71',points:DATA.curves.qlearning}],'Episode','Reward');
  lineChart('dchart',[
    {label:'DQN',color:'#2879bd',points:DATA.curves.dqnVal},
    {label:'Double DQN',color:'#087f71',points:DATA.curves.ddqnVal}],'Training episode','Validation success %');
  const arrows=['↑','↓','←','→'];
  for(const carryingFlag of[0,1]){
    const el=$('policy'+carryingFlag);el.style.gridTemplateColumns='repeat(6,1fr)';el.replaceChildren();
    for(let y=0;y<6;y++)for(let x=0;x<6;x++){
      const d=document.createElement('div');d.className='pcell';
      if(DATA.layouts.small.shelves.some(s=>s[0]===x&&s[1]===y)){d.classList.add('shelf');d.textContent='▦'}
      else if(x===5&&y===0){d.classList.add('pick');d.textContent='P'}
      else if(x===5&&y===5){d.classList.add('drop');d.textContent='D'}
      else d.textContent=arrows[DATA.policy[carryingFlag][x][y]];
      el.append(d);
    }
  }
}
$('run').onclick=run;
$('step').onclick=()=>{stop();tick()};
$('reset').onclick=()=>reset(false);
$('newmission').onclick=()=>reset(true);
$('size').onchange=()=>{stressed=false;n=+$('size').value;agentOptions();reset(false)};
$('agent').onchange=()=>{stop();previewQ();draw()};
$('speed').oninput=()=>{draw();if(timer){stop();run()}};
$('clear').onclick=()=>$('log').replaceChildren();
$('stress').onclick=()=>{if(n!==10)return;stressed=!stressed;reset(false);
  log(stressed?'Stress layout applied - same frozen model, no retraining':'Original layout restored')};
$('map').onclick=e=>{
  const m=$('edit').value;if(m==='none'||n!==10||done)return;
  const p=[+e.target.dataset.x,+e.target.dataset.y];
  if(!Number.isFinite(p[0])||blocked(p)||eq(p,robot)||eq(p,charger))return;
  if(m==='pickup'&&(carrying||eq(p,drop)))return;
  if(m==='drop'&&eq(p,pickup))return;
  stop();if(m==='pickup')pickup=p;else drop=p;
  log((m==='pickup'?'Pickup':'Drop-off')+' moved to ('+p+') by instructor');
  previewQ();draw();
};
agentOptions();buildResults();reset(false);buildCharts();
window.addEventListener('resize',buildCharts);
</script></body></html>
"""
