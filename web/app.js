"use strict";
const $=id=>document.getElementById(id);
let frame=null, result=null;
function rng(seed){let a=(seed>>>0)||1;return()=>{a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
function gauss(r){let u=0,v=0;while(!u)u=r();v=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)}
function builtin(n){
  if(n==="Breast Cancer (demo)")return window.BC;
  const t=n==="OR Logic"?[0,1,1,1]:[0,1,1,0];
  return{cols:["input_a","input_b","target"],rows:[[0,0,t[0]],[0,1,t[1]],[1,0,t[2]],[1,1,t[3]]]};
}
function parseCSV(text){
  const lines=text.replace(/\r/g,"").split("\n").filter(l=>l.trim());
  if(lines.length<2)throw new Error("Include a header, feature columns and data rows.");
  const split=l=>{const o=[];let c="",q=false;for(const ch of l){if(ch=='"')q=!q;else if(ch==","&&!q){o.push(c);c=""}else c+=ch}o.push(c);return o.map(s=>s.trim())};
  const cols=split(lines[0]);
  if(cols.length<2)throw new Error("Include feature columns and a target column.");
  if(lines.length-1>10000||cols.length>100)throw new Error("Use at most 10,000 rows and 100 columns.");
  return{cols,rows:lines.slice(1).map(l=>split(l).map(v=>v===""?null:(isNaN(Number(v))?v:Number(v))))};
}
function setFrame(f){frame=f;const t=$("target");t.innerHTML=f?f.cols.map((c,i)=>`<option value="${i}">${esc(c)}</option>`).join(""):"";if(f)t.value=f.cols.length-1;renderData();drawDiagram()}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
function renderData(){
  if(!frame){$("datav").innerHTML='<div class="panel-h"><h2>Dataset</h2></div><span class="muted">Upload a CSV to see its rows here.</span>';return}
  const h="<div class='muted'>"+frame.rows.length+" rows · "+frame.cols.length+" columns (first 10 shown)</div><table><tr>"+frame.cols.map(c=>"<th>"+esc(c)+"</th>").join("")+"</tr>"+frame.rows.slice(0,10).map(r=>"<tr>"+r.map(v=>"<td>"+esc(v??"")+"</td>").join("")+"</tr>").join("")+"</table>";
  $("datav").innerHTML=`<div class="panel-h"><h2>Dataset</h2><span class="cap">First rows</span></div>`+h;
}
function sizes(){const n=+$("hl").value;const a=[];for(let i=0;i<n;i++){const e=$("hs"+i);a.push(e?Math.max(1,Math.min(128,+e.value||1)):(i?8:16))}return a}
function buildSizes(){const n=Math.max(1,Math.min(5,+$("hl").value||1));$("hl").value=n;const old=sizes();let h="";for(let i=0;i<n;i++)h+=`<label>Layer ${i+1} neurons</label><input type="number" id="hs${i}" min="1" max="128" value="${old[i]??(i?8:16)}">`;$("sizes").innerHTML=h;for(let i=0;i<n;i++)$("hs"+i).oninput=drawDiagram;drawDiagram()}
function nFeatures(){return frame?frame.cols.length-1:0}
function drawDiagram(){
  const c=$("diagram"),x=c.getContext("2d");x.clearRect(0,0,c.width,c.height);
  const L=[nFeatures()||2,...sizes(),1];const cols=L.length,W=c.width,H=c.height;
  const pos=L.map((n,i)=>{const sh=Math.min(n,10);return Array.from({length:sh},(_,j)=>[60+i*(W-120)/(cols-1),H/2+(j-(sh-1)/2)*Math.min(30,(H-40)/Math.max(sh,1))])});
  x.strokeStyle="#34344a";x.lineWidth=.6;
  for(let i=0;i<cols-1;i++)for(const a of pos[i])for(const b of pos[i+1]){x.beginPath();x.moveTo(...a);x.lineTo(...b);x.stroke()}
  pos.forEach((p,i)=>{p.forEach(q=>{x.beginPath();x.arc(q[0],q[1],9,0,7);x.fillStyle=i==0?"#2a2a3d":i==cols-1?"#9B8AFB":"#3b3470";x.fill();x.strokeStyle="#9B8AFB";x.lineWidth=1;x.stroke()});
    x.fillStyle="#9999B1";x.font="12px sans-serif";x.textAlign="center";
    x.fillText((i==0?"Input":i==cols-1?"Output":"Hidden "+i)+" ("+L[i]+(L[i]>10?", 10 shown":"")+")",pos[i][0][0],18)});
  let tot=0,rows="";for(let i=0;i<L.length-1;i++){const p=L[i]*L[i+1]+L[i+1];tot+=p;rows+=`<tr><td>${i<L.length-2?"Hidden "+(i+1):"Output"}</td><td>${L[i]} → ${L[i+1]}</td><td>${p}</td></tr>`}
  $("summary").innerHTML=`<div class="panel-h"><h2>Parameters</h2><span class="cap">Trainable weights per layer</span></div><table><tr><th>Layer</th><th>Shape</th><th>Parameters</th></tr>${rows}<tr><td><b>Total trainable parameters</b></td><td></td><td><b>${tot}</b></td></tr></table>`;
}
function prepare(f,ti,tf,seed){
  const n=f.rows.length;if(n<5)throw new Error("At least five rows are recommended for a train/test split.");
  const fi=f.cols.map((_,i)=>i).filter(i=>i!=ti);
  for(const i of fi)for(const r of f.rows)if(r[i]!==null&&typeof r[i]==="string")throw new Error("Non-numeric feature columns are not supported yet: "+f.cols[i]);
  const tg=f.rows.map(r=>r[ti]);if(tg.some(v=>v===null))throw new Error("The target column contains missing values. Remove those rows before training.");
  const classes=[...new Set(tg)];if(classes.length!=2)throw new Error("The target must contain exactly two classes for binary classification. Select a binary target column.");
  const y=tg.map(v=>v===classes[0]?0:1);
  const med=fi.map(i=>{const v=f.rows.map(r=>r[i]).filter(v=>v!==null&&isFinite(v)).sort((a,b)=>a-b);return v.length?v[Math.floor(v.length/2)]:0});
  const X=f.rows.map(r=>fi.map((i,k)=>r[i]===null||!isFinite(r[i])?med[k]:r[i]));
  const R=rng(seed);const tr=[],te=[];
  for(const cl of[0,1]){const idx=y.map((v,i)=>v===cl?i:-1).filter(i=>i>=0);
    for(let i=idx.length-1;i>0;i--){const j=Math.floor(R()*(i+1));[idx[i],idx[j]]=[idx[j],idx[i]]}
    const nt=Math.max(1,Math.round(idx.length*tf));if(idx.length-nt<1)throw new Error("Could not split the data by class. Ensure each class has enough examples, or adjust the test fraction.");
    te.push(...idx.slice(0,nt));tr.push(...idx.slice(nt))}
  const m=fi.map((_,k)=>tr.reduce((s,i)=>s+X[i][k],0)/tr.length);
  const sd=fi.map((_,k)=>{const v=Math.sqrt(tr.reduce((s,i)=>s+(X[i][k]-m[k])**2,0)/tr.length);return v||1});
  const sc=i=>X[i].map((v,k)=>(v-m[k])/sd[k]);
  return{Xtr:tr.map(sc),Xte:te.map(sc),ytr:tr.map(i=>y[i]),yte:te.map(i=>y[i]),names:fi.map(i=>f.cols[i]),classes,teIdx:te};
}
function train(d,hs,epochs,lr,seed){
  const L=[d.Xtr[0].length,...hs,1];const R=rng(seed);
  const W=[],B=[];for(let l=0;l<L.length-1;l++){const s=Math.sqrt(2/L[l]);W.push(Array.from({length:L[l]},()=>Array.from({length:L[l+1]},()=>gauss(R)*s)));B.push(new Array(L[l+1]).fill(0))}
  const fwd=X=>{const A=[X],Z=[];for(let l=0;l<W.length;l++){const a=A[l],z=a.map(r=>{const o=B[l].slice();for(let k=0;k<r.length;k++){const rk=r[k],w=W[l][k];for(let j=0;j<o.length;j++)o[j]+=rk*w[j]}return o});Z.push(z);A.push(l==W.length-1?z.map(r=>r.map(v=>v>=0?1/(1+Math.exp(-v)):Math.exp(v)/(1+Math.exp(v)))):z.map(r=>r.map(v=>Math.max(0,v))))}return{A,Z}};
  const N=d.Xtr.length,hist=[];
  for(let e=0;e<epochs;e++){
    const{A,Z}=fwd(d.Xtr);const P=A[A.length-1];let loss=0;
    for(let i=0;i<N;i++){const p=Math.min(1-1e-12,Math.max(1e-12,P[i][0]));loss-=d.ytr[i]*Math.log(p)+(1-d.ytr[i])*Math.log(1-p)}hist.push(loss/N);
    let dz=P.map((r,i)=>[r[0]-d.ytr[i]]);
    for(let l=W.length-1;l>=0;l--){
      const a=A[l];const dW=W[l].map(r=>r.map(()=>0)),dB=new Array(B[l].length).fill(0);
      for(let i=0;i<N;i++)for(let j=0;j<dB.length;j++){const g=dz[i][j]/N;dB[j]+=g;for(let k=0;k<a[i].length;k++)dW[k][j]+=a[i][k]*g}
      let nd=null;
      if(l>0){nd=a.map((_,i)=>W[l].map((w,k)=>{let s=0;for(let j=0;j<w.length;j++)s+=dz[i][j]*w[j];return Z[l-1][i][k]>0?s:0}))}
      for(let k=0;k<W[l].length;k++)for(let j=0;j<dB.length;j++)W[l][k][j]-=lr*dW[k][j];
      for(let j=0;j<dB.length;j++)B[l][j]-=lr*dB[j];
      dz=nd}
  }
  return{predict:X=>fwd(X).A.slice(-1)[0].map(r=>r[0]),hist};
}
function metrics(y,p){let tp=0,tn=0,fp=0,fn=0;y.forEach((t,i)=>{const q=p[i]>=.5?1:0;if(t&&q)tp++;else if(!t&&!q)tn++;else if(!t&&q)fp++;else fn++});
  const acc=(tp+tn)/y.length,pr=tp+fp?tp/(tp+fp):0,rc=tp+fn?tp/(tp+fn):0,f1=pr+rc?2*pr*rc/(pr+rc):0;return{acc,pr,rc,f1,tp,tn,fp,fn}}
function drawLoss(h){
  const c=$("loss"),x=c.getContext("2d"),W=c.width,H=c.height;x.clearRect(0,0,W,H);
  const mx=Math.max(...h),mn=Math.min(...h),pad=44;
  x.strokeStyle="#282838";x.fillStyle="#9999B1";x.font="12px sans-serif";x.textAlign="right";
  for(let i=0;i<=4;i++){const yy=H-pad-(H-2*pad)*i/4;x.beginPath();x.moveTo(pad,yy);x.lineTo(W-10,yy);x.stroke();x.fillText((mn+(mx-mn)*i/4).toFixed(3),pad-6,yy+4)}
  x.textAlign="center";x.fillText("epoch 1",pad+10,H-14);x.fillText("epoch "+h.length,W-30,H-14);
  x.beginPath();x.strokeStyle="#9B8AFB";x.lineWidth=2;
  h.forEach((v,i)=>{const px=pad+(W-pad-10)*i/Math.max(1,h.length-1),py=H-pad-(H-2*pad)*(v-mn)/((mx-mn)||1);i?x.lineTo(px,py):x.moveTo(px,py)});x.stroke();
}
function show(res,d){
  const m=res.m,f=v=>(v*100).toFixed(1)+"%";
  $("metrics").innerHTML=[["Test accuracy",f(m.acc)],["Precision",f(m.pr)],["Recall",f(m.rc)],["F1 score",f(m.f1)],["Final train loss",res.hist[res.hist.length-1].toFixed(4)]].map(([l,v])=>`<div class="card"><div class="l">${l}</div><div class="v">${v}</div></div>`).join("");
  drawLoss(res.hist);
  $("cm").innerHTML=`<div class="panel-h"><h2>Confusion matrix</h2><span class="cap">Held-out test rows</span></div><div class="muted">Confusion matrix (test set, ${d.yte.length} rows). Class 0 = "${esc(d.classes[0])}", class 1 = "${esc(d.classes[1])}".</div><table style="max-width:420px"><tr><th></th><th>Pred 0</th><th>Pred 1</th></tr><tr><th>Actual 0</th><td>${m.tn}</td><td>${m.fp}</td></tr><tr><th>Actual 1</th><td>${m.fn}</td><td>${m.tp}</td></tr></table>`;
  const rows=d.yte.slice(0,25).map((t,i)=>{const p=res.pte[i],q=p>=.5?1:0;return`<tr><td>${i+1}</td><td>${t}</td><td>${p.toFixed(3)}</td><td>${q}</td><td class="${q==t?"ok":"bad"}">${q==t?"correct":"wrong"}</td></tr>`}).join("");
  $("pred").innerHTML=`<div class="panel-h"><h2>Predictions</h2><span class="cap">First 25 test rows</span></div><table><tr><th>#</th><th>Actual</th><th>Probability of class 1</th><th>Predicted</th><th></th></tr>${rows}</table>`;
}
function tab(t){document.querySelectorAll(".tab").forEach(e=>{e.classList.toggle("on",e.dataset.t==t);e.setAttribute("aria-selected",e.dataset.t==t?"true":"false")});for(const k of["design","train","pred","data"])$("t-"+k).classList.toggle("hide",k!=t)}
document.querySelectorAll(".tab").forEach(e=>e.onclick=()=>tab(e.dataset.t));
$("ep").oninput=()=>$("ev").textContent=$("ep").value;$("ts").oninput=()=>$("tv").textContent=$("ts").value;
$("hl").oninput=buildSizes;
$("src").onchange=()=>{const u=$("src").value=="u";$("bsel").classList.toggle("hide",u);$("usel").classList.toggle("hide",!u);u?setFrame(null):setFrame(builtin($("ds").value))};
$("ds").onchange=()=>setFrame(builtin($("ds").value));
$("file").onchange=async()=>{$("err").textContent="";const f=$("file").files[0];if(!f)return;try{if(f.size>5*1024*1024)throw new Error("CSV is too large. Choose a file under 5 MB.");setFrame(parseCSV(await f.text()))}catch(e){$("err").textContent="Could not read CSV: "+e.message;setFrame(null)}};
$("go").onclick=()=>{
  $("err").textContent="";if(!frame){$("err").textContent="Choose a dataset first.";return}
  const b=$("go");b.disabled=true;b.textContent="Training...";
  setTimeout(()=>{try{
    const seed=+$("seed").value||0,d=prepare(frame,+$("target").value,+$("ts").value,seed);
    const net=train(d,sizes(),+$("ep").value,+$("lr").value,seed);
    const pte=net.predict(d.Xte);result={hist:net.hist,pte,m:metrics(d.yte,pte)};show(result,d);tab("train");
  }catch(e){$("err").textContent=e.message}b.disabled=false;b.textContent="Train network"},30);
};
buildSizes();setFrame(builtin("XOR Logic"));
