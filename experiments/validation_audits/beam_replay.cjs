const fs = require("node:fs");
const file = fs.readFileSync(process.argv[2]);
function beam(ids, probs, frames, bonus) {
  let nextId = 1;
  const root = { id: 0, key: -1, label: 98, depth: 0, parent: null };
  let live = [{ node: root, blank: 1, nonblank: 0 }];
  for (let t = 0; t < frames; t++) {
    const candidates = new Map();
    function get(key, parent, label, node) {
      let c = candidates.get(key);
      if (!c) {
        c = { key, parent, label, node, blank: 0, nonblank: 0 };
        candidates.set(key, c);
      } else if (node) c.node = node;
      return c;
    }
    for (const {node,blank,nonblank} of live) {
      const stay = get(node.key, node.parent, node.label, node);
      for (let j=10*t; j<10*t+10; j++) {
        const label = ids[j], p = probs[j];
        if (label === 98) { stay.blank += (blank+nonblank)*p; continue; }
        const extend = get(100*node.id+label, node, label, node.children?.get(label));
        let mass = blank+nonblank;
        if (label === node.label) { stay.nonblank += nonblank*p; mass=blank; }
        const weight = label===94 ? (node.depth ? -bonus : 0) : bonus;
        extend.nonblank += mass*p*Math.exp(weight);
      }
    }
    live = [...candidates.values()].sort((a,b)=>(b.blank+b.nonblank)-(a.blank+a.nonblank)).slice(0,50);
    const scale=live[0].blank+live[0].nonblank;
    for (const c of live) {
      if (!c.node) c.node={id:nextId++,key:c.key,parent:c.parent,label:c.label,depth:c.label===94 ? Math.max(0,c.parent.depth-1) : c.parent.depth+1};
      if(c.node.parent){ c.node.parent.children ??= new Map(); c.node.parent.children.set(c.node.label,c.node); } c.blank/=scale; c.nonblank/=scale;
    }
  }
  let sequence=[]; for(let n=live[0].node;n.parent;n=n.parent)sequence.push(n.label);
  return sequence.reverse();
}
function distance(pred,ref) {
  let row = Array.from({length:ref.length+1},(_,i)=>i);
  for (const p of pred) {const newRow=[row[0]+1]; for(let j=1;j<=ref.length;j++)newRow[j]=Math.min(newRow[j-1]+1,row[j]+1,row[j-1]+Number(p!==ref[j-1]));row=newRow;}
  return row[ref.length];
}
let idx=0,counts=[0,0,0],n=0,nWindows=0;
while(idx<file.length){
  const frames=file.readUInt32LE(idx), chars=file.readUInt32LE(idx+4);idx+=8;
  const ref=file.subarray(idx,idx+chars);idx+=chars;
  const ids=file.subarray(idx,idx+frames*10);idx+=frames*10;
  const probs=new Float32Array(frames*10); Buffer.from(probs.buffer).set(file.subarray(idx,idx+frames*40));idx+=frames*40;
  const greedy=[];let prev=98;for(let j=0;j<ids.length;j+=10){if(ids[j]!==prev && ids[j]!==98)greedy.push(ids[j]);prev=ids[j];}
  counts[0]+=distance(greedy,ref);
  for(let k=0;k<2;k++)counts[k+1]+=distance(beam(ids,probs,frames,2*k),ref);
  n+=chars;nWindows++;
}
if(n!==4514 || nWindows!==212)throw Error("Incomplete validation recording");
console.log({counts,n,nWindows});

