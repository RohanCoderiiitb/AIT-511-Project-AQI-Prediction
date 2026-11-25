// Layered, deterministic ink-and-paper landscape sized to the overview card.
function paintLandscape() {
  const canvas = document.querySelector('#land');
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = Math.min(devicePixelRatio, 2);
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext('2d');
  ctx.scale(width * ratio / 800, height * ratio / 260);
  const sky = ctx.createLinearGradient(0,0,700,240);
  sky.addColorStop(0,'#e9e4f4'); sky.addColorStop(.52,'#e9dfef'); sky.addColorStop(1,'#f8dbd1');
  ctx.fillStyle=sky; ctx.fillRect(0,0,800,260);
  ctx.fillStyle='#fff1d9'; ctx.beginPath(); ctx.arc(648,75,40,0,2*Math.PI); ctx.fill();
  function shape(color, path) { ctx.fillStyle=color; ctx.fill(new Path2D(path)); }
  shape('#d8ccde','M0 215 Q105 205 179 195 T342 178 Q406 183 476 150 Q514 126 547 136 T632 123 Q690 95 724 114 T800 98 V260 H0Z');
  shape('#c5b8d2','M0 237 Q130 231 241 210 Q348 185 412 197 T524 174 Q576 153 626 157 T718 145 Q759 132 800 137 V260 H0Z');
  let seed=1357;
  function random(){seed=(seed*16807)%2147483647;return seed/2147483647;}
  for(let x=357;x<818;){const w=6+random()*16, y=183-random()*21-17*(x/800);ctx.fillStyle='#b4a7c4';ctx.fillRect(x,y,w,255-y);if(random()>.7)ctx.fillRect(x+w*.3,y-5,w*.45,6);x+=w+random()*6;}
  // Arched gateway and domed pavilions in the middle distance.
  ctx.fillStyle='#9c8daa';ctx.fill(new Path2D('M550 204 V145 H547 V140 H551 V129 H548 V124 H556 V117 H580 V124 H589 V129 H586 V140 H590 V145 H586 V204 H575 V165 Q568 148 561 165 V204 Z'));
  for(const [x,y,s] of [[671,157,1],[700,147,1.24],[739,164,.75]]){
    ctx.save();ctx.translate(x,y);ctx.scale(s,s);
    shape('#9b8ca9','M-15 49 V3 H-18 V0 H-14 Q-12 -9 -3 -14 L0 -22 L3 -14 Q12 -9 14 0 H18 V3 H15 V49Z');ctx.restore();
  }
  shape('#a89ab7','M0 254 C120 238 194 251 283 231 S420 209 498 211 S669 179 800 188 V260 H0Z');
  shape('#887d9c','M175 260 Q302 233 390 239 T575 218 Q644 201 714 209 T800 193 V260Z');
  shape('#716882','M435 260 Q540 225 645 233 Q724 238 800 210 V260Z');
  for(let x=659;x<810;x+=5+random()*10){let y=236-(x-659)*.14,s=5+random()*9;ctx.fillStyle='#746983';ctx.fillRect(x-1,y-8,2,13);ctx.beginPath();ctx.ellipse(x,y-11,s*.5,s,0,0,Math.PI*2);ctx.fill();}
  for(const [x,y] of [[528,55],[542,50],[715,41]]){ctx.strokeStyle='#a599ad';ctx.lineWidth=1.4;ctx.stroke(new Path2D('M'+x+' '+y+'q3 -1 5 2q2 -4 5 -4'));}
}
new ResizeObserver(paintLandscape).observe(document.querySelector('#land'));
