'use strict';
if(new URLSearchParams(location.search).get('profile')==='1'){
  let previous, intervals=[];
  function frame(now){if(previous!=null)intervals.push(now-previous);previous=now;requestAnimationFrame(frame);}
  requestAnimationFrame(frame);
  setInterval(()=>{
    const values=intervals.splice(0).sort((a,b)=>a-b);
    const at=q=>values.length?values[Math.min(values.length-1,Math.floor((values.length-1)*q))]:null;
    fetch('/api/profile-probe',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
      wall_ts:Date.now()/1000,visible:!document.hidden,count:values.length,p50_ms:at(.5),p95_ms:at(.95),max_ms:at(1)
    })}).catch(()=>{});
  },1000);
}
