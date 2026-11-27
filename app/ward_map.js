// Local equirectangular projection around Delhi. No network tiles or WebGL required.
export default function ({parentElement, data, setTriggerValue}) {
  const canvas = parentElement.querySelector('canvas');
  const button = parentElement.querySelector('button');
  const tooltip = parentElement.querySelector('output');
  const ctx = canvas.getContext('2d');
  const ink = '#173d38', muted = '#667a70';
  const ratio = Math.cos(28.65 * Math.PI / 180);
  const projected = ([lon, lat]) => [(lon - 77.1) * ratio, 28.65 - lat];
  const wards = data.geo.features.filter(f => f.id in data.values).map(f => {
    const polygons = f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates;
    const path = new Path2D();
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const polygon of polygons) for (const ring of polygon) {
      ring.forEach((point, i) => {
        const [x, y] = projected(point);
        if (i === 0) path.moveTo(x, y); else path.lineTo(x, y);
        x0 = Math.min(x0,x); y0 = Math.min(y0,y); x1 = Math.max(x1,x); y1 = Math.max(y1,y);
      });
      path.closePath();
    }
    return {id:f.id, name:data.names[f.id], path, x0, y0, x1, y1};
  });
  const chosen = wards.find(w => w.id === data.selected);
  const min = Math.min(...Object.values(data.values)), max = Math.max(...Object.values(data.values));
  const stops = data.palette.map(hex => [1,3,5].map(i => parseInt(hex.slice(i,i+2),16)));
  function fill(value) {
    const t = (value-min)/(max-min || 1)*(stops.length-1), i = Math.min(Math.floor(t), stops.length-2);
    return 'rgb('+stops[i].map((v,c)=>Math.round(v+(stops[i+1][c]-v)*(t-i))).join(',')+')';
  }
  let scale, tx, ty, width, height;
  function draw() {
    const zoomed = canvas.dataset.zoom === 'yes';
    button.textContent = zoomed ? 'Show all wards' : 'Enlarge selected ward';
    const extent = zoomed && chosen ? [chosen] : wards;
    width = canvas.clientWidth; height = canvas.clientHeight;
    if (!width || !height) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(width*dpr); canvas.height = Math.round(height*dpr);
    const x0=Math.min(...extent.map(w=>w.x0)), x1=Math.max(...extent.map(w=>w.x1));
    const y0=Math.min(...extent.map(w=>w.y0)), y1=Math.max(...extent.map(w=>w.y1));
    const pad = zoomed ? 64 : 28;
    scale = Math.min((width-2*pad)/(x1-x0), (height-2*pad)/(y1-y0));
    tx = (width-scale*(x1+x0))/2; ty = (height-scale*(y1+y0))/2;
    ctx.setTransform(dpr,0,0,dpr,0,0);
    ctx.fillStyle='#e9ede4'; ctx.fillRect(0,0,width,height);
    ctx.strokeStyle='#dfe4d9';ctx.lineWidth=1;ctx.beginPath();
    const step = 0.1;
    for(let x=-.4; x<=.4; x+=step) {ctx.moveTo(tx+x*scale,0);ctx.lineTo(tx+x*scale,height);}
    for(let y=-.4; y<=.4; y+=step) {ctx.moveTo(0,ty+y*scale);ctx.lineTo(width,ty+y*scale);}
    ctx.stroke();
    ctx.save();ctx.translate(tx,ty);ctx.scale(scale,scale);ctx.lineJoin='round';
    for(const w of wards) {
      ctx.fillStyle=fill(data.values[w.id]);ctx.fill(w.path,'evenodd');
      ctx.lineWidth=.7/scale;ctx.strokeStyle='#f9f5eb';ctx.stroke(w.path);
    }
    if(chosen){ctx.lineWidth=2.5/scale;ctx.strokeStyle=ink;ctx.stroke(chosen.path);}
    ctx.fillStyle=ink;
    for(const p of data.stations){const [x,y]=projected(p);ctx.beginPath();ctx.arc(x,y,2.7/scale,0,Math.PI*2);ctx.fill();}
    ctx.restore();
    if (!zoomed && data.landmarks) {
      for (const [name, lon, lat, side] of [
        ['Narela',77.0893,28.8615,1], ['Najafgarh',76.979,28.611,-1],
        ['Anand Vihar',77.316,28.646,1], ['Mehrauli',77.18,28.52,1]]) {
        const [x,y]=projected([lon,lat]), px=tx+x*scale, py=ty+y*scale;
        ctx.font='12px Georgia, serif';ctx.textAlign=side>0?'left':'right';
        const stride=width>500?32:9, tw=ctx.measureText(name).width;
        const at=Math.max(side<0?tw+5:5,Math.min(width-(side>0?tw+5:5),px+side*stride));
        ctx.strokeStyle=muted;ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(px,py);ctx.lineTo(at,py-7);ctx.stroke();
        ctx.fillStyle=ink;ctx.beginPath();ctx.arc(px,py,1.8,0,Math.PI*2);ctx.fill();
        ctx.strokeStyle='#faf8f1';ctx.lineWidth=3;ctx.strokeText(name,at,py-10);ctx.fillText(name,at,py-10);
      }
    }
    ctx.textAlign='left';ctx.fillStyle=muted;ctx.font='10px monospace';
    ctx.fillText('↑ N',13,21);
    const km=zoomed?1:10, length=km/111.2*scale;
    ctx.fillRect(13,height-15,length,2);ctx.fillText(km+' km',13,height-21);
  }
  function hit(event) {
    const r=canvas.getBoundingClientRect(), x=(event.clientX-r.left-tx)/scale, y=(event.clientY-r.top-ty)/scale;
    ctx.save();ctx.resetTransform();
    const found=wards.find(w=>x>=w.x0&&x<=w.x1&&y>=w.y0&&y<=w.y1&&ctx.isPointInPath(w.path,x,y,'evenodd'));
    ctx.restore();return found;
  }
  canvas.onpointermove = e => {
    const w=hit(e);canvas.style.cursor=w?'pointer':'default';
    tooltip.hidden=!w;
    if(w) tooltip.textContent=w.name+' · '+data.values[w.id].toFixed(1)+' µg/m³';
  };
  canvas.onpointerleave=()=>{tooltip.hidden=true;};
  canvas.onclick=e=>{const w=hit(e);if(w && w.id!==data.selected)setTriggerValue('picked',w.id);};
  button.onclick=()=>{canvas.dataset.zoom=canvas.dataset.zoom==='yes'?'no':'yes';draw();};
  const observer=new ResizeObserver(draw);observer.observe(canvas);draw();
  return ()=>observer.disconnect();
}
