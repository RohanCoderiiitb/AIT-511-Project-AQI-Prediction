const el = id => document.getElementById(id);
const months = Array.from({length:12}, (_, i) => new Date(2020,i,1).toLocaleDateString('en-US',{month:'long'}));
const cities = Object.keys(atlas.monthly[0]).filter(key => key !== 'month');
const icons = {layers:'<path d="m3 8 9-5 9 5-9 5zM3 12l9 5 9-5M3 16l9 5 9-5"/>',trend:'<path d="M3 5v14h18M6 14l4-5 4 3 6-7"/>',bars:'<path d="M4 19h16M6 15v-4m5 4V7m5 8V4"/>'};
document.querySelectorAll('[data-icon]').forEach(node => node.innerHTML='<svg aria-hidden="true" viewBox="0 0 24 24">'+icons[node.dataset.icon]+'</svg>');
cities.forEach(city => el('city').add(new Option(city,city)));
months.forEach((month,i) => el('month').add(new Option(month,i)));
el('city').value='Delhi';
const inventory = atlas.inventory.find(row=>row.file==='station_hour');
el('coverage').innerHTML=[['Monitoring stations',inventory.stations],['Cities in archive',inventory.cities],['Station-hour records',(Number(inventory.rows)/1e6).toFixed(2)+'M']].map(([name,value])=>'<div><dt>'+name+'</dt><dd>'+value+'</dd></div>').join('');
function chart(values, chosen) {
  const width=Math.max(250,el('trend').clientWidth), height=194;
  const ceiling=Math.ceil(Math.max(...values)/40)*40;
  const x=i=>31+i*(width-43)/11, y=v=>159-v/ceiling*144;
  const points=values.map((v,i)=>x(i)+','+y(v)).join(' ');
  let content='<defs><linearGradient id="fill" x2="0" y2="1"><stop stop-color="#b99bdc" stop-opacity=".38"/><stop offset="1" stop-color="#b99bdc" stop-opacity=".04"/></linearGradient></defs>';
  for(let i=0;i<=4;i++){const v=ceiling*i/4; content+='<line x1="30" x2="'+(width-10)+'" y1="'+y(v)+'" y2="'+y(v)+'" stroke="#e7e5ed" stroke-dasharray="3 4"/><text x="0" y="'+(y(v)+4)+'">'+v+'</text>';}
  content+='<polygon points="'+x(0)+',159 '+points+' '+x(11)+',159" fill="url(#fill)"/><polyline points="'+points+'" fill="none" stroke="#8b6aba" stroke-width="3" stroke-linejoin="round"/>';
  values.forEach((v,i)=>{
    content+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="'+(i===chosen?5.5:2.8)+'" fill="'+(i===chosen?'#694597':'#fff')+'" stroke="#8862b5" stroke-width="1.6"><title>'+months[i]+': '+v+' µg/m³</title></circle>';
    if(width>440||i%2===0)content+='<text x="'+x(i)+'" y="183" text-anchor="middle">'+months[i].slice(0,3)+'</text>';
  });
  el('trend').innerHTML='<svg class="chart" viewBox="0 0 '+width+' '+height+'" fill="#676474" font-size="10" role="img" aria-label="'+el('city').value+' monthly PM2.5, January to December: '+values.join(', ')+' micrograms per cubic metre">'+content+'</svg>';
}
function overview(){
  const city=el('city').value, month=Number(el('month').value), row=atlas.monthly[month];
  el('place').textContent=city; el('reading').textContent=Number(row[city]).toFixed(1);
  el('period').textContent=months[month]+' average · 2015–2020 archive';
  el('legend').textContent=city;chart(atlas.monthly.map(r=>Number(r[city])),month);
  const ranked=[...cities].sort((a,b)=>row[b]-row[a]), top=ranked.slice(0,5);
  if(!top.includes(city))top.push(city);
  el('rankLabel').textContent=months[month]+' mean PM2.5 · top five of ten cities'+(top.length>5?' + selection':'');
  el('ranks').innerHTML=top.map(c=>'<div class="rank '+(c===city?'selected':'')+'"><span>'+c+'</span><div class="track"><i style="width:'+100*row[c]/row[ranked[0]]+'%"></i></div><strong>'+Number(row[c]).toFixed(1)+'</strong></div>').join('');
}
el('city').onchange=el('month').onchange=overview;
new ResizeObserver(()=>{if(!el('overview').hidden)overview();}).observe(el('trend'));
const metrics = {
  scores: 'model:Model|MAE:MAE|RMSE:RMSE|R2:R²|warn_F1:Warning F1',
  forecasts: 'model:Model|rows:Rows|MAE:MAE|RMSE:RMSE|skill_vs_persistence:Skill vs persistence|F1:Warning F1',
  core: 'model:Model|mae:Validation MAE|test_MAE_train_only:Test MAE|train_s:Train (s)|size_MB:Size (MB)|peak_extra_MB:Peak extra memory (MB)|batch_us_per_row:Batch (µs/row)|single_ms_p50:Median latency (ms)',
  scaling: 'model:Model|rows:Training rows|threads:Threads|validation_rows:Validation rows|mae:MAE|rmse:RMSE|train_s:Train (s)|batch_us_per_row:Batch (µs/row)',
  tree_budget: 'model:Model|trees:Trees|fraction:Tree fraction|validation_rows:Validation rows|mae:MAE|rmse:RMSE|us_per_row:Batch (µs/row)'
};
function benchmarks(){
  const experiment = el('experiment').value, split = el('split').value;
  const usesSplit = ['scores','pca','forecasts'].includes(experiment);
  el('split').closest('label').hidden = !usesSplit;
  let rows;
  if (experiment === 'pca') {
    rows = atlas.pca[split].map(r => ({...r,model:r.Model+' · '+r.Feature_Set}));
  } else {
    rows = experiment === 'scores' ? atlas.scores : atlas.analyses[experiment];
    rows = usesSplit ? rows.filter(r => r.split === split) : [...rows];
  }
  if (usesSplit || experiment === 'core') rows.sort((a,b)=>(a.MAE ?? a.mae)-(b.MAE ?? b.mae));
  const cols = experiment === 'robustness' ? Object.keys(rows[0]).map(k=>[k,k==='model'?'Model':k])
    : (metrics[experiment] || metrics.scores).split('|').map(c=>c.split(':'));
  const notes = {core:'CPU timings on the benchmark machine. Both accuracy columns use models fitted on 2015–18.',
    scaling:'Training size and thread count vary. Every configuration uses the same validation split.',
    tree_budget:'Each ensemble is evaluated using a fraction of its fitted trees on the full validation split.',
    robustness:'Sensitivity under each stress condition. The lockdown column reports the change in skill in points.'};
  el('benchmarkNote').textContent = notes[experiment] || '24-hour PM2.5 prediction · Lower MAE and RMSE indicate smaller errors.';
  el('metricHeaders').replaceChildren(...cols.map(([,label])=>{
    const th=document.createElement('th'); th.textContent=label; return th;
  }));
  el('scores').replaceChildren(...rows.map(row=>{
    const tr=document.createElement('tr');
    for(const [key] of cols){
      const raw=row[key];
      tr.insertCell().textContent = raw == null || raw === '' ? '—' : key === 'model' ? raw :
        Number(raw).toLocaleString('en-US',{maximumFractionDigits:3});
    }
    return tr;
  }));
}
el('split').onchange=el('experiment').onchange=benchmarks;
function predictModel(row){
  const values=trained.features.map(key=>{
    const v=row?.[key];
    if(typeof v==='boolean')return Number(v);
    if(!Number.isFinite(v)||!Number.isFinite(Math.fround(v)))throw Error('Provide a finite numeric value for '+key+'.');
    return Math.fround(v);
  });
  let total=0;
  for(const tree of trained.trees){
    let node=0;
    while(node>=0){node=values[tree.split_feature[node]]<=tree.threshold[node]?tree.left_child[node]:tree.right_child[node];}
    total+=tree.leaf_value[~node];
  }
  return Math.max(0,trained.logTarget?Math.expm1(total):total);
}
function scenario(pm){
  const row=Object.fromEntries(trained.features.map(k=>[k,0]));
  for(const k of trained.features){
    if(/^pm25_(lag|mean|max|min)/.test(k))row[k]=pm;
    if(/^pm10_/.test(k))row[k]=1.5*pm;
    if(/^no2_/.test(k))row[k]=32;
    if(/^co_/.test(k))row[k]=1;
    if(/^so2_/.test(k))row[k]=12;
    if(/^o3_/.test(k))row[k]=30;
  }
  return Object.assign(row,{no_now:15,nox_now:40,nh3_now:22,benzene_now:2,toluene_now:6,
    wx_t2m:18,wx_t2mdew:9,wx_rh2m:55,wx_rh_mean24h:55,wx_qv2m:7,
    wx_ws2m:2,wx_ws10m:3,wx_ws10_mean24h:3,wx_wd_cos:1,wx_ps:99,
    wx_allsky_sfc_sw_dwn:450,wx_cloud_amt:15,hour_cos:-1,month:1,dayofweek:2,
    doy_sin:Math.sin(2*Math.PI*15/365.25),doy_cos:Math.cos(2*Math.PI*15/365.25),
    days_from_diwali:30,days_from_dussehra:30,days_from_holi:-30,lat:28.61,lon:77.21});
}
el('features').textContent=trained.features.join(', ');
let forecastRequest = 0;
function resetResult(){forecastRequest++;el('result').textContent='Run a forecast to see the predicted concentration.';}
function changeMethod(){
  const mode=el('method').selectedIndex;
  el('customModelLabel').hidden=mode===2;el('advanced').hidden=mode!==1;el('base').hidden=mode===1;el('pm').disabled=mode===1;
  el('methodNote').textContent=mode===0?'Illustrative winter scenario with steady PM2.5 history, PM10 at 1.5× PM2.5, and fixed weather and location inputs.':'Persistence carries the current station reading forward by 24 hours.';
  resetResult();
}
el('method').onchange=changeMethod;
el('pm').oninput=el('row').oninput=resetResult;
for (const name of customNames) {
  const label = ['Ridge','PCA_Ridge'].includes(name) ? name.replace('_',' + ')+' (robustness fit)' : name;
  el('customModel').add(new Option(label,name));
}
el('customModel').onchange=resetResult;
el('predict').onsubmit=async e=>{
  e.preventDefault();
  const request=++forecastRequest;
  try{
    const mode=el('method').selectedIndex, pm=el('pm').valueAsNumber;
    const name=el('customModel').value;
    let value=pm;
    let loadMs=0;
    let start=performance.now();
    if(mode!==2){
      const row=mode===0?scenario(pm):JSON.parse(el('row').value);
      if(name==='LightGBM') value=predictModel(row);
      else {
        el('result').textContent='Loading '+name+'…';
        const cached=customLoads.has(name);
        const model=await loadCustomModel(name);
        if(!cached)loadMs=performance.now()-start;
        start=performance.now();
        if(request!==forecastRequest)return;
        value=customPrediction(model,row);
      }
    }
    el('result').innerHTML='<strong>'+value.toFixed(1)+'</strong> µg/m³<p>'+(mode===2?'Persistence':el('customModel').selectedOptions[0].text)+' · t + 24 h</p><p>'+(value>trained.threshold?'Above':'At or below')+' the project warning threshold of '+trained.threshold+' µg/m³.</p>';
    const timing=document.createElement('p');
    timing.className='caption';
    timing.textContent=(loadMs ? 'First load '+(loadMs/1000).toFixed(2)+' s · ' : '')+'Prediction '+(performance.now()-start).toFixed(1)+' ms';
    el('result').append(timing);
  }catch(error){if(request!==forecastRequest)return;el('result').textContent=error instanceof SyntaxError?'Enter a valid JSON object containing one feature row.':error.message;}
};
const forecastDays = Object.create(null);
const stationSelect = el('station'), dateSelect = el('forecastDate'), modelSelect = el('archiveModel');
const stationLoads = new Map();
for (const [id, city] of Object.entries(forecastArchive.stations).sort((a,b)=>a[1].localeCompare(b[1]) || a[0].localeCompare(b[0]))) {
  stationSelect.add(new Option(city+' · '+id, id));
}
forecastArchive.models.forEach(name=>modelSelect.add(new Option(name, name)));

function loadStation(id) {
  if (!stationLoads.has(id)) {
    const script = document.createElement('script');
    script.src = 'forecasts/'+encodeURIComponent(id)+'.js';
    stationLoads.set(id, new Promise((resolve, reject)=>{
      script.onload = resolve;
      script.onerror = ()=>{stationLoads.delete(id); reject(new Error('Could not load the station archive.'));};
      document.head.append(script);
    }));
  }
  return stationLoads.get(id);
}
async function changeStation() {
  const id = stationSelect.value, previous = dateSelect.value;
  resetResult();
  dateSelect.replaceChildren(new Option('Loading dates…', ''));
  dateSelect.disabled = el('viewForecast').disabled = true;
  try {
    await loadStation(id);
    if (id !== stationSelect.value) return;
    const days = Object.keys(forecastDays[id]).sort().reverse();
    dateSelect.replaceChildren(...days.map(day=>new Option(day, day)));
    if (days.includes(previous)) dateSelect.value = previous;
    dateSelect.disabled = el('viewForecast').disabled = false;
  } catch (error) {
    if (id !== stationSelect.value) return;
    dateSelect.replaceChildren(new Option('Unavailable', ''));
    el('result').textContent = error.message;
  }
}
function pm25Band(value) {
  const limits = [30, 60, 90, 120, 250];
  const labels = ['Good', 'Satisfactory', 'Moderate', 'Poor', 'Very poor', 'Severe'];
  return labels[limits.filter(limit=>value > limit).length];
}
stationSelect.onchange = changeStation;
dateSelect.onchange = modelSelect.onchange = resetResult;
el('archiveForm').onsubmit = event=>{
  event.preventDefault();
  forecastRequest++;
  const id = stationSelect.value, day = dateSelect.value;
  const mean = forecastDays[id][day][modelSelect.selectedIndex];
  const reading = document.createElement('strong');
  reading.textContent = mean.toFixed(1);
  const category = document.createElement('p');
  category.textContent = 'PM2.5 AQI category · '+pm25Band(mean);
  const context = document.createElement('p');
  context.textContent = forecastArchive.stations[id]+' · '+id+' · '+day+' IST · '+modelSelect.value;
  const note = document.createElement('p');
  note.className = 'caption';
  note.textContent = 'Category uses the predicted daily mean PM2.5. Overall station AQI can be higher due to other pollutants.';
  el('result').replaceChildren(reading, ' µg/m³ daily mean', category, context, note);
};
const pages={overview:['Air quality overview','Explore historical pollution patterns across India’s monitoring network.'],forecast:['Forecast lab','Explore archived daily PM2.5 forecasts by station, date and model.'],models:['Model comparison','Compare prediction errors and warning performance on held-out data.']};
function route(){
  const key=Object.hasOwn(pages,location.hash.slice(1))?location.hash.slice(1):'overview';
  Object.keys(pages).forEach(k=>el(k).hidden=k!==key);el('filters').hidden=key!=='overview';
  [el('title').textContent,el('subtitle').textContent]=pages[key];document.title=pages[key][0]+' · Air Atlas';
  document.querySelectorAll('nav a').forEach(a=>{const active=a.hash==='#'+key;a.classList.toggle('active',active);if(active)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');});
  if(key==='forecast' && !dateSelect.options.length)changeStation();
  if(key==='overview')overview();if(key==='models')benchmarks();
}
window.addEventListener('hashchange',route);changeMethod();route();
