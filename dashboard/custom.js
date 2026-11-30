const customNames = ['LightGBM', 'XGBoost', 'RandomForest', 'DecisionTree', 'CatBoost',
  'HistGradientBoosting', 'AdaBoost', 'Ridge', 'PCA_Ridge'];
const customLoads = new Map();
const compressedModels = new Map();
function customPayload(name, payload) {
  compressedModels.set(name, payload);
}
async function readCustomModel(name) {
  if (!customNames.includes(name)) throw Error('Unknown model.');
  await new Promise((resolve, reject)=>{
    const script = document.createElement('script');
    script.src = 'custom-models/'+name+'.js';
    script.onload = ()=>{script.remove(); resolve();};
    script.onerror = ()=>{script.remove(); reject(Error('Model file could not be loaded. Run again to retry.'));};
    document.head.append(script);
  });
  const binary = atob(compressedModels.get(name));
  compressedModels.delete(name);
  const bytes = new Uint8Array(binary.length);
  for (let i=0;i<binary.length;i++) bytes[i]=binary.charCodeAt(i);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(stream).json();
}
function loadCustomModel(name) {
  if (!customLoads.has(name)) {
    customLoads.set(name, readCustomModel(name).catch(error=>{customLoads.delete(name); throw error;}));
  }
  return customLoads.get(name);
}
function customPrediction(model, row) {
  const x = model.features.map(key=>{
    const value = row?.[key];
    if ((typeof value !== 'number' && typeof value !== 'boolean') || !Number.isFinite(Math.fround(value)))
      throw Error('Provide a finite numeric value for '+key+'.');
    return Math.fround(value);
  });
  let value = model.bias || 0;
  if (model.coef) {
    model.coef.forEach((c,i)=>{value += c*x[i];});
  } else if (model.oblivious) {
    for (const tree of model.oblivious) {
      let leaf = 0;
      for (let i=0;i<tree.length-1;i++) {
        const [feature, threshold] = tree[i];
        if (x[feature]>threshold) leaf += 2**i;
      }
      value += tree[tree.length-1][leaf];
    }
    value = value*model.scaleBias[0]+model.scaleBias[1][0];
  } else {
    const predictions = model.trees.map(([features, thresholds, left, right, leaves])=>{
      let i = 0;
      while (left[i]>=0) {
        const a=x[features[i]], b=thresholds[i];
        i=(model.strict ? a<Math.fround(b) : a<=b) ? left[i] : right[i];
      }
      return leaves[i];
    });
    if (model.weights) {
      const order = predictions.map((_,i)=>i).sort((a,b)=>predictions[a]-predictions[b]);
      const half = model.weights.reduce((a,b)=>a+b,0)/2;
      let weight=0;
      for (const i of order) {
        weight+=model.weights[i];
        if (weight>=half) {value=predictions[i]; break;}
      }
    } else {
      const sum=predictions.reduce((a,b)=>a+b,0);
      value+=model.average ? sum/predictions.length : sum;
    }
  }
  return Math.max(0,model.logTarget ? Math.expm1(value) : value);
}
