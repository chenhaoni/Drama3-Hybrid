/* Mirrors the resource rules of study.engine_v2.plan for integer CLI units.
   This computes a plan. It never probes a device or loads a model. */
(function(host){
  "use strict";
  const G=1073741824,M=1048576,E=3146496,S=3149824,N=10240;
  const tiers=[24,16,12,8],gpuDefaults={24:2141,16:1458,12:776,8:0};
  function solve(o) {
    const {vram,ram,commit,target=null,mode="auto",gpu=null,warm=null,cache=0}=o;
    for(const n of [vram,ram,commit,cache,gpu??0,warm??0]){
      if(!Number.isSafeInteger(n)||n<0||n>1048576)throw Error('number');
    }
    if(!['auto','A','full','B2'].includes(mode))throw Error('mode');
    if(target!==null&&!tiers.includes(target))throw Error('tier');
    if((mode==='B2')!==(cache!==0))throw Error('budget');
    if((gpu??0)+(warm??0)>N)throw Error('slots');
    const budget=cache*G;
    for(const t of target===null?tiers:[target]){
      if(target===null&&gpu===null&&vram<t-1)continue;
      const g=gpu??gpuDefaults[t],w8=t===8;
      const modes=mode==='auto'?(warm===null?['full','A']:['A']):[mode];
      for(const m of modes){
        const defaults=m==='full'?[0]:w8?[3072,2048]:[1792,1536];
        for(const count of warm===null?defaults:[warm]){
          const w=warm===null?Math.min(count,N-g):count;
          if(g+w>N)throw Error('slots');
          const lru=m==='B2'?Math.floor(budget/S)-w:0;
          if(m==='B2'&&warm===null&&lru<=0)continue;
          if(m==='B2'&&(lru<=0||lru>N-g-w))throw Error('lru');
          if(m==='full'&&(w||budget))throw Error('full');
          const vram_guard=(w8?7040:9728)*M+g*E;
          const footprint=(budget||w*S)+64*S;
          const ram_guard=m==='full'?(N-g)*E+12*G:footprint+8*G;
          const commit_guard=m==='full'?(N-g)*E+26*G:footprint+(w8?13:15)*G+g*E;
          if(vram*G>=vram_guard&&ram*G>=ram_guard&&commit*G>=commit_guard){
            return {tier:t,mode:m,gpu_slots:g,warm_slots:w,cache_budget:budget,lru_slots:lru,
              precision:w8?'lossy_w8g128_approved_blind':'lossless_fp8',scheme:w8?'w8g128_all':'fp8',
              graph:m==='full'?'frame':'segments',vram_guard,ram_guard,commit_guard};
          }
        }
      }
    }
    throw Error('capacity');
  }
  function options(o) {
    const a=[];
    if(o.target!=null)a.push('--target',o.target);
    if(o.mode&&o.mode!=='auto')a.push('--mode',o.mode);
    if(o.gpu!=null)a.push('--gpu-slots',o.gpu);
    if(o.warm!=null)a.push('--warm-slots',o.warm);
    if(o.mode==='B2')a.push('--cache-gib',o.cache);
    return a.join(' ');
  }
  host.resourcePlan={solve,options};
})(globalThis);
