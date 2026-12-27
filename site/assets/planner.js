(()=>{
  'use strict';
  const $=id=>document.getElementById(id);
  const en=document.documentElement.lang==='en',tr=(a,b)=>en?b:a;
  const engine=globalThis.resourcePlan;
  const examples={24:[24,64,64],16:[16,64,64],12:[12,24,26],8:[8,24,26]};
  const presetButtons=[...document.querySelectorAll('[data-preset]')];
  const msg={
    number:tr('请填入非负的整数 GiB。可选行数留空即可自动计算。','Use whole, nonnegative GiB values. Optional slot counts can stay blank.'),
    capacity:tr('可用资源未达到所选条件。检查整机提交余量，尝试自动选档，或在关闭其他应用后重新读取可用容量。','No plan passed the selected conditions. Check commit headroom, try automatic selection, or close other apps and measure again.'),
    budget:tr('B2 需要正整数 GiB 预算。','B2 requires a positive integer GiB budget.'),
    lru:tr('预算必须容纳锁页行和至少一个 LRU 槽，也不能超过剩余专家行。','The budget must cover pinned rows and at least one LRU slot without exceeding the remaining experts.'),
    slots:tr('显存与锁页行必须为非负整数，合计最多 10,240 行。','GPU and warm slots must be nonnegative integers totaling at most 10,240.'),
    full:tr('full 使用全锁页。锁页行请留空或填 0。','For full pinning, leave the warm slot field blank or set it to zero.')
  };
  function read(k,optional=false){
    const box=$(k);
    if(box.validity.badInput)throw Error('number');
    if(optional&&box.value==='')return null;
    const n=box.valueAsNumber;
    if(!Number.isSafeInteger(n)||n<0||n>1048576)throw Error('number');
    return n;
  }
  function show(){
    const m=$('storage').value;
    $('budgetRow').hidden=m!=='B2';
    $('cache').disabled=m!=='B2';
    try{
      const opt={vram:read('vram'),ram:read('ram'),commit:read('commit'),mode:m,
        target:+$('target').value||null,gpu:read('gpu',true),warm:read('warm',true),cache:m==='B2'?read('cache'):0};
      const z=engine.solve(opt),loss=z.tier===8;
      const title={full:tr('全锁页','Full pinning'),A:tr('系统缓存','OS cache'),B2:tr('无缓冲读','Direct I/O')};
      const gi=v=>(v/1073741824).toFixed(3);
      const note=loss?tr('此档为有损 W8，语音内容和时长可能变化。请先确认能否接受，再实际生成。','W8 is lossy. Speech content and duration may change. Review this tradeoff before running.'):
        tr('采用 FP8 路径。逐位一致性仅在已测配置与固定输入上核验过。','FP8 path. Bitwise equality was verified only on the tested configurations and inputs.');
      const rows=[[tr('空闲显存','Free VRAM'),z.vram_guard],[tr('可用内存','Available RAM'),z.ram_guard],[tr('提交余量','Commit headroom'),z.commit_guard]];
      const slots=[[tr('GPU 专家槽','GPU slots'),z.gpu_slots]];
      if(z.mode!=='full')slots.push([tr('锁页行','Warm rows'),z.warm_slots]);
      if(z.mode==='B2')slots.push(['LRU',z.lru_slots]);
      $('report').innerHTML='<div class="big"><strong class="num">'+z.tier+' GiB</strong><span>'+z.mode+' · '+title[z.mode]+'</span></div>'+
        '<div class="slots">'+slots.map(([k,v])=>'<span>'+k+' <b>'+v.toLocaleString('en-US')+'</b></span>').join('')+'</div>'+
        '<p class="'+(loss?'notice':'oknote')+'">'+note+'</p><h3>'+tr('估算门槛 · GiB','Estimated thresholds · GiB')+'</h3>'+
        '<dl>'+rows.map(([k,v])=>'<div><dt>'+k+'</dt><dd class="num">'+gi(v)+'</dd></div>').join('')+'</dl>';
      const cmd='.\\run.ps1 study.engine_v2 ';
      $('command').textContent=(cmd+'plan --free-vram '+opt.vram+' --available-ram '+opt.ram+' --commit-headroom '+opt.commit+' '+engine.options(opt)).trim();
      const resolved={target:z.tier,mode:z.mode,gpu:z.gpu_slots,warm:z.mode==='full'?null:z.warm_slots,cache:opt.cache};
      $('batch').textContent='$out = "runs/demo-" + [guid]::NewGuid().ToString("N")\n'+cmd+'batch .\\requests.json $out --cache runs/cache '+engine.options(resolved);
      $('cmds').hidden=false;
    } catch(e) {
      if(!(e.message in msg))throw e;
      $('report').innerHTML='<p class="notice">'+msg[e.message]+'</p>';
      $('cmds').hidden=true;$('command').textContent='';$('batch').textContent='';
    }
  }
  function mark(n){
    for(const b of presetButtons)b.setAttribute('aria-pressed',String(+b.dataset.preset===n));
  }
  function demo(n){
    const v=examples[n];['vram','ram','commit'].forEach((name,i)=>$(name).value=v[i]);
    $('target').value='';$('storage').value='auto';$('gpu').value='';$('warm').value='';$('cache').value=n===8?12:8;
    mark(n);show();
  }
  for(const b of presetButtons)b.addEventListener('click',()=>demo(+b.dataset.preset));
  $('inputs').addEventListener('input',()=>{mark(0);show();});
  $('inputs').addEventListener('change',()=>{mark(0);show();});
  $('inputs').addEventListener('submit',e=>{e.preventDefault();show();});
  $('inputs').addEventListener('reset',e=>{e.preventDefault();demo(12);$('more').open=false;});
  // A language switch carries only numeric fields and known selectors in a URL fragment.
  const shareKeys=['vram','ram','commit','target','storage','gpu','warm','cache'];
  const carry=new URLSearchParams(location.hash.slice(1));
  if(carry.get('planner')==='1'&&shareKeys.every(k=>carry.has(k))){
    const valid=shareKeys.every(k=>{
      const v=carry.get(k),box=$(k);
      return box.tagName==='SELECT'?[...box.options].some(o=>o.value===v):/^(?:-?\d+(?:\.\d+)?)?$/.test(v)&&v.length<21;
    });
    if(valid){
      for(const k of shareKeys)$(k).value=carry.get(k);
      $('more').open=carry.get('more')==='1';
      const n=Number(carry.get('preset')),ex=examples[n];
      mark(ex&&['vram','ram','commit'].every((k,i)=>$(k).valueAsNumber===ex[i])&&$('storage').value==='auto'&&['target','gpu','warm'].every(k=>!$(k).value)?n:0);
    }
  }
  const lang=document.querySelector('[data-language]');
  lang.addEventListener('click',()=>{
    const choice=presetButtons.find(b=>b.getAttribute('aria-pressed')==='true');
    const state=new URLSearchParams({planner:'1',more:$('more').open?'1':'0',preset:choice?.dataset.preset||''});
    for(const k of shareKeys)state.set(k,$(k).value);
    lang.hash=state.toString();
  });
  show();
})();
