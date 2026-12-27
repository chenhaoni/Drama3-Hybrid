(() => {
 'use strict';
 const en=document.documentElement.lang==='en',tr=(a,b)=>en?b:a;
 const $=id=>document.getElementById(id),d=window.M2,p=d.profiles;
 const f=(x,n=2)=>Number(x).toFixed(n),sec=x=>f(x)+' s';
 function line(i){
   const take=(i+18)%18,id=d.utterance_ids[take],a=d.utterances.b24l20c32p[take],b=d.utterances.e24[take];
   const before=(a[0]+a[1])/2000,after=(b[0]+b[1])/2000,duration=b[2]/d.sample_rate_hz;
   $('lineID').textContent=id;$('voice').textContent=tr('角色 ','Voice ')+id.at(-1);
   $('length').textContent=sec(duration)+tr(' 音频',' audio');$('counter').textContent=String(take+1).padStart(2,'0')+' / 18';
   $('seek').value=take+1;$('seek').setAttribute('aria-valuetext',id+' · '+sec(duration));
   $('was').textContent=sec(before);$('now').textContent=sec(after);$('lineGain').textContent=f(before/after)+'×';
   let chart='<g stroke="#d0eddf" opacity=".14" stroke-width="1" stroke-dasharray="3 5">';
   for(let x=0;x<=480;x+=60)chart+='<path d="M'+x+' 0v133"/>';
   chart+='</g><path d="M0 66.5h480" stroke="#90cbbb" opacity=".36"/>';
   const profile=window.RMS[take];
   chart+=profile.map((v,k)=>{
     const x=480*(k+.5)/profile.length,h=2+v*.591;
     const hue=k%22===0?'#e4ffb7':'#bdf885';
     return '<path stroke="'+hue+'" stroke-linecap="round" stroke-width="3.1" d="M'+f(x)+' '+f(66.5-h)+' v'+f(2*h)+'"/>';
   }).join('');
   $('wave').innerHTML=chart;
   $('ticks').innerHTML=[0,.25,.5,.75,1].map(x=>'<span>'+f(duration*x)+'s</span>').join('');
 }
 $('seek').addEventListener('input',e=>line(+e.target.value-1));
 $('prev').addEventListener('click',()=>line(+$('seek').value-2));
 $('next').addEventListener('click',()=>line(+$('seek').value));
 line(0);
 let tier=24,high='pure',low='A';
 const modes={pure:tr('批量 · 纯处理','Batch · processing'),swap:tr('批量 · 含切换','Batch · with swap'),live:tr('逐句常驻','Per line · resident'),A:tr('A · 系统缓存','A · OS cache'),B2:tr('B2 · 无缓冲读','B2 · direct I/O')};
 function tierChange(t){
   tier=t;
   document.querySelectorAll('[data-tier]').forEach(x=>x.setAttribute('aria-pressed',String(+x.dataset.tier===t)));
   const list=t>=16?['pure','swap','live']:['A','B2'];
   $('mode').replaceChildren(...list.map(x=>new Option(modes[x],x)));
   $('mode').value=t>=16?high:low;
   draw();
 }
 function draw(){
   const highMem=tier>=16,is8=tier===8,choice=$('mode').value;
   const base=d.tiers[tier].base;
   const ref=p[choice==='live'?(tier===24?'r24l12c32p':'r16l2c32p'):base];
   const eng=p[(choice==='B2'?'d':'e')+tier],swap=choice==='swap';
   const old=highMem?ref.held_s+(swap?ref.switch_s:0):null,now=eng.held_s;
   const bar=(label,value,type)=>{
     const right=value===null?tr('加载时触限','Limit hit at load'):sec(value);
     return '<div class="lane '+type+'"><div><span>'+label+'</span><b class="num">'+right+'</b></div>'+
       (value===null?'<div class="noresult">'+tr('两次都触发 20 GiB 进程提交上限','20 GiB process commit limit hit twice')+'</div>':'<div class="track"><i style="width:'+f(value/Math.max(old,now)*100,5)+'%"></i></div>')+'</div>';
   };
   const engineLabel=tr('混合引擎','Hybrid engine')+(is8?tr(' · 有损 W8',' · lossy W8'):' · FP8');
   $('chart').innerHTML=bar(tr('原版 Windows offload','Windows offload baseline'),old,'baseline')+bar(engineLabel,now,is8?'lossy':'ours');
   $('chartNote').textContent=highMem?(choice==='live'?tr('模型与完整 Codec 同时驻留，逐句得到波形。','The full codec and model stay resident for per-line output.'):swap?
      tr('原版计入一次实测模型卸载、清理和完整 Codec 加载。','Includes one measured unload, cleanup and full codec load for the baseline.'):
      tr('原版先生成整批码，再合成音频。这里对原版有利，扣除了阶段切换时间。','The baseline generates the codes in a batch and decodes later. The comparison excludes the cost of switching stages.')):
      tr('基线未完成，无法计算同限加速比。引擎两种读法都通过 20 GiB 进程提交限制。','No matched speedup is available. Both engine storage paths finished under the process limit.');
   const head=highMem?f(old/now)+'×':sec(now);
   const detail=highMem?tr('每批省下 ','Saved ')+sec(old-now)+tr('',' per batch'):tr('18 句全部完成','All 18 lines completed');
   const metrics=[
     [tr('音频时长','Output length'),sec(eng.audio_s)],
     [tr('合并 RTF','Pooled RTF'),f(eng.rtf,3)],
     [tr('本地显存峰值','Local VRAM peak'),f(eng.local_gib)+' GiB'],
     [tr('进程提交峰值','Process commit peak'),f(eng.commit_gib)+' GiB'],
     [tr('整机提交增量','System commit rise'),f(eng.delta_gib)+' GiB']
   ];
   $('profile').innerHTML='<div class="score"><strong class="num">'+head+'</strong><span>'+detail+'</span></div><dl>'+metrics.map(([k,v])=>'<div><dt>'+k+'</dt><dd class="num">'+v+'</dd></div>').join('')+'</dl>';
   const notes={
    24:tr('同输入、同种子、同 32 行分块。两轮共 36 句的生成码与波形逐位一致。36.01 秒是连续批量时间，从进程启动到首句完整波形平均需 33.78 秒。','Identical prompts, seeds and 32-row chunks. Codes and PCM matched bit for bit in 36 paired lines. The 36.01 s batch is warm. Startup to the first complete waveform averaged 33.78 s.'),
    16:tr('同输出的两轮引擎等待为 39.03 和 49.18 秒。逐句基线仅余 24 MiB 本地显存，换驱动或桌面负载可能改变结果。','The engine took 39.03 s and 49.18 s for identical output. Only 24 MiB of headroom remained in the resident baseline. Driver and desktop loads can affect results.'),
    12:tr('FP8 输出与放开主机限制的基线逐位一致。A 的整机提交增量为 23.12 / 20.35 GiB，B2 峰值达 25.11 GiB。20 GiB 只限制工作进程。','FP8 matches a host-uncapped baseline bit for bit. System commit rose by 23.12 / 20.35 GiB in A and peaked at +25.11 GiB in B2. The 20 GiB cap applies to process commit only.'),
    8:tr('W8 属于有损量化，音频长度也有变化。单人六组盲听 3 胜 2 平 1 负，额外控制句 S1C 在 5 个种子中有 2 次达到长度上限。','W8 is lossy and changes output duration. One listener rated six pairs with 3 wins, 2 ties and 1 loss. A separate control, S1C, reached the length limit in 2 of 5 seeds.')
   };
   $('caution').className='rnote'+(highMem?'':' warm');
   $('caution').textContent=notes[tier];
   const formatRows=(r,add)=>r.waits?r.waits.map(v=>sec(v+(add?r.switch_s:0))):[tr('提交超限','Limit hit'),tr('提交超限','Limit hit')];
   // Per-round switch costs vary. Keep round tables on the same pure-processing basis.
   const tableHeader=[tr('纯处理秒','Processing only'),tr('第一轮','Round 1'),tr('第二轮','Round 2')];
   $('rounds').innerHTML='<table><thead><tr>'+tableHeader.map(v=>'<th scope="col">'+v+'</th>').join('')+'</tr></thead><tbody>'+
    [[tr('原版','Baseline'),...formatRows(ref,false)],[engineLabel,...formatRows(eng,false)]].map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
 }
 $('tiers').addEventListener('click',ev=>{const el=ev.target.closest('[data-tier]');if(el)tierChange(+el.dataset.tier);});
 $('mode').addEventListener('change',ev=>{if(tier>=16)high=ev.target.value;else low=ev.target.value;draw();});
 // Only non-sensitive comparison choices travel in the language link fragment.
 const carry=new URLSearchParams(location.hash.slice(1));
 const selected=Number(carry.get('tier')),take=Number(carry.get('line'));
 if(['pure','swap','live'].includes(carry.get('batch')))high=carry.get('batch');
 if(['A','B2'].includes(carry.get('storage')))low=carry.get('storage');
 tierChange([24,16,12,8].includes(selected)?selected:24);
 if(Number.isInteger(take)&&take>=1&&take<=18)line(take-1);
 if(carry.has('results'))$('results').scrollIntoView();
 const lang=document.querySelector('[data-language]');
 lang.addEventListener('click',()=>{
   const state=new URLSearchParams({line:$('seek').value,tier:String(tier),batch:high,storage:low});
   if(location.hash==='#results'||$('results').getBoundingClientRect().top<80)state.set('results','1');
   lang.hash=state.toString();
 });
})();
