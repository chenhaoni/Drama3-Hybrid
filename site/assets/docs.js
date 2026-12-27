(()=>{
 'use strict';
 const en=document.documentElement.lang==='en';
 const input=document.getElementById('query'), out=document.getElementById('matches');
 const details=document.getElementById('chapters');
 const compact=matchMedia('(max-width:850px)');
 function layout(){details.open=!compact.matches;}
 compact.addEventListener('change',layout);layout();
 const headingLinks=[...document.querySelectorAll('.toc nav a')];
 const heads=headingLinks.map(a=>document.querySelector(a.hash));
 function current(){
   let index=0;
   for(let j=0;j<heads.length;j++)if(heads[j].getBoundingClientRect().top<=112)index=j;
   if(window.scrollY>0 && window.scrollY+window.innerHeight>=document.documentElement.scrollHeight-2){
     const requested=headingLinks.findIndex(a=>a.hash===location.hash);
     index=requested>=0 && heads[requested].getBoundingClientRect().top>=0 ? requested : heads.length-1;
   }
   headingLinks.forEach((v,i)=>{if(index===i)v.setAttribute('aria-current','location');else v.removeAttribute('aria-current');});
 }
 window.addEventListener('scroll',current,{passive:true});window.addEventListener('hashchange',current);window.addEventListener('load',current);current();
 const clean=s=>s.toLowerCase().replace(/[-_]/g,' ').replace(/\s+/g,' ').trim();
 const entries=window.docIndex.map(x=>({...x,keys:clean(x.title+' '+x.label),hay:clean(x.title+' '+x.label+' '+x.text)}));
 function search(){
   const q=clean(input.value);
   out.replaceChildren();
   out.hidden=!q;
   if(!q)return;
   const tokens=q.split(' ');
   const hits=entries.filter(x=>tokens.every(t=>x.hay.includes(t))).sort((a,b)=>Number(b.keys.includes(q))-Number(a.keys.includes(q))).slice(0,8);
   if(!hits.length){out.textContent=en?'No matches. Try a shorter keyword.':'没有匹配项。试试更短的词。';return;}
   for(const hit of hits){
     const a=document.createElement('a'),strong=document.createElement('strong'),meta=document.createElement('small');
     a.href=hit.page+'.html'+(hit.id?'#'+hit.id:'');
     strong.textContent=hit.label;meta.textContent=hit.title;
     a.append(strong,meta);out.append(a);
   }
 }
 input.addEventListener('input',search);
 document.addEventListener('keydown',e=>{
    if(e.key==='Escape'){out.hidden=true;input.blur();}
    if(e.key==='/'&&!e.ctrlKey&&!e.metaKey&&!e.altKey&&document.activeElement!==input){
      e.preventDefault();input.focus();input.select();search();
    }
 });
 document.addEventListener('click',e=>{if(e.target===input)search();else out.hidden=true;});
})();
