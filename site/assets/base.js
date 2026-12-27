(() => {
  'use strict';
  const en=document.documentElement.lang==='en';
  const lang=document.querySelector('[data-language]');
  if(lang)lang.addEventListener('click',()=>{if(location.hash)lang.hash=location.hash;});
  function message(b,text,original){
    b.textContent=text;
    setTimeout(()=>{b.textContent=original;},1700);
  }
  async function copy(block,b) {
    const s=block.textContent.trimEnd(),previous=en?'Copy':'复制';
    try {
      if(!navigator.clipboard?.writeText)throw Error();
      await navigator.clipboard.writeText(s);
      message(b,en?'Copied':'已复制',previous);
    }catch{
      const selection=getSelection(),range=document.createRange();
      range.selectNodeContents(block);
      selection.removeAllRanges();selection.addRange(range);
      let done=false;
      try{done=document.execCommand('copy');}catch{}
      if(done)selection.removeAllRanges();
      message(b,done?(en?'Copied':'已复制'):(en?'Selected · Ctrl+C':'已选中 · Ctrl+C'),previous);
    }
  }
  function keepFlags(block){
    if(!block.textContent.includes('--')||block.children.length)return;
    const tokens=block.textContent.split(/(--[a-z][a-z-]*(?: (?:\d+|full|auto|B2|A)(?=\s|$))?)/g);
    if(tokens.length<3)return;
    block.replaceChildren(...tokens.map((s,i)=>{
      if(!(i%2))return document.createTextNode(s);
      const flag=document.createElement('span');flag.className='flag';flag.textContent=s;return flag;
    }));
  }
  for(const block of document.querySelectorAll('pre>code')){
    keepFlags(block);
    if(block.id==='command'||block.id==='batch'){
      const watch=new MutationObserver(()=>keepFlags(block));watch.observe(block,{childList:true});
    }
    const wrap=document.createElement('div'),pre=block.parentElement,b=document.createElement('button');
    wrap.className='codewrap';pre.before(wrap);wrap.append(pre);
    b.type='button';b.className='copy';b.textContent=en?'Copy':'复制';
    b.setAttribute('aria-label',en?'Copy code':'复制代码');b.setAttribute('aria-live','polite');
    b.addEventListener('click',()=>copy(block,b));wrap.append(b);
  }
  for(const t of document.querySelectorAll('article table')){
    const w=document.createElement('div');w.className='table-scroll';
    t.before(w);w.append(t);
    const heading=w.previousElementSibling;
    if(heading?.tagName==='H2'&&heading.id)w.setAttribute('aria-labelledby',heading.id);
    else w.setAttribute('aria-label',en?'Scrollable data table':'可横向滚动的数据表');
    w.setAttribute('role','region');
    const tip=document.createElement('span');
    tip.className='pan-note';tip.hidden=true;
    tip.textContent=en?'Scroll across for more columns ↔':'左右滑动可查看全部列 ↔';
    w.before(tip);
    function size(){
      const overflow=t.scrollWidth>w.clientWidth+1;
      tip.hidden=!overflow;
      w.classList.toggle('pan',overflow&&t.rows[0].cells.length>=4&&t.rows[0].cells[0].offsetWidth<w.clientWidth*.44);
      if(overflow)w.tabIndex=0;else w.removeAttribute('tabindex');
    }
    size();
    if(window.ResizeObserver)new ResizeObserver(size).observe(w);
  }
})();
