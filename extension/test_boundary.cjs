// Exercise every setting and playback step offline with Node's built-in modules.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const html=fs.readFileSync(path.join(__dirname,'Boundary.html'),'utf8');
const nodes={};
function register(markup) {
  for(const [,id] of markup.matchAll(/ id="([a-z0-9]+)"/g)) {
    nodes[id]={setAttribute(k,v){this[k]=v}};
  }
}
register(html);
Object.defineProperty(nodes.options,'innerHTML',{set:register});
nodes.step.value=25;
let tick;
const view=vm.createContext({document:{getElementById:k=>nodes[k]},
  setInterval:fn=>{tick=fn;return 1},clearInterval:()=>{tick=null}});
vm.runInContext(html.split('<script>')[1].split('</script>')[0],view);
const data=vm.runInContext('data',view);
let count=0;
for(const x of [170,171])for(const h of [25,26])for(const s of [57,93])for(const g of [57,93]){
  for(const id of ['x'+x,'h'+h,'s'+s,'g'+g]){
    nodes[id].onclick();
    assert.equal(nodes[id]['aria-pressed'],true);
  }
  assert.equal(+nodes.step.value,h);
  const cap=x===171&&h===25?1:2;
  assert.equal(nodes.count.textContent,cap+' of 2 doors');
  const d=data[[x,h,s,g].join('-')];
  assert.equal(d.worlds.filter(w=>w.first).length,cap);
  for(let t=0;t<=h;t++){
    nodes.step.value=t;nodes.step.oninput();
    const figs=nodes.worlds.innerHTML.split('<figure>').slice(1);
    assert.equal(figs.length,2);
    assert.equal(nodes.time.textContent,'Step '+t+' / '+h);
    for(const [k,w] of d.worlds.entries()){
      const dx=Math.abs(x-(124.5+5*(h-19)+(k===(g===93?0:1)?20:0)));
      assert.equal(w.end,dx);
      assert(figs[k].includes(dx.toFixed(1)+' px'));
      assert(figs[k].includes((dx<16?'Hit':'Miss')+' at '+h));
      assert(figs[k].includes('Now ('+w.path[t].join(', ')+')'));
      assert(!/NaN|undefined/.test(figs[k]));
    }
    count++;
  }
  nodes.play.onclick();assert.equal(nodes.step.value,0);
  for(let t=1;t<=h;t++)tick();
  assert.equal(tick,null);assert.equal(nodes.step.value,h);
  nodes.play.onclick();nodes.end.onclick();assert.equal(tick,null);
}
console.log('All '+count+' scrub positions and 16 replay sequences passed');
