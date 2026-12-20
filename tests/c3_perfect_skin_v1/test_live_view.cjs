/* Real GET-only job data through actual app.js + isolated DOM/canvas stubs.
 * Not a browser/visual QA, never uploads or creates a task. */
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'../..'),folder=path.join(root,'api/candidates/c3_perfect_skin_v1');
const jid=process.argv[2];assert.match(jid||'',/^[a-f0-9]{32}$/);
const localOnly=jid==='ebde5e749e6d4bdab1ae10df505762b6';
const expectedRows=localOnly?3:5;
class Element{
 constructor(){this.children=[];this._text='';this.listeners={};this.value='';this.checked=false;this.width=640;this.height=480;}
 set textContent(v){this._text=String(v);this.children=[];}get textContent(){return this._text+this.children.map(c=>c.textContent||'').join('');}
 append(...c){this.children.push(...c);}replaceChildren(...c){this._text='';this.children=[...c];}removeAttribute(){}addEventListener(k,fn){this.listeners[k]=fn;}
}
const elements={},html=fs.readFileSync(path.join(folder,'index.html'),'utf8');
for(const m of html.matchAll(/id="([^"]+)"/g))elements[m[1]]=new Element();
let boxes=0,getCalls=0;
elements.canvas.getContext=()=>({clearRect(){},drawImage(){},strokeRect(){boxes++;},fillText(){}});
class Img{constructor(){this.naturalWidth=1200;this.naturalHeight=1600;}set src(value){assert.ok(value.startsWith('data:image/'));queueMicrotask(()=>this.onload());}}
const sandbox={document:{getElementById:id=>{assert.ok(elements[id]);return elements[id];},createElement:()=>new Element()},
 Image:Img,URLSearchParams,location:{search:'?job='+jid},sessionStorage:{getItem:()=>null,setItem(){}},
 crypto:{randomUUID:()=>{throw new Error('Must never submit');}},setTimeout,queueMicrotask,console,
 fetch:async(url,options)=>{assert.ok(!options?.method||options.method==='GET');assert.ok(url==='/health'||url==='/api/skin/jobs/'+jid);getCalls++;return fetch('http://127.0.0.1:8013'+url);}};
vm.createContext(sandbox);vm.runInContext(fs.readFileSync(path.join(folder,'app.js'),'utf8'),sandbox);
(async()=>{
 const end=Date.now()+5000;
 while(Date.now()<end&&!elements.notice.textContent.includes('Job partial'))await new Promise(r=>setTimeout(r,50));
 assert.match(elements.notice.textContent,/Job partial/);assert.match(elements['c3-meta'].textContent,/seed 2026/);
 assert.equal(elements.detections.children.length,expectedRows);assert.equal(boxes,expectedRows);
 if(localOnly){assert.match(elements['skin-meta'].textContent,/Perfect chưa bật/);assert.match(elements.notice.textContent,/Perfect: Bỏ qua/);}
 else assert.match(elements['skin-meta'].textContent,/Perfect từ chối ảnh hoặc tác vụ/);
 if(jid==='ac635de6944e41d190b75a54866314f4')assert.match(elements['skin-meta'].textContent,/trọn khuôn mặt/);
 assert.equal(elements.metrics.children.length,0);
 const receipt={status:'PASS',job_id:jid,scope:'actual live partial job + actual app.js + DOM/canvas stubs',
  c3_rows_visible:expectedRows,box_draw_calls:boxes,provider_error_visible:!localOnly,provider_skipped_visible:localOnly,missing_metrics_not_invented:true,
  get_calls:getCalls,post_calls:0,visual_browser_qa:false};
 const name=localOnly?'local_only_view_contract.json':jid==='ac635de6944e41d190b75a54866314f4'?'live_view_contract_attempt02.json':'live_view_contract.json';
 fs.writeFileSync(path.join(root,'reports/c3_perfect_skin_v1',name),JSON.stringify(receipt,null,2));
 console.log(JSON.stringify(receipt));
})().catch(e=>{console.error(e.message);process.exitCode=1;});
