/* Executes the real app.js in an isolated DOM stub. No browser, no network. */
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const root=path.resolve(__dirname,'../..'),app=path.join(root,'api/candidates/c3_skinive_demo_v1');
class Element{
 constructor(tag='div'){this.tag=tag;this.children=[];this.listeners={};this._text='';this.value='';this.checked=false;this.disabled=false;this.files=[];this.width=640;this.height=480;this.className='';this.type='';}
 set textContent(v){this._text=String(v);this.children=[];}get textContent(){return this._text+this.children.map(c=>c.textContent||'').join('');}
 append(...c){this.children.push(...c);}replaceChildren(...c){this._text='';this.children=[...c];}removeAttribute(){}addEventListener(k,fn){this.listeners[k]=fn;}
}
const html=fs.readFileSync(path.join(app,'index.html'),'utf8'),elements={};
for(const m of html.matchAll(/id="([^"]+)"/g))elements[m[1]]=new Element();
const document={getElementById:id=>{assert.ok(elements[id],`HTML missing ${id}`);return elements[id];},createElement:tag=>new Element(tag)};
const draws=[];elements.canvas.getContext=()=>({clearRect(){},drawImage(){draws.push('image');},strokeRect(){draws.push('box');},fillText(){}});
class Img{constructor(){this.naturalWidth=640;this.naturalHeight=800;}set src(v){queueMicrotask(()=>this.onload());}}
class Form{constructor(){this.fields={};}append(k,v){this.fields[k]=v;}}
const storage=new Map(),calls=[],checks=[];let scenario='local',serial=0,slowResolve=null;
const c3={seed:2026,model:'C3',predictions:[{class_id:4,source:'B0',score:.7,bbox_xyxy:[1,2,30,40]}],image_size:[640,800],preview:'data:image/jpeg;base64,TEST',threshold_profile:'FULL_VAL40_T1_NEW_IMAGE_RESEARCH'};
const skinOk={status:'success',elapsed_ms:900,result:{receipt_id:'abcdef0123456789abcdef0123456789',usage_estimated:1,usage_actual:null,scan_known:true,
 skin_texture_type:'combination',detected_skin_types:['oily'],overall_assessment:'<img src=x onerror=alert(1)>',
 metrics:[{concern:'acne',label:'Acne',value:.81},{concern:'pigmentation',label:'Pigmentation',value:null}]}};
const sandbox={document,Image:Img,FormData:Form,URLSearchParams,location:{search:''},crypto:{randomUUID:()=>`request-${++serial}`},
 sessionStorage:{setItem:(k,v)=>storage.set(k,v),getItem:k=>storage.get(k)},setTimeout:fn=>setTimeout(fn,0),queueMicrotask,console,
 fetch:async(url,opt)=>{
  calls.push({url,method:opt?.method||'GET',fields:opt?.body?.fields});
  if(url==='/health')return{json:async()=>({gateway:true,c3_reachable:true,provider_configured:false,provider_reason:'provider_contract_pending',contract_status:'DOCUMENTED_HOST_PENDING'})};
  if(url==='/api/skinive/receipts')return{ok:true,json:async()=>({attempts:1,cap_current:1,hard_cap:5,note:'Local attempts only.',receipts:[{receipt_id:'abcdef0123456789abcdef0123456789',created_utc:'2026-11-25T00:00:00+00:00',status:'success',provider_scan_fingerprint:'0123456789ab',provider_code:null,http_status:200}]})};
  if(url.includes('/api/skinive/receipts/'))return{ok:true,json:async()=>({reread:true,metrics:[{concern:'acne'}],field_names:['created_at']})};
  if(opt?.method==='POST'){
   c3.seed=Number(opt.body.fields.seed);
   if(scenario==='slow')return new Promise(resolve=>{slowResolve=()=>resolve({ok:true,json:async()=>({id:'slow-job'})});});
   return{ok:true,json:async()=>({id:`job-${serial}`})};
  }
  const skin=scenario==='partial'?{status:'error',error:'provider_subscription_blocked_402',http_status:402,receipt_id:'feedface'.repeat(4)}
   :scenario==='skin'?skinOk:scenario==='empty'?{status:'success',elapsed_ms:1,result:{...skinOk.result,metrics:[],overall_assessment:null}}
   :{status:'skipped',reason:'local_mode'};
  const j={seed:c3.seed,mode:scenario==='local'?'local':'hybrid',status:scenario==='partial'?'partial':'success',c3:{status:'success',elapsed_ms:1234,result:c3},skin_api:skin};
  return{ok:true,json:async()=>j};
 }};
vm.createContext(sandbox);vm.runInContext(fs.readFileSync(path.join(app,'app.js'),'utf8'),sandbox);
const tick=()=>new Promise(r=>setImmediate(r));
(async()=>{
 await tick();
 assert.equal(elements.cloud.checked,false);assert.equal(elements.consent.checked,false);checks.push('cloud_consent_default_off');
 assert.match(elements.health.textContent,/Contract Skinive chưa xác minh/);checks.push('contract_pending_visible_in_health');
 elements.seed.value='2026';elements.image.files=[{size:100,name:'photo.jpg'}];
 await elements.submit.listeners.click();await tick();
 assert.equal(calls.find(c=>c.fields).fields.mode,'local');assert.equal(elements.detections.children.length,1);assert.ok(draws.includes('box'));checks.push('upload_boxes_table_c3');
 assert.match(elements.notice.textContent,/Skinive: Bỏ qua/);checks.push('skipped_cloud_not_shown_as_success');
 const n=calls.filter(c=>c.fields).length;elements.cloud.checked=true;await elements.submit.listeners.click();assert.equal(calls.filter(c=>c.fields).length,n);checks.push('no_consent_no_upload');
 elements.consent.checked=true;scenario='partial';elements.seed.value='43';elements.seed.listeners.change();await elements.submit.listeners.click();
 assert.match(elements['c3-meta'].textContent,/43/);assert.match(elements['skin-meta'].textContent,/gói đăng ký bị chặn/);assert.match(elements['skin-meta'].textContent,/HTTP 402/);assert.equal(elements.detections.children.length,1);checks.push('partial_keeps_c3_and_error_code');
 scenario='skin';elements.seed.value='44';elements.seed.listeners.change();await elements.submit.listeners.click();
 assert.match(elements.metrics.textContent,/acne · Acne/);assert.match(elements.metrics.textContent,/confidence 0.81 \/ 1/);assert.match(elements.metrics.textContent,/Chưa có dữ liệu/);
 assert.doesNotMatch(elements.metrics.textContent,/Nám|Sẹo|Mụn mủ|Sẩn/);checks.push('literal_concerns_null_not_zero_no_c3_mapping');
 assert.match(elements.assessment.textContent,/<img src=x/);checks.push('provider_text_rendered_as_text');
 assert.match(elements['skin-meta'].textContent,/chưa đối chiếu/);checks.push('usage_actual_unknown_visible');
 scenario='empty';await elements.submit.listeners.click();assert.match(elements.metrics.textContent,/không đồng nghĩa da không có vấn đề/);checks.push('zero_concerns_not_clear_skin');
 scenario='slow';const pending=elements.submit.listeners.click();await tick();elements.image.listeners.change();slowResolve();await pending;
 assert.equal(elements.detections.children.length,0);assert.equal(elements.metrics.children.length,0);assert.equal(elements['c3-status'].textContent,'Chưa có job');checks.push('stale_result_not_attached_to_new_image');
 assert.ok(calls.filter(c=>c.url.includes('/api/skin/jobs/')&&c.method==='GET').length>=4);checks.push('poll_is_get_only');
 const src=fs.readFileSync(path.join(app,'app.js'),'utf8');assert.ok(!src.includes('innerHTML'));assert.ok(!/SKINIVE_(WIDGET_KEY|API_TOKEN)|\bapi_token\b|[?&]key=/.test(src));checks.push('no_html_injection_no_secrets_in_js');
 await elements['load-receipts'].listeners.click();await tick();assert.match(elements.receipts.textContent,/0123456789ab/);
 const posts=calls.filter(c=>c.method==='POST').length;const btn=elements.receipts.children[1].children[1];await btn.listeners.click();await tick();
 assert.equal(calls.filter(c=>c.method==='POST').length,posts);assert.match(elements.reread.textContent,/không gắn với ảnh đang chọn/);checks.push('receipt_reread_get_only');
 scenario='local';sandbox.location.search='?job='+'a'.repeat(32);const before=calls.filter(c=>c.method==='POST').length;await sandbox.initialize();await tick();
 assert.equal(calls.filter(c=>c.method==='POST').length,before);assert.ok(calls.some(c=>c.url.endsWith('a'.repeat(32))));checks.push('deeplink_refresh_get_only_no_new_scan');
 const result={status:'PASS',checks,test_type:'NodeVM_DOM_contract',visual_browser_QA:false};
 fs.mkdirSync(path.join(root,'reports/c3_skinive_demo_v1'),{recursive:true});fs.writeFileSync(path.join(root,'reports/c3_skinive_demo_v1/frontend_tests.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));
})().catch(e=>{console.error(e);process.exitCode=1;});
