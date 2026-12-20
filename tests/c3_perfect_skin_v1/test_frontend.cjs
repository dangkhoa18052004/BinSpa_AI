/* Executes real app.js in an isolated DOM stub. No browser/desktop automation. */
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const root=path.resolve(__dirname,'../..'),app=path.join(root,'api/candidates/c3_perfect_skin_v1');
class Element{
 constructor(tag='div'){this.tag=tag;this.children=[];this.listeners={};this._text='';this.value='';this.checked=false;this.disabled=false;this.files=[];this.width=640;this.height=480;}
 set textContent(v){this._text=String(v);this.children=[];}get textContent(){return this._text+this.children.map(c=>c.textContent||'').join('');}
 append(...c){this.children.push(...c);}replaceChildren(...c){this._text='';this.children=[...c];}removeAttribute(){}addEventListener(k,fn){this.listeners[k]=fn;}
}
const html=fs.readFileSync(path.join(app,'index.html'),'utf8'),elements={};
for(const match of html.matchAll(/id="([^"]+)"/g))elements[match[1]]=new Element();
const document={getElementById:id=>{assert.ok(elements[id],`HTML missing ${id}`);return elements[id];},createElement:tag=>new Element(tag)};
const draws=[];elements.canvas.getContext=()=>({clearRect(){},drawImage(){draws.push('image');},strokeRect(){draws.push('box');},fillText(){}});
class Img{constructor(){this.naturalWidth=640;this.naturalHeight=800;}set src(v){queueMicrotask(()=>this.onload());}}
class Form{constructor(){this.fields={};}append(k,v){this.fields[k]=v;}}
const storage=new Map(),calls=[],checks=[];let scenario='local',serial=0,slowResolve=null;
const c3={seed:2026,model:'C3',predictions:[{class_id:4,source:'B0',score:.7,bbox_xyxy:[1,2,30,40]}],image_size:[640,800],preview:'data:image/jpeg;base64,TEST',threshold_profile:'FULL_VAL40_T1_NEW_IMAGE_RESEARCH'};
const sandbox={document,Image:Img,FormData:Form,URLSearchParams,location:{search:''},crypto:{randomUUID:()=>`request-${++serial}`},sessionStorage:{setItem:(k,v)=>storage.set(k,v),getItem:k=>storage.get(k)},setTimeout:fn=>setTimeout(fn,0),queueMicrotask,console,
 fetch:async(url,opt)=>{
  calls.push({url,fields:opt?.body?.fields});
  if(url==='/health')return{json:async()=>({gateway:true,c3_reachable:true,provider_configured:false})};
  if(opt?.method==='POST'){
   c3.seed=Number(opt.body.fields.seed);
   if(scenario==='slow')return new Promise(resolve=>{slowResolve=()=>resolve({ok:true,json:async()=>({id:'slow-job'})});});
   return{ok:true,json:async()=>({id:`job-${serial}`})};
  }
  const j={seed:c3.seed,status:scenario==='partial'?'partial':'success',c3:{status:'success',elapsed_ms:1234,result:c3},skin_api:scenario==='partial'?{status:'error',error:'provider_quota_429'}:scenario==='skin'?{status:'success',elapsed_ms:100,result:{mode:'SD',units_actual:null,units_reserved:9,metrics:[{display_name:'<script>unsafe</script>',value:null,score_direction:'unknown',mask:null}]}}:{status:'skipped',reason:'local_mode'}};
  return{ok:true,json:async()=>j};
 }};
vm.createContext(sandbox);vm.runInContext(fs.readFileSync(path.join(app,'app.js'),'utf8'),sandbox);
(async()=>{
 await new Promise(r=>setImmediate(r));
 assert.equal(elements.cloud.checked,false);assert.equal(elements.consent.checked,false);checks.push('cloud_consent_default_off');
 elements.seed.value='2026';elements.image.files=[{size:100,name:'photo.jpg'}];
 await elements.submit.listeners.click();await new Promise(r=>setImmediate(r));
 assert.equal(calls.find(c=>c.fields).fields.mode,'local');assert.equal(elements.detections.children.length,1);assert.ok(draws.includes('box'));checks.push('upload_boxes_table_provenance');
 assert.match(elements.notice.textContent,/Perfect: Bỏ qua/);assert.match(elements.notice.textContent,/Perfect chưa chạy/);checks.push('skipped_cloud_cannot_look_like_provider_success');
 const n=calls.filter(c=>c.fields).length;elements.cloud.checked=true;await elements.submit.listeners.click();assert.equal(calls.filter(c=>c.fields).length,n);checks.push('consent_blocks_post');
 elements.consent.checked=true;scenario='partial';elements.seed.value='43';elements.seed.listeners.change();await elements.submit.listeners.click();
 assert.match(elements['c3-meta'].textContent,/43/);assert.match(elements['skin-meta'].textContent,/quota/);assert.equal(elements.detections.children.length,1);checks.push('partial_retains_c3_seed43');
 scenario='skin';elements.seed.value='44';elements.seed.listeners.change();await elements.submit.listeners.click();
 assert.match(elements.metrics.textContent,/Chưa có dữ liệu/);assert.match(elements.metrics.textContent,/Chưa xác minh/);assert.match(elements.metrics.textContent,/<script>/);checks.push('missing_metric_unknown_direction_literal_text_seed44');
 scenario='slow';const pending=elements.submit.listeners.click();await new Promise(r=>setImmediate(r));elements.image.listeners.change();slowResolve();await pending;
 assert.equal(elements.detections.children.length,0);assert.equal(elements['c3-status'].textContent,'Chưa có job');checks.push('stale_response_ignored_after_image_change');
 assert.ok(calls.filter(c=>c.url.includes('/api/skin/jobs/') && !c.fields).length>=3);checks.push('poll_only_get_no_paid_post');
 assert.ok(!fs.readFileSync(path.join(app,'app.js'),'utf8').includes('innerHTML'));checks.push('no_provider_html_execution');
 sandbox.renderC3({status:'error',error:'c3_gpu_busy'},0);assert.match(elements['c3-meta'].textContent,/GPU đang bận/);checks.push('gpu_busy_actionable_message');
 sandbox.renderSkin({status:'error',error:'provider_image_or_task_rejected',provider_code:'error_no_face'});assert.match(elements['skin-meta'].textContent,/không phát hiện khuôn mặt/);checks.push('sanitized_engine_error_visible');
 sandbox.renderSkin({status:'error',error:'provider_image_or_task_rejected',provider_code:'error_src_face_out_of_bound'});assert.match(elements['skin-meta'].textContent,/trọn khuôn mặt/);checks.push('actual_face_bounds_error_visible');
 sandbox.renderSkin({status:'skipped',reason:'provider_disabled'});assert.match(elements['skin-meta'].textContent,/đang tắt/);checks.push('disabled_cloud_is_distinct_from_missing_credentials');
 scenario='local';sandbox.location.search='?job='+'a'.repeat(32);const postsBefore=calls.filter(c=>c.fields).length;await sandbox.initialize();await new Promise(r=>setImmediate(r));assert.equal(calls.filter(c=>c.fields).length,postsBefore);assert.ok(calls.some(c=>c.url.endsWith('a'.repeat(32))));checks.push('job_deeplink_get_only_no_paid_resubmission');
 const result={status:'PASS',checks,test_type:'NodeVM_DOM_contract',visual_browser_QA:false};
 fs.mkdirSync(path.join(root,'reports/c3_perfect_skin_v1'),{recursive:true});fs.writeFileSync(path.join(root,'reports/c3_perfect_skin_v1/frontend_tests.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));
})().catch(e=>{console.error(e);process.exitCode=1;});
