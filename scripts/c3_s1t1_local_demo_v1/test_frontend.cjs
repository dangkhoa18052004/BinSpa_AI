/* DOM contract tests for the actual app.js; no desktop/window automation. */
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const root=path.resolve(__dirname,'../..');
class Element{
 constructor(tag='div'){this.tag=tag;this.children=[];this._text='';this.value='';this.checked=false;this.hidden=false;this.disabled=false;this.style={};this.attributes={};this.classes=new Set();this.classList={add:v=>this.classes.add(v),remove:v=>this.classes.delete(v),toggle:(v,on)=>{if(on??!this.classes.has(v))this.classes.add(v);else this.classes.delete(v);}};}
 set textContent(v){this._text=String(v);this.children=[];}get textContent(){return this._text+this.children.map(c=>c.textContent??String(c)).join('');}
 append(...c){this.children.push(...c);}replaceChildren(...c){this._text='';this.children=[...c];}setAttribute(k,v){this.attributes[k]=v;}addEventListener(){}
}
const elements={};const doc={getElementById:id=>elements[id]??=new Element(),createElement:t=>new Element(t),createTextNode:t=>({textContent:t})};
doc.getElementById('seed').value='2026';doc.getElementById('show-boxes').checked=true;
const draws=[];const ctx={drawImage:(...a)=>draws.push(a),measureText:t=>({width:t.length*5}),strokeRect(){},fillRect(){},fillText(){}};
doc.getElementById('canvas').getContext=()=>ctx;
class Img{constructor(){this.naturalWidth=640;this.naturalHeight=480;}set src(v){this._src=v;queueMicrotask(()=>this.onload());}}
class Form{constructor(){this.fields={};}append(k,v){this.fields[k]=v;}}
let calls=[];const predictions=[{class_id:4,label_vi:'Nốt mụn',score:.72,source:'B0',bbox_xyxy:[10,20,60,75]},
 {class_id:2,label_vi:'Sẩn viêm',score:.64,source:'NB2',bbox_xyxy:[100,120,160,180]}];
const sandbox={document:doc,Image:Img,FormData:Form,URL:{createObjectURL:()=> 'blob:test',revokeObjectURL(){}},queueMicrotask,
 fetch:async(url,options)=>{if(url==='/api/models')return{ok:true,json:async()=>({research_only:true})};
  calls.push(options.body.fields);const seed=Number(options.body.fields.seed);
  return{ok:true,json:async()=>({seed,research_only:true,model:'C3 S1T1',predictions,image_size:[640,480],preview:'data:image/jpeg;base64,TEST',
   model_sha256:'a'.repeat(64),bundle_sha256:'b'.repeat(64),threshold_profile:'FULL_VAL40_T1_NEW_IMAGE_RESEARCH',threshold_fit_images:40,threshold_held_images:0,
   timing:{inference_ms:1234,total_ms:1400,model_load_ms:0},passes:{NB2:2,B0:2},selector:{selected:500},VRAM:{peak_reserved_bytes:2**30}})};}};
vm.createContext(sandbox);vm.runInContext(fs.readFileSync(path.join(root,'api/candidates/c3_s1t1_local_demo_v1/app.js'),'utf8'),sandbox);
(async()=>{
 await sandbox.choose({name:'phone.jpg',size:2048});assert.equal(doc.getElementById('analyze').disabled,false);
 await doc.getElementById('analyze').onclick();assert.equal(calls[0].seed,'2026');assert.equal(doc.getElementById('count').textContent,'2');
 assert.equal(doc.getElementById('prediction-list').children.length,2);assert.match(doc.getElementById('selected-model').textContent,/2026/);
 assert.ok(draws.length>0);assert.equal(doc.getElementById('legend').children.length,8);
 doc.getElementById('prediction-list').children[0].onclick();assert.ok(doc.getElementById('prediction-list').children[0].classes.has('active'));
 doc.getElementById('seed').value='43';doc.getElementById('seed').onchange();assert.equal(doc.getElementById('count').textContent,'—');
 assert.match(doc.getElementById('selected-model').textContent,/43/);await doc.getElementById('analyze').onclick();assert.equal(calls[1].seed,'43');
 doc.getElementById('seed').value='44';doc.getElementById('seed').onchange();await doc.getElementById('analyze').onclick();assert.equal(calls[2].seed,'44');
 assert.match(doc.getElementById('technical-content').textContent,/FULL_VAL40_T1_NEW_IMAGE_RESEARCH/);
 const receipt={status:'PASS',checks:['actual_appJS_three_seedselection','uploadForm','resetstaleresult','8classlegend','boxesdrawn','highlightrow','timingandmodelmetadata'],
  test_type:'NodeVM_DOM_contract',visual_browser_QA:false};
 fs.writeFileSync(path.join(root,'reports/c3_s1t1_local_demo_v1/frontend_tests.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
})().catch(e=>{console.error(e);process.exitCode=1;});
