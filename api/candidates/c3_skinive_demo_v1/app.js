'use strict';
const $ = id => document.getElementById(id);
const labels = ['Mụn đầu trắng','Mụn đầu đen','Sẩn viêm','Mụn mủ','Nốt mụn','Nám','Sẹo lõm','Sẹo phì đại'];
const states = {queued:'Đang chờ',running:'Đang chạy',success:'Đã có kết quả',error:'Lỗi',skipped:'Bỏ qua'};
const reasons = {
  local_mode:'Chế độ chỉ C3 local.',
  consent_missing:'Chưa đồng ý gửi ảnh tới Skinive.',
  provider_disabled:'Skinive đang tắt ở backend; ảnh chỉ được xử lý bằng C3.',
  provider_contract_pending:'Contract Skinive chưa xác minh đủ (thiếu host scanner từ link widget của tài khoản); không gửi ảnh.',
  provider_widget_only:'Tài khoản chỉ có widget; luồng upload trực tiếp chưa khả dụng.',
  provider_insufficient_access:'Tài khoản chưa có quyền phân tích ảnh.',
  provider_not_configured:'Thiếu widget key Skinive ở backend; C3 vẫn hoạt động.',
  provider_widget_key_invalid_401:'Skinive báo widget key không hợp lệ hoặc đã bị thu hồi.',
  provider_subscription_blocked_402:'Skinive báo gói đăng ký bị chặn (hết hạn/hết lượt/tạm ngưng). Không tự nạp hay nâng cấp.',
  provider_quota_service_503:'Dịch vụ quota của Skinive lỗi; Skinive chặn scan. Không tự gửi lại.',
  provider_rate_limited_429:'Skinive giới hạn tần suất.',
  provider_image_rejected_422:'Skinive từ chối ảnh.',
  provider_bad_request_400:'Skinive từ chối yêu cầu.',
  scan_create_unconfirmed_no_retry:'Chưa xác định scan đã được tạo hay chưa. Không tự gửi lại; đối chiếu Usage trong Dashboard trước.',
  previous_attempt_unreconciled:'Còn lượt scan trước chưa đối chiếu (không rõ kết quả). Đối chiếu Usage trước khi gửi tiếp.',
  scan_budget_exhausted:'Đã chạm giới hạn lượt scan local của vòng thử. Không tự mở rộng.',
  ledger_unavailable:'Sổ biên nhận local lỗi; chặn gửi cloud để an toàn.',
  provider_schema_unknown:'Skinive trả dữ liệu ngoài schema đã biết; không đoán nghĩa.',
  provider_transport_error:'Lỗi kết nối tới Skinive.',
  provider_image_too_small:'Ảnh dẫn xuất quá nhỏ; C3 vẫn xử lý.',
  c3_unavailable:'C3 chưa sẵn sàng. Kiểm tra server cổng 8012.',
  c3_gpu_busy:'C3 đã kết nối nhưng GPU đang bận. Hoàn tất hoặc đóng ứng dụng/job đang giữ GPU rồi bấm Phân tích lại.',
  c3_inference_error:'Server C3 gặp lỗi khi phân tích. Kiểm tra log cổng 8012.',
  busy:'Hàng chờ đã đầy, chưa tạo job.',retention_capacity:'RAM đang giữ đủ số job; chờ job cũ hết hạn.',
  job_expired_or_unknown:'Job đã hết hạn hoặc server đã khởi động lại.',
  provider_history_not_configured:'Chưa cấu hình token quản trị/product ID để đọc lịch sử.',
  provider_scan_unknown:'Biên nhận này không có scan ID; không thể đọc lại.'
};
let generation = 0, active = null, renderedC3 = null, submitting = false, pendingRequest = null;
const text = (id, value) => { $(id).textContent = value; };
const message = code => reasons[code] || `Trạng thái kỹ thuật: ${code || 'không xác định'}`;
function element(tag, value){const e=document.createElement(tag);if(value!==undefined&&value!==null)e.textContent=value;return e;}
function clearResults(){
  for(const id of ['c3-meta','skin-meta','detections','metrics','counts','provenance','profile','assessment']) $(id).replaceChildren();
  const c=$('canvas'); c.getContext('2d').clearRect(0,0,c.width,c.height); c.removeAttribute('width');
}
function reset(){
  generation++; active = null; renderedC3 = null; pendingRequest = null; clearResults();
  text('c3-status','Chưa có job'); text('skin-status','Chưa có job');
  text('notice','Lựa chọn đã đổi. Kết quả job trước không được gán cho ảnh/seed mới; scan đã gửi không bị hủy.');
}
for(const id of ['image','seed','cloud','consent']) $(id).addEventListener('change',reset);
function renderC3(branch, token){
  text('c3-status',states[branch.status] || branch.status);
  if(branch.status==='error'){text('c3-meta',message(branch.error));return;}
  if(branch.status!=='success' || renderedC3===active) return;
  renderedC3=active; const r=branch.result;
  text('c3-meta',`Bản nghiên cứu · seed ${r.seed} · ${r.model} · ${(branch.elapsed_ms/1000).toFixed(2)} s · ${r.predictions.length} box`);
  text('counts',r.predictions.length ? 'Nhãn, nguồn, score và tọa độ từng box ở bảng dưới.' : 'Không có box vượt ngưỡng T1. Điều này không khẳng định không có tổn thương.');
  text('provenance',JSON.stringify({model_sha256:r.model_sha256,bundle_sha256:r.bundle_sha256,threshold_profile:r.threshold_profile,thresholds:r.thresholds,selector:r.selector,timing:r.timing,warnings:r.warnings},null,2));
  $('detections').replaceChildren(...r.predictions.map(p=>{const tr=element('tr');for(const v of [labels[p.class_id] || p.label,p.source,Number(p.score).toFixed(4),p.bbox_xyxy.map(x=>Number(x).toFixed(1)).join(', ')])tr.append(element('td',v));return tr;}));
  const image=new Image(); image.onload=()=>{
    if(token!==generation)return;
    const c=$('canvas'), ctx=c.getContext('2d'); c.width=image.naturalWidth;c.height=image.naturalHeight;ctx.drawImage(image,0,0);
    const sx=c.width/r.image_size[0],sy=c.height/r.image_size[1];ctx.lineWidth=Math.max(1.5,c.width/700);ctx.font=`${Math.max(11,c.width/75)}px system-ui`;
    for(const p of r.predictions){const [x1,y1,x2,y2]=p.bbox_xyxy;ctx.strokeStyle=p.source==='B0'?'#d87b21':'#00d7c4';ctx.fillStyle=ctx.strokeStyle;ctx.strokeRect(x1*sx,y1*sy,(x2-x1)*sx,(y2-y1)*sy);ctx.fillText(`${labels[p.class_id]} ${Number(p.score).toFixed(2)}`,x1*sx,Math.max(14,y1*sy-4));}
  };image.src=r.preview;
}
function metricRow(m){
  const e=element('div');e.className='metric';
  e.append(element('h3',m.label && m.label!==m.concern ? `${m.concern} · ${m.label}` : (m.concern || m.provider_field || '?')));
  e.append(element('strong',m.value==null?'Chưa có dữ liệu':`confidence ${Number(m.value).toFixed(2)} / 1`));
  e.append(element('p','Ước lượng của Skinive rằng concern hiện diện trên toàn ảnh; không phải mức độ hay số nốt.'));
  return e;
}
function renderSkinResult(r, meta){
  text('skin-meta',meta);
  const prof=[];
  if(r.skin_texture_type)prof.push(element('p',`Kết cấu da (Skinive): ${r.skin_texture_type}`));
  if(r.detected_skin_types&&r.detected_skin_types.length)prof.push(element('p',`Loại da (Skinive): ${r.detected_skin_types.join(', ')}`));
  $('profile').replaceChildren(...prof);
  const rows=(r.metrics||[]).map(metricRow);
  if(!rows.length)rows.push(element('p','Skinive không trả concern nào cho ảnh này. Điều này không đồng nghĩa da không có vấn đề.'));
  $('metrics').replaceChildren(...rows);
  text('assessment',r.overall_assessment?`Nhận xét tổng quát (văn bản của Skinive): ${r.overall_assessment}`:'');
}
function renderSkin(branch){
  text('skin-status',states[branch.status] || branch.status);
  if(branch.status==='skipped'){text('skin-meta',message(branch.reason));return;}
  if(branch.status==='error'){
    const extra=[branch.provider_code?`mã: ${branch.provider_code}`:'',branch.http_status?`HTTP ${branch.http_status}`:'',branch.receipt_id?`biên nhận ${branch.receipt_id.slice(0,8)}`:''].filter(Boolean).join(' · ');
    text('skin-meta',message(branch.error)+(extra?` (${extra})`:''));return;
  }
  if(branch.status!=='success')return;
  const r=branch.result;
  renderSkinResult(r,`Bản nghiên cứu · Skinive Face Scanner · ${(branch.elapsed_ms/1000).toFixed(2)} s · biên nhận ${String(r.receipt_id||'').slice(0,8)} · lượt dự trù ${r.usage_estimated} · lượt thực tế: ${r.usage_actual ?? 'chưa đối chiếu'}${r.scan_known?'':' · không nhận được scan ID'}`);
}
async function poll(id,token){
  while(token===generation){
    try{
      const res=await fetch(`/api/skin/jobs/${encodeURIComponent(id)}`,{cache:'no-store'});const j=await res.json();if(token!==generation)return;
      if(!res.ok)throw new Error(message(j.error));
      $('seed').value=String(j.seed);
      renderC3(j.c3,token);renderSkin(j.skin_api);
      const skipped=j.skin_api.status==='skipped';
      const viewStatus=j.mode==='hybrid'&&skipped&&j.c3.status==='success'?'partial':j.status;
      const note=skipped?`Skinive chưa chạy: ${message(j.skin_api.reason)}`:j.status==='partial'?'Một nhánh lỗi; kết quả nhánh thành công vẫn được giữ.':'';
      text('notice',`Bản nghiên cứu · Job ${viewStatus} · ${id}. C3: ${states[j.c3.status]||j.c3.status} · Skinive: ${states[j.skin_api.status]||j.skin_api.status}. ${note}`);
      if(['success','partial','error'].includes(j.status))return;
    }catch(e){if(token===generation)text('notice',`Không lấy được trạng thái: ${e.message}. Chỉ đang đọc job; không tạo lại scan.`);return;}
    await new Promise(resolve=>setTimeout(resolve,900));
  }
}
$('submit').addEventListener('click',async()=>{
  if(submitting)return;
  const file=$('image').files[0];if(!file){text('notice','Hãy chọn ảnh.');return;}
  if(file.size>15*1024*1024){text('notice','Ảnh vượt 15 MiB.');return;}
  if($('cloud').checked && !$('consent').checked){text('notice','Cần đồng ý gửi ảnh trước khi bật Skinive. Bạn vẫn có thể tắt cloud để dùng C3.');return;}
  // A transport-ambiguous POST may be retried manually with the SAME request id (server dedups).
  const requestId=pendingRequest || crypto.randomUUID();pendingRequest=requestId;
  const token=++generation;renderedC3=null;active=null;clearResults();
  text('c3-status','Đang gửi');text('skin-status','Đang gửi');
  const data=new FormData();data.append('image',file);data.append('seed',$('seed').value);data.append('mode',$('cloud').checked?'hybrid':'local');data.append('provider_consent',$('consent').checked?'true':'false');data.append('request_id',requestId);
  submitting=true;$('submit').disabled=true;
  try{
    const response=await fetch('/api/skin/jobs',{method:'POST',body:data});const j=await response.json();
    if(token!==generation)return;
    if(!response.ok){pendingRequest=null;throw new Error(message(j.error));}
    active=j.id;pendingRequest=null;sessionStorage.setItem('c3-skinive-last-job',j.id);await poll(j.id,token);
  }catch(e){if(token===generation)text('notice',`${e.message}. Nếu POST mất kết nối, bấm lại giữ request ID để tránh tạo scan trùng trong phiên server.`);}
  finally{submitting=false;$('submit').disabled=false;}
});
async function loadReceipts(){
  try{
    const s=await (await fetch('/api/skinive/receipts',{cache:'no-store'})).json();
    if(s.ledger){text('receipts',message(s.ledger));return;}
    const head=element('p',`Lượt local đã dùng ${s.attempts} / trần hiện tại ${s.cap_current} (tối đa ${s.hard_cap}). ${s.note}`);
    const rows=s.receipts.map(r=>{
      const d=element('div');d.className='receipt';
      d.append(element('span',`${r.created_utc} · ${r.status} · biên nhận ${r.receipt_id.slice(0,8)} · scan ${r.provider_scan_fingerprint||'không có ID'}${r.provider_code?' · mã '+r.provider_code:''}${r.http_status?' · HTTP '+r.http_status:''}`));
      if(r.provider_scan_fingerprint){const b=element('button','Đọc lại (GET)');b.type='button';b.className='secondary';b.addEventListener('click',()=>reread(r.receipt_id));d.append(b);}
      return d;
    });
    $('receipts').replaceChildren(head,...rows);
  }catch{text('receipts','Không tải được biên nhận.');}
}
async function reread(rid){
  text('reread','Đang đọc lại bằng GET…');
  try{const res=await fetch(`/api/skinive/receipts/${encodeURIComponent(rid)}/scan`,{cache:'no-store'});const j=await res.json();
    text('reread',res.ok?`Đọc lại scan (không gắn với ảnh đang chọn): ${(j.metrics||[]).length} concern · trường lịch sử: ${(j.field_names||[]).join(', ')}`:message(j.error));
  }catch{text('reread','Không đọc lại được.');}
}
$('load-receipts').addEventListener('click',loadReceipts);
async function initialize(){
  try{const h=await (await fetch('/health')).json();
    text('health',`Gateway sẵn sàng · C3 ${h.c3_reachable?'đã kết nối':'chưa kết nối'} · Skinive ${h.provider_configured?'đã cấu hình (cần đồng ý từng ảnh)':'chưa sẵn sàng: '+message(h.provider_reason)} · contract ${h.contract_status}`);
  }catch{text('health','Gateway không phản hồi.');}
  const linked=new URLSearchParams(location.search).get('job');
  const old=linked && /^[a-f0-9]{32}$/.test(linked) ? linked : sessionStorage.getItem('c3-skinive-last-job');
  if(old){active=old;text('notice','Khôi phục trạng thái job trước bằng GET; không gửi lại ảnh hay tạo scan.');poll(old,generation);}
}
initialize();
