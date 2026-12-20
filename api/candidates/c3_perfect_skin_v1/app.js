'use strict';
const $ = id => document.getElementById(id);
const labels = ['Mụn đầu trắng','Mụn đầu đen','Sẩn viêm','Mụn mủ','Nốt mụn','Nám','Sẹo lõm','Sẹo phì đại'];
const states = {queued:'Đang chờ',running:'Đang chạy',success:'Đã có kết quả',error:'Lỗi',skipped:'Bỏ qua'};
const reasons = {local_mode:'Chế độ chỉ C3 local.',consent_missing:'Chưa đồng ý gửi ảnh cloud.',provider_not_configured:'Perfect chưa được cấu hình và xác minh tài khoản.',provider_auth_401:'Perfect từ chối xác thực.',provider_permission_403:'Tài khoản chưa có quyền.',provider_quota_429:'Perfect giới hạn tần suất hoặc quota.',provider_image_or_task_rejected:'Perfect từ chối ảnh hoặc tác vụ.',provider_image_too_small:'Ảnh dẫn xuất có cạnh ngắn dưới 480 px; C3 vẫn xử lý.',task_create_unconfirmed_no_retry:'Chưa xác định POST tạo task đã thành công hay chưa. Không tự gửi lại; kiểm dashboard trước.',smoke_budget_exhausted:'Đã chạm ngân sách smoke. Không tự nạp thêm.',provider_deadline:'Hết thời gian chờ local; task cloud có thể vẫn chạy và tính phí.',c3_unavailable:'C3 chưa sẵn sàng. Kiểm tra server cổng 8012.',busy:'Hàng chờ đã đầy, chưa tạo job.',retention_capacity:'RAM đang giữ đủ số job; chờ job cũ hết hạn.',job_expired_or_unknown:'Job đã hết hạn hoặc server đã khởi động lại.'};
Object.assign(reasons, {
  provider_disabled: 'Perfect đang tắt ở backend; ảnh chỉ được xử lý bằng C3.',
  provider_not_configured: 'Perfect chưa bật hoặc cấu hình backend chưa sẵn sàng; C3 vẫn hoạt động.',
  c3_gpu_busy: 'C3 đã kết nối nhưng GPU đang bận. Hãy hoàn tất hoặc thoát ứng dụng/job đang giữ GPU (cả client Liên Minh nếu còn mở), rồi bấm Phân tích ảnh lại.',
  c3_inference_error: 'Server C3 đã kết nối nhưng gặp lỗi khi phân tích. Kiểm tra log C3 tại cổng 8012.'
});
Object.assign(reasons, {
  error_no_face: 'Perfect không phát hiện khuôn mặt phù hợp trong ảnh.',
  error_src_face_out_of_bound: 'Perfect yêu cầu ảnh thấy trọn khuôn mặt; khuôn mặt trong ảnh đang quá lớn hoặc bị cắt ngoài khung.',
  error_pose: 'Perfect không xác định được tư thế khuôn mặt phù hợp.',
  error_face_parsing: 'Perfect không phân vùng được khuôn mặt.',
  invalid_parameter: 'Perfect từ chối tham số tác vụ.',
  error_inference: 'Pipeline phân tích của Perfect gặp lỗi.'
});
let generation = 0, active = null, renderedC3 = null, submitting = false, pendingRequest = null;
const text = (id, value) => { $(id).textContent = value; };
const message = code => reasons[code] || `Trạng thái kỹ thuật: ${code || 'không xác định'}`;
function reset(){
  generation++; active = null; renderedC3 = null; pendingRequest = null;
  for(const id of ['c3-meta','skin-meta','detections','metrics','counts','provenance']) $(id).replaceChildren();
  text('c3-status','Chưa có job'); text('skin-status','Chưa có job');
  const c=$('canvas'); c.getContext('2d').clearRect(0,0,c.width,c.height); c.removeAttribute('width');
  text('notice','Lựa chọn đã đổi. Kết quả job trước không được gán cho ảnh/seed mới; task đã gửi không bị hủy.');
}
for(const id of ['image','seed','cloud','consent']) $(id).addEventListener('change',reset);
function element(tag, value){const e=document.createElement(tag);if(value!==undefined)e.textContent=value;return e;}
function renderC3(branch, token){
  text('c3-status',states[branch.status] || branch.status);
  if(branch.status==='error'){text('c3-meta',message(branch.error));return;}
  if(branch.status!=='success' || renderedC3===active) return;
  renderedC3=active; const r=branch.result;
  text('c3-meta',`Bản nghiên cứu · seed ${r.seed} · ${r.model} · ${(branch.elapsed_ms/1000).toFixed(2)} s · ${r.predictions.length} box`);
  text('counts',r.predictions.length ? 'Nhãn, nguồn, score và tọa độ từng box ở bảng dưới.' : 'Không có box vượt ngưỡng T1. Điều này không khẳng định không có tổn thương.');
  text('provenance',JSON.stringify({model_sha256:r.model_sha256,bundle_sha256:r.bundle_sha256,threshold_profile:r.threshold_profile,thresholds:r.thresholds,threshold_fit_images:r.threshold_fit_images,threshold_held_images:r.threshold_held_images,selector:r.selector,timing:r.timing,warnings:r.warnings},null,2));
  const rows=r.predictions.map(p=>{const tr=element('tr');for(const v of [labels[p.class_id] || p.label,p.source,Number(p.score).toFixed(4),p.bbox_xyxy.map(x=>Number(x).toFixed(1)).join(', ')])tr.append(element('td',v));return tr;});
  $('detections').replaceChildren(...rows);
  const image=new Image(); image.onload=()=>{
    if(token!==generation)return;
    const c=$('canvas'), ctx=c.getContext('2d'); c.width=image.naturalWidth;c.height=image.naturalHeight;ctx.drawImage(image,0,0);
    const sx=c.width/r.image_size[0],sy=c.height/r.image_size[1];ctx.lineWidth=Math.max(1.5,c.width/700);ctx.font=`${Math.max(11,c.width/75)}px system-ui`;
    for(const p of r.predictions){const [x1,y1,x2,y2]=p.bbox_xyxy;ctx.strokeStyle=p.source==='B0'?'#d87b21':'#00d7c4';ctx.fillStyle=ctx.strokeStyle;ctx.strokeRect(x1*sx,y1*sy,(x2-x1)*sx,(y2-y1)*sy);ctx.fillText(`${labels[p.class_id]} ${p.score.toFixed(2)}`,x1*sx,Math.max(14,y1*sy-4));}
  };image.src=r.preview;
}
function renderSkin(branch){
  text('skin-status',states[branch.status] || branch.status);
  if(branch.status==='skipped'){text('skin-meta',message(branch.reason));return;}
  if(branch.status==='error'){text('skin-meta',message(branch.error)+(branch.provider_code?' '+message(branch.provider_code):''));return;}
  if(branch.status!=='success')return;
  const r=branch.result;
  text('skin-meta',`Bản nghiên cứu · Perfect Corp · ${r.mode} · ${(branch.elapsed_ms/1000).toFixed(2)} s · units thực tế: ${r.units_actual ?? 'chưa xác minh'} · dự trù ${r.units_reserved}`);
  $('metrics').replaceChildren(...r.metrics.map(m=>{
    const e=element('div');e.className='metric';e.append(element('h3',m.display_name));
    e.append(element('strong',m.value==null?'Chưa có dữ liệu':`${m.value.toFixed(2)} / ${m.scale?.[1] ?? '?'}`));
    e.append(element('p',m.score_direction==='higher_is_better'?'raw_score · điểm cao hơn được nhà cung cấp diễn giải là tốt hơn.':'Chưa xác minh chiều diễn giải điểm.'));
    if(m.mask && m.mask.startsWith('data:image/png;base64,')){const im=element('img');im.src=m.mask;im.alt=`Mask ${m.display_name} · hiển thị riêng`;e.append(im);e.append(element('small','Mask riêng · hệ tọa độ chưa xác minh.'));}
    return e;
  }));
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
      const note=skipped?`Perfect chưa chạy: ${message(j.skin_api.reason)}`:j.status==='partial'?'Một nhánh lỗi; kết quả nhánh thành công vẫn được giữ.':'';
      text('notice',`Bản nghiên cứu · Job ${viewStatus} · ${id}. C3: ${states[j.c3.status]||j.c3.status} · Perfect: ${states[j.skin_api.status]||j.skin_api.status}. ${note}`);
      if(['success','partial','error'].includes(j.status))return;
    }catch(e){if(token===generation)text('notice',`Không lấy được trạng thái: ${e.message}. Chỉ đang đọc job; không tạo lại task.`);return;}
    await new Promise(resolve=>setTimeout(resolve,900));
  }
}
$('submit').addEventListener('click',async()=>{
  if(submitting)return;
  const file=$('image').files[0];if(!file){text('notice','Hãy chọn ảnh.');return;}
  if(file.size>15*1024*1024){text('notice','Ảnh vượt 15 MiB.');return;}
  if($('cloud').checked && !$('consent').checked){text('notice','Cần đồng ý gửi ảnh trước khi bật phân tích cloud. Bạn vẫn có thể tắt cloud để dùng C3.');return;}
  // A transport-ambiguous POST can be manually retried using the SAME id.
  // Completed jobs are deliberately a new submission with an explicit warning.
  const requestId=pendingRequest || crypto.randomUUID();pendingRequest=requestId;
  const token=++generation;renderedC3=null;active=null;
  for(const id of ['detections','metrics','provenance','counts'])$(id).replaceChildren();
  const canvas=$('canvas');canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);canvas.removeAttribute('width');
  text('c3-status','Đang gửi');text('skin-status','Đang gửi');text('c3-meta','');text('skin-meta','');
  const data=new FormData();data.append('image',file);data.append('seed',$('seed').value);data.append('mode',$('cloud').checked?'hybrid':'local');data.append('provider_consent',$('consent').checked?'true':'false');data.append('request_id',requestId);
  submitting=true;$('submit').disabled=true;
  try{
    const response=await fetch('/api/skin/jobs',{method:'POST',body:data});const j=await response.json();
    if(token!==generation)return;
    if(!response.ok){pendingRequest=null;throw new Error(message(j.error));}
    active=j.id;pendingRequest=null;sessionStorage.setItem('c3-perfect-last-job',j.id);await poll(j.id,token);
  }catch(e){if(token===generation)text('notice',`${e.message}. Nếu POST mất kết nối, bấm lại giữ request ID để tránh tạo task trùng trong phiên server.`);}
  finally{submitting=false;$('submit').disabled=false;}
});
async function initialize(){
  try{const h=await (await fetch('/health')).json();text('health',`Gateway sẵn sàng · C3 ${h.c3_reachable?'đã kết nối':'chưa kết nối'} · Perfect ${h.provider_configured?'đã cấu hình (cần quyền gửi từng ảnh)':'chưa cấu hình / live pending'}`);}catch{text('health','Gateway không phản hồi.');}
  const linked=new URLSearchParams(location.search).get('job');
  const old=linked && /^[a-f0-9]{32}$/.test(linked) ? linked : sessionStorage.getItem('c3-perfect-last-job');
  if(old){active=old;text('notice','Khôi phục trạng thái job trước bằng GET; không gửi lại ảnh hay tạo task.');poll(old,generation);}
}
initialize();
