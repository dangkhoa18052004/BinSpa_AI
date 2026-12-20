"""UTF-8 narrative closure based on the already fixed D3 results."""
from .common import *
def main():
 action='Giữ B0, dừng mở rộng crop; điều tra đúng6 nodule M có box match đúng lớp/IoU≥0,5 ở floor nhưng score<0,10, đối chiếu exposure và positive assignment của D2/M, không đổi threshold hoặc mở thêm tỉ lệ training.'
 p=RD/'decision.json';d=read_json(p);d['next_action']=action;write_json(p,d)
 p=RD/'FINAL_REPORT.md';text=p.read_text(encoding='utf8')
 text=text.replace('Phân biệt inference và học phối hợp bằng cùng weights/canvas;', 'Giữ weights và đổi view lấy thêm một số tiny nhưng làm precision/FP xấu đi; học phối hợp1:1 không giữ được các nhóm bảo vệ hoặc tăng thêm tiny so cùng policy. Chưa có cơ sở chọn pilot crop từ D3;')
 lines=text.splitlines();lines=[('Bước tiếp theo: '+action) if line.startswith('Bước tiếp theo: ') else line for line in lines]
 text='\n'.join(lines)+'\n\nBằng chứng chọn bước tiếp: M A+B mất8 nodule so A1000 A+B;6 trường hợp vẫn có match đúng ở floor nhưng score thấp hơn0,10 (M_nodule_score_evidence.json). Đây là vấn đề score quan sát được, chưa chứng minh nguyên nhân duy nhất là ngữ cảnh hay thiếu supervision. Không hạ threshold để cứu gate.\n'
 text+='\nSự cố thực thi: đã resume M từ checkpoint300 để tối ưu riêng việc parse prediction GPU→CPU. Bbox/score/class khớp chính xác trong kiểm thử500 dòng; không đổi native forward/loss/optimizer/schedule/protocol. Không có update chưa checkpoint phải học lại; ledger cũ giữ nguyên. Native loss_items M gồm box/cls/l1 của one-to-one như package local, trong khi total loss là E2E weighted sum; không cộng component để suy ra total.\n'
 p.write_text(text,encoding='utf8')
 (RD/'NEXT_ACTION.md').write_text('# Một bước tiếp theo\n\n'+action+'\n\nBằng chứng:6/8 nodule bị mất vẫn có box đúng dưới0,10; xem M_nodule_score_evidence.json, nodule_audit.csv, exposure_audit.csv và loss_trace. Mục tiêu bước sau là phân tách vấn đề score/ranking với positive supervision bằng các artifact đã khóa; chưa quy nguyên nhân cho BN, context hoặc capacity khi chưa có đối chứng.\n\nD3 không đạt gate mở pilot crop, nên chưa đề xuất training toàn train, đổi model/loss/ratio, thêm dữ liệu hoặc thay serving.\n',encoding='utf8')
 h=read_json(RD/'handoff.json');h['final_report_sha256']=sha(p);write_json(RD/'handoff.json',h)
 assert '\ufffd' not in text and '?' not in action
 print('UTF8 NOTES FINALIZED',flush=True)
if __name__=='__main__':main()
