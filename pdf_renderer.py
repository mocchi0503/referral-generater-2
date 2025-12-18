# template_gen.py
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont

W, H = A4  # 595 x 842 pt

# 日本語フォント（OS依存しにくいCID）
pdfmetrics.registerFont(UnicodeCIDFont("HeiseiKakuGo-W5"))
FONT = "HeiseiKakuGo-W5"

def draw_wrapped_text(c, text, x, y_top, box_w, box_h, font_name=FONT, font_size=10, leading=None):
    """
    (x, y_top) を左上として、幅box_w、高さbox_hの枠内に上からテキストを折り返し描画。
    収まりきらない分は切り捨て（実運用は次ページ/別紙に回す）。
    """
    if leading is None:
        leading = font_size * 1.35

    c.setFont(font_name, font_size)
    lines = []
    for para in (text or "").split("\n"):
        para = para.strip()
        if not para:
            lines.append("")
            continue

        # 1行を幅に収まるように日本語前提で1文字ずつ貪欲分割
        buf = ""
        for ch in para:
            test = buf + ch
            if pdfmetrics.stringWidth(test, font_name, font_size) <= box_w:
                buf = test
            else:
                lines.append(buf)
                buf = ch
        if buf:
            lines.append(buf)

    max_lines = int(box_h // leading)
    y = y_top - leading
    for i, line in enumerate(lines[:max_lines]):
        c.drawString(x, y, line)
        y -= leading

def draw_box(c, x, y, w, h, label=None, label_font_size=10):
    """(x,y)左下の矩形 + 任意で左上にラベル"""
    c.rect(x, y, w, h, stroke=1, fill=0)
    if label:
        c.setFont(FONT, label_font_size)
        c.drawString(x + 6, y + h - 14, label)
def wrap_text_lines(text, box_w, font_name=FONT, font_size=10):
    """
    テキストを指定幅で折り返した結果の「行リスト」を返す
    """
    lines = []
    for para in (text or "").split("\n"):
        para = para.strip()
        if not para:
            lines.append("")
            continue

        buf = ""
        for ch in para:
            test = buf + ch
            if pdfmetrics.stringWidth(test, font_name, font_size) <= box_w:
                buf = test
            else:
                lines.append(buf)
                buf = ch
        if buf:
            lines.append(buf)
    return lines


def calc_box_height(text, box_w, font_size=10, leading=None, padding=34):
    """
    テキスト量から必要な box 高さを計算
    """
    if leading is None:
        leading = font_size * 1.35

    lines = wrap_text_lines(text, box_w, FONT, font_size)
    text_h = len(lines) * leading
    return text_h + padding
    
def render_referral_pdf(
    out_path: str,
    data: dict,
):
    """
    data 例:
    {
      "to": {"hospital":"○○病院","dept":"呼吸器内科","doctor":"○○先生"},
      "sender": {"hospital":"△△クリニック","addr":"東京都...","tel":"03-...","doctor":"宮本 直 先生"},
      "date":"2025年12月17日",
      "patient":{"name":"山田 太郎","sex":"男","dob":"1980年1月1日","age":"45","addr":"群馬県...","tel_home":"", "tel_mobile":"", "job":"会社員"},
      "body":{"dx":"気管支喘息","purpose":"喘息コントロール目的に...","pmh_fh":"アレルギー性鼻炎...","course":"10年前より...","rx":"吸入ステロイド...","remarks":"別紙参照"}
    }
    """
    c = canvas.Canvas(out_path, pagesize=A4)
    c.setTitle("診療情報提供書")

    margin = 36  # 0.5 inch
    x0 = margin
    x1 = W - margin
    y_top = H - margin

    # ---- タイトル ----
    c.setFont(FONT, 18)
    c.drawCentredString(W / 2, y_top, "診療情報提供書")

    # ---- 宛先（紹介先） ----
    c.setFont(FONT, 12)
    to = data.get("to", {})
    to_line = f'{to.get("hospital","")}　{to.get("dept","")}　{to.get("doctor","")}'
    c.drawCentredString(W / 2, y_top - 28, to_line)

    # ---- 日付（右） ----
    c.setFont(FONT, 11)
    c.drawRightString(x1, y_top - 52, data.get("date", ""))

    # ---- 紹介元ブロック（右上）＋押印欄 ----
    # ここがあなたの追加したい部分：固定で枠を作る
    sender = data.get("sender", {})
    box_w = 250
    box_h = 86
    box_x = x1 - box_w
    box_y = y_top - 52 - box_h - 6  # 日付の下

    draw_box(c, box_x, box_y, box_w, box_h)
    c.setFont(FONT, 9.5)
    c.drawString(box_x + 8, box_y + box_h - 16, f'紹介元：{sender.get("hospital","")}')
    c.drawString(box_x + 8, box_y + box_h - 32, f'住所：{sender.get("addr","")}')
    c.drawString(box_x + 8, box_y + box_h - 48, f'TEL：{sender.get("tel","")}')
    c.drawString(box_x + 8, box_y + box_h - 64, f'医師：{sender.get("doctor","")}')

    # 押印欄
    c.setFont(FONT, 10)
    c.drawString(box_x + box_w - 70, box_y + 10, "印")
    c.rect(box_x + box_w - 92, box_y + 6, 18, 18, stroke=1, fill=0)  # □

    # ---- メイン表の開始位置（紹介元ブロックの下から） ----
    table_top = box_y - 16
    table_x = x0
    table_w = x1 - x0

    # 1) 患者情報ブロック
    patient_h = 120
    patient_y = table_top - patient_h
    draw_box(c, table_x, patient_y, table_w, patient_h)

    p = data.get("patient", {})
    c.setFont(FONT, 10.5)
    # 左側
    left_x = table_x + 10
    top_y = patient_y + patient_h - 18
    c.drawString(left_x, top_y,       f'氏名：{p.get("name","")}')
    c.drawString(left_x, top_y - 18,  f'住所：{p.get("addr","")}')
    c.drawString(left_x, top_y - 36,  f'電話（自宅）：{p.get("tel_home","")}')
    c.drawString(left_x, top_y - 54,  f'電話（携帯）：{p.get("tel_mobile","")}')
    c.drawString(left_x, top_y - 72,  f'生年月日：{p.get("dob","")}　（{p.get("age","")}歳）')
    c.drawString(left_x, top_y - 90,  f'職業：{p.get("job","")}')

    # 右側（性別）
    c.drawString(table_x + table_w - 130, top_y, f'性別：{p.get("sex","")}')

    # 2) 本文各セクション（縦に積む）
    body = data.get("body", {})
    # セクション定義（label, key, height）
    sections = [
    ("傷病名", "dx", 40),
    ("紹介目的", "purpose", 60),
    ("既往歴及び家族歴", "pmh_fh", 60),
    ("症状経過及び検査結果・治療経過", "course", 80),
    ("現在の処方", "rx", 50),
    ("備考", "remarks", 50),]

    cur_top = patient_y - 14
       # ===== 本文セクション描画（改ページ対応） =====
    bottom_limit = margin  # A4下マージン

    cur_top = patient_y - 14

    MAX_SECTION_HEIGHT = 300  # 上限（任意）

    for label, key, min_h in sections:
        content = body.get(key, "")
        text_w = table_w - 20

        # ★ここが追加：必要高さを計算
        needed_h = calc_box_height(
            content,
            box_w=text_w,
            font_size=10,
            padding=34
        )

        h = max(min_h, min(needed_h, MAX_SECTION_HEIGHT))
        y = cur_top - h
    
        # 改ページ判定
        if y < bottom_limit:
            c.showPage()
            c.setFont(FONT, 12)
            cur_top = H - margin
            y = cur_top - h

        draw_box(c, table_x, y, table_w, h, label=label, label_font_size=10.5)

        draw_wrapped_text(
            c,
            content,
            table_x + 10,
            y + h - 26,
            text_w,
            h - 34,
            font_size=10
        )

        cur_top = y - 10

     
    c.save()

if __name__ == "__main__":
    dummy = {
        "to": {"hospital":"A総合病院", "dept":"呼吸器内科", "doctor":"呼吸 二郎 先生"},
        "sender": {"hospital":"Bクリニック", "addr":"群馬県前橋市…", "tel":"027-xxx-xxxx", "doctor":"宮本 直 先生"},
        "date":"2025年12月17日",
        "patient":{"name":"山田 太郎", "sex":"男", "dob":"1980年1月1日", "age":"45",
                   "addr":"群馬県前橋市…", "tel_home":"", "tel_mobile":"090-xxxx-xxxx", "job":"会社員"},
        "body":{
            "dx":"気管支喘息",
            "purpose":"喘息コントロールについてご高診・ご加療をお願い申し上げます。",
            "pmh_fh":"アレルギー性鼻炎。家族歴：特記なし。",
            "course":"10年前より喘息。最近夜間症状が増悪。SpO2 97%。胸部X線は明らかな浸潤影なし。…",
            "rx":"ブデソニド/ホルモテロール 吸入 1日2回、頓用SABA。",
            "remarks":"必要に応じて別紙・検査データを添付します。"
        }
    }
    render_referral_pdf("referral_output.pdf", dummy)
    print("Generated: referral_output.pdf")
