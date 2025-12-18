import os
from dotenv import load_dotenv
import re
import json
import sqlite3
from datetime import datetime

import chromadb

import streamlit as st
from openai import OpenAI
from pdf_renderer import render_referral_pdf
# ========= 設定 =========
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY が .env に設定されていません。")

client = OpenAI(api_key=OPENAI_API_KEY)

# ========= DB 初期化 =========
DB_PATH = "referrals.sqlite3"

def init_sqlite():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS referrals (
        id TEXT PRIMARY KEY,
        created_at TEXT,
        to_hospital TEXT,
        to_department TEXT,
        purpose TEXT,
        patient_demo TEXT,
        raw_emr TEXT,
        letter TEXT,
        summary_json TEXT
    )
    """)
    conn.commit()
    return conn

conn = init_sqlite()

# ========= VectorDB (Chroma) 初期化 =========
chroma_client = chromadb.PersistentClient(path="./chroma_store")
collection = chroma_client.get_or_create_collection(name="referrals")

def mask_phi(text: str) -> str:
    if not text:
        return ""
    t = text
    t = re.sub(r"\bID[:：]?\s*\d+\b", "ID: [MASKED]", t)
    t = re.sub(r"\b0\d{1,4}-\d{1,4}-\d{4}\b", "[TEL_MASKED]", t)
    t = re.sub(r"(東京都|北海道|大阪府|京都府|..県).{0,30}(市|区|町|村).{0,30}", "[ADDRESS_MASKED]", t)
    t = re.sub(r"(患者|氏名)[:：]\s*[^\s　]{2,10}", r"\1: [NAME_MASKED]", t)
    return t

def embed_text(text: str) -> list[float]:
    emb = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return emb.data[0].embedding

def summarize_for_index(emr_text: str, letter: str) -> dict:
    prompt = f"""
あなたは医療文書の情報抽出アシスタントです。
以下の紹介状/診療録から、検索に使うための短い構造化サマリをJSONで作ってください。
厳守：
- 不明は null か空配列
- 追加の推測はしない
- 個人名/ID/住所などは出さない（出ていても伏せる）
・入力された情報に「明示的に書かれていない事実・判断・経過」は一切追加しない
・推測、一般論、医学的に妥当と思われる補足も禁止

出力JSONのキー：
diagnoses: string[]
purpose_tags: string[]  # 例: 精査依頼/加療依頼/手術目的/転院/経過報告/コントロール相談
key_findings: string[] # 重要所見・検査・画像
meds: string[]
one_liner: string      # 1行で何の紹介か

[EMR]
{emr_text}

[LETTER]
{letter}
"""
    res = client.responses.create(
        model="gpt-5.2",
        input=[{"role":"user","content":[{"type":"input_text","text":prompt}]}],
        max_output_tokens=400,
    )
    txt = res.output[0].content[0].text.strip()
    try:
        return json.loads(txt)
    except Exception:
        return {"diagnoses": [], "purpose_tags": [], "key_findings": [], "meds": [], "one_liner": txt[:200]}

def save_referral(to_hospital, to_department, purpose, patient_demo, raw_emr, letter):
    rid = datetime.now().strftime("%Y%m%d%H%M%S%f")
    created_at = datetime.now().isoformat()

    masked_emr = mask_phi(raw_emr)
    masked_letter = mask_phi(letter)

    summary = summarize_for_index(masked_emr, masked_letter)
    summary_str = json.dumps(summary, ensure_ascii=False)

    index_text = f"""
紹介先:{to_hospital} 科:{to_department}
目的:{purpose}
一言:{summary.get('one_liner','')}
傷病名:{', '.join(summary.get('diagnoses',[]))}
タグ:{', '.join(summary.get('purpose_tags',[]))}
所見:{'; '.join(summary.get('key_findings',[]))}
投薬:{'; '.join(summary.get('meds',[]))}
""".strip()

    vec = embed_text(index_text)

    cur = conn.cursor()
    cur.execute("""
    INSERT INTO referrals (id, created_at, to_hospital, to_department, purpose, patient_demo, raw_emr, letter, summary_json)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (rid, created_at, to_hospital, to_department, purpose, patient_demo, masked_emr, masked_letter, summary_str))
    conn.commit()

    collection.add(
        ids=[rid],
        embeddings=[vec],
        documents=[index_text],
        metadatas=[{
            "to_hospital": to_hospital or "",
            "to_department": to_department or "",
        }]
    )
    return rid, summary

def search_examples(query: str, dept_filter: str, k: int):
    if not query.strip():
        return []
    vec = embed_text(query)
    where = None
    if dept_filter.strip():
        where = {"to_department": dept_filter.strip()}

    res = collection.query(
        query_embeddings=[vec],
        n_results=k,
        where=where
    )
    ids = res["ids"][0] if res and res.get("ids") else []
    if not ids:
        return []

    cur = conn.cursor()
    qmarks = ",".join(["?"] * len(ids))
    rows = cur.execute(f"""
        SELECT id, created_at, to_hospital, to_department, purpose, letter, summary_json
        FROM referrals
        WHERE id IN ({qmarks})
    """, ids).fetchall()

    row_map = {r[0]: r for r in rows}
    return [row_map[i] for i in ids if i in row_map]
    
st.set_page_config(page_title="紹介状ジェネレーター", layout="wide")
st.title("紹介状ジェネレーター（電子カルテ → 紹介状）")
st.sidebar.header("過去紹介状の検索（RAG）")
q_text = st.sidebar.text_area("検索クエリ（今回の要点を雑に）", height=120, placeholder="例：喘息 コントロール相談 ICS/LABA ...")
filter_dept = st.sidebar.text_input("診療科フィルタ（任意）", placeholder="呼吸器内科 など")
top_k = st.sidebar.slider("候補数", 1, 10, 5)

examples = []
if st.sidebar.button("検索する"):
    examples = search_examples(q_text, filter_dept, top_k)
    st.sidebar.success(f"{len(examples)}件ヒット")
st.write("電子カルテの内容 + 紹介先 + 紹介目的 を入れると、紹介状案を自動生成します。")


# ========= 入力フォーム =========
with st.form("referral_form"):
    st.subheader("紹介先情報")

    col1, col2 = st.columns(2)

    with col1:
        to_hospital = st.text_input("紹介先医療機関名", placeholder="A総合病院 など")
        to_department = st.text_input("紹介先 診療科", placeholder="呼吸器内科 など")
        to_doctor = st.text_input("紹介先 担当医師名", placeholder="呼吸 太郎 先生 など")

    with col2:
        st.caption("※任意入力。電子カルテに含まれていれば省略可。")
        patient_name = st.text_input("患者氏名（任意）", placeholder="患者 三郎 様 など")
        patient_demo = st.text_input("年齢・性別・ID等（任意）", placeholder="41歳 男 / ID: 123456 など")

    st.subheader("紹介目的")
    purpose = st.text_area(
        "紹介目的（自由記載）",
        height=80,
        placeholder="気管支喘息コントロール目的で専門的加療をお願いしたい など",
    )

    st.subheader("電子カルテ内容")
    emr_text = st.text_area(
        "電子カルテ（診療録・経過・検査結果・投薬など）をコピペしてください",
        height=300,
        placeholder="S: 4月下旬より喘鳴を伴う咳嗽あり……\nO: SpO2, 胸部聴診, 検査値, 画像所見……\nP: ICS/LABA開始……",
    )

    generate_btn = st.form_submit_button("紹介状を生成する")

if examples:
    st.subheader("検索で見つかった過去例（上位）")
    for (rid, created_at, th, td, purp, let, summ) in examples:
        with st.expander(f"{rid} | {created_at[:10]} | {td} | {purp[:30]}"):
            st.write(f"紹介先: {th} / 科: {td}")
            try:
                st.json(json.loads(summ))
            except Exception:
                st.write(summ)
            st.text_area("紹介状本文", let, height=200)

# ========= LLM 呼び出し =========
if generate_btn:
    if not emr_text.strip():
        st.error("電子カルテのテキストが空です。何かしら貼り付けてください。")
        st.stop()

    with st.spinner("LLMで紹介状を作成中…"):

        # プロンプト組み立て
        prompt = f"""
以下の情報から、日本の標準的な「紹介状（診療情報提供書）」を作成してください。

# 役割
あなたは日本の臨床医です。紹介元主治医として、他院宛ての診療情報提供書を書きます。

# 厳守事項
- 文章は**医療機関間で使うフォーマルな日本語**にする。
- 事実は、電子カルテと入力された情報から分かる範囲**だけ**を書くこと。
  - 想像で新しい疾患名・検査値・薬剤・既往歴などを作らない。
  - 分からない項目は「不明」または空欄「　　　　　」としてよい。
- 個人名や医療機関名は、入力にあるものだけ使う。無い場合は書かない。
- 病状経過は、紹介に必要な部分だけを**簡潔に要約**する。
- 1つの連続した紹介状テキストとして出力し、余計な説明文やJSONは出さない。
・入力された情報に「明示的に書かれていない事実・判断・経過」は一切追加しない
・推測、一般論、医学的に妥当と思われる補足も禁止

# 体裁（おおよそでよい）
- 冒頭に「紹介状（診療情報提供書）」と記載
- 以下の項目を可能な範囲で含めること：
  - 紹介先医療機関名
  - 担当診療科
  - 担当医師
  - 日付（「　　　　　年　　月　　日」と空欄でもよい）
  - 紹介元医療機関名（分かれば）
  - 患者情報（氏名、年齢、性別、生年月日など分かる範囲）
  - 傷病名
  - 紹介目的
  - 既往歴・家族歴
  - 病状経過
  - 検査所見・画像所見
  - 投薬内容
  - 今後の方針・依頼事項
  - 結びの挨拶

# 入力情報

[紹介先情報]
紹介先医療機関名: {to_hospital}
紹介先診療科: {to_department}
紹介先担当医: {to_doctor}

[患者情報（任意入力）]
患者氏名: {patient_name}
その他: {patient_demo}

[紹介目的]
{purpose}

[電子カルテ内容]
{emr_text}
"""

        try:
            response = client.responses.create(
                model="gpt-5.2",
                input=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": prompt,
                            }
                        ],
                    }
                ],
                max_output_tokens=2500,
            )

            letter = response.output[0].content[0].text.strip()
            st.session_state["latest_letter"] = letter
        except Exception as e:
            st.error(f"LLM呼び出しでエラーが発生しました: {e}")
            st.stop()

def generate_pdf_body_json(emr_text, purpose):
    prompt = f"""
以下の情報から、診療情報提供書PDFに差し込む本文をJSONで作成してください。

# 厳守
- JSONのみ出力
- 推測禁止。不明は空文字
- 簡潔・箇条書き可

# 出力スキーマ
{{
  "dx": "",
  "purpose": "",
  "pmh_fh": "",
  "course": "",
  "rx": "",
  "remarks": ""
}}

[紹介目的]
{purpose}

[電子カルテ]
{emr_text}
"""
    res = client.responses.create(
        model="gpt-5.2",
        input=[{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
      
        max_output_tokens=2500,
    )
    raw = res.output[0].content[0].text.strip()
    return json.loads(raw)

if "latest_letter" in st.session_state:
    st.subheader("生成された紹介状")
    st.text_area(
        "紹介状テキスト",
        st.session_state["latest_letter"],
        height=400
    )
if "latest_letter" in st.session_state:
    if st.button("この内容をPDF書式で出力"):
        with st.spinner("PDF用に構造化中…"):
            body_json = generate_pdf_body_json(emr_text, purpose)

        pdf_data = {
            "to": {
                "hospital": to_hospital,
                "dept": to_department,
                "doctor": to_doctor
            },
            "sender": {
                "hospital": "本島総合病院",
                "addr": "〒373-0033 群馬県太田市西本町３−８",
                "tel": "0276-22-7131",
                "doctor": "宮 芳紀"
            },
            "date": datetime.now().strftime("%Y年%m月%d日"),
            "patient": {
                "name": patient_name,
                "sex": "",
                "dob": "",
                "age": "",
                "addr": "",
                "tel_home": "",
                "tel_mobile": "",
                "job": ""
            },
            "body": body_json
        }

        out_path = "referral_structured.pdf"
        render_referral_pdf(out_path, pdf_data)

        with open(out_path, "rb") as f:
            st.download_button(
                "PDFをダウンロード",
                f,
                file_name="診療情報提供書.pdf",
                mime="application/pdf"
            )
if "latest_letter" in st.session_state:
    if st.button("この紹介状をDBに保存"):
        rid, summary = save_referral(
            to_hospital,
            to_department,
            purpose,
            patient_demo,
            emr_text,
            st.session_state["latest_letter"],
        )
        st.success(f"保存しました: {rid}")
        st.json(summary)
