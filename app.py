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

import os
import psycopg2

def init_db():
    DATABASE_URL = os.getenv("DATABASE_URL")
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL が設定されていません（Streamlit Secrets を確認）")

    conn = psycopg2.connect(DATABASE_URL)
    conn.autocommit = True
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

    cur.execute("""
    CREATE TABLE IF NOT EXISTS users (
        user_id TEXT PRIMARY KEY,
        password_hash TEXT NOT NULL,
        salt TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS sender_templates (
        id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        user_id TEXT NOT NULL,
        name TEXT NOT NULL,
        hospital TEXT NOT NULL,
        addr TEXT NOT NULL,
        tel TEXT NOT NULL,
        doctor TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS referral_targets (
        id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        user_id TEXT NOT NULL,
        name TEXT NOT NULL,
        hospital TEXT NOT NULL,
        department TEXT NOT NULL,
        doctor TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS purpose_templates (
        id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        user_id TEXT NOT NULL,
        title TEXT NOT NULL,
        body TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """)

    # 初期テンプレ投入（空のときだけ）
    cur.execute("SELECT COUNT(*) FROM purpose_templates WHERE user_id = %s", ("default",))
    count = cur.fetchone()[0]
    if count == 0:
        defaults = [
            ("精査依頼", "精査加療目的にご高診をお願いいたします。"),
            ("加療依頼", "加療目的にご高診をお願いいたします。"),
            ("治療方針相談", "今後の治療方針につきご意見を賜りたくご紹介いたします。"),
            ("手術目的", "手術適応の検討および手術加療目的にご高診をお願いいたします。"),
            ("転院依頼", "継続加療のため転院をご検討いただきたくご紹介いたします。"),
            ("経過報告", "治療経過のご報告を申し上げます。"),
            ("コントロール不良相談", "病状コントロール不良のため専門的評価・調整をご相談いたします。"),
            ("検査依頼", "検査（必要な検査）目的にご依頼申し上げます。"),
            ("セカンドオピニオン", "セカンドオピニオン目的にご高診をお願いいたします。"),
            ("地域連携・継続フォロー", "地域連携の一環として、継続フォローをご検討いただきたくご紹介いたします。"),
        ]
        cur.executemany("""
            INSERT INTO purpose_templates (user_id, title, body, created_at)
            VALUES (%s, %s, %s, %s)
        """, [("default", t, b, datetime.now().isoformat()) for (t, b) in defaults])

    conn.commit()
    return conn

conn = init_db()


if conn is None:
    raise RuntimeError("init_sqlite() が None を返しています。return conn のインデントを確認。")



# ========= VectorDB (Chroma) 初期化 =========
chroma_client = chromadb.PersistentClient(path="./chroma_store")
collection = chroma_client.get_or_create_collection(name="referrals")

def extract_patient_info_from_emr(emr_text: str) -> dict:
    """
    電カルコピペから '確実に抜ける' 患者情報だけをregexで抽出。
    見つからないものは "" で返す（推測しない）。
    """
    if not emr_text:
        return {
            "name": "", "sex": "", "age": "", "dob": "",
            "patient_id": "", "addr": "", "tel_home": "", "tel_mobile": ""
        }

    t = emr_text

    def pick(pattern, group=1, flags=0):
        m = re.search(pattern, t, flags)
        return m.group(group).strip() if m else ""

    # 氏名（「氏名: 山田 太郎」「患者: 山田太郎」など）
    raw_name = pick(r"(?:氏名|患者)[:：]\s*([^\n\r]{2,30})")
    name = raw_name.strip(" 　")

    # 年齢（「年齢: 54歳」「54歳」形式。誤爆防止にラベル優先）
    # 年齢：まず「年齢: 78歳」系
    age = pick(r"(?:年齢|Age)[:：]?\s*([0-9]{1,3})\s*歳?")
    age_text = age

    # 次に「70代後半」系（年齢ラベルの後ろを優先）
    if not age_text:
        age_text = pick(r"(?:年齢|Age)[:：]?\s*([0-9]{1,3}\s*歳|[0-9]{2}代(?:前半|後半)?)")
        
    # 性別（男/女/男性/女性/M/F）
    sex = pick(r"(?:性別|Sex)[:：]?\s*(男|女|男性|女性|M|F)")
    if sex in ("男性", "M"):
        sex = "男"
    elif sex in ("女性", "F"):
        sex = "女"

    # 生年月日（YYYY/MM/DD or YYYY-MM-DD）
    dob = pick(r"(?:生年月日|DOB)[:：]?\s*([0-9]{4}[\/\-\.][0-9]{1,2}[\/\-\.][0-9]{1,2})")

    # 患者ID
    patient_id = pick(
    r"^(?:患者ID|ID)\s*[:：]\s*([0-9A-Za-z\-]+)\s*$",
    flags=re.M
    )

    # 住所（かなり揺れるので雑に。嫌なら外してOK）
    addr = pick(r"(?:住所|現住所)[:：]\s*([^\n\r]{5,60})")

    # 電話（携帯/固定っぽいラベルがあればそれ優先）
    tel_mobile = pick(r"(?:携帯|携帯電話|Mobile)[:：]?\s*(0\d{1,4}[-(]?\d{1,4}[-)]?\d{3,4})")
    tel_home   = pick(r"(?:自宅|TEL|Tel|電話)[:：]?\s*(0\d{1,4}[-(]?\d{1,4}[-)]?\d{3,4})")

    # 同じ番号を両方に入れない
    if tel_mobile and tel_home and tel_mobile == tel_home:
        tel_home = ""

    return {
        "name": name,
        "sex": sex,
        "age": age_text,
        "dob": dob,
        "patient_id": patient_id,
        "addr": addr,
        "tel_home": tel_home,
        "tel_mobile": tel_mobile
    }

def ensure_user_id_columns(conn):
    if conn is None:
        raise RuntimeError("ensure_user_id_columns: conn is None（init_sqliteが失敗/return connが無い/呼び順が逆）")

    cur = conn.cursor()

    # purpose_templates
    cols = [r[1] for r in cur.execute("PRAGMA table_info(purpose_templates)").fetchall()]
    if "user_id" not in cols:
        cur.execute("ALTER TABLE purpose_templates ADD COLUMN user_id TEXT NOT NULL DEFAULT 'default'")

    # referral_targets
    cols = [r[1] for r in cur.execute("PRAGMA table_info(referral_targets)").fetchall()]
    if "user_id" not in cols:
        cur.execute("ALTER TABLE referral_targets ADD COLUMN user_id TEXT NOT NULL DEFAULT 'default'")

    # sender_templates
    cols = [r[1] for r in cur.execute("PRAGMA table_info(sender_templates)").fetchall()]
    if "user_id" not in cols:
        cur.execute("ALTER TABLE sender_templates ADD COLUMN user_id TEXT NOT NULL DEFAULT 'default'")

    conn.commit()


# ensure_user_id_columns(conn)


from typing import Optional

def section_header(title: str, note: Optional[str] = None):
    st.markdown(f"## {title}")
    if note:
        st.markdown(
            f"<div style='color:#666; font-size:0.85rem; margin-top:-8px; margin-bottom:8px;'>{note}</div>",
            unsafe_allow_html=True,
        )


def build_patient_demo_str(info: dict) -> str:
    parts = []
    age = info.get("age", "")
    sex = info.get("sex", "")
    if age:
        parts.append(age)  # "78歳"や"70代後半"想定
    if sex:
        parts.append(sex)
    if info.get("patient_id"):
        parts.append(f'ID: {info["patient_id"]}')
    if info.get("dob"):
        parts.append(f'生年月日: {info["dob"]}')
    return " / ".join(parts)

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

def save_referral(user_id: str, to_hospital, to_department, purpose, patient_demo, raw_emr, letter):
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
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """, (rid, created_at, to_hospital, to_department, purpose, patient_demo, masked_emr, masked_letter, summary_str))
    conn.commit()

    # ★ここが追加：user_id を Chroma metadata に入れる
    collection.add(
        ids=[rid],
        embeddings=[vec],
        documents=[index_text],
        metadatas=[{
            "user_id": (user_id or "").strip(),
            "to_hospital": to_hospital or "",
            "to_department": to_department or "",
        }]
    )
    return rid, summary

# ========= Templates / Master lists (user-scoped) =========

import base64, hashlib, hmac

def _hash_password(password: str, salt_b64: str) -> str:
    salt = base64.b64decode(salt_b64.encode("utf-8"))
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return base64.b64encode(dk).decode("utf-8")

def copy_default_purpose_templates(new_user_id: str):
    cur = conn.cursor()
    cur.execute("""
        SELECT title, body
        FROM purpose_templates
        WHERE user_id = 'default'
        ORDER BY id
    """)
    rows = cur.fetchall()

    if not rows:
        return

    cur.executemany("""
        INSERT INTO purpose_templates (user_id, title, body, created_at)
        VALUES (%s, %s, %s, %s)
    """, [
        (new_user_id, title, body, datetime.now().isoformat())
        for (title, body) in rows
    ])
    conn.commit()

def create_user(user_id: str, password: str) -> None:
    user_id = (user_id or "").strip()
    if not user_id or not password:
        raise ValueError("user_id/password required")

    salt = os.urandom(16)
    salt_b64 = base64.b64encode(salt).decode("utf-8")
    pw_hash = _hash_password(password, salt_b64)

    cur = conn.cursor()
    cur.execute("""
        INSERT INTO users (user_id, password_hash, salt, created_at)
        VALUES (%s, %s, %s, %s)
    """, (user_id, pw_hash, salt_b64, datetime.now().isoformat()))
    conn.commit()

    # 新規ユーザーに default テンプレをコピー
    copy_default_purpose_templates(user_id)

def list_targets(user_id: str):
    cur = conn.cursor()
    cur.execute("""
        SELECT id, name, hospital, department, doctor
        FROM referral_targets
        WHERE user_id = %s
        ORDER BY id DESC
    """, (user_id,))
    return cur.fetchall()

def add_target(user_id: str, name, hospital, department, doctor):
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO referral_targets (user_id, name, hospital, department, doctor, created_at)
        VALUES (%s, %s, %s, %s, %s, %s)
    """, (user_id, name.strip(), hospital.strip(), department.strip(), doctor.strip(), datetime.now().isoformat()))
    conn.commit()

def delete_target(user_id: str, target_id: int):
    cur = conn.cursor()
    cur.execute("""
        DELETE FROM referral_targets
        WHERE id = %s AND user_id = %s
    """, (target_id, user_id))
    conn.commit()

def list_distinct_hospitals(user_id: str):
    cur = conn.cursor()
    cur.execute("""
        SELECT DISTINCT hospital
        FROM referral_targets
        WHERE user_id = %s
          AND hospital IS NOT NULL AND hospital <> ''
        ORDER BY hospital
    """, (user_id,))
    rows = cur.fetchall()
    return [r[0] for r in rows]

def list_distinct_departments(user_id: str, hospital: str):
    cur = conn.cursor()
    cur.execute("""
        SELECT DISTINCT department
        FROM referral_targets
        WHERE user_id = %s
          AND hospital = %s
          AND department IS NOT NULL AND department <> ''
        ORDER BY department
    """, (user_id, hospital))
    rows = cur.fetchall()
    return [r[0] for r in rows]

def list_distinct_doctors(user_id: str, hospital: str, department: str):
    cur = conn.cursor()
    cur.execute("""
        SELECT DISTINCT doctor
        FROM referral_targets
        WHERE user_id = %s
          AND hospital = %s
          AND department = %s
          AND doctor IS NOT NULL AND doctor <> ''
        ORDER BY doctor
    """, (user_id, hospital, department))
    rows = cur.fetchall()
    return [r[0] for r in rows]

def list_purpose_templates(user_id: str):
    cur = conn.cursor()
    cur.execute("""
        SELECT id, title, body
        FROM purpose_templates
        WHERE user_id = %s
        ORDER BY id ASC
    """, (user_id,))
    return cur.fetchall()

def get_purpose_template_by_id(user_id: str, tid: int):
    cur = conn.cursor()
    cur.execute("""
        SELECT id, title, body
        FROM purpose_templates
        WHERE id = %s AND user_id = %s
    """, (tid, user_id))
    return cur.fetchone()

def add_purpose_template(user_id: str, title: str, body: str):
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO purpose_templates (user_id, title, body, created_at)
        VALUES (%s, %s, %s, %s)
    """, (user_id, title.strip(), body.strip(), datetime.now().isoformat()))
    conn.commit()

def delete_purpose_template(user_id: str, template_id: int):
    cur = conn.cursor()
    cur.execute("""
        DELETE FROM purpose_templates
        WHERE id = %s AND user_id = %s
    """, (template_id, user_id))
    conn.commit()

def list_sender_templates(user_id: str):
    cur = conn.cursor()
    cur.execute("""
        SELECT id, name, hospital, addr, tel, doctor
        FROM sender_templates
        WHERE user_id = %s
        ORDER BY id DESC
    """, (user_id,))
    return cur.fetchall()

def get_sender_template_by_id(user_id: str, tid: int):
    cur = conn.cursor()
    cur.execute("""
        SELECT id, name, hospital, addr, tel, doctor
        FROM sender_templates
        WHERE id = %s AND user_id = %s
    """, (tid, user_id))
    return cur.fetchone()

def add_sender_template(user_id: str, name, hospital, addr, tel, doctor):
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO sender_templates (user_id, name, hospital, addr, tel, doctor, created_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
    """, (user_id, name.strip(), hospital.strip(), addr.strip(), tel.strip(), doctor.strip(), datetime.now().isoformat()))
    conn.commit()

def delete_sender_template(user_id: str, template_id: int):
    cur = conn.cursor()
    cur.execute("""
        DELETE FROM sender_templates
        WHERE id = %s AND user_id = %s
    """, (template_id, user_id))
    conn.commit()


def verify_user(user_id: str, password: str) -> bool:
    cur = conn.cursor()
    cur.execute("""
        SELECT password_hash, salt
        FROM users
        WHERE user_id = %s
    """, (user_id.strip(),))
    row = cur.fetchone()
    if not row:
        return False
    stored_hash, salt_b64 = row
    calc = _hash_password(password, salt_b64)
    return hmac.compare_digest(stored_hash, calc)


def search_examples(user_id: str, query: str, dept_filter: str, k: int):
    if not query.strip():
        return []
    vec = embed_text(query)

    # ★重要：user_id で必ず分離（他ユーザー混入を防ぐ）
    where = {"user_id": (user_id or "").strip()}
    if dept_filter.strip():
        where["to_department"] = dept_filter.strip()

    res = collection.query(query_embeddings=[vec], n_results=k, where=where)
    ids = res["ids"][0] if res and res.get("ids") else []
    if not ids:
        return []

    cur = conn.cursor()
    qmarks = ",".join(["%s"] * len(ids))
    cur.execute(f"""
        SELECT id, created_at, to_hospital, to_department, purpose, letter, summary_json
        FROM referrals
        WHERE id IN ({qmarks})
    """, tuple(ids))
    rows = cur.fetchall()

    row_map = {r[0]: r for r in rows}
    return [row_map[i] for i in ids if i in row_map]
    
st.set_page_config(page_title="紹介状ジェネレーター", layout="wide")
st.session_state.setdefault("auth_user", None)

import sqlite3

st.session_state.setdefault("auth_user", None)

def require_login():
    if st.session_state["auth_user"]:
        return st.session_state["auth_user"]

    st.title("ログイン / 新規登録")

    tab_login, tab_signup = st.tabs(["ログイン", "新規登録"])

    with tab_login:
        with st.form("login_form"):
            uid = st.text_input("ユーザーID")
            pw  = st.text_input("パスワード", type="password")
            ok  = st.form_submit_button("ログイン")

        if ok:
            if verify_user(uid, pw):
                st.session_state["auth_user"] = uid.strip()
                st.success("ログインしました")
                st.rerun()
            else:
                st.error("IDまたはパスワードが違います")

    with tab_signup:
        with st.form("signup_form"):
            uid = st.text_input("ユーザーID（半角英数推奨）", key="signup_uid")
            pw1 = st.text_input("パスワード", type="password", key="signup_pw1")
            pw2 = st.text_input("パスワード（確認）", type="password", key="signup_pw2")
            go  = st.form_submit_button("登録")

        if go:
            uid = (uid or "").strip()
            if not uid or not pw1:
                st.error("ユーザーIDとパスワードは必須です")
            elif pw1 != pw2:
                st.error("パスワードが一致しません")
            else:
                try:
                    create_user(uid, pw1)
                    st.success("登録しました。ログインしてください。")
                except psycopg2.errors.UniqueViolation:
                    st.error("そのユーザーIDは既に使われています")
                except Exception as e:
                    st.error(f"登録に失敗しました: {e}")

    st.stop()

USER_ID = require_login()
# ===== ログイン状態表示 & ログアウト =====
if st.session_state.get("auth_user"):
    st.sidebar.markdown(f"**ログイン中:** {st.session_state['auth_user']}")
    if st.sidebar.button("ログアウト", key="logout_btn"):
        st.session_state["auth_user"] = None
        st.rerun()

# ログイン後：初回ユーザーの初期テンプレ投入（空ならdefaultからコピー）
if len(list_purpose_templates(USER_ID)) == 0:
    copy_default_purpose_templates(USER_ID)
    st.rerun()
    
st.title("診療情報提供書作成 (電子カルテ→診療情報提供書) ")
st.sidebar.header("過去診療情報提供書の検索（RAG）")
q_text = st.sidebar.text_area("検索クエリ（今回の要点を雑に）", height=120, placeholder="例：喘息 コントロール相談 ICS/LABA ...")
filter_dept = st.sidebar.text_input("診療科フィルタ（任意）", placeholder="呼吸器内科 など")
top_k = st.sidebar.slider("候補数", 1, 10, 5)

examples = []
if st.sidebar.button("検索する"):
    examples = search_examples(USER_ID, q_text, filter_dept, top_k)
    st.sidebar.success(f"{len(examples)}件ヒット")
st.write("電子カルテの内容 + 紹介先 + 紹介目的 を入れると、診療情報提供書案を自動生成します。")


# ========= 入力フォーム =========

# ★ セッションステート初期化（必ずフォームより前）
# UI keys だけが正（唯一の真実）
st.session_state.setdefault("to_hospital_ui", "")
st.session_state.setdefault("to_department_ui", "")
st.session_state.setdefault("to_doctor_ui", "")
st.session_state.setdefault("purpose_text_ui", "")
st.session_state.setdefault("emr_text_ui", "")

st.session_state.setdefault("from_hospital_ui", "")
st.session_state.setdefault("from_addr_ui", "")
st.session_state.setdefault("from_tel_ui", "")
st.session_state.setdefault("from_doctor_ui", "")
st.session_state.setdefault("sender_tpl_selectbox", "(選択しない)")




# ★ 紹介先テンプレ一覧（ユーザー別）
targets = list_targets(USER_ID)

# ★ テンプレUI（フォームの外）
def _apply_target_template(sel_h, sel_d, sel_doc):
    st.session_state["to_hospital_ui"] = sel_h
    st.session_state["to_department_ui"] = sel_d
    st.session_state["to_doctor_ui"] = sel_doc


def _apply_target_template(sel_h, sel_d, sel_doc):
    st.session_state["to_hospital_ui"] = sel_h
    st.session_state["to_department_ui"] = sel_d
    st.session_state["to_doctor_ui"] = sel_doc

with st.popover("📌 紹介先テンプレ（選択 / 追加 / 削除）"):
    st.caption("よく使う紹介先を登録しておくとワンクリックで入力できます。")
    st.subheader("テンプレ選択（病院 → 診療科 → 医師）")

    hospitals = list_distinct_hospitals(USER_ID)
    sel_h = st.selectbox("病院名", ["(選択しない)"] + hospitals, key="target_sel_hospital")

    departments = []
    if sel_h != "(選択しない)":
        departments = list_distinct_departments(USER_ID, sel_h)
    sel_d = st.selectbox("診療科", ["(選択しない)"] + departments, key="target_sel_department")

    doctors = []
    if sel_h != "(選択しない)" and sel_d != "(選択しない)":
        doctors = list_distinct_doctors(USER_ID, sel_h, sel_d)
    sel_doc = st.selectbox("医師名", ["(選択しない)"] + doctors, key="target_sel_doctor")

    if sel_h != "(選択しない)" and sel_d != "(選択しない)" and sel_doc != "(選択しない)":
        st.button(
            "この選択を入力欄に反映",
            key="target_apply_btn",
            on_click=_apply_target_template,
            args=(sel_h, sel_d, sel_doc),
        )

    st.divider()
    st.subheader("テンプレ追加")
    new_h = st.text_input("病院名", key="target_new_h")
    new_d = st.text_input("診療科", key="target_new_d")
    new_doc = st.text_input("医師名", key="target_new_doc")

    if st.button("追加する", key="target_add_btn"):
        if not (new_h and new_d and new_doc):
            st.error("病院名・診療科・医師名は必須です。")
        else:
            auto_name = f"{new_h} {new_d} {new_doc}"
            add_target(USER_ID, auto_name, new_h, new_d, new_doc)
            st.success("追加しました。")
            st.rerun()

    st.divider()
    st.subheader("テンプレ削除")

    targets = list_targets(USER_ID)  # ★ここもUSER_IDで絞る
    if not targets:
        st.info("削除できるテンプレがありません。")
    else:
        del_map = {f"#{t[0]} {t[1]}｜{t[2]} {t[3]} {t[4]}": t[0] for t in targets}
        del_sel = st.selectbox("削除するテンプレ", ["(削除しない)"] + list(del_map.keys()), key="target_del_sel")

        if del_sel != "(削除しない)":
            if st.button("このテンプレを削除", type="primary", key="target_del_btn"):
                delete_target(USER_ID, del_map[del_sel])
                st.success("削除しました。")
                st.rerun()


def _apply_purpose_template(preview_body):
    st.session_state["purpose_text_ui"] = preview_body

def _clear_purpose_text():
    st.session_state["purpose_text_ui"] = ""

with st.popover("🧩 紹介目的テンプレ（選択 / 追加 / 削除）"):
    st.caption("よく使う紹介目的を登録しておくとワンクリックで入力できます。")

    st.subheader("テンプレ選択（本文を入力欄へ反映）")
    templates = list_purpose_templates(USER_ID)  # [(id,title,body), ...]

    id_to_title = {tid: title for (tid, title, _) in templates}
    options = [None] + [tid for (tid, _, _) in templates]

    sel_tid = st.selectbox(
        "目的テンプレ",
        options,
        key="purpose_tpl_selectbox",
        format_func=lambda x: "(自由記述)" if x is None else id_to_title.get(x, "(不明)"),
    )

    if sel_tid is not None:
        row = get_purpose_template_by_id(USER_ID, int(sel_tid))
        preview_body = row[2] if row else ""

        st.text_area(
            "テンプレ本文（プレビュー）",
            preview_body,
            height=120,
            disabled=True,
            key="purpose_tpl_preview",
        )

        st.button(
            "このテンプレ本文を入力欄に反映",
            key="purpose_apply_btn",
            on_click=_apply_purpose_template,
            args=(preview_body,),
        )
    else:
        st.info("自由記述モードです。入力欄を直接編集してください。")
        st.button("入力欄を空にする", key="purpose_clear_btn", on_click=_clear_purpose_text)

    st.divider()

    # ↓↓↓ ここから下（テンプレ追加・削除）は今のままでOK

    st.subheader("テンプレ追加")
    p_title = st.text_input("テンプレ名（例：精査依頼）", key="purpose_new_title")
    p_body = st.text_area("目的文テンプレ", key="purpose_new_body", height=120)

    if st.button("目的テンプレを追加", key="purpose_add_btn"):
        if not (p_title and p_body):
            st.error("テンプレ名と本文は必須です。")
        else:
            add_purpose_template(USER_ID, p_title, p_body)
            st.success("追加しました。")
            st.rerun()

    st.divider()

    st.subheader("テンプレ削除")
    templates = list_purpose_templates(USER_ID)
    if not templates:
        st.info("削除できるテンプレがありません。")
    else:
        del_map = {f"#{tid} {title}": tid for (tid, title, _) in templates}
        del_sel = st.selectbox("削除するテンプレ", ["(削除しない)"] + list(del_map.keys()), key="purpose_del_sel")

        if del_sel != "(削除しない)":
            if st.button("この目的テンプレを削除", type="primary", key="purpose_del_btn"):
                delete_purpose_template(USER_ID, del_map[del_sel])

                # 削除したテンプレが選択中なら戻す
                if st.session_state.get("purpose_tpl_selectbox") == del_sel:
                    st.session_state["purpose_tpl_selectbox"] = "(自由記述)"

                st.success("削除しました。")
                st.rerun()

def _apply_sender_template(h, a, t, d):
    st.session_state["from_hospital_ui"] = h
    st.session_state["from_addr_ui"] = a
    st.session_state["from_tel_ui"] = t
    st.session_state["from_doctor_ui"] = d

with st.popover("🏥 紹介元テンプレ（選択 / 追加 / 削除）"):
    st.caption("よく使う紹介元情報を登録しておくとワンクリックで入力できます。")

    st.subheader("テンプレ選択（入力欄へ反映）")
    sender_templates = list_sender_templates(USER_ID)
    options = ["(選択しない)"] + [f"{tid}:{name}" for (tid, name, _, _, _, _) in sender_templates]
    st.selectbox("紹介元テンプレ", options, key="sender_tpl_selectbox")

    if st.session_state["sender_tpl_selectbox"] != "(選択しない)":
        tid = int(st.session_state["sender_tpl_selectbox"].split(":")[0])
        row = get_sender_template_by_id(USER_ID, tid)
        if row:
            _, name, h, a, t, d = row
            st.text_area("プレビュー", f"{h}\n{a}\nTEL: {t}\n医師: {d}", height=120, disabled=True, key="sender_tpl_preview")

            st.button(
                "このテンプレを入力欄に反映",
                key="sender_apply_btn",
                on_click=_apply_sender_template,
                args=(h, a, t, d),
            )

    st.divider()

    st.subheader("テンプレ追加")
    new_h = st.text_input("医療機関名", key="sender_new_h")
    new_a = st.text_input("住所", key="sender_new_a")
    new_t = st.text_input("電話", key="sender_new_t")
    new_d = st.text_input("担当医師名", key="sender_new_d")

    if st.button("追加する", key="sender_add_btn"):
        if not (new_h and new_a and new_t and new_d):
            st.error("医療機関名・住所・電話・医師名は必須です。")
        else:
            auto_name = f"{new_h} {new_d}"
            add_sender_template(USER_ID, auto_name, new_h, new_a, new_t, new_d)
            st.success("追加しました。")
            st.rerun()

    st.divider()

    st.subheader("テンプレ削除")
    sender_templates = list_sender_templates(USER_ID)
    if not sender_templates:
        st.info("削除できるテンプレがありません。")
    else:
        del_map = {f"#{tid} {name}": tid for (tid, name, _, _, _, _) in sender_templates}
        del_sel = st.selectbox("削除するテンプレ", ["(削除しない)"] + list(del_map.keys()), key="sender_del_sel")

        if del_sel != "(削除しない)":
            if st.button("このテンプレを削除", type="primary", key="sender_del_btn"):
                delete_sender_template(USER_ID, del_map[del_sel])
                st.success("削除しました。")
                st.rerun()


# ★ フォーム本体（ここから）
# ===== 入力UI =====

# 1) 電子カルテを最上部に
section_header(
    "電子カルテ",
    "診療録・経過・検査結果・投薬などをそのままコピペしてください。",
)
emr_text = st.text_area(
    label="",
    key="emr_text_ui",
    height=360,
)

colA, colB = st.columns([1, 1])
extract_btn = colA.button("EMRからPDF書式に患者情報を抽出（regex）", key="btn_extract")
generate_btn = colB.button("診療情報提供書を生成する", key="btn_generate")

st.divider()

# 2) 紹介先情報（折りたたみ）
with st.expander("紹介先情報（クリックで開く）", expanded=False):
    to_hospital = st.text_input(
        "紹介先医療機関名",
        placeholder="A総合病院 など",
        key="to_hospital_ui",
    )
    to_department = st.text_input(
        "紹介先 診療科",
        placeholder="呼吸器内科 など",
        key="to_department_ui",
    )
    to_doctor = st.text_input(
        "紹介先 担当医師名",
        placeholder="呼吸 太郎 先生 など",
        key="to_doctor_ui",
    )

# 3) 紹介目的（折りたたみ）
with st.expander("紹介目的（クリックで開く）", expanded=False):
    st.caption("テンプレは自動入力されます。必要なら編集してください。")
    purpose = st.text_area(
        label="",
        key="purpose_text_ui",
        height=140,
    )

# 4) 紹介元情報（折りたたみ）
with st.expander("紹介元情報（クリックで開く）", expanded=False):
    from_hospital = st.text_input("紹介元医療機関名", key="from_hospital_ui", placeholder="本島総合病院 など")
    from_addr     = st.text_input("住所", key="from_addr_ui", placeholder="〒373... 群馬県... など")
    from_tel      = st.text_input("電話", key="from_tel_ui", placeholder="0276-... など")
    from_doctor   = st.text_input("紹介元 担当医師名", key="from_doctor_ui", placeholder="田中 太郎 など")
# ===== 送信されたらUI→canonicalに同期 =====

to_hospital   = st.session_state["to_hospital_ui"]
to_department = st.session_state["to_department_ui"]
to_doctor     = st.session_state["to_doctor_ui"]
purpose       = st.session_state["purpose_text_ui"]
emr_text      = st.session_state["emr_text_ui"]

# ✅ フォーム外で、押されたボタンに応じて処理する（Streamlitの定石）
if extract_btn:
    info = extract_patient_info_from_emr(emr_text)
    st.session_state["extracted_patient"] = info

    if info.get("name"):
        st.session_state["patient_name_autofill"] = info["name"]

    demo_str = build_patient_demo_str(info)
    if demo_str:
        st.session_state["patient_demo_autofill"] = demo_str

    st.success("抽出しました（見つかった項目のみ反映）")
    st.json(info)
    st.rerun()

    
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

    with st.spinner("LLMで診療情報提供書を作成中…"):
       # --- 紹介目的テンプレ情報を取得 ---
        sel_tid = st.session_state.get("purpose_tpl_selectbox", None)

        purpose_template_title = ""
        purpose_template_body = ""

        if sel_tid is not None:
            row = get_purpose_template_by_id(USER_ID, int(sel_tid))
            if row:
                _, purpose_template_title, purpose_template_body = row
        patient_name = st.session_state.get("patient_name_autofill", "")
        patient_demo = st.session_state.get("patient_demo_autofill", "")
        # プロンプト組み立て
        prompt = f"""
以下の情報から、日本の標準的な「紹介状（診療情報提供書）」を作成してください。

# 役割
あなたは日本の臨床医です。紹介元主治医として、他院宛ての診療情報提供書を書きます。

# 厳守事項
- 文章は日本の医療機関間文書における**最上級にへりくだった敬語表現**にする。
- 全体として、**一貫して謙譲語・丁寧語を基調**とし、過度に簡潔すぎる文体や口語的表現は避けること。
- 事実は、電子カルテと入力された情報から分かる範囲**だけ**を書くこと。
  - 想像で新しい疾患名・検査値・薬剤・既往歴などを作らない。
  - 分からない項目は「不明」または空欄「　　　　　」としてよい。
- 個人名や医療機関名は、入力にあるものだけ使う。無い場合は書かない。
- 病状経過は、紹介に必要な部分だけを**簡潔に要約**する。
- 1つの連続した紹介状テキストとして出力し、余計な説明文やJSONは出さない。
・入力された情報に「明示的に書かれていない事実・判断・経過」は一切追加しない
・推測、一般論、医学的に妥当と思われる補足も禁止
- 紹介目的欄は、以下を踏まえて作成すること：
  - 選択された「紹介目的テンプレ」は、目的の**カテゴリ・方向性**を示すものである。
  - 電子カルテの内容から読み取れる範囲で、**今回の症例に即した具体的な紹介目的文**を作成すること。
  - ただし、電子カルテに明示されていない病名・検査・治療内容・評価・判断は一切追加しない。
  - テンプレ文をそのまま転記する必要はなく、文体・語尾は症例に合わせて調整してよい。
  - 目的文は1〜2文程度とし、簡潔かつ謙譲的な依頼表現とすること。


# 体裁（必ず下記の6項目**だけ**を出力すること）

  - 傷病名
  - 紹介目的
  - 既往歴・家族歴
  - 病状経過
  - 検査所見・画像所見
  - 今後の方針・依頼事項
 

# 入力情報

[紹介先情報]
紹介先医療機関名: {to_hospital}
紹介先診療科: {to_department}
紹介先担当医: {to_doctor}

[患者情報（任意入力）]
患者氏名: {patient_name}
その他: {patient_demo}

[紹介目的テンプレ]
目的カテゴリ: {purpose_template_title}
テンプレ文（方向性）: {purpose_template_body}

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
    st.subheader("生成された診療情報提供書")
    st.text_area(
        "診療情報提供書テキスト",
        st.session_state["latest_letter"],
        height=400
    )
if "latest_letter" in st.session_state:
    if st.button("この内容をPDF書式で出力"):
         # ★ ここで必ず定義する（generate_btnを押していなくてもOK）
        extracted = st.session_state.get("extracted_patient", {})
        patient_name = st.session_state.get("patient_name_autofill", "")

        with st.spinner("PDF用に構造化中…"):
            body_json = generate_pdf_body_json(emr_text, purpose)
        extracted = st.session_state.get("extracted_patient", {})
        pdf_data = {
            "to": {
                "hospital": to_hospital,
                "dept": to_department,
                "doctor": to_doctor
            },
            "sender": {
                "hospital": st.session_state.get("from_hospital_ui",""),
                "addr": st.session_state.get("from_addr_ui",""),
                "tel": st.session_state.get("from_tel_ui",""),
                "doctor": st.session_state.get("from_doctor_ui",""),
             },
            "date": datetime.now().strftime("%Y年%m月%d日"),
            "patient": {
                "name": patient_name or extracted.get("name",""),
                "sex": extracted.get("sex",""),
                "dob": extracted.get("dob",""),
                "age": extracted.get("age",""),
                "addr": extracted.get("addr",""),
                "tel_home": extracted.get("tel_home",""),
                "tel_mobile": extracted.get("tel_mobile",""),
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
    if st.button("この診療情報提供書をDBに保存"):
        patient_demo = st.session_state.get("patient_demo_autofill", "")
        safe_patient_demo = mask_phi(patient_demo)
        rid, summary = save_referral(
            USER_ID,
            to_hospital,
            to_department,
            purpose,
            safe_patient_demo,
            emr_text,
            st.session_state["latest_letter"],
        )
        st.success(f"保存しました: {rid}")
        st.json(summary)
