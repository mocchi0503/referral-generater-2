# ai_generator.py
import os, json
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM = """あなたは日本の医療機関で使う診療情報提供書（紹介状）の本文を作成します。
出力は必ずJSONのみ。余計な文章は禁止。"""

def generate_body_json(raw_emr_text: str) -> dict:
    prompt = f"""
以下の「電子カルテの内容」から、診療情報提供書の本文を作成してください。

以下の制約を必ず守ってください。
・入力された情報に「明示的に書かれていない事実・判断・経過」は一切追加しない
・推測、一般論、医学的に妥当と思われる補足も禁止
・不明な項目は「記載なし」「不明」と明記する
【電子カルテの内容】
{raw_emr_text}

【出力JSONスキーマ】
{{
  "dx": "傷病名",
  "purpose": "紹介目的",
  "pmh_fh": "既往歴および家族歴",
  "course": "症状経過および検査結果・治療経過",
  "rx": "現在の処方",
  "remarks": "備考"
}}
"""
  r = client.responses.create(
    model="gpt-5.2",
    input=[
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
    ],
    temperature=0.2,
)

text = r.output[0].content[0].text
return json.loads(text)
