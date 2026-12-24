import asyncio
import csv
import math
import os
import re
import threading
from collections import Counter

import requests
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request

from linebot.v3 import WebhookHandler
from linebot.v3.exceptions import InvalidSignatureError
from linebot.v3.messaging import (
    ApiClient,
    Configuration,
    MessageAction,
    MessagingApi,
    QuickReply,
    QuickReplyItem,
    ReplyMessageRequest,
    TextMessage,
)
from linebot.v3.webhooks import MessageEvent, TextMessageContent

app = FastAPI()
load_dotenv(override=True)

get_access_token = (os.getenv("ACCESS_TOKEN") or "").strip()
get_channel_secret = (os.getenv("CHANNEL_SECRET") or "").strip()
GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
GROQ_MODEL = (os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b").strip()
GOOGLE_SHEET_URL = (os.getenv("GOOGLE_SHEET_URL") or "").strip()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILENAME = (os.getenv("DATA_FILE") or "health_data.csv").strip()
CSV_FILE_PATH = os.path.join(BASE_DIR, CSV_FILENAME)

MAX_CONTEXT_CHARS = 6000
MAX_MATCHED_ROWS = 8
NO_DATA_REPLY = "ขออภัย ยังไม่มีข้อมูลในส่วนนี้ในระบบ แนะนำให้ปรึกษาเจ้าหน้าที่ห้องพยาบาลเพิ่มเติม"

# เก็บข้อมูลเพศและชั้นเรียนชั่วคราวของแต่ละ User ID (หายเมื่อเซิร์ฟเวอร์รีสตาร์ท)
USER_PROFILES = {}
_PROFILE_LOCK = threading.Lock()

# แคชดัชนี CSV เพื่อลดการอ่านไฟล์ซ้ำทุกครั้งที่นักเรียนทักแชท
_CSV_CACHE = {
    "path": None,
    "mtime": None,
    "records": [],
    "idf": {},
}
_CSV_CACHE_LOCK = threading.Lock()

# แทนที่คำภาษาพูด -> คำมาตรฐานก่อนตัด 3-gram
# หมายเหตุ: "พารา" แทนเป็น "พาราเซตามอล" ตรงๆ เพื่อไม่ให้ได้โบนัสคำซ้ำสองเท่า
THAI_SYNONYMS = {
    "ไข้ขึ้น": "มีไข้",
    "ไข้มา": "มีไข้",
    "ตัวร้อน": "มีไข้",
    "ตัวรุม": "มีไข้",
    "เป็นไข้": "มีไข้",
    "ปวดท้องเมนส์": "ปวดประจำเดือน",
    "ปวดเมนส์": "ปวดประจำเดือน",
    "เมนส์": "ประจำเดือน",
    "ผื่นขึ้น": "ผื่น",
    "ตุ่มขึ้น": "ตุ่ม",
    "สิวขึ้น": "สิว",
    "เลือดออกจมูก": "เลือดกำเดาไหล",
    "ปวดหัว": "ปวดหัว ปวดศีรษะ",
    "เวียนหัว": "เวียนหัว เวียนศีรษะ",
    "มึนหัว": "เวียนศีรษะ",
    "พารา": "พาราเซตามอล",
    "อ้วก": "อ้วก อาเจียน",
    "ถ่ายเหลว": "ท้องเสีย",
    "จู๊ดๆ": "ท้องเสีย",
    "มีดบาด": "มีดบาด แผล",
}

# แทนที่คำทั่วไป/คำลงท้ายด้วยช่องว่าง เพื่อกัน 3-gram ข้ามคำ
# ใช้ lookbehind/lookahead ป้องกันการตัดกลางคำจริง เช่น
# - "นะ" ใน ปฏิชีวนะ / ภาชนะ / ลักษณะ / สถานะ / แนะนำ
# - "ไหม" ใน แผลไหม้ / ไฟไหม้ / ตัดไหม / ไหมเย็บ
# - นำ "ขึ้น"/"ลง" ออกเพื่อกันตัดคำอย่าง ดีขึ้น / รุนแรงขึ้น / ไข้ไม่ลง / แมลง / ข้อเท้าแพลง / เปลี่ยนแปลง
STOP_PATTERN = re.compile(
    r"(เกิดจากอะไร|เพราะเหตุใด|เพราะอะไร|ควรทำอย่างไร|ต้องทำอย่างไร|ทำอย่างไรดี|ทำอย่างไร|"
    r"ทำไงดี|ทำไง|ยังไงดี|ยังไง|อย่างไร|หรือเปล่า|ได้ไหม|ดีไหม|ปกติไหม|ผิดปกติไหม|อันตรายไหม|"
    r"ครับผม|ครับ|ค่ะ|นะคะ|นะครับ|จ้า|จ๊ะ|หน่อย|บ้าง|มั้ย|"
    r"(?:คะ|ไหม)(?=$|[\s!?？.,])|"
    r"(?<!ชีว)(?<!ภาช)(?<!ลัก)(?<!สถา)นะ(?=$|[\s!?？.,])|"
    r"ต้องทำ|ควรทำ|ควร|ต้อง|มาก|เลย|แล้ว|"
    r"\?|!|？|\s+|[,/()\-.:])"
)

# คำสั้น 2 ตัวอักษรที่พบบ่อยเกินไปหรือไม่สื่ออาการ
# (คำทางการแพทย์อย่าง ไอ, หู, คอ, ตา, ไต, ขา, ยา, ฝี ยังเก็บไว้จับคู่ตรงคำ)
STOP_SHORT_WORDS = {
    "นำ", "ปี", "ใน", "มา", "ไป", "ได้", "ให้", "ทำ", "กิน", "มี", "ดี",
    "ก็", "จะ", "ที่", "คน", "กด", "วัน", "ของ", "กับ", "และ", "แต่", "เป็น",
}

GREETINGS = {
    "สวัสดี", "สวัสดีครับ", "สวัสดีค่ะ", "หวัดดี",
    "ดีครับ", "ดีค่ะ", "ฮัลโหล", "hello", "hi",
    "test", "ทดสอบ", "ขอบคุณ", "ขอบคุณครับ", "ขอบคุณค่ะ",
}

configuration = Configuration(access_token=get_access_token)
handler = WebhookHandler(channel_secret=get_channel_secret)


# ==========================================
# 1. ส่งข้อมูลบันทึกลง Google Sheets
# ==========================================
def log_to_google_sheets(user_id: str, gender: str, grade: str, category: str, symptom: str, advice: str):
    if not GOOGLE_SHEET_URL:
        print("Warning: ยังไม่ได้ตั้งค่า GOOGLE_SHEET_URL ใน Environment")
        return

    payload = {
        "user_id": user_id,
        "gender": gender,
        "grade": grade,
        "category": category,
        "symptom": symptom,
        "advice": advice,
    }
    try:
        res = requests.post(GOOGLE_SHEET_URL, json=payload, timeout=10)
        print("Google Sheets Log Status:", res.status_code)
    except Exception as e:
        print("Google Sheets Log Error:", e)


# ==========================================
# 2. ตรวจจับคำทักทาย/คำขอบคุณก่อนส่งเข้าค้นหา CSV
# ==========================================
def _strip_greeting_noise(text: str) -> str:
    t = re.sub(r"[\s!?？.,~ๆ]+", "", text.lower().strip())
    if not t:
        return ""
    if t in GREETINGS:
        return t
    return re.sub(r"(?:ครับผม|ครับ|ค่ะ|คะ|นะคะ|นะครับ|นะ|จ้า|จ๊ะ|มาก|เลย)+$", "", t)


def is_greeting(text: str) -> bool:
    t_core = _strip_greeting_noise(text)
    return bool(t_core) and (t_core in GREETINGS)


def build_greeting_reply(text: str) -> TextMessage:
    t_core = _strip_greeting_noise(text)
    if t_core.startswith("ขอบคุณ"):
        return TextMessage(text="ยินดี หากมีอาการหรือคำถามสุขภาพเพิ่มเติม พิมพ์สอบถามได้เลย")
    if t_core in ("test", "ทดสอบ"):
        return TextMessage(text="ระบบพร้อมใช้งานครับ พิมพ์อาการหรือคำถามสุขภาพที่ต้องการสอบถามได้เลย")
    return TextMessage(text="สวัสดี พิมพ์อาการหรือคำถามสุขภาพที่ต้องการสอบถามได้เลย")


# ==========================================
# 3. อ่านไฟล์ CSV และคัดเฉพาะแถวที่ตรงคำถาม (IDF + ชื่อคอลัมน์จริง)
# ==========================================
def _extract_tokens_and_ngrams(text: str, n: int = 3):
    cleaned = STOP_PATTERN.sub(" ", text.lower())
    chunks = list(dict.fromkeys(c for c in cleaned.split() if len(c) >= 2))
    ngrams = set()
    short_words = set()
    for ch in chunks:
        if len(ch) >= n:
            for idx in range(len(ch) - n + 1):
                ngrams.add(ch[idx : idx + n])
        elif len(ch) == 2 and not ch.isdigit() and ch not in STOP_SHORT_WORDS:
            short_words.add(ch)
    return ngrams, short_words, chunks


def _normalize_query(q: str) -> str:
    s = q.lower().strip()
    # เรียงคำยาวก่อน เช่น "ปวดท้องเมนส์" จะถูกแทนที่ก่อน "เมนส์"
    for slang in sorted(THAI_SYNONYMS.keys(), key=len, reverse=True):
        if slang in s:
            if slang == "พารา" and "พาราเซตามอล" in s:
                continue
            s = s.replace(slang, f" {THAI_SYNONYMS[slang]} ")
    return re.sub(r"\s+", " ", s).strip()


def _load_csv_index(file_path: str):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"ไม่พบไฟล์ CSV: {file_path}")

    mtime = os.path.getmtime(file_path)
    with _CSV_CACHE_LOCK:
        if _CSV_CACHE["path"] == file_path and _CSV_CACHE["mtime"] == mtime:
            return _CSV_CACHE["records"], _CSV_CACHE["idf"]

        rows = None
        for enc in ("utf-8-sig", "cp874"):
            try:
                with open(file_path, "r", encoding=enc, newline="") as f:
                    rows = list(csv.reader(f))
                    break
            except UnicodeDecodeError:
                continue

        if not rows or len(rows) <= 1:
            raise ValueError("ไฟล์ CSV ว่างเปล่า หรือมีเฉพาะหัวตารางไม่มีข้อมูล")

        headers = [h.strip() for h in rows[0]]
        records = []
        df_counts = Counter()

        for i, row in enumerate(rows[1:], start=1):
            if "".join(row).strip() == "":
                continue

            row_dict = {
                headers[j]: (row[j].strip() if j < len(row) and row[j] else "")
                for j in range(len(headers))
            }
            cat_ng, cat_sw, _ = _extract_tokens_and_ngrams(row_dict.get("หมวดหมู่", ""))
            q_ng, q_sw, _ = _extract_tokens_and_ngrams(row_dict.get("คำถาม", ""))
            a_ng, a_sw, _ = _extract_tokens_and_ngrams(row_dict.get("คำตอบที่ถูกต้อง", ""))

            for ng in (cat_ng | q_ng | a_ng):
                df_counts[ng] += 1

            records.append((i, row_dict, cat_ng, q_ng, a_ng, cat_sw, q_sw, a_sw))

        total_docs = len(records)
        idf = {ng: math.log((total_docs + 1) / (cnt + 1)) + 1.0 for ng, cnt in df_counts.items()}

        _CSV_CACHE.update({
            "path": file_path,
            "mtime": mtime,
            "records": records,
            "idf": idf,
        })
        return records, idf


def read_csv_knowledge(file_path: str, user_question: str = "") -> str:
    records, idf = _load_csv_index(file_path)

    q_norm = _normalize_query(user_question)
    if not q_norm:
        return ""

    u_ng, u_sw, u_chunks = _extract_tokens_and_ngrams(q_norm)
    if not u_ng and not u_sw and not u_chunks:
        return ""

    scored_records = []
    for i, rd, cat_ng, q_ng, a_ng, cat_sw, q_sw, a_sw in records:
        score = 0.0

        # ถ่วงน้ำหนัก IDF โดยเน้น คำถาม > หมวดหมู่ > คำตอบที่ถูกต้อง (ข้าม ข้อ และ URL)
        for ng in (u_ng & q_ng):
            score += idf.get(ng, 1.0) * 3.0
        for ng in (u_ng & cat_ng):
            score += idf.get(ng, 1.0) * 1.2
        for ng in (u_ng & a_ng):
            score += idf.get(ng, 1.0) * 0.8

        question_text = rd.get("คำถาม", "").lower()
        category_text = rd.get("หมวดหมู่", "").lower()

        # จับคำสั้น 2 ตัวอักษรแบบตรงคำ (เช่น "ไอ") เพื่อไม่ให้ไปชนคำอย่าง "ไอบูโพรเฟน"
        for sw in u_sw:
            if sw in q_sw:
                score += 6.0
            elif sw in cat_sw:
                score += 3.0
            elif sw in a_sw:
                score += 1.5

        # โบนัสเมื่อคำหลักตรงในคอลัมน์ "คำถาม" หรือ "หมวดหมู่"
        for ch in u_chunks:
            if len(ch) >= 3 and ch in question_text:
                score += 8.0
            elif len(ch) >= 3 and ch in category_text:
                score += 3.5

        if score < 5.0:
            continue

        # ตัดคอลัมน์ URL อ้างอิง ออกเพื่อประหยัด Token
        lines = []
        for col in ("หมวดหมู่", "ประเภทสถานการณ์", "คำถาม", "คำตอบที่ถูกต้อง", "แหล่งอ้างอิง"):
            val = rd.get(col, "")
            if val:
                lines.append(f"{col}: {val}")

        if lines:
            row_no = rd.get("ข้อ") or str(i)
            sort_id = int(row_no) if row_no.isdigit() else i
            text_block = f"[ข้อ {row_no}]\n" + "\n".join(lines)
            scored_records.append((score, sort_id, text_block))

    if not scored_records:
        return ""

    scored_records.sort(key=lambda x: (-x[0], x[1]))

    selected_blocks = []
    total_chars = 0
    for score, sort_id, block in scored_records[:MAX_MATCHED_ROWS]:
        if total_chars + len(block) > MAX_CONTEXT_CHARS:
            remaining = MAX_CONTEXT_CHARS - total_chars
            if remaining > 300:
                selected_blocks.append(block[:remaining] + "...")
            break
        selected_blocks.append(block)
        total_chars += len(block)

    return "\n\n---\n\n".join(selected_blocks)


# ==========================================
# 4. ส่งคำถามให้ AI ตอบ + แยกหมวดหมู่โรคสำหรับบันทึกชีต
# ==========================================
def ask_ai_from_csv(user_question: str, csv_context: str) -> tuple[str, str, str]:
    if not GROQ_API_KEY:
        print("Warning: ยังไม่ได้ตั้งค่า GROQ_API_KEY ใน Environment")
        return "ขออภัย ระบบ AI ยังไม่พร้อมใช้งาน กรุณาติดต่อเจ้าหน้าที่ห้องพยาบาล", "ระบบขัดข้อง", "-"

    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    system_prompt = f"""คุณคือผู้ช่วยคัดกรองอาการและให้คำแนะนำด้านสุขภาพประจำห้องพยาบาลโรงเรียน ผ่าน LINE Official Account
กติกาการตอบคำถาม:
1. ใช้ข้อมูลจาก "ฐานข้อมูลสุขภาพ" ด้านล่างนี้เป็นหลัก ห้ามแต่งข้อมูลทางการแพทย์ขึ้นมาเอง และปรับภาษาให้เป็นธรรมชาติ เหมาะกับนักเรียนมัธยม
2. ห้ามใช้เครื่องหมายดอกจัน (**) ในข้อความโดยเด็ดขาด
3. เรื่องการใช้ยา: ห้ามระบุตัวเลขขนาดยาสูงๆ (เช่น 1 กรัม หรือ 4 กรัม/วัน) ให้นักเรียนทานเอง ให้แนะนำเพียงว่า "รับประทานยาตามฉลาก หรือติดต่อขอรับยาตามน้ำหนักตัวจากเจ้าหน้าที่ห้องพยาบาล"
4. แบ่งคำตอบให้อ่านง่ายบนมือถือเป็น 2 ส่วนดังนี้:

📋 คำแนะนำและการดูแลเบื้องต้น
- สรุปวิธีดูแลตัวเองเป็นข้อๆ สั้นกระชับ อ่านง่าย
- ระบุอาการอันตรายที่ต้องรีบพบแพทย์ทันที (ถ้ามี)

🏥 คำแนะนำการไปห้องพยาบาล
- เลือกตอบให้ตรงกับความรุนแรงเพียง 1 ระดับ โดยต้องมีสัญลักษณ์สีนำหน้าเสมอ:
  - 🔴 ควรไปห้องพยาบาลทันที (กรณีอาการรุนแรง มีไข้สูง บาดเจ็บ มีแผล เลือดออก หรือมีอาการเตือนอันตราย)
  - 🟡 แนะนำให้ไปห้องพยาบาล (กรณีปวดหรือมีอาการรบกวนการเรียน ต้องการขอรับยาตามน้ำหนักตัว หรือขอนอนพักสังเกตอาการ)
  - 🟢 ดูแลตัวเองเบื้องต้นได้ (กรณีอาการเล็กน้อย สามารถดื่มน้ำหรือพักสายตาได้ แต่หากไม่ดีขึ้นให้แวะมาห้องพยาบาล)
- ใช้ฟิลด์ "ประเภทสถานการณ์" ในฐานข้อมูลช่วยประกอบการเลือกระดับสี:
  - ฉุกเฉิน -> พิจารณาเป็น 🔴 ควรไปห้องพยาบาลทันที (และแจ้งให้โทร 1669 หากมีระบุไว้ในฐานข้อมูล)
  - เฝ้าระวัง -> พิจารณาเป็น 🟡 แนะนำให้ไปห้องพยาบาล
  - ความรู้ทั่วไป -> พิจารณาเป็น 🟢 ดูแลตัวเองเบื้องต้นได้ (ยกเว้นอาการรบกวนการเรียน)
- อธิบายเหตุผลสั้นๆ 1-2 บรรทัดประกอบการตัดสินใจ

5. หากคำถามอยู่นอกเหนือจากฐานข้อมูล หรือฐานข้อมูลไม่มีเนื้อหาที่ตรงกับคำถามจริง (เช่น ถามเวลาเปิด-ปิด ตารางเวร ที่ตั้งอาคาร ชื่อเจ้าหน้าที่ เบอร์ภายใน หรือระเบียบเฉพาะโรงเรียน แต่ไม่มีระบุไว้ตรงตัวในฐานข้อมูล) ห้ามคาดเดาหรือยกตัวอย่างตัวเลขขึ้นมาเองเด็ดขาด ให้ตอบเฉพาะประโยคนี้ประโยคเดียวโดยไม่ต้องแบ่งหัวข้อ 📋 หรือ 🏥: "{NO_DATA_REPLY}"
6. บรรทัดสุดท้ายของคำตอบ ให้ระบุแท็กสรุปสำหรับระบบบันทึกข้อมูลในรูปแบบนี้เท่านั้น:
[บันทึกข้อมูล: ประเภทโรค=<ระบุกลุ่มอาการสั้นๆ เช่น ไข้หวัด, ทางเดินหายใจ, ปวดศีรษะ, ทางเดินอาหาร, อุบัติเหตุ/แผล, ความรู้ทั่วไป, อื่นๆ>, ห้องพยาบาล=<ควรไปทันที / แนะนำให้ไป / ดูแลเองได้>]

=== ฐานข้อมูลสุขภาพ ===
{csv_context}"""

    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_question},
        ],
        "temperature": 0.1,
        "max_tokens": 1024,
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)
    except requests.RequestException as e:
        print("Groq Request Error:", e)
        return "ขออภัย ระบบประมวลผลขัดข้องชั่วคราว กรุณาลองส่งคำถามใหม่อีกครั้ง", "ระบบขัดข้อง", "-"

    if response.status_code != 200:
        print("Groq API Error:", response.status_code, response.text[:500])
        return "ขออภัย ระบบประมวลผลขัดข้องชั่วคราว กรุณาลองส่งคำถามใหม่อีกครั้ง", "ระบบขัดข้อง", "-"

    try:
        result = response.json()
    except ValueError:
        print("Groq JSON Decode Error:", response.text[:500])
        return "ขออภัย ระบบประมวลผลขัดข้องชั่วคราว กรุณาลองส่งคำถามใหม่อีกครั้ง", "ระบบขัดข้อง", "-"

    choices = result.get("choices") or []
    if not choices:
        print("Groq Empty Choices:", result)
        return "ขออภัย ระบบประมวลผลขัดข้องชั่วคราว กรุณาลองส่งคำถามใหม่อีกครั้ง", "ระบบขัดข้อง", "-"

    raw_answer = (choices[0].get("message", {}).get("content") or "").strip()

    # ดึงค่าประเภทโรคและคำแนะนำห้องพยาบาลออกจากแท็กบรรทัดสุดท้าย
    category = "ทั่วไป"
    infirmary_status = "ดูในคำตอบ"
    match = re.search(
        r"\[บันทึกข้อมูล:\s*ประเภทโรค=(.*?),\s*ห้องพยาบาล=(.*?)\]",
        raw_answer,
        flags=re.DOTALL,
    )
    if match:
        category = match.group(1).strip()
        infirmary_status = match.group(2).strip()

    # ลบแท็กออก และลบเครื่องหมาย ** ออกเผื่อ AI เผลอใส่มา
    clean_answer = re.sub(r"\[บันทึกข้อมูล:.*?\]", "", raw_answer, flags=re.DOTALL)
    clean_answer = clean_answer.replace("**", "").strip()
    if not clean_answer:
        return NO_DATA_REPLY, category, infirmary_status
    if len(clean_answer) > 4900:
        clean_answer = clean_answer[:4900] + "..."

    return clean_answer, category, infirmary_status


# ==========================================
# 5. สร้างปุ่ม Quick Reply สำหรับเลือกเพศและชั้นเรียน
# ==========================================
def build_gender_question() -> TextMessage:
    return TextMessage(
        text="กรุณาเลือกเพศของคุณ",
        quick_reply=QuickReply(
            items=[
                QuickReplyItem(action=MessageAction(label="ชาย", text="เพศ: ชาย")),
                QuickReplyItem(action=MessageAction(label="หญิง", text="เพศ: หญิง")),
                QuickReplyItem(action=MessageAction(label="ไม่ระบุ", text="เพศ: ไม่ระบุ")),
            ]
        ),
    )


def build_grade_question() -> TextMessage:
    grades = ["ม.4", "ม.5", "ม.6"]
    items = [
        QuickReplyItem(action=MessageAction(label=g, text=f"ชั้น: {g}"))
        for g in grades
    ]
    return TextMessage(
        text="กรุณาเลือกชั้นเรียนของคุณ",
        quick_reply=QuickReply(items=items),
    )


# ฟังก์ชันกลางสำหรับค้นหา CSV -> ถาม AI -> บันทึก Google Sheets
def process_health_question(user_id: str, profile: dict, question: str) -> TextMessage:
    gender = profile.get("gender", "ไม่ระบุ")
    grade = profile.get("grade", "ไม่ระบุ")

    try:
        csv_content = read_csv_knowledge(CSV_FILE_PATH, question)
    except (FileNotFoundError, ValueError, OSError) as e:
        print("CSV Error:", e)
        return TextMessage(text="ขออภัย ไม่สามารถอ่านข้อมูลจากไฟล์ CSV ได้ในขณะนี้ กรุณาลองใหม่อีกครั้ง")
    except Exception as e:
        print("Search Error:", e)
        return TextMessage(text="ขออภัย ระบบประมวลผลขัดข้องชั่วคราว กรุณาลองส่งคำถามใหม่อีกครั้ง")

    if not csv_content:
        log_to_google_sheets(user_id, gender, grade, "นอกฐานข้อมูล", question, "-")
        return TextMessage(text=NO_DATA_REPLY)

    try:
        ai_reply, category, infirmary_status = ask_ai_from_csv(question, csv_content)
        log_to_google_sheets(user_id, gender, grade, category, question, infirmary_status)
        return TextMessage(text=ai_reply)
    except Exception as e:
        print("Process Error:", e)
        return TextMessage(text="ขออภัย ระบบประมวลผลขัดข้องชั่วคราว กรุณาลองส่งคำถามใหม่อีกครั้ง")


# ==========================================
# 6. รับ Webhook และจัดการลำดับการคุยใน LINE
# ==========================================
@app.post("/callback")
async def callback(request: Request, x_line_signature: str = Header(None)):
    body = await request.body()
    body_str = body.decode("utf-8")
    try:
        # รันใน worker thread เพื่อไม่ให้ requests.post บล็อก Event Loop ของ FastAPI
        await asyncio.to_thread(handler.handle, body_str, x_line_signature)
    except InvalidSignatureError:
        raise HTTPException(status_code=400, detail="Invalid signature.")
    return "OK"


@handler.add(MessageEvent, message=TextMessageContent)
def handle_message(event: MessageEvent):
    user_id = getattr(event.source, "user_id", None) or "unknown"
    user_message = event.message.text.strip()

    question_to_process = None
    profile_snap = None
    reply_msg = None

    with _PROFILE_LOCK:
        profile = USER_PROFILES.setdefault(user_id, {})

        # 1. กรณีผู้ใช้กดปุ่มเลือกเพศ
        if user_message.startswith("เพศ:"):
            profile["gender"] = user_message.replace("เพศ:", "", 1).strip() or "ไม่ระบุ"
            if "grade" not in profile:
                reply_msg = build_grade_question()
            else:
                question_to_process = profile.pop("pending_question", None)
                profile_snap = dict(profile)
                if not question_to_process:
                    reply_msg = TextMessage(
                        text=f"บันทึกข้อมูลเรียบร้อย (เพศ: {profile_snap['gender']} | ชั้น: {profile_snap['grade']})\nพิมพ์อาการหรือคำถามสุขภาพที่ต้องการสอบถามได้เลย"
                    )

        # 2. กรณีผู้ใช้กดปุ่มเลือกชั้นเรียน
        elif user_message.startswith("ชั้น:"):
            profile["grade"] = user_message.replace("ชั้น:", "", 1).strip() or "ไม่ระบุ"
            if "gender" not in profile:
                reply_msg = build_gender_question()
            else:
                question_to_process = profile.pop("pending_question", None)
                profile_snap = dict(profile)
                if not question_to_process:
                    reply_msg = TextMessage(
                        text=f"บันทึกข้อมูลเรียบร้อย (เพศ: {profile_snap['gender']} | ชั้น: {profile_snap['grade']})\nพิมพ์อาการหรือคำถามสุขภาพที่ต้องการสอบถามได้เลย"
                    )

        # 3. กรณีผู้ใช้ขอเปลี่ยนข้อมูลส่วนตัวใหม่
        elif user_message in ("เปลี่ยนข้อมูล", "ลงทะเบียนใหม่", "ตั้งค่าใหม่"):
            USER_PROFILES[user_id] = {}
            reply_msg = build_gender_question()

        # 4. กรณีคำทักทาย/คำขอบคุณ (ตอบทันที ไม่เก็บเป็น pending_question และไม่ส่งเข้า AI)
        elif is_greeting(user_message):
            reply_msg = build_greeting_reply(user_message)

        # 5. กรณีผู้ใช้พิมพ์ถามอาการ แต่ยังไม่มีข้อมูลเพศหรือชั้นเรียน
        elif "gender" not in profile:
            profile["pending_question"] = user_message
            reply_msg = build_gender_question()

        elif "grade" not in profile:
            profile["pending_question"] = user_message
            reply_msg = build_grade_question()

        # 6. กรณีมีข้อมูลครบแล้ว -> เตรียมส่งไปค้นหา CSV + ถาม AI + บันทึกลง Google Sheets
        else:
            question_to_process = user_message
            profile_snap = dict(profile)

    # เรียกงานที่ใช้เวลานาน (CSV/Groq/Sheets) นอก lock
    if question_to_process is not None:
        reply_msg = process_health_question(user_id, profile_snap, question_to_process)

    try:
        with ApiClient(configuration) as api_client:
            line_bot_api = MessagingApi(api_client)
            line_bot_api.reply_message(
                ReplyMessageRequest(
                    reply_token=event.reply_token,
                    messages=[reply_msg],
                )
            )
    except Exception as e:
        print("LINE Reply Error:", e)


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
