import csv
import math
import os
import re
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

get_access_token = os.getenv("ACCESS_TOKEN")
get_channel_secret = os.getenv("CHANNEL_SECRET")
GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
GROQ_MODEL = (os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b").strip()
GOOGLE_SHEET_URL = (os.getenv("GOOGLE_SHEET_URL") or "").strip()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILENAME = (os.getenv("DATA_FILE") or "health_data.csv").strip()
CSV_FILE_PATH = os.path.join(BASE_DIR, CSV_FILENAME)

MAX_CONTEXT_CHARS = 6000
MAX_MATCHED_ROWS = 8
NO_DATA_REPLY = "ขออภัย ยังไม่มีข้อมูลในส่วนนี้ในระบบ แนะนำให้ปรึกษาเจ้าหน้าที่ห้องพยาบาลเพิ่มเติม"

# เก็บข้อมูลเพศและชั้นเรียนชั่วคราวของแต่ละ User ID
USER_PROFILES = {}

# แคชดัชนี CSV เพื่อลดการอ่านไฟล์ซ้ำทุกครั้งที่นักเรียนทักแชท
_CSV_CACHE = {
    "path": None,
    "mtime": None,
    "records": [],
    "idf": {},
}

# แปลงคำภาษาพูดของนักเรียน -> คำที่มักอยู่ในฐานข้อมูล
THAI_SYNONYMS = {
    "ปวดหัว": "ปวดศีรษะ",
    "เวียนหัว": "เวียนศีรษะ",
    "มึนหัว": "เวียนศีรษะ",
    "ตัวร้อน": "มีไข้",
    "พารา": "พาราเซตามอล",
    "ปวดเมนส์": "ปวดประจำเดือน",
    "เมนส์": "ประจำเดือน",
    "อ้วก": "อาเจียน",
    "ถ่ายเหลว": "ท้องเสีย",
    "มีดบาด": "แผล",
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
# 2. อ่านไฟล์ CSV และคัดเฉพาะแถวที่ตรงคำถาม (IDF + ชื่อคอลัมน์จริง)
# ==========================================
def _make_ngrams(text: str, n: int = 3) -> set:
    # ไม่ตัดคำว่า "ดี" เปล่าๆ เพื่อป้องกันการตัดกลางคำอย่าง "สวัสดี"
    cleaned = re.sub(
        r"(บ้าง|มั้ย|ไหม|ครับผม|ครับ|ค่ะ|คะ|นะ|จ้า|หน่อย|ทำไงดี|ทำไง|ยังไง|อย่างไร|ต้องทำ|ควรทำ|เกิดจากอะไร|เพราะเหตุใด|เพราะอะไร|หรือเปล่า|ได้ไหม|ดีไหม|ปกติไหม|ผิดปกติไหม|อันตรายไหม|มาก|เลย|แล้ว|\?|!|？|\s+|[,/()\-.:])",
        "",
        text.lower(),
    )
    if len(cleaned) >= n:
        return {cleaned[idx : idx + n] for idx in range(len(cleaned) - n + 1)}
    return {cleaned} if cleaned else set()


def _load_csv_index(file_path: str):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"ไม่พบไฟล์ CSV: {file_path}")

    mtime = os.path.getmtime(file_path)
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
        cat_ng = _make_ngrams(row_dict.get("หมวดหมู่", ""))
        q_ng = _make_ngrams(row_dict.get("คำถาม", ""))
        a_ng = _make_ngrams(row_dict.get("คำตอบที่ถูกต้อง", ""))

        for ng in (cat_ng | q_ng | a_ng):
            df_counts[ng] += 1

        records.append((i, row_dict, cat_ng, q_ng, a_ng))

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

    q_lower = user_question.lower().strip()
    if not q_lower:
        return ""

    q_exp = q_lower
    for slang, formal in THAI_SYNONYMS.items():
        if slang in q_lower and formal not in q_exp:
            q_exp += " " + formal

    u_ng = _make_ngrams(q_exp)
    u_ng_raw = _make_ngrams(q_lower)
    q_phrases = [p for p in re.split(r"[\s,/()\-?]+", q_exp) if len(p) >= 3]

    scored_records = []
    for i, rd, cat_ng, q_ng, a_ng in records:
        score = 0.0

        # ถ่วงน้ำหนัก IDF โดยเน้น คำถาม > หมวดหมู่ > คำตอบที่ถูกต้อง (ข้าม ข้อ และ URL)
        for ng in (u_ng & q_ng):
            score += idf.get(ng, 1.0) * (3.0 if ng in u_ng_raw else 1.8)
        for ng in (u_ng & cat_ng):
            score += idf.get(ng, 1.0) * (1.2 if ng in u_ng_raw else 0.8)
        for ng in (u_ng & a_ng):
            score += idf.get(ng, 1.0) * (0.8 if ng in u_ng_raw else 0.5)

        # โบนัสเมื่อวลีในคำถามนักเรียนไปปรากฏอยู่ในคอลัมน์ "คำถาม"
        question_text = rd.get("คำถาม", "").lower()
        for ph in q_phrases:
            if ph in question_text:
                score += 6.0

        # ตัดแถวที่คะแนน 0 ทิ้ง
        if score <= 0:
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
# 3. ส่งคำถามให้ AI ตอบ + แยกหมวดหมู่โรคสำหรับบันทึกชีต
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

5. หากคำถามอยู่นอกเหนือจากฐานข้อมูล หรือฐานข้อมูลไม่มีเนื้อหาที่ตรงกับอาการที่ถาม ให้ตอบว่า "{NO_DATA_REPLY}"
6. บรรทัดสุดท้ายของคำตอบ ให้ระบุแท็กสรุปสำหรับระบบบันทึกข้อมูลในรูปแบบนี้เท่านั้น:
[บันทึกข้อมูล: ประเภทโรค=<ระบุกลุ่มอาการสั้นๆ เช่น ไข้หวัด, ทางเดินหายใจ, ปวดศีรษะ, ทางเดินอาหาร, อุบัติเหตุ/แผล, อื่นๆ>, ห้องพยาบาล=<ควรไปทันที / แนะนำให้ไป / ดูแลเองได้>]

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
# 4. สร้างปุ่ม Quick Reply สำหรับเลือกเพศและชั้นเรียน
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
        if not csv_content:
            log_to_google_sheets(user_id, gender, grade, "นอกฐานข้อมูล", question, "-")
            return TextMessage(text=NO_DATA_REPLY)

        ai_reply, category, infirmary_status = ask_ai_from_csv(question, csv_content)
        log_to_google_sheets(user_id, gender, grade, category, question, infirmary_status)
        return TextMessage(text=ai_reply)
    except Exception as e:
        print("Error:", e)
        return TextMessage(text="ขออภัย ไม่สามารถอ่านข้อมูลจากไฟล์ CSV ได้ในขณะนี้ กรุณาลองใหม่อีกครั้ง")


# ==========================================
# 5. รับ Webhook และจัดการลำดับการคุยใน LINE
# ==========================================
@app.post("/callback")
async def callback(request: Request, x_line_signature: str = Header(None)):
    body = await request.body()
    body_str = body.decode("utf-8")
    try:
        handler.handle(body_str, x_line_signature)
    except InvalidSignatureError:
        raise HTTPException(status_code=400, detail="Invalid signature.")
    return "OK"


@handler.add(MessageEvent, message=TextMessageContent)
def handle_message(event: MessageEvent):
    user_id = getattr(event.source, "user_id", None) or "unknown"
    user_message = event.message.text.strip()

    profile = USER_PROFILES.setdefault(user_id, {})

    # 1. กรณีผู้ใช้กดปุ่มเลือกเพศ
    if user_message.startswith("เพศ:"):
        profile["gender"] = user_message.replace("เพศ:", "", 1).strip() or "ไม่ระบุ"
        if "grade" not in profile:
            reply_msg = build_grade_question()
        else:
            pending_q = profile.pop("pending_question", None)
            if pending_q:
                reply_msg = process_health_question(user_id, profile, pending_q)
            else:
                reply_msg = TextMessage(
                    text=f"บันทึกข้อมูลเรียบร้อย (เพศ: {profile['gender']} | ชั้น: {profile['grade']})\nพิมพ์อาการหรือคำถามสุขภาพที่ต้องการสอบถามได้เลย"
                )

    # 2. กรณีผู้ใช้กดปุ่มเลือกชั้นเรียน
    elif user_message.startswith("ชั้น:"):
        profile["grade"] = user_message.replace("ชั้น:", "", 1).strip() or "ไม่ระบุ"
        if "gender" not in profile:
            reply_msg = build_gender_question()
        else:
            pending_q = profile.pop("pending_question", None)
            if pending_q:
                reply_msg = process_health_question(user_id, profile, pending_q)
            else:
                reply_msg = TextMessage(
                    text=f"บันทึกข้อมูลเรียบร้อย (เพศ: {profile['gender']} | ชั้น: {profile['grade']})\nพิมพ์อาการหรือคำถามสุขภาพที่ต้องการสอบถามได้เลย"
                )

    # 3. กรณีผู้ใช้ขอเปลี่ยนข้อมูลส่วนตัวใหม่
    elif user_message in ("เปลี่ยนข้อมูล", "ลงทะเบียนใหม่", "ตั้งค่าใหม่"):
        USER_PROFILES[user_id] = {}
        reply_msg = build_gender_question()

    # 4. กรณีผู้ใช้พิมพ์ถามอาการ แต่ยังไม่มีข้อมูลเพศหรือชั้นเรียน
    elif "gender" not in profile:
        profile["pending_question"] = user_message
        reply_msg = build_gender_question()

    elif "grade" not in profile:
        profile["pending_question"] = user_message
        reply_msg = build_grade_question()

    # 5. กรณีมีข้อมูลครบแล้ว -> ตอบคำถาม + บันทึกลง Google Sheets
    else:
        reply_msg = process_health_question(user_id, profile, user_message)

    with ApiClient(configuration) as api_client:
        line_bot_api = MessagingApi(api_client)
        line_bot_api.reply_message(
            ReplyMessageRequest(
                reply_token=event.reply_token,
                messages=[reply_msg],
            )
        )


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
