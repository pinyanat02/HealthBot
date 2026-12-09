import csv
import os
import re
import requests
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException, Header

from linebot.v3 import WebhookHandler
from linebot.v3.exceptions import InvalidSignatureError
from linebot.v3.webhooks import MessageEvent, TextMessageContent
from linebot.v3.messaging import (
    ApiClient,
    MessagingApi,
    Configuration,
    ReplyMessageRequest,
    TextMessage,
    QuickReply,
    QuickReplyItem,
    MessageAction,
)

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

# เก็บข้อมูลเพศและชั้นเรียนชั่วคราวของแต่ละ User ID
USER_PROFILES = {}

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
# 2. อ่านไฟล์ CSV และคัดเฉพาะแถวที่ตรงคำถาม
# ==========================================
def read_csv_knowledge(file_path: str, user_question: str = "") -> str:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"ไม่พบไฟล์ CSV: {file_path}")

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

    headers = rows[0]
    q_lower = user_question.lower().strip()
    cleaned_q = re.sub(
        r"(บ้าง|ไหม|มั้ย|ครับ|ค่ะ|คะ|\?|\s+)",
        "",
        q_lower,
    )

    q_ngrams = set()
    if len(cleaned_q) >= 3:
        for idx in range(len(cleaned_q) - 2):
            q_ngrams.add(cleaned_q[idx : idx + 3])
    elif cleaned_q:
        q_ngrams.add(cleaned_q)

    scored_records = []
    for i, row in enumerate(rows[1:], start=1):
        if "".join(row).strip() == "":
            continue

        score = 0
        record_lines = []
        for j, header in enumerate(headers):
            col_name = header.strip() if header.strip() else f"คอลัมน์ {j + 1}"
            cell_val = row[j].strip() if j < len(row) and row[j] else ""
            if cell_val:
                record_lines.append(f"{col_name}: {cell_val}")
                cell_lower = cell_val.lower()
                if len(cell_lower) >= 2 and cell_lower in q_lower:
                    score += 30 if j == 0 else 15
                cell_tokens = [t for t in re.split(r"[\s,/()\-]+", cell_lower) if len(t) >= 2]
                for token in cell_tokens:
                    if token in q_lower:
                        score += 15 if j == 0 else 6
                for ng in q_ngrams:
                    if ng in cell_lower:
                        score += 4 if j == 0 else 1

        if record_lines:
            text_block = f"[รายการที่ {i}]\n" + "\n".join(record_lines)
            scored_records.append((score, i, text_block))

    scored_records.sort(key=lambda x: (-x[0], x[1]))

    selected_blocks = []
    total_chars = 0
    for score, i, block in scored_records[:MAX_MATCHED_ROWS]:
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
  • 🔴 ควรไปห้องพยาบาลทันที (กรณีอาการรุนแรง มีไข้สูง บาดเจ็บ มีแผล เลือดออก หรือมีอาการเตือนอันตราย)
  • 🟡 แนะนำให้ไปห้องพยาบาล (กรณีปวดหรือมีอาการรบกวนการเรียน ต้องการขอรับยาตามน้ำหนักตัว หรือขอนอนพักสังเกตอาการ)
  • 🟢 ดูแลตัวเองเบื้องต้นได้ (กรณีอาการเล็กน้อย สามารถดื่มน้ำหรือพักสายตาได้ แต่หากไม่ดีขึ้นให้แวะมาห้องพยาบาล)
- อธิบายเหตุผลสั้นๆ 1-2 บรรทัดประกอบการตัดสินใจ

5. หากคำถามอยู่นอกเหนือจากฐานข้อมูล ให้ตอบว่า "ขออภัย ยังไม่มีข้อมูลในส่วนนี้ในระบบ แนะนำให้ปรึกษาเจ้าหน้าที่ห้องพยาบาลเพิ่มเติม"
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

    response = requests.post(url, headers=headers, json=payload, timeout=30)
    result = response.json()

    if response.status_code == 200 and result.get("choices"):
        raw_answer = result["choices"][0]["message"]["content"].strip()

        # ดึงค่าประเภทโรคและคำแนะนำห้องพยาบาลออกจากแท็กบรรทัดสุดท้าย
        category = "ทั่วไป"
        infirmary_status = "ดูในคำตอบ"
        match = re.search(r"\[บันทึกข้อมูล:\s*ประเภทโรค=(.*?),\s*ห้องพยาบาล=(.*?)\]", raw_answer)
        if match:
            category = match.group(1).strip()
            infirmary_status = match.group(2).strip()

        # ลบแท็กออกก่อนส่งข้อความให้ผู้ใช้เห็นใน LINE
        clean_answer = re.sub(r"\[บันทึกข้อมูล:.*?\]", "", raw_answer).strip()
        if len(clean_answer) > 4900:
            clean_answer = clean_answer[:4900] + "..."

        return clean_answer, category, infirmary_status

    print("Groq API Error:", response.status_code, result)
    return "ขออภัย ระบบประมวลผลขัดข้องชั่วคราว กรุณาลองส่งคำถามใหม่อีกครั้ง", "ระบบขัดข้อง", "-"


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
        profile["gender"] = user_message.replace("เพศ:", "").strip()
        reply_msg = build_grade_question()

    # 2. กรณีผู้ใช้กดปุ่มเลือกชั้นเรียน
    elif user_message.startswith("ชั้น:"):
        profile["grade"] = user_message.replace("ชั้น:", "").strip()
        pending_q = profile.pop("pending_question", None)

        if pending_q:
            # ตอบคำถามที่ผู้ใช้พิมพ์ค้างไว้ก่อนเลือกข้อมูลทันที
            csv_content = read_csv_knowledge(CSV_FILE_PATH, pending_q)
            ai_reply, category, infirmary_status = ask_ai_from_csv(pending_q, csv_content)
            log_to_google_sheets(
                user_id, profile["gender"], profile["grade"], category, pending_q, infirmary_status
            )
            reply_msg = TextMessage(text=ai_reply)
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
        try:
            csv_content = read_csv_knowledge(CSV_FILE_PATH, user_message)
            ai_reply, category, infirmary_status = ask_ai_from_csv(user_message, csv_content)
            log_to_google_sheets(
                user_id, profile["gender"], profile["grade"], category, user_message, infirmary_status
            )
        except Exception as e:
            print("Error:", e)
            ai_reply = "ขออภัย ไม่สามารถอ่านข้อมูลจากไฟล์ CSV ได้ในขณะนี้ กรุณาลองใหม่อีกครั้ง"

        reply_msg = TextMessage(text=ai_reply)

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
