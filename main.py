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
)

app = FastAPI()

load_dotenv(override=True)

# โหลดค่าจากไฟล์ .env
get_access_token = os.getenv("ACCESS_TOKEN")
get_channel_secret = os.getenv("CHANNEL_SECRET")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ตั้งค่าตำแหน่งไฟล์ CSV (ค้นหาในโฟลเดอร์เดียวกับ main.py อัตโนมัติ)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILENAME = os.getenv("DATA_FILE") or "health_data.csv"
CSV_FILE_PATH = os.path.join(BASE_DIR, CSV_FILENAME)

GROQ_MODEL = "openai/gpt-oss-120b"

configuration = Configuration(access_token=get_access_token)
handler = WebhookHandler(channel_secret=get_channel_secret)


# ==========================================
# 1. อ่านและจัดรูปแบบข้อมูลจากไฟล์ CSV
# ==========================================
MAX_CONTEXT_CHARS = 4500
MAX_MATCHED_ROWS = 5

def read_csv_knowledge(file_path: str, user_question: str = "") -> str:
    if not os.path.exists(file_path):
        print(f"Error: หาไฟล์ CSV ไม่เจอที่ -> {file_path}")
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
        r"(อาการ|โรค|วิธี|รักษา|แก้|ยังไง|อย่างไร|คืออะไร|ทำไง|ดีครับ|ดีคะ|ครับ|ค่ะ|\?)",
        " ",
        q_lower,
    )
    q_words = [w.strip() for w in cleaned_q.split() if len(w.strip()) >= 2]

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
                    score += 20 if j == 0 else 10
                for w in q_words:
                    if w in cell_lower:
                        score += 8 if j == 0 else 3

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
# 2. ส่งคำถามและข้อมูลจาก CSV ให้ AI ตอบ
# ==========================================
def ask_ai_from_csv(user_question: str, csv_context: str) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    system_prompt = f"""คุณคือผู้ช่วยตอบคำถามด้านสุขภาพผ่าน LINE Official Account
กติกาที่ต้องปฏิบัติตามอย่างเคร่งครัด:
1. ตอบคำถามโดยใช้ข้อมูลจาก "ฐานข้อมูลสุขภาพ (CSV)" ด้านล่างนี้เท่านั้น ห้ามนำความรู้จากภายนอกมาตอบ และห้ามคาดเดาข้อมูลที่ไม่มีระบุในตารางโดยเด็ดขาด
2. หากคำถามของผู้ใช้ไม่มีคำตอบหรืออยู่นอกเหนือจากข้อมูลในตาราง ให้ตอบกลับอย่างสุภาพว่า "ขออภัย ยังไม่มีข้อมูลในส่วนนี้ในระบบครับ" และแนะนำให้ปรึกษาแพทย์หรือผู้เชี่ยวชาญ
3. ใช้ภาษาไทยที่สุภาพ อ่านง่าย กระชับ เหมาะกับการอ่านบนหน้าจอมือถือ

=== ฐานข้อมูลสุขภาพ (CSV) ===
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
        answer = result["choices"][0]["message"]["content"].strip()
        if len(answer) > 4900:
            answer = answer[:4900] + "..."
        return answer

    print("Groq API Error:", result)
    return "ขออภัย ระบบประมวลผลขัดข้องชั่วคราว กรุณาลองส่งคำถามใหม่อีกครั้ง"


# ==========================================
# 3. รับ Webhook และส่งคำตอบกลับ LINE
# ==========================================
@app.post("/callback")
async def callback(request: Request, x_line_signature: str = Header(None)):
    body = await request.body()
    body_str = body.decode("utf-8")
    try:
        handler.handle(body_str, x_line_signature)
    except InvalidSignatureError:
        print("Invalid signature. Please check your channel access token/channel secret.")
        raise HTTPException(status_code=400, detail="Invalid signature.")

    return "OK"


@handler.add(MessageEvent, message=TextMessageContent)
def handle_message(event: MessageEvent):
    user_message = event.message.text.strip()

    try:
        csv_content = read_csv_knowledge(CSV_FILE_PATH, user_message)
        ai_reply = ask_ai_from_csv(user_message, csv_content)
    except Exception as e:
        print("Error:", e)
        ai_reply = "ขออภัย ไม่สามารถอ่านข้อมูลจากไฟล์ CSV ได้ในขณะนี้ กรุณาลองใหม่อีกครั้งครับ"

    with ApiClient(configuration) as api_client:
        line_bot_api = MessagingApi(api_client)
        line_bot_api.reply_message(
            ReplyMessageRequest(
                reply_token=event.reply_token,
                messages=[TextMessage(text=ai_reply)],
            )
        )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
