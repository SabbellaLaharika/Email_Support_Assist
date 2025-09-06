from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
import pandas as pd
import re
import uuid
import uvicorn
import html
import os

app = FastAPI(title="AI Communication Assistant - Dev Server")

# Load CSV on startup
CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "sample_data.csv")
df = pd.read_csv(CSV_PATH)

# Ensure required columns exist; try common names
# Expect columns: id, from, subject, body, received_at (if missing we'll synthesize)
REQUIRED_COLS = ['id', 'from_email', 'subject', 'body', 'received_at']
# Try to normalize column names
col_map = {}
for c in df.columns:
    lc = c.strip().lower()
    if lc in ('id','message-id','message_id'):
        col_map[c] = 'id'
    elif lc in ('from','from_email','sender'):
        col_map[c] = 'from_email'
    elif lc in ('subject',):
        col_map[c] = 'subject'
    elif lc in ('body','message','content','text'):
        col_map[c] = 'body'
    elif lc in ('date','received_at','timestamp','time'):
        col_map[c] = 'received_at'
# rename
df = df.rename(columns=col_map)

# Fill missing columns
if 'id' not in df.columns:
    df['id'] = [str(uuid.uuid4()) for _ in range(len(df))]
if 'from_email' not in df.columns:
    df['from_email'] = ''
if 'subject' not in df.columns:
    df['subject'] = ''
if 'body' not in df.columns:
    df['body'] = ''
if 'received_at' not in df.columns:
    df['received_at'] = [datetime.utcnow().isoformat() for _ in range(len(df))]
else:
    # normalize date strings where possible
    df['received_at'] = df['received_at'].astype(str)

# In-memory DB
EMAILS: Dict[str, Dict[str, Any]] = {}

PHONE_RE = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?)?\d{6,12}")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
ORDER_RE = re.compile(r"\b(?:ORD|ORDER|TKT|CASE|INV)[- ]?\d{3,,}\b", re.IGNORECASE)

# simple sentiment keywords
NEG_WORDS = {"not working","cannot","can't","can not","failed","error","unable","urgent","asap","immediately","frustrat","angry","disappointed","down","outage"}
POS_WORDS = {"thanks","thank you","great","awesome","good","happy","appreciate","resolved","fixed"}

PRIORITY_KEYWORDS = {"immediately","urgent","asap","asap!","now","critical","cannot access","can't access","unable to access","down","outage"}

def simple_sentiment(text: str) -> str:
    t = text.lower()
    neg = any(w in t for w in NEG_WORDS)
    pos = any(w in t for w in POS_WORDS)
    if neg and not pos:
        return "negative"
    if pos and not neg:
        return "positive"
    return "neutral"

def simple_priority(text: str, subject: str) -> str:
    combined = (subject or "") + " " + (text or "")
    combined = combined.lower()
    return "urgent" if any(k in combined for k in PRIORITY_KEYWORDS) else "not_urgent"

def extract_entities(text: str) -> dict:
    phones = PHONE_RE.findall(text or "")
    emails = EMAIL_RE.findall(text or "")
    # crude order id extraction: numbers sequences or patterns
    orders = re.findall(r"\b(?:ORD|ORDER|ORDERID|INV|TKT)[- ]?\d{3,}\b", text or "", re.IGNORECASE)
    return {
        "phones": list(set(phones)),
        "emails": list(set(emails)),
        "orders": orders
    }

def build_draft(email_obj: dict, kb_context: Optional[List[str]] = None) -> str:
    # kb_context is a list of short snippets (we don't have RAG here)
    name = email_obj.get("from_email","")
    subj = email_obj.get("subject","")
    body = email_obj.get("body","")
    sentiment = email_obj.get("sentiment","neutral")
    entities = email_obj.get("entities",{})
    # empathy if negative
    start = ""
    if sentiment == "negative":
        start = "Hi,\n\nI'm sorry to hear about the trouble — thank you for reporting this. "
    else:
        start = "Hi,\n\nThanks for reaching out. "
    # reference product/order if present
    ref = ""
    if entities.get("orders"):
        ref = f"We received your reference {', '.join(entities.get('orders'))}. "
    # simple action suggestion
    action = "Could you please provide any screenshots or the exact error message? This will help us investigate quickly."
    draft = f"""{start}{ref}I’ve reviewed your message about \"{subj}\". {action}

Next steps:
1. I will investigate this on our side and reply with updates within 2 business hours.
2. If you prefer immediate escalation, reply to this message and we’ll route it to our engineering team.

Regards,
Support Team
"""
    return draft

# Initialize EMAILS
for _, row in df.iterrows():
    eid = str(row['id'])
    obj = {
        "id": eid,
        "from_email": str(row.get('from_email','') or ''),
        "subject": str(row.get('subject','') or ''),
        "body": str(row.get('body','') or ''),
        "received_at": str(row.get('received_at')),
        "status": "new"
    }
    obj["sentiment"] = simple_sentiment(obj["subject"] + " " + obj["body"])
    obj["priority"] = simple_priority(obj["body"], obj["subject"])
    obj["entities"] = extract_entities(obj["body"])
    obj["draft"] = None
    obj["sent_at"] = None
    EMAILS[eid] = obj

class EmailDTO(BaseModel):
    id: str
    from_email: str
    subject: str
    body: str
    received_at: str
    sentiment: Optional[str] = None
    priority: Optional[str] = None
    entities: Optional[dict] = None
    status: Optional[str] = None
    draft: Optional[str] = None

@app.get("/emails", response_model=List[EmailDTO])
def list_emails():
    # return sorted by priority -> urgent first, then received_at desc
    items = list(EMAILS.values())
    items.sort(key=lambda e: (0 if e.get("priority")=="urgent" else 1, -1), )
    return items

@app.get("/emails/{eid}", response_model=EmailDTO)
def get_email(eid: str):
    if eid not in EMAILS:
        raise HTTPException(status_code=404, detail="Email not found")
    return EMAILS[eid]

@app.post("/emails/{eid}/draft")
def generate_draft(eid: str):
    if eid not in EMAILS:
        raise HTTPException(status_code=404, detail="Email not found")
    e = EMAILS[eid]
    # For this demo use simple draft builder (no LLM)
    draft = build_draft(e)
    e["draft"] = draft
    e["status"] = "drafted"
    return {"id": eid, "draft": draft}

@app.post("/emails/{eid}/send")
def send_email(eid: str):
    if eid not in EMAILS:
        raise HTTPException(status_code=404, detail="Email not found")
    e = EMAILS[eid]
    if not e.get("draft"):
        raise HTTPException(status_code=400, detail="No draft to send. Generate draft first.")
    e["status"] = "sent"
    e["sent_at"] = datetime.utcnow().isoformat()
    return {"id": eid, "status": "sent", "sent_at": e["sent_at"]}

@app.get("/", include_in_schema=False)
def read_root():
    frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html")
    return FileResponse(frontend_path)

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    # Return a 204 No Content response to prevent 404 errors from browsers
    return Response(status_code=204)

@app.get("/stats")
def stats():
    now = datetime.utcnow()
    last24 = [e for e in EMAILS.values() if True]  # sample dataset; assume all within 24h
    total = len(EMAILS)
    resolved = sum(1 for e in EMAILS.values() if e.get("status")=="sent")
    pending = total - resolved
    by_sentiment = {}
    for e in EMAILS.values():
        s = e.get("sentiment","neutral")
        by_sentiment[s] = by_sentiment.get(s,0)+1
    by_priority = {}
    for e in EMAILS.values():
        p = e.get("priority","not_urgent")
        by_priority[p] = by_priority.get(p,0)+1
    return {
        "total": total,
        "last24h": len(last24),
        "resolved": resolved,
        "pending": pending,
        "by_sentiment": by_sentiment,
        "by_priority": by_priority
    }

if __name__ == "__main__":
    uvicorn.run("run_dev:app", host="0.0.0.0", port=8000, reload=True)