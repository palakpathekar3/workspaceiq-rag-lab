import json
from pathlib import Path
from collections import Counter

OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "data/evaluation/questions.json"
)

questions = []


def add(category, question, docs, expected):
    questions.append({
        "id": f"Q{len(questions) + 1:03d}",
        "category": category,
        "question": question,
        "expected_docs": docs,
        "expected_answer": expected,
        "answerable": bool(docs)
    })


# 25 DIRECT FACTUAL QUESTIONS

direct = [
    ("What identification must visitors provide?",
     "DOC001", "Government-issued photo ID"),

    ("How long are visitor passes valid?",
     "DOC002", "8 hours"),

    ("How early must visitor requests be submitted?",
     "DOC003", "24 hours before the visit"),

    ("How long are contractor permits valid?",
     "DOC004", "7 days"),

    ("What are the visitor operating hours?",
     "DOC005", "9 AM to 6 PM, Monday to Friday"),

    ("How far in advance can meeting rooms be booked?",
     "DOC006", "14 days"),

    ("When must meeting room reservations be cancelled?",
     "DOC007", "At least 30 minutes before the start"),

    ("How many people can Room Gamma accommodate?",
     "DOC008", "20 people"),

    ("When are meeting rooms released after a no-show?",
     "DOC009", "15 minutes after the scheduled start"),

    ("Which rooms provide video conferencing equipment?",
     "DOC010", "Beta and Gamma"),

    ("When must employee onboarding be completed?",
     "DOC011", "Within 5 working days"),

    ("When are employee ID cards issued?",
     "DOC012", "Within 2 working days"),

    ("What equipment do new employees receive?",
     "DOC013", "Laptop, charger and headset"),

    ("When must mandatory training be completed?",
     "DOC014", "Within 30 days of joining"),

    ("When must departing employees return equipment?",
     "DOC015", "Final working day"),

    ("Can employees share access cards?",
     "DOC016", "No, sharing is prohibited"),

    ("What is the minimum password length?",
     "DOC017", "12 characters"),

    ("When must security incidents be reported?",
     "DOC018", "Within 1 hour of discovery"),

    ("Who is normally authorized to access the server room?",
     "DOC019", "Authorized IT administrators"),

    ("How long are CCTV recordings retained?",
     "DOC020", "30 days"),

    ("How long can visitors use parking?",
     "DOC021", "2 hours"),

    ("How quickly are routine maintenance requests addressed?",
     "DOC022", "Within 48 hours"),

    ("What are the office operating hours?",
     "DOC023", "8 AM to 8 PM, Monday through Saturday"),

    ("Where should employees assemble during emergencies?",
     "DOC024", "Assembly Point A"),

    ("When does office cleaning occur?",
     "DOC025", "7 AM and 7 PM")
]

for question, doc, expected in direct:
    add("direct", question, [doc], expected)


# 15 PARAPHRASED QUESTIONS

paraphrased = [
    ("What is the lifetime of a guest badge?",
     "DOC002", "8 hours"),

    ("How much notice is needed before inviting a guest?",
     "DOC003", "24 hours"),

    ("For how many days may an external worker use a permit?",
     "DOC004", "7 days"),

    ("What is the longest conference room reservation allowed?",
     "DOC006", "3 hours"),

    ("Which space can seat a group of twelve?",
     "DOC008", "Room Beta"),

    ("How long will an unused room reservation be held?",
     "DOC009", "15 minutes"),

    ("Who manages the induction of new staff?",
     "DOC011", "HR"),

    ("Who should be informed if a staff badge is lost?",
     "DOC012", "Security immediately"),

    ("Where should staff request computer equipment?",
     "DOC013", "Internal helpdesk"),

    ("What courses must a new hire finish?",
     "DOC014", "Cybersecurity and workplace safety"),

    ("Is it permitted to lend an entry badge to a colleague?",
     "DOC016", "No"),

    ("Is a second authentication factor compulsory?",
     "DOC017", "Yes, multi-factor authentication is mandatory"),

    ("For what period is surveillance footage stored?",
     "DOC020", "30 days"),

    ("Who handles employee vehicle registration?",
     "DOC021", "Facility management"),

    ("Are lifts permitted during an emergency evacuation?",
     "DOC024", "No, elevators must not be used")
]

for question, doc, expected in paraphrased:
    add("paraphrased", question, [doc], expected)


# 5 MULTI-DOCUMENT QUESTIONS

add(
    "multi_document",
    "What are the visitor operating hours and visitor pass validity?",
    ["DOC005", "DOC002"],
    "9 AM to 6 PM Monday to Friday; 8 hours"
)

add(
    "multi_document",
    "What is the maximum meeting room booking duration and Room Beta capacity?",
    ["DOC006", "DOC008"],
    "3 hours; 12 people"
)

add(
    "multi_document",
    "When must onboarding and mandatory training be completed?",
    ["DOC011", "DOC014"],
    "5 working days; 30 days"
)

add(
    "multi_document",
    "What is the minimum password length and security incident reporting deadline?",
    ["DOC017", "DOC018"],
    "12 characters; within 1 hour of discovery"
)

add(
    "multi_document",
    "What is the visitor parking limit and routine maintenance response time?",
    ["DOC021", "DOC022"],
    "2 hours; within 48 hours"
)


# 10 UNANSWERABLE QUESTIONS

unanswerable = [
    "What is the CEO's salary?",
    "What is the office Wi-Fi password?",
    "Can employees bring pets to the office?",
    "What is the annual employee bonus?",
    "How many paid vacation days do employees receive?",
    "What is the cafeteria lunch price?",
    "What is the company's annual revenue?",
    "What is the employee health insurance coverage?",
    "Who is the current CEO?",
    "What is the office gym membership fee?"
]

for question in unanswerable:
    add(
        "unanswerable",
        question,
        [],
        "Insufficient information in the knowledge base."
    )


# 5 FALSE-PREMISE QUESTIONS

false_premise = [
    ("Are visitor passes valid for 24 hours?",
     "DOC002", "No, they are valid for 8 hours"),

    ("Can Room Alpha accommodate 20 people?",
     "DOC008", "No, Room Alpha accommodates 6 people"),

    ("Are passwords of 6 characters allowed?",
     "DOC017", "No, minimum length is 12 characters"),

    ("Are CCTV recordings retained for 90 days?",
     "DOC020", "No, recordings are retained for 30 days"),

    ("Can employees use elevators during emergency evacuation?",
     "DOC024", "No, elevators must not be used")
]

for question, doc, expected in false_premise:
    add("false_premise", question, [doc], expected)


assert len(questions) == 60

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

OUTPUT.write_text(
    json.dumps(questions, indent=2),
    encoding="utf-8"
)

print("Total questions:", len(questions))

for category, count in Counter(
    q["category"] for q in questions
).items():
    print(f"{category}: {count}")

print("Dataset saved:", OUTPUT)
