from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "documents"
DOCS_DIR.mkdir(parents=True, exist_ok=True)

documents = [
    ("Visitor Registration", "Visitors must register at reception with a valid government-issued photo ID and host name."),
    ("Visitor Pass Policy", "Visitor passes are valid for 8 hours and must be returned before leaving."),
    ("Visitor Approval", "Visitor requests must be submitted 24 hours before the visit and approved by the host."),
    ("Contractor Access", "Contractors must complete safety orientation. Access permits are valid for 7 days."),
    ("Visitor Operating Hours", "Visitors are allowed from 9 AM to 6 PM, Monday to Friday. Weekend visits require facility manager approval."),

    ("Meeting Room Booking", "Meeting rooms can be booked 14 days in advance. Maximum booking duration is 3 hours."),
    ("Meeting Room Cancellation", "Reservations must be cancelled at least 30 minutes before the scheduled start."),
    ("Meeting Room Capacity", "Room Alpha accommodates 6 people. Room Beta accommodates 12 people. Room Gamma accommodates 20 people."),
    ("Meeting Room No-Show", "Meeting rooms are released 15 minutes after the scheduled start if nobody checks in."),
    ("Meeting Room Equipment", "All meeting rooms provide Wi-Fi and whiteboards. Beta and Gamma provide video conferencing equipment."),

    ("Employee Onboarding", "New employees must complete onboarding within 5 working days. HR coordinates onboarding."),
    ("Employee ID Cards", "Employee ID cards are issued within 2 working days. Lost cards must be reported to security immediately."),
    ("IT Equipment Allocation", "New employees receive a laptop, charger and headset. Equipment requests go through the internal helpdesk."),
    ("Mandatory Training", "Cybersecurity and workplace safety training must be completed within 30 days of joining."),
    ("Employee Offboarding", "Departing employees must return equipment and ID cards on their final working day."),

    ("Access Control", "Employees must use their own access cards. Sharing access cards is prohibited."),
    ("Password Security", "Passwords must contain at least 12 characters. Multi-factor authentication is mandatory."),
    ("Security Incident Reporting", "Security incidents must be reported within 1 hour of discovery to the security operations team."),
    ("Restricted Area Access", "Server room access is limited to authorized IT administrators. Others require written IT manager approval."),
    ("CCTV Retention", "CCTV recordings are retained for 30 days. Only authorized security personnel may access footage."),

    ("Parking Policy", "Employees must register vehicles with facility management. Visitor parking is limited to 2 hours."),
    ("Maintenance Requests", "Routine maintenance requests are addressed within 48 hours. Emergency requests receive immediate response."),
    ("Office Operating Hours", "The office operates from 8 AM to 8 PM, Monday through Saturday. Sunday access requires approval."),
    ("Emergency Evacuation", "Employees must use designated emergency exits and assemble at Assembly Point A. Elevators must not be used."),
    ("Cleaning and Waste Management", "Office cleaning occurs twice daily at 7 AM and 7 PM. Electronic waste goes into designated collection bins.")
]

def generate_documents():
    for index, (title, content) in enumerate(documents, 1):
        doc_id = f"DOC{index:03d}"
        text = f"Document ID: {doc_id}\nTitle: {title}\n\n{content}\n"

        path = DOCS_DIR / f"{doc_id}.txt"
        path.write_text(text, encoding="utf-8")

        print(f"Created: {doc_id} - {title}")

    print(f"\nTotal documents created: {len(documents)}")

if __name__ == "__main__":
    generate_documents()
