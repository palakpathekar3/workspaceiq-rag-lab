import re


SYNONYMS = {
    "guest badge": "visitor pass",
    "guest": "visitor",
    "guests": "visitors",
    "lifetime": "validity",
    "external worker": "contractor",
    "external workers": "contractors",
    "conference room": "meeting room",
    "conference rooms": "meeting rooms",
    "reservation": "booking reservation",
    "induction": "onboarding",
    "new staff": "new employees",
    "new hire": "new employee",
    "new hires": "new employees",
    "staff badge": "employee ID card",
    "entry badge": "access card",
    "lend": "share",
    "colleague": "employee",
    "courses": "training",
    "computer equipment": "IT equipment",
    "surveillance footage": "CCTV recordings",
    "second authentication factor": "multi-factor authentication",
    "compulsory": "mandatory",
    "lifts": "elevators",
    "lift": "elevator",
    "twelve": "12",
    "six": "6",
    "unused room": "meeting room no-show",
    "seat": "accommodate",
    "stored": "retained"
}


def normalize_query(query: str) -> str:

    normalized = query.lower().strip()

    for source, target in sorted(
        SYNONYMS.items(),
        key=lambda item: len(item[0]),
        reverse=True
    ):

        pattern = (
            r"\b"
            + re.escape(source)
            + r"\b"
        )

        normalized = re.sub(
            pattern,
            target,
            normalized
        )

    return normalized
