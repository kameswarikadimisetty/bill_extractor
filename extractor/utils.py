"""
utils.py
---------
Utility functions for cleaning numeric/currency/date fields.
"""

import re
from dateutil import parser


def extract_float(text):
    """Extract float from text safely."""
    text = text.replace(",", "").replace("$", "")
    match = re.findall(r"\d+\.\d+|\d+", text)
    if match:
        return float(match[-1])
    return None


def extract_date(text):
    """Try to parse date/time from text."""
    try:
        dt = parser.parse(text, fuzzy=True)
        return dt.strftime("%d/%m/%Y %I:%M%p")
    except Exception:
        return None


def clean_text(text):
    """Normalize text spacing and remove special chars."""
    return re.sub(r"[^A-Za-z0-9\s.$:%/-]", "", text).strip()
