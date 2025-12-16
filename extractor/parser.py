"""
parser.py
----------
Parses OCR text lines into structured fields and item tables.
"""

import re
import pandas as pd
from .utils import extract_float, extract_date, clean_text
import re

def parse_text_to_fields(text: str) -> dict:
    """
    Parses raw OCR text into structured key–value fields commonly found on bills.
    
    Args:
        text (str): Raw OCR output from pytesseract.
    
    Returns:
        dict: A dictionary with extracted field names and values.
    """
    try:
        fields = {}

        # Normalize text for consistent parsing
        text = text.replace(":", " : ").replace("\n", " ").replace("\t", " ")
        text = re.sub(r'\s+', ' ', text).strip().lower()

        # Common fields and their regex patterns
        patterns = {
            "invoice_no": r"(invoice\s*(no|number)\s*[:\-]?\s*)([a-z0-9\-\/]+)",
            "invoice_date": r"(date\s*[:\-]?\s*)(\d{1,2}[\/\-\.\s]\d{1,2}[\/\-\.\s]\d{2,4})",
            "gstin": r"(gstin\s*[:\-]?\s*)([0-9a-z]{15})",
            "bill_to": r"(bill\s*to\s*[:\-]?\s*)([a-z\s]+)",
            "total_amount": r"(total\s*(amount|rs|inr)?\s*[:\-]?\s*)(\d+[.,]?\d*)",
            "sub_total": r"(sub\s*total\s*[:\-]?\s*)(\d+[.,]?\d*)",
            "tax_amount": r"(tax|gst|cgst|sgst|igst)\s*(amount|rs|inr)?\s*[:\-]?\s*(\d+[.,]?\d*)",
            "phone": r"(phone|mobile|contact)\s*[:\-]?\s*(\+?\d{10,12})",
            "email": r"([a-z0-9\._]+@[a-z0-9\.-]+\.[a-z]{2,})",
        }

        # Extract values for each field
        for field, pattern in patterns.items():
            match = re.search(pattern, text)
            if match:
                # Pick last group as the main value (avoid label text)
                fields[field] = match.groups()[-1].strip()

        # Fallback: find currency-like totals if no "total" found
        if "total_amount" not in fields:
            money_matches = re.findall(r"rs\.?\s?[\d,]+\.\d{2}", text)
            if money_matches:
                fields["total_amount"] = money_matches[-1]

        return fields

    except Exception as e:
        print(f"[ERROR] Parsing failed: {e}")
        return {}



def parse_header(text_lines):
    """Extract merchant name, invoice number, and date."""
    merchant = text_lines[0].strip() if text_lines else ""
    invoice = None
    date_time = None

    for line in text_lines:
        if "invoice" in line.lower():
            inv_match = re.search(r"invoice\s*#?\s*(\w+)", line, re.IGNORECASE)
            if inv_match:
                invoice = inv_match.group(1)
        date_candidate = extract_date(line)
        if date_candidate:
            date_time = date_candidate

    return {
        "Merchant": merchant,
        "Invoice": invoice,
        "DateTime": date_time,
    }


def parse_items(text_lines):
    """Extract item lines and prices."""
    item_pattern = re.compile(r"([A-Za-z ]+)\s+([\d.]+)?\s*\$?\s*([\d.]+)$")
    items = []

    for line in text_lines:
        line = clean_text(line)
        match = item_pattern.search(line)
        if match:
            name = match.group(1).strip()
            qty = match.group(2)
            price = match.group(3)
            if qty is None or qty == "":
                qty = "1"
            items.append({
                "Item": name,
                "Qty": float(qty),
                "Price": float(price)
            })
    return pd.DataFrame(items)


def parse_totals(text_lines):
    """Extract subtotal, tax, total."""
    totals = {"Subtotal": None, "Tax": None, "Total": None}
    for line in text_lines:
        if "subtotal" in line.lower():
            totals["Subtotal"] = extract_float(line)
        elif "tax" in line.lower():
            totals["Tax"] = extract_float(line)
        elif "total" in line.lower():
            totals["Total"] = extract_float(line)
    return totals


def parse_bill_text(raw_text):
    """Full pipeline: header, items, totals."""
    text_lines = [ln for ln in raw_text.split("\n") if ln.strip()]
    header = parse_header(text_lines)
    items_df = parse_items(text_lines)
    totals = parse_totals(text_lines)
    return header, items_df, totals
