import streamlit as st
from PIL import Image
import pytesseract
import pandas as pd
import re
import io
import cv2
import numpy as np

# Path to Tesseract (update if needed)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

st.set_page_config(page_title="🧾 Bill Extractor", layout="wide")
st.title("🧾 Smart Bill Data Extractor")
st.caption("Upload a bill or receipt image to automatically extract structured data.")

# --------------------------------------------
# Preprocessing Function
# --------------------------------------------
def preprocess_image(image_bytes):
    """Enhance image for better OCR."""
    file_bytes = np.asarray(bytearray(image_bytes.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, h=30)
    blur = cv2.GaussianBlur(gray, (3,3), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((1,1), np.uint8)
    processed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    return processed

# --------------------------------------------
# Parsing Function
# --------------------------------------------
def parse_bill_text(text):
    """Extract merchant, invoice, items, and totals from OCR text."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    merchant = None
    invoice = None
    date_time = None
    items = []
    subtotal = tax = total = cash = None

    for line in lines:
        # Merchant Name (first uppercase line)
        if not merchant and re.match(r"^[A-Z ]{3,}$", line):
            merchant = line

        # Invoice line
        if "Invoice" in line:
            match = re.search(r"#?(\d+)", line)
            if match:
                invoice = match.group(1)
            date_match = re.search(r"\d{2}/\d{2}/\d{4}", line)
            if date_match:
                date_time = date_match.group(0)

        # Items (Format like: ITEM QTY PRICE)
        if re.search(r"\$\d+\.\d+", line):
            parts = re.split(r"\s{2,}|\t", line)
            if len(parts) == 1:
                # handle missing spacing between qty and price
                match = re.match(r"([A-Za-z ]+)\s+(\d+)?\s*\$?(\d+\.\d+)", parts[0])
                if match:
                    item = match.group(1).strip()
                    qty = match.group(2) if match.group(2) else "1"
                    price = match.group(3)
                    items.append({"Item": item, "Qty": qty, "Price ($)": price})
            elif len(parts) >= 2:
                item = parts[0]
                qty_price = re.findall(r"\d+|\$\d+\.\d+", parts[1])
                qty = qty_price[0] if qty_price else "1"
                price = qty_price[-1].replace("$", "") if qty_price else ""
                items.append({"Item": item, "Qty": qty, "Price ($)": price})

        # Totals
        if "SUBTOTAL" in line.upper():
            subtotal = re.search(r"\d+\.\d+", line).group()
        if "TAX" in line.upper():
            tax = re.search(r"\d+\.\d+", line).group()
        if "TOTAL" in line.upper():
            total = re.search(r"\d+\.\d+", line).group()
        if "CASH" in line.upper():
            cash = re.search(r"\d+\.\d+", line).group()

    return {
        "Merchant": merchant,
        "Invoice": invoice,
        "DateTime": date_time,
        "Items": items,
        "Subtotal": subtotal,
        "Tax": tax,
        "Total": total,
        "Cash": cash
    }

# --------------------------------------------
# File Upload
# --------------------------------------------
uploaded_file = st.file_uploader("📂 Upload a Bill Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    st.image(uploaded_file, caption="Uploaded Bill", use_container_width=True)

    processed_img = preprocess_image(uploaded_file)
    text = pytesseract.image_to_string(processed_img, config="--oem 3 --psm 6")

    parsed = parse_bill_text(text)

    if parsed["Merchant"]:
        st.markdown(f"### 🏪 Merchant: **{parsed['Merchant']}**")
    if parsed["Invoice"]:
        st.markdown(f"**🧾 Invoice #:** {parsed['Invoice']}")
    if parsed["DateTime"]:
        st.markdown(f"**📅 Date:** {parsed['DateTime']}")

    if parsed["Items"]:
        st.markdown("### 🛒 Purchased Items")
        df = pd.DataFrame(parsed["Items"])
        st.dataframe(df, use_container_width=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if parsed["Subtotal"]:
            st.metric("Subtotal ($)", parsed["Subtotal"])
    with col2:
        if parsed["Tax"]:
            st.metric("Tax ($)", parsed["Tax"])
    with col3:
        if parsed["Total"]:
            st.metric("Total ($)", parsed["Total"])
    with col4:
        if parsed["Cash"]:
            st.metric("Cash ($)", parsed["Cash"])

else:
    st.info("👆 Upload a bill image to extract details.")
