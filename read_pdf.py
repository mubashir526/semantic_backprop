import fitz  # PyMuPDF
import sys

def main():
    doc = fitz.open("Semantic Backprop for genetic SR (1).pdf")
    with open("pdf_text.txt", "w", encoding="utf-8") as f:
        for page in doc:
            f.write(page.get_text())

if __name__ == "__main__":
    main()
