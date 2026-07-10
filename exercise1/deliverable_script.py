import sys
import time
import base64
import os
import pytesseract
from PIL import Image, ImageOps
from groq import Groq
import jiwer

pytesseract.pytesseract.tesseract_cmd = r"C:/Program Files/Tesseract-OCR/tesseract.exe"

API_KEY = "MY_API_KEY"
client = Groq(api_key=API_KEY)


def encode_image(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def run_ocr_pipeline(image_path, ground_truth=None):
    print(f"\n{'='*60}\nDOCUMENT: {image_path}\n{'='*60}")

    # ---------- 1. Traditional OCR (Tesseract) ----------
    start = time.time()
    img = Image.open(image_path).convert("L")   
    img = ImageOps.autocontrast(img)             
    tess_text = pytesseract.image_to_string(img).strip()
    tess_time = time.time() - start

    # ---------- 2. VLM OCR (Groq) ----------
    start = time.time()
    b64 = encode_image(image_path)
    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Transcribe only the literal text visible in this image, "
                            "word for word. Do not describe the image, add commentary, "
                            "or summarize. Output the transcription only."
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"}
                }
            ]
        }],
        temperature=0,
        max_completion_tokens=2048,
    )
    vlm_text = response.choices[0].message.content.strip()
    vlm_time = time.time() - start

    print(f"\n--- TESSERACT OUTPUT ({tess_time:.2f}s) ---")
    print(tess_text)

    print(f"\n--- VLM OUTPUT ({vlm_time:.2f}s) ---")
    print(vlm_text)

    # ---------- 3. Compare ----------
    print("\n--- COMPARISON NOTES ---")
    print(f"Speed: Tesseract {tess_time:.2f}s vs VLM {vlm_time:.2f}s "
          f"({'Tesseract faster' if tess_time < vlm_time else 'VLM faster'})")

    if ground_truth:
        tess_wer = jiwer.process_words(ground_truth, tess_text).wer
        vlm_wer = jiwer.process_words(ground_truth, vlm_text).wer
        print(f"WER: Tesseract {tess_wer:.2f} vs VLM {vlm_wer:.2f} "
              f"({'Tesseract more accurate' if tess_wer < vlm_wer else 'VLM more accurate'})")

    # ---------- 4. Summarize both ----------
    tess_summary = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{
            "role": "user",
            "content": f"Summarize the key information from this document in "
                        f"3 bullet points:\n\n{tess_text}"
        }],
        temperature=0,
        max_completion_tokens=300,
    ).choices[0].message.content.strip()

    vlm_summary = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{
            "role": "user",
            "content": f"Summarize the key information from this document in "
                        f"3 bullet points:\n\n{vlm_text}"
        }],
        temperature=0,
        max_completion_tokens=300,
    ).choices[0].message.content.strip()

    print("\n--- SUMMARY FROM TESSERACT TEXT ---")
    print(tess_summary)

    print("\n--- SUMMARY FROM VLM TEXT ---")
    print(vlm_summary)

    return {
        "tesseract_text": tess_text,
        "vlm_text": vlm_text,
        "tesseract_time": tess_time,
        "vlm_time": vlm_time,
        "tesseract_summary": tess_summary,
        "vlm_summary": vlm_summary,
    }


if __name__ == "__main__":
    image_path = sys.argv[1]
    run_ocr_pipeline(image_path)