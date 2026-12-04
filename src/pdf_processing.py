import io
import re

import fitz
import pytesseract
from PIL import Image


def extract_pdfs(
    pdf_payloads,
    ocr_enabled=True,
    ocr_language="eng",
    ocr_dpi=250,
    min_native_text_chars=30,
):
    """
    Extract pages from (filename, bytes) pairs uploaded through Streamlit.

    Text-based pages use PyMuPDF. Image-based pages with little selectable
    text use Tesseract OCR. Output remains compatible with the existing
    segment_document() and create_adaptive_chunks() functions.
    """
    all_pages = []
    extraction_errors = []

    for filename, pdf_bytes in pdf_payloads:
        doc = None
        try:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")

            if doc.needs_pass:
                extraction_errors.append({
                    "source": filename,
                    "page": None,
                    "error": "Password-protected PDF",
                })
                continue

            for page_number, page in enumerate(doc, start=1):
                try:
                    page_data = page.get_text("dict", sort=True)
                    blocks = []
                    image_count = 0

                    for block in page_data["blocks"]:
                        if block["type"] == 0:
                            lines = []
                            font_sizes = []
                            font_names = []
                            font_flags = []

                            for line in block["lines"]:
                                line_text = ""
                                for span in line["spans"]:
                                    line_text += span["text"]
                                    font_sizes.append(span["size"])
                                    font_names.append(span["font"])
                                    font_flags.append(span["flags"])
                                if line_text.strip():
                                    lines.append(line_text.strip())

                            block_text = "\n".join(lines).strip()
                            if block_text:
                                blocks.append({
                                    "text": block_text,
                                    "bbox": block["bbox"],
                                    "font_sizes": font_sizes,
                                    "font_names": font_names,
                                    "font_flags": font_flags,
                                })
                        elif block["type"] == 1:
                            image_count += 1

                    native_text = "\n".join(
                        block["text"] for block in blocks
                    ).strip()
                    ocr_used = False

                    # Only OCR pages containing images and too little
                    # selectable text. Normal text PDFs stay on PyMuPDF.
                    should_run_ocr = (
                        ocr_enabled
                        and image_count > 0
                        and len(native_text) < min_native_text_chars
                    )

                    if should_run_ocr:
                        try:
                            pix = page.get_pixmap(
                                dpi=ocr_dpi,
                                colorspace=fitz.csRGB,
                                alpha=False,
                            )
                            page_image = Image.open(
                                io.BytesIO(pix.tobytes("png"))
                            ).convert("RGB")

                            ocr_text = pytesseract.image_to_string(
                                page_image,
                                lang=ocr_language,
                                config="--psm 3",
                            ).strip()

                            if ocr_text:
                                # Replace sparse native text so OCR output
                                # is not duplicated with partial text.
                                blocks = [{
                                    "text": ocr_text,
                                    "bbox": (
                                        0,
                                        0,
                                        page.rect.width,
                                        page.rect.height,
                                    ),
                                    "font_sizes": [],
                                    "font_names": [],
                                    "font_flags": [],
                                }]
                                ocr_used = True

                        except Exception as ocr_exc:
                            extraction_errors.append({
                                "source": filename,
                                "page": page_number,
                                "error": f"OCR failed: {ocr_exc}",
                            })

                    all_pages.append({
                        "source": filename,
                        "page": page_number,
                        "blocks": blocks,
                        "has_text": any(
                            block["text"].strip() for block in blocks
                        ),
                        "image_count": image_count,
                        "ocr_used": ocr_used,
                    })

                except Exception as exc:
                    extraction_errors.append({
                        "source": filename,
                        "page": page_number,
                        "error": str(exc),
                    })

        except Exception as exc:
            extraction_errors.append({
                "source": filename,
                "page": None,
                "error": str(exc),
            })
        finally:
            if doc is not None:
                doc.close()

    return all_pages, extraction_errors


def normalize_text(text):
    text = text.replace("\u00a0", " ")
    text = text.replace("\t", " ")
    text = re.sub(r"[ ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def segment_document(structured_pages):
    content_units = []

    for page_data in structured_pages:
        source = page_data["source"]
        page_number = page_data["page"]

        for block_index, block in enumerate(page_data["blocks"]):
            text = normalize_text(block["text"])
            if not text:
                continue

            paragraphs = re.split(r"\n\s*\n", text)
            for paragraph in paragraphs:
                lines = [
                    line.strip()
                    for line in paragraph.split("\n")
                    if line.strip()
                ]
                current_lines = []

                for line in lines:
                    is_bullet = bool(re.match(
                        r"^([-*•▪◦‣]|\d+[.)]|[a-zA-Z][.)])\s+",
                        line,
                    ))

                    if is_bullet:
                        if current_lines:
                            content_units.append({
                                "source": source,
                                "page": page_number,
                                "block_id": block_index,
                                "text": " ".join(current_lines),
                            })
                            current_lines = []

                        content_units.append({
                            "source": source,
                            "page": page_number,
                            "block_id": block_index,
                            "text": line,
                        })
                    else:
                        current_lines.append(line)

                if current_lines:
                    content_units.append({
                        "source": source,
                        "page": page_number,
                        "block_id": block_index,
                        "text": " ".join(current_lines),
                    })

    return content_units


def split_into_sentences(text):
    text = normalize_text(text)
    if not text:
        return []

    sentences = re.split(
        r'(?<=[.!?])\s+(?=[A-Z0-9"“(\[])',
        text,
    )
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def create_adaptive_chunks(
    content_units,
    tokenizer,
    target_tokens=200,
    max_tokens=240,
    overlap_tokens=30,
    model_max_tokens=256,
):
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)

    if max_tokens > model_max_tokens:
        raise ValueError("Chunk size exceeds model limit.")

    content_limit = min(max_tokens, model_max_tokens - special_tokens)
    if target_tokens > content_limit:
        raise ValueError("Target exceeds available content limit.")
    if overlap_tokens >= target_tokens:
        raise ValueError("Overlap must be smaller than target.")

    chunks = []
    current_texts = []
    current_pages = []
    current_source = None

    def count_tokens(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    def save_chunk():
        if not current_texts:
            return

        text = " ".join(current_texts).strip()
        pages = sorted(set(current_pages))
        actual_count = len(tokenizer.encode(text, add_special_tokens=True))

        if actual_count > model_max_tokens:
            raise ValueError("Chunk exceeds model sequence limit.")

        chunks.append({
            "chunk_id": len(chunks) + 1,
            "source": current_source,
            "page_start": min(pages),
            "page_end": max(pages),
            "pages": pages,
            "section": None,
            "text": text,
            "token_count": actual_count,
        })

    def get_overlap(texts, pages):
        overlap_texts = []
        overlap_pages = []

        for text, page in zip(reversed(texts), reversed(pages)):
            candidate = [text] + overlap_texts
            if count_tokens(" ".join(candidate)) > overlap_tokens:
                break
            overlap_texts.insert(0, text)
            overlap_pages.insert(0, page)

        return overlap_texts, overlap_pages

    for unit in content_units:
        source = unit["source"]
        page = unit["page"]

        if current_source is not None and source != current_source:
            save_chunk()
            current_texts = []
            current_pages = []
            current_source = None

        current_source = source

        for sentence in split_into_sentences(unit["text"]):
            sentence = sentence.strip()
            if not sentence:
                continue

            sentence_size = count_tokens(sentence)

            if sentence_size > content_limit:
                save_chunk()
                current_texts = []
                current_pages = []

                step_size = content_limit - overlap_tokens
                if step_size <= 0:
                    raise ValueError("Invalid overlap configuration.")

                sentence_ids = tokenizer.encode(
                    sentence,
                    add_special_tokens=False,
                )

                for start in range(0, len(sentence_ids), step_size):
                    piece_ids = sentence_ids[start:start + content_limit]
                    piece = tokenizer.decode(
                        piece_ids,
                        skip_special_tokens=True,
                    ).strip()

                    if piece:
                        piece_count = len(tokenizer.encode(
                            piece,
                            add_special_tokens=True,
                        ))
                        chunks.append({
                            "chunk_id": len(chunks) + 1,
                            "source": source,
                            "page_start": page,
                            "page_end": page,
                            "pages": [page],
                            "section": None,
                            "text": piece,
                            "token_count": piece_count,
                        })

                    if start + content_limit >= len(sentence_ids):
                        break
                continue

            candidate_texts = current_texts + [sentence]
            candidate_size = count_tokens(" ".join(candidate_texts))

            if current_texts and candidate_size > target_tokens:
                previous_texts = current_texts.copy()
                previous_pages = current_pages.copy()
                save_chunk()

                current_texts, current_pages = get_overlap(
                    previous_texts,
                    previous_pages,
                )

                while current_texts and count_tokens(
                    " ".join(current_texts + [sentence])
                ) > content_limit:
                    current_texts.pop(0)
                    current_pages.pop(0)

            current_texts.append(sentence)
            current_pages.append(page)

    save_chunk()
    return chunks
