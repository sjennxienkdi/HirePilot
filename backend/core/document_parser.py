"""Document ingestion & parsing service for PDF, DOCX, and TXT files.

Production hardening based on real-world enterprise resume PDFs:
1. Visual Coordinate Reading Order: Uses PyMuPDF (`fitz`) `get_text("blocks")` sorted
   by quantized `(y0, x0)` visual coordinates rather than raw PDF stream order, fixing
   multi-column resumes whose headers appear mid/end-of-stream.
2. Watermark & Spaced-Label Normalization: Strips common template watermarks (e.g. "试用水印")
   and rejoins CJK spaced form labels (e.g. "姓 名" -> "姓名", "E m a i l" -> "Email").
3. Multimodal Vision OCR Fallback: When a PDF is an image-only scan (<25 embedded chars),
   automatically renders pages via PyMuPDF and invokes a Vision-capable LLM API when
   configured; otherwise raises a clear, actionable `DocumentParseError`.
4. Word (.docx) Full Extraction: Reads both paragraphs and tables with deduplication.
"""

from __future__ import annotations

import base64
import io
import re
from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

from backend.core.config import settings

try:
    import pymupdf as fitz  # PyMuPDF (>=1.24 recommended import)
except ImportError:
    try:
        import fitz  # type: ignore[no-redef]
    except ImportError:
        fitz = None


MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

WATERMARK_PATTERNS = (
    r"试\s*用\s*水\s*印",
    r"仅\s*供\s*参\s*考\s*水\s*印",
    r"简\s*历\s*模\s*板\s*水\s*印",
)


@dataclass
class ExtractedDocument:
    filename: str
    extension: str
    text: str
    page_count: int
    char_count: int
    warnings: list[str]
    ocr_used: bool = False


class DocumentParseError(ValueError):
    """Raised when an uploaded document cannot be parsed or contains no extractable text."""


def _normalize_text(raw: str) -> str:
    """Clean watermarks, spaced CJK form labels, and whitespace while preserving line structure."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]", "", text)

    # Strip template watermarks found in real resume builders
    for pat in WATERMARK_PATTERNS:
        text = re.sub(pat, "", text)

    # Normalize common letter-spaced Chinese/English resume form labels
    spaced_fixes = [
        (r"姓\s+名", "姓名"),
        (r"年\s+龄", "年龄"),
        (r"籍\s+贯", "籍贯"),
        (r"学\s+历", "学历"),
        (r"电\s+话", "电话"),
        (r"邮\s+箱", "邮箱"),
        (r"E\s*m\s*a\s*i\s*l", "Email"),
    ]
    for pat, repl in spaced_fixes:
        text = re.sub(pat, repl, text, flags=re.IGNORECASE)

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned: list[str] = []
    empty_run = 0
    for line in lines:
        if not line:
            empty_run += 1
            if empty_run <= 1:
                cleaned.append("")
        else:
            empty_run = 0
            cleaned.append(line)
    return "\n".join(cleaned).strip()


def _vision_ocr_pdf_pages(doc: "fitz.Document", max_pages: int = 5) -> str:
    """Use configured OpenAI-compatible Multimodal LLM to OCR image-only scanned PDF resumes."""
    if not settings.is_llm_configured:
        return ""
    try:
        from openai import OpenAI

        client = OpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=float(settings.llm_timeout),
        )
        extracted_pages: list[str] = []
        for idx in range(min(len(doc), max_pages)):
            pix = doc[idx].get_pixmap(dpi=150)
            b64 = base64.b64encode(pix.tobytes("png")).decode("ascii")
            resp = client.chat.completions.create(
                model=settings.llm_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "请完整、忠实地识别这张中文/英文简历图片中的全部文字内容，按原始段落和列表结构输出纯文本，严禁遗漏数据或编造内容。",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64}"},
                            },
                        ],
                    }
                ],
                temperature=0.0,
            )
            page_txt = (resp.choices[0].message.content or "").strip()
            if page_txt:
                extracted_pages.append(page_txt)
        return _normalize_text("\n\n".join(extracted_pages))
    except Exception:
        return ""


def _extract_pdf(content: bytes) -> tuple[str, int, list[str], bool]:
    warnings: list[str] = []
    text_chunks: list[str] = []
    page_count = 0
    ocr_used = False

    # Primary parser: PyMuPDF with visual coordinate block sorting
    if fitz is not None:
        try:
            with fitz.open(stream=content, filetype="pdf") as doc:
                page_count = len(doc)
                for page in doc:
                    blocks = page.get_text("blocks") or []
                    # Sort blocks top-to-bottom (quantized 10pt rows), then left-to-right
                    text_blocks = [b for b in blocks if len(b) >= 5 and str(b[4]).strip()]
                    text_blocks.sort(key=lambda b: (round(float(b[1]) / 10.0), float(b[0])))
                    page_text = "\n".join(str(b[4]).strip() for b in text_blocks)
                    if page_text.strip():
                        text_chunks.append(page_text)

                merged_attempt = _normalize_text("\n\n".join(text_chunks))
                if len(merged_attempt) < 25 and page_count >= 1:
                    # Scanned / image-only PDF detected -> attempt Vision OCR if live multimodal LLM configured
                    ocr_text = _vision_ocr_pdf_pages(doc)
                    if len(ocr_text) >= 25:
                        warnings.append(f"检测到纯图片扫描版 PDF（{page_count} 页），已自动启用多模态 Vision OCR 提取文本。")
                        return ocr_text, page_count, warnings, True
        except Exception as exc:
            warnings.append(f"PyMuPDF 解析降级，自动切换 pypdf: {exc}")

    # Fallback parser: pypdf
    if not text_chunks:
        try:
            reader = PdfReader(io.BytesIO(content))
            page_count = len(reader.pages)
            for page in reader.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    text_chunks.append(page_text)
        except Exception as exc:
            raise DocumentParseError(f"PDF 文件损坏或受加密保护，无法读取: {exc}") from exc

    merged = _normalize_text("\n\n".join(text_chunks))
    if len(merged) < 25:
        raise DocumentParseError(
            f"检测到纯图片扫描版 PDF（共 {page_count} 页，无嵌入式文字层）。"
            "请在「模型与 Prompt」中配置支持多模态视觉的大模型 API（如 GPT-4o / Qwen-VL / Gemini）以自动触发 Vision OCR，或上传文字版 PDF / Word 文档。"
        )
    return merged, page_count, warnings, ocr_used


def _extract_docx(content: bytes) -> tuple[str, int, list[str]]:
    warnings: list[str] = []
    try:
        doc = DocxDocument(io.BytesIO(content))
    except Exception as exc:
        raise DocumentParseError(f"Word (.docx) 文件格式异常，无法解析: {exc}") from exc

    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text and para.text.strip():
            parts.append(para.text.strip())

    # Many resumes store info inside Word tables! Extract table rows cleanly.
    seen_cells: set[str] = set()
    for table in doc.tables:
        for row in table.rows:
            row_cells = []
            for cell in row.cells:
                val = cell.text.strip().replace("\n", " / ")
                if val and val not in seen_cells:
                    row_cells.append(val)
                    seen_cells.add(val)
            if row_cells:
                parts.append(" | ".join(row_cells))

    merged = _normalize_text("\n".join(parts))
    if len(merged) < 20:
        raise DocumentParseError("Word 文档内容为空或仅包含图片，未能提取到有效简历文本。")
    return merged, max(1, len(merged) // 1800 + 1), warnings


def _extract_txt(content: bytes) -> tuple[str, int, list[str]]:
    warnings: list[str] = []
    for enc in ("utf-8", "utf-8-sig", "gb18030", "gbk", "latin-1"):
        try:
            decoded = content.decode(enc)
            cleaned = _normalize_text(decoded)
            if len(cleaned) < 20:
                raise DocumentParseError("文本文件内容过短（少于20字），请检查后重新上传。")
            return cleaned, 1, warnings
        except UnicodeDecodeError:
            continue
    raise DocumentParseError("无法识别文本文件编码，请使用 UTF-8 编码保存。")


def extract_document(filename: str, content: bytes) -> ExtractedDocument:
    """Validate and extract normalized plain text from PDF, DOCX, TXT, or MD bytes."""
    if not content:
        raise DocumentParseError(f"文件 `{filename}` 为空文件。")
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise DocumentParseError(f"文件 `{filename}` 超过 15MB 上限，请压缩后再上传。")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DocumentParseError(
            f"不支持的文件格式 `{ext}`，当前支持 PDF (.pdf)、Word (.docx) 及文本 (.txt/.md)。"
        )

    ocr_used = False
    if ext == ".pdf":
        text, pages, warnings, ocr_used = _extract_pdf(content)
    elif ext == ".docx":
        text, pages, warnings = _extract_docx(content)
    else:
        text, pages, warnings = _extract_txt(content)

    return ExtractedDocument(
        filename=filename,
        extension=ext,
        text=text,
        page_count=pages,
        char_count=len(text),
        warnings=warnings,
        ocr_used=ocr_used,
    )
