# -*- coding: utf-8 -*-
"""数据中台 · 入库管线单测（ingest.py）：切片 / txt / md / html / docx / pdf。"""
import contextlib
import shutil
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest import (chunk_text, parse_txt, parse_md, parse_html, parse_docx,
                    parse_pdf, build_chunks_from_file, PdfParseError)  # noqa: E402


@contextlib.contextmanager
def tmpdir():
    d = Path(tempfile.mkdtemp())
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---------------- 切片 ----------------

def test_chunk_text_paragraph_aggregation():
    text = "\n".join(f"段落{i}：" + "内容" * 10 for i in range(8))
    chunks = chunk_text(text, chunk_size=120, overlap=0)
    assert len(chunks) > 1
    assert all(len(c["content"]) <= 120 + 10 for c in chunks)  # 单段不超限（+余量）


def test_chunk_text_long_paragraph_hard_split():
    long = "字" * 500
    chunks = chunk_text(long, chunk_size=200, overlap=40)
    assert len(chunks) >= 3
    # 重叠：下一块开头 == 上一块结尾 40 字
    assert chunks[1]["content"][:40] == chunks[0]["content"][-40:]


def test_chunk_text_empty():
    assert chunk_text("", chunk_size=100) == []
    assert chunk_text("   \n\n  ", chunk_size=100) == []


# ---------------- 各格式解析 ----------------

def test_parse_txt_kv_lines():
    with tmpdir() as d:
        p = d / "m.txt"
        p.write_text("【参数】\n蓝牙版本：5.3\n续航时间：7小时\n", encoding="utf-8")
        chunks = parse_txt(p)
        assert [c["title"] for c in chunks] == ["蓝牙版本", "续航时间"]


def test_parse_md_strips_markup():
    with tmpdir() as d:
        p = d / "m.md"
        p.write_text("# 标题\n- 列表项一\n- 列表项二\n\n[链接文字](http://x) 正文\n", encoding="utf-8")
        text = parse_md(p)
        assert "标题" in text and "列表项一" in text
        assert "http://x" not in text and "[" not in text


def test_parse_html_extracts_text():
    with tmpdir() as d:
        p = d / "m.html"
        p.write_text("<html><body><h1>商品说明</h1><p>续航 7 小时</p></body></html>", encoding="utf-8")
        text = parse_html(p)
        assert "商品说明" in text and "续航 7 小时" in text


def test_parse_docx_paragraphs():
    xml = ('<?xml version="1.0"?>'
           '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
           '<w:body><w:p><w:r><w:t>续航时间：7小时</w:t></w:r></w:p>'
           '<w:p><w:r><w:t>充电时长：1.5小时</w:t></w:r></w:p></w:body></w:document>')
    with tmpdir() as d:
        p = d / "m.docx"
        with zipfile.ZipFile(p, "w") as z:
            z.writestr("word/document.xml", xml)
        paras = parse_docx(p)
        assert paras == ["续航时间：7小时", "充电时长：1.5小时"]


def _make_pdf(text):
    """构造极简文字型 PDF（FlateDecode + UTF-16BE Tj），仅供解析器测试。"""
    inner = b"\xfe\xff" + text.encode("utf-16-be")  # PDF 中文字符串惯例：UTF-16BE + BOM
    stream = zlib.compress(b"BT (" + inner + b") Tj ET")
    return (b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
            b"3 0 obj << /Type /Page /Parent 2 0 R /Contents 4 0 R >> endobj\n"
            b"4 0 obj << /Length " + str(len(stream)).encode() + b" >>\nstream\n"
            + stream + b"\nendstream\nendobj\ntrailer << /Root 1 0 R >>\n%%EOF")


def test_parse_pdf_text():
    with tmpdir() as d:
        p = d / "m.pdf"
        p.write_bytes(_make_pdf("耳机续航 7 小时"))
        text = parse_pdf(p)
        assert "耳机续航 7 小时" in text


def test_parse_pdf_no_stream_raises():
    with tmpdir() as d:
        p = d / "m.pdf"
        p.write_bytes(b"%PDF-1.4\nnot a real pdf with no streams\n%%EOF")
        try:
            parse_pdf(p)
        except PdfParseError as e:
            assert "OCR" in str(e)
        else:
            raise AssertionError("应抛 PdfParseError")


# ---------------- 统一入口 ----------------

def test_build_chunks_unique_titles():
    with tmpdir() as d:
        p = d / "spec.md"
        p.write_text("# 参数\n" + "\n".join(f"第{i}段" + "字" * 300 for i in range(3)), encoding="utf-8")
        chunks = build_chunks_from_file(p, source="manual2", chunk_size=200, overlap=40)
        assert len(chunks) > 3
        titles = [c["title"] for c in chunks]
        assert len(titles) == len(set(titles))  # doc_id 唯一


def test_build_chunks_source_default():
    with tmpdir() as d:
        p = d / "spec.md"
        p.write_text("内容" * 50, encoding="utf-8")
        chunks = build_chunks_from_file(p, chunk_size=80, overlap=20)
        assert chunks and all(c["source"] == "spec" for c in chunks)
