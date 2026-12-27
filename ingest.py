# -*- coding: utf-8 -*-
"""数据中台 · 文档入库管线（解析 + 参数化切片）。

无第三方解析依赖（pypi 不可达环境的取舍，与项目「手写 BM25」风格一致）：
- .txt / .json 复用 db.py 的解析器（键值行细粒度切片）；
- .docx  标准库 zipfile + xml.etree 解出段落文本（docx 本质是 zip + XML）；
- .pdf   标准库 zlib 解 FlateDecode 流，抽取文本操作符（Tj/TJ）内容。
         纯文本型 PDF 可用；扫描件/图片型 PDF 会抛 PdfParseError，提示走 OCR；
- .md / .html 标准库逐行/html.parser 剥标记。

切片：先按段落聚合，段落超长再按 chunk_size 硬切 + overlap 重叠（保持段落完整性优先）。
所有函数纯函数、可单测。
"""
import html.parser as _htmlparser
import re
import zipfile
import zlib
from pathlib import Path
from xml.etree import ElementTree as ET


class PdfParseError(RuntimeError):
    """纯文本型 PDF 才能抽文本；扫描件/图片型 PDF 抛此错误（提示走 OCR）。"""


# ---------------------------------------------------------------- 切片

def chunk_text(text, chunk_size=200, overlap=40, title=""):
    """段落优先切片：段落累加到 chunk_size；单段超长硬切并保留 overlap。

    返回 [{title, content}]，title 沿用传入的节标题（或空）。
    """
    text = (text or "").strip()
    if not text:
        return []
    paras = [p.strip() for p in text.splitlines() if p.strip()]
    chunks = []
    buf = []
    size = 0
    for p in paras:
        if size + len(p) > chunk_size and buf:
            chunks.append(" ".join(buf))
            # 重叠：保留上一段结尾 overlap 字符
            if overlap > 0 and len(buf) > 1:
                tail = buf[-1][-overlap:]
                buf = [tail] if tail else []
            else:
                buf = []
            size = sum(len(x) for x in buf)
        if len(p) > chunk_size:  # 单段超长：硬切
            buf = []
            size = 0
            for i in range(0, len(p), chunk_size - overlap):
                pieces = [p[i:i + chunk_size]]
                chunks.append(" ".join(pieces))
        else:
            buf.append(p)
            size += len(p)
    if buf:
        chunks.append(" ".join(buf))
    return [{"title": title, "content": c} for c in chunks]


# ---------------------------------------------------------------- 解析器

def _split_kv(text):
    """「键：值」段落拆成一条条独立知识（检索粒度更细），其余按空行分块。"""
    out = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if not lines:
            continue
        head, body = lines[0].strip("【】"), lines[1:]
        if body and all(("：" in l) or (":" in l) for l in body):
            for l in body:
                key = re.split(r"[：:]", l, 1)[0].strip()
                out.append({"title": key, "content": l})
        else:
            out.append({"title": head, "content": " ".join(body)})
    return out


def parse_txt(path, chunk_size=0, overlap=0):
    """txt：沿用 db.parse_manual 的键值行切片（chunk_size=0 表示不硬切）。"""
    text = Path(path).read_text(encoding="utf-8")
    if chunk_size and chunk_size > 0:
        chunks = []
        for block in re.split(r"\n\s*\n", text):
            block = block.strip()
            if not block:
                continue
            lines = [l.strip() for l in block.splitlines() if l.strip()]
            if not lines:
                continue
            head = lines[0].strip("【】")
            body = "\n".join(lines[1:])
            if body and all(("：" in l) or (":" in l) for l in lines[1:]):
                for l in lines[1:]:
                    key = re.split(r"[：:]", l, 1)[0].strip()
                    chunks.append({"title": key, "content": l})
            else:
                chunks += chunk_text(body, chunk_size, overlap, title=head)
        return chunks
    return _split_kv(text)


def parse_docx(path):
    """docx = zip + XML：从 word/document.xml 抽段落文本。"""
    try:
        with zipfile.ZipFile(path) as z:
            xml = z.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError) as e:
        raise RuntimeError(f"无法解析 docx：{e}")
    root = ET.fromstring(xml)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paras = []
    for p in root.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"):
        texts = [t.text or "" for t in p.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t")]
        line = "".join(texts).strip()
        if line:
            paras.append(line)
    return paras


def _decode_pdf_str(b):
    """PDF 字符串字节 → 文本：探测 UTF-16BE/LE BOM、UTF-8，兜底 latin-1。"""
    if b.startswith(b"\xfe\xff"):
        try:
            return b[2:].decode("utf-16-be")
        except UnicodeDecodeError:
            pass
    if b.startswith(b"\xff\xfe"):
        try:
            return b[2:].decode("utf-16-le")
        except UnicodeDecodeError:
            pass
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return b.decode("latin-1")


def parse_pdf(path):
    """纯文本型 PDF 的极简抽取：解 FlateDecode 流 + 抽 Tj/TJ 文本（字节级）。

    只覆盖「文字型 PDF」这条主干；扫描件/图片型抛 PdfParseError（提示 OCR）。
    """
    data = Path(path).read_bytes()
    streams = re.findall(rb"stream\r?\n(.*?)endstream", data, re.S)
    if not streams:
        raise PdfParseError("PDF 内没有内容流（可能是扫描件/图片型 PDF，请先 OCR）")
    texts = []
    for raw in streams:
        raw = raw.rstrip(b"\r\n")
        try:
            raw = zlib.decompress(raw)
        except zlib.error:
            continue  # 非 FlateDecode 流（如未压缩/图片流），跳过
        for m in re.finditer(rb"\((?:[^()\\]|\\.)*\)\s*Tj", raw):
            s = re.search(rb"\(((?:[^()\\]|\\.)*)\)", m.group(0))
            if not s:
                continue
            inner = re.sub(rb"\\([()\\])", rb"\1", s.group(1))
            txt = _decode_pdf_str(inner)
            if txt.strip():
                texts.append(txt)
    if not texts:
        raise PdfParseError("PDF 文本层为空（扫描件/图片型 PDF，请先 OCR）")
    return " ".join(texts)


class _TextHTMLParser(_htmlparser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, d):
        if d.strip():
            self.parts.append(d.strip())


def parse_html(path):
    p = _TextHTMLParser()
    p.feed(Path(path).read_text(encoding="utf-8", errors="replace"))
    return " ".join(p.parts)


def parse_md(path):
    """markdown：剥标题/列表/代码围栏标记，按空行分块。"""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    out = []
    in_code = False
    for l in lines:
        if l.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            out.append(l)
            continue
        l = re.sub(r"^#{1,6}\s*", "", l)      # 标题
        l = re.sub(r"^[-*+]\s+", "", l)       # 列表
        l = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", l)  # 链接
        l = re.sub(r"[*_~`]", "", l)          # 行内标记
        out.append(l)
    return "\n".join(out)


# ---------------------------------------------------------------- 统一入口

def parse_file(path, chunk_size=0, overlap=0):
    """按扩展名解析任意支持格式 → [{title, content}]。"""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".txt":
        return parse_txt(p, chunk_size, overlap)
    if suffix == ".docx":
        return chunk_text("\n".join(parse_docx(p)), chunk_size or 200, overlap or 40)
    if suffix == ".pdf":
        return chunk_text(parse_pdf(p), chunk_size or 200, overlap or 40)
    if suffix in (".md", ".markdown"):
        return chunk_text(parse_md(p), chunk_size or 200, overlap or 40)
    if suffix in (".html", ".htm"):
        return chunk_text(parse_html(p), chunk_size or 200, overlap or 40)
    raise RuntimeError(f"不支持的格式：{suffix}（支持 .txt/.docx/.pdf/.md/.html）")


def build_chunks_from_file(path, source=None, chunk_size=0, overlap=0):
    """解析文件 → 带 source/doc_id 的知识块（db.py 消费的格式）。

    同一文档内标题重复的块自动加序号（doc_id = source:title 必须唯一）。
    """
    p = Path(path)
    source = source or p.stem
    seen = {}
    out = []
    for c in parse_file(p, chunk_size, overlap):
        base = c["title"] or p.stem
        n = seen.get(base, 0) + 1
        seen[base] = n
        title = base if n == 1 else f"{base}#{n}"
        out.append({"source": source, "category": "doc", "title": title, "content": c["content"]})
    return out
