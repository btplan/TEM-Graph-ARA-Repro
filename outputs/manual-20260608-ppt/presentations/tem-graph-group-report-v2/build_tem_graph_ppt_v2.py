from __future__ import annotations

import html
import re
import shutil
import struct
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[4]
WORKSPACE = Path(__file__).resolve().parent
ASSET_DIR = WORKSPACE / "assets"
OUTPUT_DIR = WORKSPACE / "output"
PREVIEW_DIR = WORKSPACE / "preview"
TEMPLATE = Path(r"C:/Users/Plan_/Desktop/模板ppt.pptx")
FINAL_PPTX = OUTPUT_DIR / "TEM-Graph-ARA-组会汇报-v2.pptx"
PREVIEW_HTML = PREVIEW_DIR / "TEM-Graph-ARA-组会汇报-v2-preview.html"

EMU = 914400
SLIDE_W = 12192000
SLIDE_H = 6858000

NAVY = "12388E"
INK = "0B2E59"
RED = "C00000"
WHITE = "FFFFFF"
BG = "F7F9FC"
LINE = "D9E2F1"
GRAY = "6B7280"
LIGHT = "EEF3FB"
PALE_RED = "FDECEC"


def emu(v: float) -> int:
    return int(round(v * EMU))


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def png_size(path: Path) -> tuple[int, int] | None:
    try:
        with path.open("rb") as f:
            sig = f.read(24)
        if sig[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        return struct.unpack(">II", sig[16:24])
    except OSError:
        return None


def jpg_size(path: Path) -> tuple[int, int] | None:
    data = path.read_bytes()
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        i += 2
        if marker in (0xD8, 0xD9):
            continue
        if i + 2 > len(data):
            break
        length = int.from_bytes(data[i : i + 2], "big")
        if marker in range(0xC0, 0xC4):
            h = int.from_bytes(data[i + 3 : i + 5], "big")
            w = int.from_bytes(data[i + 5 : i + 7], "big")
            return w, h
        i += length
    return None


def image_size(path: Path) -> tuple[int, int] | None:
    if path.suffix.lower() == ".png":
        return png_size(path)
    if path.suffix.lower() in (".jpg", ".jpeg"):
        return jpg_size(path)
    return None


def fit(path: Path, x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    size = image_size(path)
    if not size:
        return x, y, w, h
    iw, ih = size
    scale = min(w / iw, h / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    return x + (w - nw) // 2, y + (h - nh) // 2, nw, nh


def extract_pdf_jpegs() -> list[Path]:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    for old in ASSET_DIR.glob("paper_fig_*.jpg"):
        old.unlink()
    pdfs = [
        next((ROOT / "papers").glob("Advanced Materials*.pdf")),
        ROOT / "papers" / "adma202417478-sup-0001-suppmat.pdf",
    ]
    found: list[tuple[int, Path]] = []
    stream_re = re.compile(rb"<<(?P<dict>.*?)>>\s*stream\r?\n(?P<data>.*?)\r?\nendstream", re.S)
    idx = 1
    for pdf in pdfs:
        data = pdf.read_bytes()
        for m in stream_re.finditer(data):
            d = m.group("dict")
            if b"/Subtype" not in d or b"/Image" not in d or b"/DCTDecode" not in d:
                continue
            img = m.group("data").strip(b"\r\n")
            if not img.startswith(b"\xff\xd8"):
                continue
            out = ASSET_DIR / f"paper_fig_{idx:02d}.jpg"
            out.write_bytes(img)
            if out.stat().st_size > 80_000:
                found.append((out.stat().st_size, out))
            idx += 1
    found.sort(reverse=True)
    return [p for _, p in found[:6]]


class Slide:
    def __init__(self, idx: int, title: str, section: str = ""):
        self.idx = idx
        self.title = title
        self.section = section
        self.parts: list[str] = []
        self.rels: list[tuple[str, str, str]] = []
        self.media: list[Path] = []

    def rid(self, typ: str, target: str) -> str:
        r = f"rId{len(self.rels) + 1}"
        self.rels.append((r, typ, target))
        return r

    def rect(self, x, y, w, h, fill=WHITE, line=None, alpha=None):
        a = ""
        if alpha is not None:
            a = f'<a:alpha val="{alpha}"/>'
        fill_xml = f'<a:solidFill><a:srgbClr val="{fill}">{a}</a:srgbClr></a:solidFill>'
        line_xml = '<a:ln><a:noFill/></a:ln>' if line is None else f'<a:ln w="9525"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>'
        spid = 1000 + len(self.parts)
        self.parts.append(f"""
<p:sp><p:nvSpPr><p:cNvPr id="{spid}" name="box"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>{fill_xml}{line_xml}</p:spPr>
<p:txBody><a:bodyPr/><a:lstStyle/><a:p/></p:txBody></p:sp>""")

    def text(self, x, y, w, h, text, size=18, color=INK, bold=True, align="l", valign="top", margin=55000, fill=None, line=None):
        paragraphs = text if isinstance(text, list) else str(text).split("\n")
        fill_xml = "<a:noFill/>" if fill is None else f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
        line_xml = '<a:ln><a:noFill/></a:ln>' if line is None else f'<a:ln w="9525"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>'
        anchor = {"top": "t", "mid": "ctr", "bottom": "b"}.get(valign, "t")
        pxml = []
        for p in paragraphs:
            pxml.append(f"""
<a:p><a:pPr algn="{align}"/>
<a:r><a:rPr lang="zh-CN" sz="{size * 100}" b="{1 if bold else 0}">
<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>
<a:latin typeface="Microsoft YaHei"/><a:ea typeface="Microsoft YaHei"/><a:cs typeface="Microsoft YaHei"/>
</a:rPr><a:t>{esc(p)}</a:t></a:r></a:p>""")
        spid = 1000 + len(self.parts)
        self.parts.append(f"""
<p:sp><p:nvSpPr><p:cNvPr id="{spid}" name="text"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>
<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>{fill_xml}{line_xml}</p:spPr>
<p:txBody><a:bodyPr wrap="square" anchor="{anchor}" lIns="{margin}" tIns="{margin}" rIns="{margin}" bIns="{margin}"/><a:lstStyle/>{''.join(pxml)}</p:txBody></p:sp>""")

    def image(self, path: Path | str, x, y, w, h):
        src = path if isinstance(path, Path) else ROOT / path
        if not src.exists():
            self.text(x, y, w, h, f"缺失图片：{src.name}", 14, RED, fill=PALE_RED, line=RED)
            return
        ext = src.suffix.lower().lstrip(".").replace("jpeg", "jpg")
        target = f"../media/s{self.idx}_{len(self.media)+1}.{ext}"
        rid = self.rid("http://schemas.openxmlformats.org/officeDocument/2006/relationships/image", target)
        self.media.append(src)
        ix, iy, iw, ih = fit(src, x, y, w, h)
        spid = 1000 + len(self.parts)
        self.parts.append(f"""
<p:pic><p:nvPicPr><p:cNvPr id="{spid}" name="{esc(src.name)}"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>
<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>
<p:spPr><a:xfrm><a:off x="{ix}" y="{iy}"/><a:ext cx="{iw}" cy="{ih}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>""")

    def header(self):
        self.rect(0, 0, SLIDE_W, SLIDE_H, BG, None)
        self.rect(0, 0, emu(0.16), SLIDE_H, NAVY, None)
        self.text(emu(0.55), emu(0.35), emu(2.2), emu(0.28), self.section, 10, NAVY, True, margin=0)
        self.text(emu(0.55), emu(0.72), emu(10.7), emu(0.58), self.title, 24, INK, True, margin=0)
        self.rect(emu(0.55), emu(1.35), emu(0.55), emu(0.035), NAVY, None)
        self.text(emu(11.75), emu(0.35), emu(0.7), emu(0.25), f"{self.idx:02d}", 9, GRAY, True, "r", margin=0)

    def footer(self, source="资料：原文 PDF、Supporting Information 与本项目复现产物"):
        self.rect(emu(0.55), emu(7.0), emu(11.8), emu(0.01), LINE, None)
        self.text(emu(0.55), emu(7.08), emu(10.8), emu(0.18), source, 7, GRAY, True, margin=0)

    def xml(self):
        return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{SLIDE_W}" cy="{SLIDE_H}"/><a:chOff x="0" y="0"/><a:chExt cx="{SLIDE_W}" cy="{SLIDE_H}"/></a:xfrm></p:grpSpPr>{''.join(self.parts)}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>"""

    def rels_xml(self):
        rels = ['<Relationship Id="rIdLayout" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>']
        for rid, typ, target in self.rels:
            rels.append(f'<Relationship Id="{rid}" Type="{typ}" Target="{esc(target)}"/>')
        return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{''.join(rels)}</Relationships>"""


def note(sl: Slide, x, y, w, h, title, body, red=False):
    color = RED if red else NAVY
    fill = PALE_RED if red else WHITE
    sl.rect(x, y, w, h, fill, LINE)
    sl.rect(x, y, emu(0.045), h, color, None)
    sl.text(x + emu(0.18), y + emu(0.16), w - emu(0.32), emu(0.28), title, 14, color, True, margin=0)
    sl.text(x + emu(0.18), y + emu(0.55), w - emu(0.32), h - emu(0.68), body, 11, INK, True, margin=0)


def bullet(sl: Slide, x, y, w, lines, size=13):
    sl.text(x, y, w, emu(0.34 * len(lines) + 0.2), [f"• {line}" for line in lines], size, INK, True, margin=0)


def flow(sl: Slide, x, y, labels: list[str], box_w=1.45):
    for i, lab in enumerate(labels):
        bx = x + emu(i * (box_w + 0.22))
        sl.rect(bx, y, emu(box_w), emu(0.55), WHITE, NAVY)
        sl.text(bx + emu(0.05), y + emu(0.13), emu(box_w - 0.1), emu(0.24), lab, 9, INK, True, "ctr", "mid", margin=0)
        if i < len(labels) - 1:
            sl.rect(bx + emu(box_w), y + emu(0.27), emu(0.22), emu(0.018), NAVY, None)


def bar(sl: Slide, x, y, label, value, red=False):
    color = RED if red else NAVY
    sl.text(x, y, emu(2.3), emu(0.22), label, 10, INK, True, margin=0)
    sl.rect(x + emu(2.45), y + emu(0.05), emu(3.2), emu(0.12), LINE, None)
    sl.rect(x + emu(2.45), y + emu(0.05), int(emu(3.2) * min(value, 1)), emu(0.12), color, None)
    sl.text(x + emu(5.8), y - emu(0.01), emu(0.7), emu(0.22), f"{value:.3f}", 10, color, True, margin=0)


def slides(figs: list[Path]) -> list[Slide]:
    paper_figs = figs + [ROOT / "outputs/stage3_corrected/graph_overlays/14167_graph_overlay.png"]
    ss: list[Slide] = []
    def add(title, sec):
        s = Slide(len(ss) + 1, title, sec); ss.append(s); return s

    s = add("Exploring Structure Diversity in Atomic Resolution Microscopy With Graph", "组会汇报")
    s.rect(0, 0, SLIDE_W, SLIDE_H, WHITE, None)
    s.rect(0, 0, emu(0.24), SLIDE_H, NAVY, None)
    s.text(emu(0.75), emu(0.9), emu(10.8), emu(1.1), "从图表示文献到工程级复现", 36, INK, True, margin=0)
    s.text(emu(0.75), emu(2.25), emu(10.9), emu(0.42), "文献精读 / TEM Graph EGNN / ARA 风格复现记录", 18, NAVY, True, margin=0)
    s.rect(emu(0.75), emu(3.15), emu(4.5), emu(0.04), NAVY, None)
    s.text(emu(0.75), emu(5.95), emu(9.0), emu(0.32), "Advanced Materials, 2025；复现材料来自本项目 outputs 与 ara_export", 10, GRAY, True, margin=0)

    s = add("汇报只回答三件事：文献做了什么、我复现了什么、边界在哪里", "汇报逻辑")
    s.header()
    note(s, emu(0.75), emu(1.75), emu(3.6), emu(2.6), "01 文献本身", "背景、问题、图表示方法、模型、实验结果和贡献。")
    note(s, emu(4.75), emu(1.75), emu(3.6), emu(2.6), "02 复现工作", "用替代 TEM 数据跑通从图像到 graph sample 再到 EGNN 诊断的工程链路。")
    note(s, emu(8.75), emu(1.75), emu(3.2), emu(2.6), "03 ARA 一页", "只说明如何记录证据、声明边界和可追踪链路。", red=True)
    s.text(emu(0.75), emu(5.25), emu(11.2), emu(0.42), "本版将 ARA 压缩为一页说明，复现部分聚焦链路、结果和边界。", 15, INK, True, margin=0)
    s.footer()

    s = add("文献出发点：原子分辨图像需要转化为可学习的结构对象", "文献 1/9")
    s.header(); s.image(paper_figs[0], emu(0.75), emu(1.65), emu(7.1), emu(4.8))
    note(s, emu(8.25), emu(1.85), emu(3.6), emu(1.5), "核心动机", "仅有显微图像还不够；需要把原子位置、邻接关系和局部结构量化。")
    note(s, emu(8.25), emu(3.65), emu(3.6), emu(1.5), "方法方向", "将 atomic-resolution microscopy 表达为 graph，从而进入图学习框架。", red=True)
    s.footer("原文图：主文 PDF 抽取图像；文字为汇报解读")

    s = add("研究问题：结构多样性如何在图中被表达和分类", "文献 2/9")
    s.header(); flow(s, emu(0.75), emu(1.8), ["显微图像", "原子中心", "局部邻接", "图样本", "结构类别"], 1.65)
    s.image(paper_figs[1], emu(0.9), emu(2.75), emu(5.4), emu(3.15))
    note(s, emu(6.75), emu(2.65), emu(4.95), emu(1.3), "科学问题", "缺陷和结构差异不是孤立像素，而是局部拓扑与几何扰动。")
    bullet(s, emu(6.8), emu(4.35), emu(4.8), ["节点：原子柱/局部中心", "边：近邻关系", "坐标：相对几何", "标签：结构或缺陷类别"], 13)
    s.footer("原文图：主文 PDF 抽取图像")

    s = add("图表示路线：从原子中心构造邻接图，再提取局部子图", "文献 3/9")
    s.header(); s.image(paper_figs[2], emu(0.75), emu(1.55), emu(6.4), emu(4.9))
    note(s, emu(7.55), emu(1.7), emu(4.15), emu(1.35), "表示层", "graph representation 把图像中的局部结构显式化。")
    note(s, emu(7.55), emu(3.3), emu(4.15), emu(1.35), "学习层", "模型读取节点特征、边和坐标，而不是只读取整幅图像。")
    note(s, emu(7.55), emu(4.9), emu(4.15), emu(1.0), "汇报重点", "这一点也是本项目复现的工程核心。", red=True)
    s.footer("原文图：主文 PDF 抽取图像")

    s = add("模型思想：坐标信息是区分局部结构扰动的关键输入", "文献 4/9")
    s.header(); s.image(paper_figs[3], emu(0.75), emu(1.55), emu(6.1), emu(4.85))
    s.rect(emu(7.35), emu(1.72), emu(4.2), emu(3.7), WHITE, LINE)
    s.text(emu(7.65), emu(2.0), emu(3.7), emu(0.34), "EGNN 输入关系", 16, NAVY, True, margin=0)
    flow(s, emu(7.65), emu(2.75), ["节点特征", "边", "相对坐标"], 1.05)
    bullet(s, emu(7.65), emu(3.65), emu(3.55), ["节点强度描述局部成像", "边描述原子近邻拓扑", "坐标描述几何扰动方向与距离"], 12)
    s.footer("原文图：主文 PDF 抽取图像")

    s = add("任务与标签：文献结论依赖真实结构类别定义", "文献 5/9")
    s.header(); s.image(paper_figs[4] if len(paper_figs) > 4 else paper_figs[0], emu(0.75), emu(1.6), emu(5.8), emu(4.5))
    note(s, emu(7.0), emu(1.75), emu(4.65), emu(1.55), "标签是结论边界", "normal / vacancy / vacancy-line 等任务必须绑定原文数据和标签定义。", red=True)
    note(s, emu(7.0), emu(3.65), emu(4.65), emu(1.55), "对复现的影响", "没有原始数据和源码时，不能把替代数据上的 synthetic 指标当成原文数值复现。")
    s.footer("原文图：主文或 SI PDF 抽取图像")

    s = add("实验结果的阅读方式：看模型是否真正利用结构信息", "文献 6/9")
    s.header(); s.image(paper_figs[5] if len(paper_figs) > 5 else paper_figs[1], emu(0.75), emu(1.55), emu(6.5), emu(4.85))
    note(s, emu(7.65), emu(1.75), emu(3.9), emu(1.35), "结果关注点", "图模型的价值在于是否提高结构类别区分能力。")
    note(s, emu(7.65), emu(3.35), emu(3.9), emu(1.35), "汇报解读", "不能只看最终准确率，还要看坐标、邻接和节点特征分别贡献了什么。")
    s.footer("原文图：主文或 SI PDF 抽取图像")

    s = add("文献贡献：把 microscopy + ML 的接口从像素推进到结构图", "文献 7/9")
    s.header()
    note(s, emu(0.85), emu(1.75), emu(3.25), emu(3.3), "1 表示贡献", "提出从原子分辨图像到 graph representation 的结构化路线。")
    note(s, emu(4.55), emu(1.75), emu(3.25), emu(3.3), "2 建模贡献", "用图神经网络整合节点特征、拓扑和坐标信息。")
    note(s, emu(8.25), emu(1.75), emu(3.25), emu(3.3), "3 范式贡献", "提示 STEM+ML 需要可复现的数据、metadata 和中间结构对象。", red=True)
    s.text(emu(0.85), emu(5.65), emu(10.8), emu(0.36), "这也是我把复现重点放在“工程链路 + 证据记录”上的原因。", 15, INK, True, margin=0)
    s.footer()

    s = add("文献局限：复现时不能跳过数据与标签边界", "文献 8/9")
    s.header()
    note(s, emu(0.85), emu(1.7), emu(5.25), emu(3.4), "直接数值复现的限制", "当前没有原文源码和原始数据，因此不能复现原文真实 MoS2 vacancy / vacancy-line 指标。", red=True)
    note(s, emu(6.65), emu(1.7), emu(5.25), emu(3.4), "可复现的核心", "可以复现从 TEM 图像到原子中心、邻接图、局部 graph sample、节点特征和坐标输入的工程链路。")
    s.text(emu(0.85), emu(5.65), emu(10.8), emu(0.36), "因此本汇报把复现定位为 engineering-level reproduction。", 15, INK, True, margin=0)
    s.footer()

    s = add("文献小结：图表示是方法核心，真实标签是科学结论前提", "文献 9/9")
    s.header()
    s.text(emu(0.9), emu(1.75), emu(10.8), emu(0.7), "一句话概括：文献证明了原子分辨显微图像可以被组织成图结构来学习结构多样性。", 24, INK, True, margin=0)
    bullet(s, emu(1.0), emu(3.0), emu(10.2), ["方法核心是图表示，不是单纯图像分类", "坐标和邻接关系是结构扰动建模的关键", "复现必须尊重原始数据、标签和指标边界"], 16)
    s.rect(emu(0.9), emu(5.45), emu(10.6), emu(0.55), PALE_RED, RED)
    s.text(emu(1.05), emu(5.58), emu(10.2), emu(0.24), "这为后续复现设定边界：跑通链路可以，冒充真实缺陷识别不可以。", 14, RED, True, margin=0)
    s.footer()

    s = add("复现范围：用替代数据跑通图表示工程链路", "复现 1/4")
    s.header(); flow(s, emu(0.72), emu(1.75), ["TEM 图像", "原子中心", "Delaunay 图", "局部子图", "EGNN 诊断"], 1.65)
    s.image(ROOT / "outputs/stage4/graph_sample_examples.png", emu(0.75), emu(2.65), emu(5.6), emu(3.3))
    note(s, emu(6.75), emu(2.6), emu(4.9), emu(1.15), "已完成", "12 张 TEM ImageNet 图像进入工程链路。")
    note(s, emu(6.75), emu(4.0), emu(4.9), emu(1.15), "已完成", "Stage 4 提取 958 个 graph samples，其中 834 个为主训练候选。")
    s.footer("复现证据：outputs/stage4/graph_samples_summary.csv")

    s = add("复现结果：synthetic 任务用于验证通路，不用于真实缺陷声明", "复现 2/4")
    s.header()
    s.image(ROOT / "outputs/stage8b/enhanced_geometry_egnn_ablation_barplot.png", emu(0.75), emu(1.6), emu(5.7), emu(3.65))
    s.rect(emu(6.95), emu(1.8), emu(4.75), emu(3.2), WHITE, LINE)
    s.text(emu(7.2), emu(2.08), emu(4.2), emu(0.28), "Stage 8b 坐标通路诊断", 15, NAVY, True, margin=0)
    bar(s, emu(7.2), emu(2.75), "geometry statistics", 0.8986)
    bar(s, emu(7.2), emu(3.35), "EGNN with coords", 1.0)
    bar(s, emu(7.2), emu(3.95), "EGNN without coords", 0.1667, red=True)
    s.text(emu(7.2), emu(4.65), emu(4.2), emu(0.36), "解释：坐标信息可被增强模型利用。", 12, INK, True, margin=0)
    s.footer("复现证据：outputs/stage8b/enhanced_geometry_egnn_ablation_summary.csv")

    s = add("复现边界：当前结果是工程验证，不是真实材料缺陷识别", "复现 3/4")
    s.header()
    note(s, emu(0.85), emu(1.7), emu(5.25), emu(3.45), "可以说", "已跑通 TEM image -> graph sample -> EGNN diagnostic 的工程复现链路；增强坐标输入能在 synthetic geometry task 中被模型利用。")
    note(s, emu(6.65), emu(1.7), emu(5.25), emu(3.45), "不能说", "不能声称识别真实 TEM 缺陷，不能把 synthetic labels 等同于 vacancy ground truth，不能声称复现原文真实 F1。", red=True)
    s.footer("边界证据：reports/SUBMISSION_CHECKLIST.md；ara/CLAIMS.md")

    s = add("ARA 只占一页：把复现过程变成可追踪科研记录", "ARA")
    s.header()
    flow(s, emu(0.75), emu(1.8), ["输入", "输出", "证据", "声明", "边界"], 1.45)
    note(s, emu(0.85), emu(3.0), emu(3.25), emu(2.0), "证据链", "每个阶段保留文件、图、指标和摘要。")
    note(s, emu(4.55), emu(3.0), emu(3.25), emu(2.0), "可审计", "有效链路和作废链路分开记录。")
    note(s, emu(8.25), emu(3.0), emu(3.25), emu(2.0), "边界控制", "CLAIMS 明确哪些结论能讲、哪些不能讲。", red=True)
    s.text(emu(0.85), emu(5.65), emu(10.7), emu(0.32), "这里的 ARA 不是单独方法，而是复现工作的一套科研记录标准。", 14, INK, True, margin=0)
    s.footer("ARA 证据：ara_export/MANIFEST.yaml；ara_export/trace/")

    s = add("总结：文献提供图学习路线，复现提供可继续推进的工程基线", "总结")
    s.header()
    s.text(emu(0.9), emu(1.7), emu(10.7), emu(0.55), "结论", 24, NAVY, True, margin=0)
    bullet(s, emu(1.0), emu(2.55), emu(10.3), ["文献核心是把原子分辨图像转成结构图，再用图模型学习结构多样性。", "本复现已跑通图表示工程链路，但没有复现原文真实缺陷指标。", "下一步需要真实含缺陷 TEM 数据、专家标签、ResNet baseline 和更接近原文的 EGNN 对照。"], 16)
    s.rect(emu(0.9), emu(5.65), emu(10.6), emu(0.05), NAVY, None)
    s.text(emu(0.9), emu(5.95), emu(10.6), emu(0.3), "Thank you", 16, INK, True, "ctr", margin=0)
    s.footer()
    return ss


def presentation_xml(n):
    ids = "".join(f'<p:sldId id="{256+i}" r:id="rId{i+2}"/>' for i in range(n))
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst><p:sldIdLst>{ids}</p:sldIdLst><p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}" type="screen16x9"/><p:notesSz cx="6858000" cy="9144000"/><p:defaultTextStyle/></p:presentation>"""


def presentation_rels(n):
    rels = ['<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>']
    rels += [f'<Relationship Id="rId{i+2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i+1}.xml"/>' for i in range(n)]
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{''.join(rels)}</Relationships>"""


def content_types(original: bytes, n: int) -> bytes:
    text = original.decode("utf-8")
    text = re.sub(r'<Override PartName="/ppt/slides/slide\d+\.xml" ContentType="application/vnd\.openxmlformats-officedocument\.presentationml\.slide\+xml"\s*/>', "", text)
    if 'Extension="jpg"' not in text:
        text = text.replace("</Types>", '<Default Extension="jpg" ContentType="image/jpeg"/></Types>')
    if 'Extension="png"' not in text:
        text = text.replace("</Types>", '<Default Extension="png" ContentType="image/png"/></Types>')
    overrides = "".join(f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>' for i in range(1, n + 1))
    return text.replace("</Types>", overrides + "</Types>").encode("utf-8")


def build(slides_: list[Slide]):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    with ZipFile(TEMPLATE, "r") as zin, ZipFile(FINAL_PPTX, "w", ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            name = item.filename
            if name == "[Content_Types].xml" or name == "ppt/presentation.xml" or name == "ppt/_rels/presentation.xml.rels":
                continue
            if name.startswith("ppt/slides/"):
                continue
            zout.writestr(item, zin.read(name))
        zout.writestr("[Content_Types].xml", content_types(zin.read("[Content_Types].xml"), len(slides_)))
        zout.writestr("ppt/presentation.xml", presentation_xml(len(slides_)))
        zout.writestr("ppt/_rels/presentation.xml.rels", presentation_rels(len(slides_)))
        for s in slides_:
            zout.writestr(f"ppt/slides/slide{s.idx}.xml", s.xml())
            zout.writestr(f"ppt/slides/_rels/slide{s.idx}.xml.rels", s.rels_xml())
            for j, src in enumerate(s.media, 1):
                ext = src.suffix.lower().lstrip(".").replace("jpeg", "jpg")
                zout.write(src, f"ppt/media/s{s.idx}_{j}.{ext}")
    rows = "".join(f"<li>{s.idx:02d} {esc(s.title)}</li>" for s in slides_)
    PREVIEW_HTML.write_text(f"<html><meta charset='utf-8'><body style='font-family:Microsoft YaHei'><h1>PPT v2 结构预览</h1><ol>{rows}</ol></body></html>", encoding="utf-8")


def qa(slides_: list[Slide]):
    with ZipFile(FINAL_PPTX) as zf:
        names = zf.namelist()
        slide_count = len([n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)])
        media_count = len([n for n in names if n.startswith("ppt/media/")])
        assert slide_count == len(slides_)
        assert media_count >= 8
        text = "\n".join(zf.read(f"ppt/slides/slide{i}.xml").decode("utf-8") for i in range(1, len(slides_) + 1))
        assert "Microsoft YaHei" in text
        banned = ["关键失败", "template DNA", "production planning"]
        for b in banned:
            assert b not in text
    print(f"OK v2 slides={slide_count} media={media_count} file={FINAL_PPTX}")


def main():
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    if PREVIEW_DIR.exists():
        shutil.rmtree(PREVIEW_DIR)
    figs = extract_pdf_jpegs()
    assert len(figs) >= 4, "PDF figures not extracted"
    ss = slides(figs)
    build(ss)
    qa(ss)


if __name__ == "__main__":
    main()
