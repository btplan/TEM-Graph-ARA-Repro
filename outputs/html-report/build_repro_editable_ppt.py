from __future__ import annotations

import html
import re
import shutil
import struct
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "html-report"
TEMPLATE = Path(r"C:/Users/Plan_/Desktop/模板ppt.pptx")
FINAL = OUT_DIR / "TEM-Graph-工程复现组会汇报.pptx"

EMU = 914400
SLIDE_W = 12192000
SLIDE_H = 6858000

BLUE = "12388E"
BLACK = "111111"
RED = "C00000"
WHITE = "FFFFFF"
SOFT = "F4F6FA"
SOFT_RED = "FFF0F0"
LINE = "D9D9D9"
MUTED = "666666"


def emu(v: float) -> int:
    return int(round(v * EMU))


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def png_size(path: Path) -> tuple[int, int] | None:
    try:
        sig = path.read_bytes()[:24]
    except OSError:
        return None
    if sig[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return struct.unpack(">II", sig[16:24])


def fit_image(path: Path, x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    size = png_size(path)
    if not size:
        return x, y, w, h
    iw, ih = size
    scale = min(w / iw, h / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    return x + (w - nw) // 2, y + (h - nh) // 2, nw, nh


class Slide:
    def __init__(self, idx: int, title: str, kicker: str):
        self.idx = idx
        self.title = title
        self.kicker = kicker
        self.parts: list[str] = []
        self.rels: list[tuple[str, str, str]] = []
        self.media: list[Path] = []

    def rel(self, typ: str, target: str) -> str:
        rid = f"rId{len(self.rels) + 1}"
        self.rels.append((rid, typ, target))
        return rid

    def rect(self, x: int, y: int, w: int, h: int, fill: str, line: str | None = None):
        line_xml = '<a:ln><a:noFill/></a:ln>' if line is None else f'<a:ln w="9525"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>'
        spid = 1000 + len(self.parts)
        self.parts.append(f"""
<p:sp>
  <p:nvSpPr><p:cNvPr id="{spid}" name="shape"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
  <p:spPr>
    <a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>
    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
    <a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>
    {line_xml}
  </p:spPr>
  <p:txBody><a:bodyPr/><a:lstStyle/><a:p/></p:txBody>
</p:sp>""")

    def text(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        content: str | list[str],
        size: int = 16,
        color: str = BLACK,
        bold: bool = True,
        align: str = "l",
        valign: str = "top",
        fill: str | None = None,
        line: str | None = None,
        margin: int = 65000,
    ):
        fill_xml = "<a:noFill/>" if fill is None else f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
        line_xml = '<a:ln><a:noFill/></a:ln>' if line is None else f'<a:ln w="9525"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>'
        anchor = {"top": "t", "mid": "ctr", "bottom": "b"}.get(valign, "t")
        lines = content if isinstance(content, list) else str(content).split("\n")
        paras = []
        for line_text in lines:
            paras.append(f"""
<a:p><a:pPr algn="{align}"/>
  <a:r>
    <a:rPr lang="zh-CN" sz="{size * 100}" b="{1 if bold else 0}">
      <a:solidFill><a:srgbClr val="{color}"/></a:solidFill>
      <a:latin typeface="Microsoft YaHei"/><a:ea typeface="Microsoft YaHei"/><a:cs typeface="Microsoft YaHei"/>
    </a:rPr>
    <a:t>{esc(line_text)}</a:t>
  </a:r>
</a:p>""")
        spid = 1000 + len(self.parts)
        self.parts.append(f"""
<p:sp>
  <p:nvSpPr><p:cNvPr id="{spid}" name="text"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>
  <p:spPr>
    <a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>
    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
    {fill_xml}{line_xml}
  </p:spPr>
  <p:txBody>
    <a:bodyPr wrap="square" anchor="{anchor}" lIns="{margin}" tIns="{margin}" rIns="{margin}" bIns="{margin}"/>
    <a:lstStyle/>{''.join(paras)}
  </p:txBody>
</p:sp>""")

    def image(self, path: str, x: int, y: int, w: int, h: int):
        src = ROOT / path
        if not src.exists():
            self.text(x, y, w, h, f"缺失图片：{path}", 14, RED, fill=SOFT_RED, line=RED)
            return
        ext = src.suffix.lower().lstrip(".")
        target = f"../media/s{self.idx}_{len(self.media) + 1}.{ext}"
        rid = self.rel("http://schemas.openxmlformats.org/officeDocument/2006/relationships/image", target)
        self.media.append(src)
        ix, iy, iw, ih = fit_image(src, x, y, w, h)
        spid = 1000 + len(self.parts)
        self.parts.append(f"""
<p:pic>
  <p:nvPicPr><p:cNvPr id="{spid}" name="{esc(src.name)}"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>
  <p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>
  <p:spPr><a:xfrm><a:off x="{ix}" y="{iy}"/><a:ext cx="{iw}" cy="{ih}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>
</p:pic>""")

    def header(self):
        self.rect(0, 0, SLIDE_W, SLIDE_H, WHITE)
        self.rect(0, 0, emu(0.14), SLIDE_H, BLUE)
        self.text(emu(0.55), emu(0.30), emu(2.1), emu(0.28), self.kicker, 10, BLUE, margin=0)
        self.text(emu(0.55), emu(0.68), emu(10.5), emu(0.58), self.title, 24, BLACK, margin=0)
        self.rect(emu(0.55), emu(1.32), emu(0.60), emu(0.04), BLUE)
        self.text(emu(11.75), emu(0.32), emu(0.6), emu(0.25), f"{self.idx:02d}", 9, MUTED, align="r", margin=0)

    def footer(self, source: str):
        self.rect(emu(0.55), emu(7.02), emu(11.75), emu(0.01), LINE)
        self.text(emu(0.55), emu(7.08), emu(11.2), emu(0.18), source, 7, MUTED, margin=0)

    def xml(self) -> str:
        return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
       xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:spTree>
    <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
    <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{SLIDE_W}" cy="{SLIDE_H}"/><a:chOff x="0" y="0"/><a:chExt cx="{SLIDE_W}" cy="{SLIDE_H}"/></a:xfrm></p:grpSpPr>
    {''.join(self.parts)}
  </p:spTree></p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>"""

    def rels_xml(self) -> str:
        rels = ['<Relationship Id="rIdLayout" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>']
        for rid, typ, target in self.rels:
            rels.append(f'<Relationship Id="{rid}" Type="{typ}" Target="{esc(target)}"/>')
        return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{''.join(rels)}</Relationships>"""


def panel(sl: Slide, x, y, w, h, title, body: list[str] | str, red=False, soft=False):
    fill = SOFT_RED if red else (SOFT if soft else WHITE)
    line = "E3A3A3" if red else LINE
    accent = RED if red else BLUE
    sl.rect(x, y, w, h, fill, line)
    sl.rect(x, y, emu(0.05), h, accent)
    sl.text(x + emu(0.18), y + emu(0.18), w - emu(0.34), emu(0.30), title, 14, accent, margin=0)
    if isinstance(body, list):
        txt = [f"• {b}" for b in body]
    else:
        txt = body
    sl.text(x + emu(0.18), y + emu(0.62), w - emu(0.34), h - emu(0.72), txt, 12, BLACK, margin=0)


def flow(sl: Slide, x, y, labels: list[str], box_w=1.35, gap=0.17):
    for i, lab in enumerate(labels):
        bx = x + emu(i * (box_w + gap))
        sl.rect(bx, y, emu(box_w), emu(0.52), WHITE, BLUE)
        sl.text(bx + emu(0.04), y + emu(0.11), emu(box_w - 0.08), emu(0.25), lab, 9, BLACK, align="ctr", valign="mid", margin=0)
        if i < len(labels) - 1:
            sl.rect(bx + emu(box_w), y + emu(0.25), emu(gap), emu(0.018), BLUE)


def metric(sl: Slide, x, y, w, value, label):
    sl.rect(x, y, w, emu(1.15), SOFT)
    sl.rect(x, y, w, emu(0.04), BLUE)
    sl.text(x + emu(0.13), y + emu(0.17), w - emu(0.26), emu(0.36), value, 24, BLUE, margin=0)
    sl.text(x + emu(0.13), y + emu(0.63), w - emu(0.26), emu(0.34), label, 10, BLACK, margin=0)


def bar(sl: Slide, x, y, label, value, red=False):
    color = RED if red else BLUE
    sl.text(x, y, emu(2.0), emu(0.22), label, 10, BLACK, margin=0)
    sl.rect(x + emu(2.1), y + emu(0.06), emu(2.8), emu(0.11), LINE)
    sl.rect(x + emu(2.1), y + emu(0.06), int(emu(2.8) * value), emu(0.11), color)
    sl.text(x + emu(5.0), y - emu(0.01), emu(0.55), emu(0.22), f"{value:.3f}", 10, color, margin=0)


def make_slides() -> list[Slide]:
    slides: list[Slide] = []
    def add(title, kicker):
        s = Slide(len(slides) + 1, title, kicker)
        slides.append(s)
        return s

    s = add("TEM Graph EGNN 的工程级复现", "复现部分组会汇报")
    s.rect(0, 0, SLIDE_W, SLIDE_H, WHITE)
    s.rect(0, 0, emu(0.16), SLIDE_H, BLUE)
    s.text(emu(0.72), emu(0.78), emu(6.0), emu(0.95), "TEM Graph EGNN 的工程级复现", 34, BLACK, margin=0)
    s.rect(emu(0.72), emu(1.95), emu(3.5), emu(0.05), BLUE)
    s.text(emu(0.72), emu(2.28), emu(5.7), emu(0.75), "替代 TEM 图像 → 原子中心 → Delaunay 图 → 局部 graph sample → synthetic 任务 → 坐标通路诊断", 16, BLUE, margin=0)
    s.text(emu(0.72), emu(3.35), emu(5.4), emu(0.42), "定位：工程级复现，不声明真实 TEM 缺陷识别性能。", 13, RED, margin=0)
    s.image("data/selected_raw/images/14167.png", emu(6.75), emu(0.72), emu(2.55), emu(2.18))
    s.image("outputs/stage2c/corrected_overlays/14167_corrected_overlay.png", emu(9.45), emu(0.72), emu(2.55), emu(2.18))
    s.image("outputs/stage3_corrected/graph_overlays/13231_graph_overlay.png", emu(6.75), emu(3.20), emu(2.55), emu(2.18))
    s.image("outputs/stage4/graph_sample_examples.png", emu(9.45), emu(3.20), emu(2.55), emu(2.18))
    s.footer("图源：data/selected_raw；outputs/stage2c；outputs/stage3_corrected；outputs/stage4。")

    s = add("复现工作覆盖从数据筛选到 Stage 8b 诊断的完整链路", "Stage Overview")
    s.header()
    flow(s, emu(0.65), emu(1.55), ["Stage 1\n选图", "Stage 2c\n中心", "Stage 3\n构图", "Stage 4\n样本", "Stage 5/7\n标签", "Stage 6-8b\n诊断"], box_w=1.52, gap=0.22)
    s.image("outputs/stage2b/alignment_overlays/14167_alignment_compare.png", emu(0.70), emu(2.45), emu(5.55), emu(3.05))
    panel(s, emu(6.55), emu(2.42), emu(5.05), emu(1.72), "阶段产物", ["Stage 1: selected_images.csv", "Stage 2c: corrected centers", "Stage 3: corrected Delaunay graphs", "Stage 4: graph samples", "Stage 5/7: synthetic labels", "Stage 8b: enhanced EGNN diagnostics"])
    metric(s, emu(6.55), emu(4.45), emu(1.15), "12", "images")
    metric(s, emu(7.88), emu(4.45), emu(1.15), "958", "samples")
    metric(s, emu(9.21), emu(4.45), emu(1.15), "834", "main")
    metric(s, emu(10.54), emu(4.45), emu(1.15), "2502", "synthetic")
    s.footer("证据：reports/stage9_reproduction_report.md；outputs/stage2b/alignment_overlays/。")

    s = add("数据处理不仅是选图，还包括原子中心定位与可视化 QA", "Data & Centers")
    s.header()
    s.image("data/selected_raw/images/13231.png", emu(0.70), emu(1.52), emu(3.35), emu(3.40))
    s.image("outputs/stage2c/corrected_overlays/13231_corrected_overlay.png", emu(4.25), emu(1.52), emu(3.35), emu(3.40))
    panel(s, emu(7.90), emu(1.55), emu(3.75), emu(1.70), "处理链路", ["TEM ImageNet v1.3 作为替代图像来源", "position 文件作为原子中心参考", "overlay 图用于检查中心是否落在原子柱上"])
    panel(s, emu(7.90), emu(3.55), emu(3.75), emu(1.20), "边界", "position 不是缺陷标签，只是原子中心参考。", red=True)
    s.text(emu(0.85), emu(5.35), emu(6.6), emu(0.25), "左：原始替代 TEM 图像；右：corrected centers overlay。", 10, MUTED, margin=0)
    s.footer("证据：data/selected_raw/images/；outputs/stage2c/corrected_overlays/。")

    s = add("图构建和局部子图样本是复现 graph representation 的核心", "Graph & Samples")
    s.header()
    s.image("outputs/stage3_corrected/graph_overlays/13411_graph_overlay.png", emu(0.70), emu(1.50), emu(5.45), emu(3.55))
    panel(s, emu(6.45), emu(1.50), emu(5.15), emu(1.25), "图定义", "V=C, E=Delaunay(C), S(v)=G[N≤2(v)]")
    panel(s, emu(6.45), emu(3.00), emu(5.15), emu(1.70), "样本构造", ["节点：原子中心", "边：Delaunay 近邻关系", "样本：hop=2 局部子图", "特征：9D patch + relative coordinate"])
    s.image("outputs/stage4/graph_sample_examples.png", emu(6.45), emu(4.95), emu(5.15), emu(1.35))
    s.footer("证据：outputs/stage3_corrected/graph_overlays/；outputs/stage4/graph_sample_examples.png。")

    s = add("两类 synthetic 任务分别诊断强度通路和几何通路", "Synthetic Tasks")
    s.header()
    panel(s, emu(0.72), emu(1.52), emu(5.05), emu(2.10), "任务设计", ["Stage 5: normal / point_defect_like / line_defect_like", "Stage 7: geometry_normal / point_distortion_like / line_distortion_like", "三类各 834，总计 2502", "train / val / test = 1485 / 294 / 723"])
    panel(s, emu(0.72), emu(3.95), emu(5.05), emu(1.30), "关键区别", "Stage 7 保持 features 和 edge_index 不变，只改 coords / rel_coords。")
    panel(s, emu(0.72), emu(5.48), emu(5.05), emu(0.70), "边界", "synthetic label 不是物理 vacancy ground truth。", red=True)
    s.image("outputs/stage7_geometry/geometry_examples.png", emu(6.15), emu(1.52), emu(5.35), emu(4.75))
    s.footer("证据：outputs/stage5/synthetic_dataset_summary.csv；outputs/stage7_geometry/geometry_dataset_summary.csv。")

    s = add("模型诊断从初始消融推进到 enhanced coordinate injection", "Model Diagnostics")
    s.header()
    s.image("outputs/stage6/egnn_ablation_barplot.png", emu(0.70), emu(1.48), emu(3.45), emu(2.40))
    s.image("outputs/stage8_geometry_egnn/geometry_egnn_ablation_barplot.png", emu(4.40), emu(1.48), emu(3.45), emu(2.40))
    s.image("outputs/stage8b/enhanced_geometry_egnn_ablation_barplot.png", emu(8.10), emu(1.48), emu(3.45), emu(2.40))
    panel(s, emu(0.78), emu(4.35), emu(3.25), emu(1.40), "Stage 6", "完成 intensity synthetic task 的训练、评估和消融输出。")
    panel(s, emu(4.48), emu(4.35), emu(3.25), emu(1.40), "Stage 8", "初始 geometry EGNN 接近随机，提示需要诊断坐标注入方式。")
    panel(s, emu(8.18), emu(4.35), emu(3.25), emu(1.40), "Stage 8b", "增强坐标注入后，验证坐标通路可用。")
    s.footer("证据：outputs/stage6/；outputs/stage8_geometry_egnn/；outputs/stage8b/。")

    s = add("核心结果：坐标通路可用，但不能外推为真实缺陷识别", "Key Results")
    s.header()
    panel(s, emu(0.72), emu(1.50), emu(5.10), emu(1.00), "Stage 8b macro F1", "")
    bar(s, emu(1.05), emu(2.75), "Geometry statistics baseline", 0.8986)
    bar(s, emu(1.05), emu(3.38), "Enhanced EGNN with coords", 1.0)
    bar(s, emu(1.05), emu(4.01), "Enhanced EGNN without coords", 0.1667, red=True)
    panel(s, emu(0.72), emu(4.85), emu(5.10), emu(1.10), "解释", "geometry task 可分；增强坐标输入有效；但缺少真实 defect ground truth。", red=True)
    s.image("outputs/stage8b/geometry_stat_distribution.png", emu(6.25), emu(1.50), emu(5.25), emu(4.85))
    s.footer("证据：outputs/stage8b/geometry_stats_baseline_metrics.csv；enhanced_geometry_egnn_ablation_summary.csv。")

    s = add("ARA 记录让复现结果可追踪、可审计、可继续扩展", "ARA & Summary")
    s.header()
    flow(s, emu(0.70), emu(1.52), ["data", "code", "output", "evidence", "claim", "limitation"], box_w=1.35, gap=0.22)
    panel(s, emu(0.80), emu(2.55), emu(2.05), emu(1.35), "Evidence", "outputs/*, reports/*, figures, metrics。")
    panel(s, emu(3.05), emu(2.55), emu(2.05), emu(1.35), "Trace", "REPRODUCTION_TRACE 与 ara_export/trace。")
    panel(s, emu(5.30), emu(2.55), emu(2.05), emu(1.35), "Claims", "明确可写入汇报的结论。")
    panel(s, emu(7.55), emu(2.55), emu(2.05), emu(1.35), "Limits", "禁止把 synthetic 结果当真实缺陷识别。", red=True)
    panel(s, emu(9.80), emu(2.55), emu(2.05), emu(1.35), "Next", "真实缺陷图像、专家标签、baseline。")
    s.image("outputs/stage8b/enhanced_geometry_egnn_training_curves.png", emu(0.80), emu(4.35), emu(4.4), emu(1.55))
    panel(s, emu(5.55), emu(4.32), emu(5.95), emu(1.25), "总结", "本次复现已形成结构化工程基线；科学性能结论需要真实含缺陷 TEM 图像与专家标签后再判断。", red=True)
    s.footer("证据：ara_export/MANIFEST.yaml；ara/REPRODUCTION_TRACE.md；ara/CLAIMS.md；reports/SUBMISSION_CHECKLIST.md。")

    return slides


def presentation_xml(n: int) -> str:
    sids = "".join(f'<p:sldId id="{256+i}" r:id="rId{i+2}"/>' for i in range(n))
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
                xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>
  <p:sldIdLst>{sids}</p:sldIdLst>
  <p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}" type="screen16x9"/>
  <p:notesSz cx="6858000" cy="9144000"/>
  <p:defaultTextStyle/>
</p:presentation>"""


def presentation_rels(n: int) -> str:
    rels = ['<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>']
    rels.extend(f'<Relationship Id="rId{i+2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i+1}.xml"/>' for i in range(n))
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{''.join(rels)}</Relationships>"""


def update_content_types(original: bytes, n: int) -> bytes:
    text = original.decode("utf-8")
    text = re.sub(r'<Override PartName="/ppt/slides/slide\d+\.xml" ContentType="application/vnd\.openxmlformats-officedocument\.presentationml\.slide\+xml"\s*/>', "", text)
    if 'Extension="png"' not in text:
        text = text.replace("</Types>", '<Default Extension="png" ContentType="image/png"/></Types>')
    overrides = "".join(
        f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        for i in range(1, n + 1)
    )
    return text.replace("</Types>", overrides + "</Types>").encode("utf-8")


def build_deck(slides: list[Slide]):
    if FINAL.exists():
        FINAL.unlink()
    with ZipFile(TEMPLATE, "r") as zin, ZipFile(FINAL, "w", ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            name = item.filename
            if name in {"[Content_Types].xml", "ppt/presentation.xml", "ppt/_rels/presentation.xml.rels"}:
                continue
            if name.startswith("ppt/slides/"):
                continue
            zout.writestr(item, zin.read(name))
        zout.writestr("[Content_Types].xml", update_content_types(zin.read("[Content_Types].xml"), len(slides)))
        zout.writestr("ppt/presentation.xml", presentation_xml(len(slides)))
        zout.writestr("ppt/_rels/presentation.xml.rels", presentation_rels(len(slides)))
        for slide in slides:
            zout.writestr(f"ppt/slides/slide{slide.idx}.xml", slide.xml())
            zout.writestr(f"ppt/slides/_rels/slide{slide.idx}.xml.rels", slide.rels_xml())
            for j, src in enumerate(slide.media, start=1):
                ext = src.suffix.lower().lstrip(".")
                zout.write(src, f"ppt/media/s{slide.idx}_{j}.{ext}")


def qa(slides: list[Slide]):
    with ZipFile(FINAL, "r") as zf:
        names = zf.namelist()
        slide_count = len([n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)])
        media = [n for n in names if n.startswith("ppt/media/")]
        assert slide_count == len(slides), (slide_count, len(slides))
        assert len(media) >= 14, media
        assert all(zf.getinfo(n).file_size > 0 for n in media)
        xml = "\n".join(zf.read(f"ppt/slides/slide{i}.xml").decode("utf-8") for i in range(1, len(slides) + 1))
        assert "Microsoft YaHei" in xml
        assert "12388E" in xml
        assert "C00000" in xml
    print(f"OK slides={slide_count} media={len(media)} file={FINAL}")


def main():
    if not TEMPLATE.exists():
        raise FileNotFoundError(TEMPLATE)
    slides = make_slides()
    build_deck(slides)
    qa(slides)


if __name__ == "__main__":
    main()
