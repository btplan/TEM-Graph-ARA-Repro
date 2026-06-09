from __future__ import annotations

import html
import re
import shutil
import struct
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[4]
WORKSPACE = Path(__file__).resolve().parent
OUTPUT_DIR = WORKSPACE / "output"
PREVIEW_DIR = WORKSPACE / "preview"
TEMPLATE = Path(r"C:/Users/Plan_/Desktop/模板ppt.pptx")
FINAL_PPTX = OUTPUT_DIR / "TEM-Graph-ARA-组会汇报.pptx"
PREVIEW_HTML = PREVIEW_DIR / "TEM-Graph-ARA-组会汇报-preview.html"

EMU_PER_INCH = 914400
SLIDE_W = 12192000
SLIDE_H = 6858000

COLORS = {
    "navy": "12388E",
    "ink": "0B2E59",
    "blue": "4874CB",
    "orange": "EE822F",
    "gold": "F2BA02",
    "green": "75BD42",
    "teal": "30C0B4",
    "red": "E54C5E",
    "bg": "F7F9FC",
    "paper": "FFFFFF",
    "muted": "6B7280",
    "line": "D7DEE8",
    "pale_blue": "EAF1FF",
    "pale_orange": "FFF2E6",
    "pale_green": "ECF8EF",
    "pale_red": "FDECEF",
}


def emu(inches: float) -> int:
    return int(round(inches * EMU_PER_INCH))


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def xml_attrs(**kwargs) -> str:
    return " ".join(f'{k}="{esc(v)}"' for k, v in kwargs.items() if v is not None)


def png_size(path: Path) -> tuple[int, int] | None:
    try:
        with path.open("rb") as f:
            sig = f.read(24)
        if sig[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        return struct.unpack(">II", sig[16:24])
    except OSError:
        return None


def fit_image(path: Path, x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    size = png_size(path)
    if not size:
        return x, y, w, h
    iw, ih = size
    scale = min(w / iw, h / ih)
    nw = int(iw * scale)
    nh = int(ih * scale)
    return x + (w - nw) // 2, y + (h - nh) // 2, nw, nh


class SlideBuilder:
    def __init__(self, idx: int, title: str, kicker: str = ""):
        self.idx = idx
        self.title = title
        self.kicker = kicker
        self.parts: list[str] = []
        self.rels: list[tuple[str, str, str]] = []
        self.media: list[Path] = []
        self.notes: list[str] = []

    def rel(self, rel_type: str, target: str) -> str:
        rid = f"rId{len(self.rels) + 1}"
        self.rels.append((rid, rel_type, target))
        return rid

    def add_bg(self, color: str = "bg"):
        self.rect(0, 0, SLIDE_W, SLIDE_H, COLORS[color], line=None, name="background")

    def rect(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        fill: str = "FFFFFF",
        line: str | None = "D7DEE8",
        radius: str = "rect",
        name: str = "shape",
        alpha: int | None = None,
    ):
        fill_xml = f'<a:solidFill><a:srgbClr val="{fill}">'
        if alpha is not None:
            fill_xml += f'<a:alpha val="{alpha}"/>'
        fill_xml += "</a:srgbClr></a:solidFill>"
        line_xml = '<a:ln><a:noFill/></a:ln>' if line is None else f'<a:ln w="9525"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>'
        spid = 1000 + len(self.parts)
        self.parts.append(
            f"""
            <p:sp>
              <p:nvSpPr><p:cNvPr id="{spid}" name="{esc(name)}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
              <p:spPr>
                <a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>
                <a:prstGeom prst="{radius}"><a:avLst/></a:prstGeom>
                {fill_xml}
                {line_xml}
              </p:spPr>
              <p:txBody><a:bodyPr/><a:lstStyle/><a:p/></p:txBody>
            </p:sp>
            """
        )

    def line(self, x: int, y: int, w: int, color: str = "12388E", thickness: int = 2):
        self.rect(x, y, w, emu(thickness / 96), color, line=None, name="rule")

    def text(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        text: str | list[str],
        size: int = 24,
        color: str = "0B2E59",
        bold: bool = True,
        fill: str | None = None,
        line: str | None = None,
        align: str = "l",
        valign: str = "top",
        margin: int = 120000,
        name: str = "text",
    ):
        paragraphs = text if isinstance(text, list) else str(text).split("\n")
        fill_xml = "<a:noFill/>" if fill is None else f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
        line_xml = '<a:ln><a:noFill/></a:ln>' if line is None else f'<a:ln w="9525"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>'
        anchor = {"top": "t", "mid": "ctr", "bottom": "b"}.get(valign, "t")
        p_xml = []
        for p in paragraphs:
            if p == "":
                p_xml.append("<a:p/>")
                continue
            p_xml.append(
                f"""
                <a:p>
                  <a:pPr algn="{align}"/>
                  <a:r>
                    <a:rPr lang="zh-CN" sz="{size * 100}" b="{1 if bold else 0}">
                      <a:solidFill><a:srgbClr val="{color}"/></a:solidFill>
                      <a:latin typeface="Microsoft YaHei"/>
                      <a:ea typeface="Microsoft YaHei"/>
                      <a:cs typeface="Microsoft YaHei"/>
                    </a:rPr>
                    <a:t>{esc(p)}</a:t>
                  </a:r>
                </a:p>
                """
            )
        spid = 1000 + len(self.parts)
        self.parts.append(
            f"""
            <p:sp>
              <p:nvSpPr><p:cNvPr id="{spid}" name="{esc(name)}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>
              <p:spPr>
                <a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>
                <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
                {fill_xml}
                {line_xml}
              </p:spPr>
              <p:txBody>
                <a:bodyPr wrap="square" anchor="{anchor}" lIns="{margin}" tIns="{margin}" rIns="{margin}" bIns="{margin}"/>
                <a:lstStyle/>
                {''.join(p_xml)}
              </p:txBody>
            </p:sp>
            """
        )

    def bullet_list(self, x: int, y: int, w: int, h: int, items: list[str], size: int = 19, color: str = "0B2E59"):
        self.text(x, y, w, h, [f"• {item}" for item in items], size=size, color=color, bold=True)

    def image(self, path: str, x: int, y: int, w: int, h: int, name: str = "image", fit: bool = True):
        src = ROOT / path
        if not src.exists():
            self.notes.append(f"Missing image: {path}")
            self.text(x, y, w, h, f"缺失图片：{path}", size=16, color=COLORS["red"], fill=COLORS["pale_red"], line=COLORS["red"])
            return
        media_idx = len(self.media) + 1
        ext = src.suffix.lower().lstrip(".") or "png"
        target = f"../media/image_s{self.idx}_{media_idx}.{ext}"
        rid = self.rel("http://schemas.openxmlformats.org/officeDocument/2006/relationships/image", target)
        self.media.append(src)
        ix, iy, iw, ih = fit_image(src, x, y, w, h) if fit else (x, y, w, h)
        spid = 1000 + len(self.parts)
        self.parts.append(
            f"""
            <p:pic>
              <p:nvPicPr><p:cNvPr id="{spid}" name="{esc(name)}"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>
              <p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>
              <p:spPr><a:xfrm><a:off x="{ix}" y="{iy}"/><a:ext cx="{iw}" cy="{ih}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>
            </p:pic>
            """
        )

    def header(self):
        self.text(emu(0.58), emu(0.28), emu(2.0), emu(0.28), self.kicker, size=10, color=COLORS["navy"], bold=True, margin=0)
        self.line(emu(0.58), emu(0.68), emu(0.54), COLORS["orange"], 3)
        self.text(emu(0.58), emu(0.75), emu(9.9), emu(0.72), self.title, size=26, color=COLORS["ink"], bold=True, margin=0)
        self.text(emu(11.75), emu(0.32), emu(0.8), emu(0.28), f"{self.idx:02d}", size=10, color=COLORS["muted"], bold=True, align="r", margin=0)

    def footer(self, source: str = "资料：论文、Supporting Information 与本项目复现产物"):
        self.line(emu(0.58), emu(7.03), emu(11.95), COLORS["line"], 1)
        self.text(emu(0.58), emu(7.08), emu(8.5), emu(0.22), source, size=8, color=COLORS["muted"], bold=True, margin=0)

    def xml(self) -> str:
        return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
       xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{SLIDE_W}" cy="{SLIDE_H}"/><a:chOff x="0" y="0"/><a:chExt cx="{SLIDE_W}" cy="{SLIDE_H}"/></a:xfrm></p:grpSpPr>
      {''.join(self.parts)}
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>"""

    def rels_xml(self) -> str:
        layout = '<Relationship Id="rIdLayout" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        rels = [layout]
        for rid, typ, target in self.rels:
            rels.append(f'<Relationship Id="{rid}" Type="{typ}" Target="{esc(target)}"/>')
        return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  {''.join(rels)}
</Relationships>"""


def card(sl: SlideBuilder, x, y, w, h, title, body, fill="FFFFFF", accent="12388E"):
    sl.rect(x, y, w, h, fill, line=COLORS["line"], radius="roundRect", name="card")
    sl.line(x + emu(0.18), y + emu(0.18), emu(0.42), accent, 4)
    sl.text(x + emu(0.18), y + emu(0.28), w - emu(0.36), emu(0.35), title, size=15, color=COLORS["ink"], bold=True, margin=0)
    sl.text(x + emu(0.18), y + emu(0.74), w - emu(0.36), h - emu(0.86), body, size=12, color=COLORS["muted"], bold=True, margin=0)


def metric(sl: SlideBuilder, x, y, w, h, value, label, color="12388E", note=""):
    sl.rect(x, y, w, h, "FFFFFF", line=COLORS["line"], radius="roundRect")
    sl.text(x + emu(0.14), y + emu(0.15), w - emu(0.28), emu(0.42), value, size=25, color=color, bold=True, margin=0)
    sl.text(x + emu(0.14), y + emu(0.62), w - emu(0.28), emu(0.26), label, size=10, color=COLORS["ink"], bold=True, margin=0)
    if note:
        sl.text(x + emu(0.14), y + emu(0.92), w - emu(0.28), emu(0.24), note, size=8, color=COLORS["muted"], bold=True, margin=0)


def flow(sl: SlideBuilder, x_inches, y, labels: list[str], colors: list[str] | None = None, box_w=1.55, gap=0.28):
    colors = colors or [COLORS["pale_blue"]] * len(labels)
    for i, label in enumerate(labels):
        bx = emu(x_inches + i * (box_w + gap))
        sl.rect(bx, y, emu(box_w), emu(0.72), colors[i], line=COLORS["navy"], radius="roundRect")
        sl.text(bx + emu(0.07), y + emu(0.12), emu(box_w - 0.14), emu(0.46), label, size=10, color=COLORS["ink"], align="ctr", valign="mid", margin=0)
        if i < len(labels) - 1:
            sl.line(bx + emu(box_w), y + emu(0.36), emu(gap), COLORS["orange"], 2)


def bar(sl: SlideBuilder, x, y, label, value, max_value=1.0, color="12388E", note=""):
    sl.text(x, y, emu(2.3), emu(0.25), label, size=11, color=COLORS["ink"], bold=True, margin=0)
    sl.rect(x + emu(2.45), y + emu(0.04), emu(4.2), emu(0.18), "E5EAF1", line=None)
    sl.rect(x + emu(2.45), y + emu(0.04), int(emu(4.2) * value / max_value), emu(0.18), color, line=None)
    sl.text(x + emu(6.8), y - emu(0.01), emu(1.2), emu(0.25), note or f"{value:.3f}", size=10, color=color, bold=True, margin=0)


def make_slides() -> list[SlideBuilder]:
    slides: list[SlideBuilder] = []

    def add(title, kicker):
        sl = SlideBuilder(len(slides) + 1, title, kicker)
        slides.append(sl)
        return sl

    # 1
    sl = add("从文献图表示到工程级复现：TEM Graph EGNN 与 ARA 证据链", "组会汇报")
    sl.rect(0, 0, SLIDE_W, SLIDE_H, COLORS["ink"], line=None)
    sl.rect(emu(0.35), emu(0.35), emu(12.6), emu(6.8), "FFFFFF", line=None, alpha=6000)
    sl.text(emu(0.75), emu(0.78), emu(1.8), emu(0.32), "文献复现汇报", size=11, color="FFFFFF", bold=True, margin=0)
    sl.text(emu(0.75), emu(1.32), emu(10.8), emu(1.45), "Exploring Structure Diversity in Atomic Resolution Microscopy With Graph", size=33, color="FFFFFF", bold=True, margin=0)
    sl.text(emu(0.75), emu(2.95), emu(10.2), emu(0.62), "文献介绍 + TEM ImageNet 替代数据工程复现 + ARA 风格科研记录", size=18, color="EAF1FF", bold=True, margin=0)
    flow(sl, emu(0.78) / EMU_PER_INCH, emu(4.3), ["TEM 图像", "原子中心", "Delaunay 图", "局部样本", "EGNN 诊断", "ARA 证据"], [COLORS["pale_blue"], COLORS["pale_blue"], COLORS["pale_green"], COLORS["pale_green"], COLORS["pale_orange"], COLORS["pale_red"]], box_w=1.55, gap=0.16)
    sl.text(emu(0.75), emu(6.55), emu(8.0), emu(0.28), "字体：微软雅黑；证据图来自本项目 outputs/ 与 ara_export/", size=9, color="D7DEE8", bold=True, margin=0)

    # 2
    sl = add("汇报逻辑：先讲文献，再讲复现如何被 ARA 化记录", "汇报逻辑")
    sl.add_bg(); sl.header()
    card(sl, emu(0.7), emu(1.75), emu(3.65), emu(3.8), "01 文献本身（主线）", "背景与问题\n图表示构造\nEGNN 思路\n结果贡献与局限", COLORS["pale_blue"], COLORS["navy"])
    card(sl, emu(4.85), emu(1.75), emu(3.65), emu(3.8), "02 复现工作（证据）", "替代数据边界\n坐标解析修正\n图样本生成\n坐标通路诊断", COLORS["pale_green"], COLORS["green"])
    card(sl, emu(9.0), emu(1.75), emu(3.65), emu(3.8), "03 ARA 体现（贯穿）", "每步输入输出\n失败与修正\n有效/作废链路\n可声明/不可声明", COLORS["pale_orange"], COLORS["orange"])
    sl.text(emu(0.72), emu(5.95), emu(11.7), emu(0.48), "注意：ARA 不作为长篇概念介绍，而是嵌入复现链路，回答“结果为什么可信、哪里不能外推”。", size=16, color=COLORS["ink"], bold=True, fill="FFFFFF", line=COLORS["line"])
    sl.footer()

    # 3
    sl = add("原子分辨显微图像的难点：看见原子不等于得到可学习结构", "文献背景")
    sl.add_bg(); sl.header()
    sl.image("data/selected_raw/images/14167.png", emu(0.75), emu(1.7), emu(4.1), emu(4.2), "TEM image")
    card(sl, emu(5.15), emu(1.72), emu(3.2), emu(1.45), "图像层面", "原子柱强度、噪声、漂移和材料背景叠加，直接像素学习容易混入成像域差异。", COLORS["pale_blue"], COLORS["navy"])
    card(sl, emu(5.15), emu(3.38), emu(3.2), emu(1.45), "结构层面", "真正需要被建模的是局部邻接、相对坐标、缺陷附近的结构扰动。", COLORS["pale_green"], COLORS["green"])
    card(sl, emu(8.75), emu(1.72), emu(3.55), emu(3.1), "文献切入点", "把 atomic-resolution microscopy 从“图像”转为“原子级 graph representation”，让结构多样性和缺陷模式进入图学习框架。", "FFFFFF", COLORS["orange"])
    sl.text(emu(8.78), emu(5.15), emu(3.5), emu(0.55), "汇报中的 TEM 图为复现替代数据示意，不代表原文数据。", size=12, color=COLORS["muted"], bold=True, margin=0)
    sl.footer()

    # 4
    sl = add("文献科学问题：如何用图结构表达显微图像中的结构多样性", "研究问题")
    sl.add_bg(); sl.header()
    flow(sl, 0.8, emu(1.85), ["原始显微图像", "原子定位", "邻接图", "局部结构样本", "缺陷/结构分类"], [COLORS["pale_blue"], COLORS["pale_blue"], COLORS["pale_green"], COLORS["pale_green"], COLORS["pale_orange"]], box_w=1.85, gap=0.33)
    card(sl, emu(0.85), emu(3.25), emu(3.5), emu(2.0), "核心假设", "结构差异不只体现在像素强度，也体现在原子节点之间的几何关系。", "FFFFFF", COLORS["navy"])
    card(sl, emu(4.85), emu(3.25), emu(3.5), emu(2.0), "模型需求", "模型需要同时读取节点特征、边连接、相对坐标，并对局部结构扰动敏感。", "FFFFFF", COLORS["green"])
    card(sl, emu(8.85), emu(3.25), emu(3.5), emu(2.0), "评价边界", "缺陷分类必须依赖明确标签和数据来源；没有 ground truth 时只能做工程通路验证。", "FFFFFF", COLORS["red"])
    sl.footer()

    # 5
    sl = add("文献方法总览：从原子中心到 graph sample，再到图神经网络", "方法主线")
    sl.add_bg(); sl.header()
    flow(sl, 0.65, emu(1.58), ["Atom columns", "Delaunay graph", "Hop-k subgraph", "Node features", "Relative coords", "EGNN classifier"], [COLORS["pale_blue"], COLORS["pale_green"], COLORS["pale_green"], COLORS["pale_orange"], COLORS["pale_orange"], COLORS["pale_red"]], box_w=1.68, gap=0.2)
    sl.text(emu(0.82), emu(3.0), emu(11.7), emu(0.42), "这套方法的价值在于：把显微图像转换为“可审计的结构对象”，而不是把整幅图直接喂给黑箱分类器。", size=18, color=COLORS["ink"], bold=True, fill="FFFFFF", line=COLORS["line"])
    card(sl, emu(0.82), emu(3.75), emu(2.75), emu(1.55), "节点", "原子柱或局部中心，携带强度 patch 等特征。", COLORS["pale_blue"], COLORS["navy"])
    card(sl, emu(3.82), emu(3.75), emu(2.75), emu(1.55), "边", "平面近邻关系，表达局部拓扑结构。", COLORS["pale_green"], COLORS["green"])
    card(sl, emu(6.82), emu(3.75), emu(2.75), emu(1.55), "坐标", "相对中心的几何位置，支撑结构扰动判断。", COLORS["pale_orange"], COLORS["orange"])
    card(sl, emu(9.82), emu(3.75), emu(2.55), emu(1.55), "输出", "局部结构或缺陷类别，依赖标签定义。", COLORS["pale_red"], COLORS["red"])
    sl.footer()

    # 6
    sl = add("文献数据与标签：结构类别定义决定了模型结论能否外推", "数据与任务")
    sl.add_bg(); sl.header()
    sl.text(emu(0.75), emu(1.55), emu(11.8), emu(0.45), "文献围绕 atomic-resolution microscopy 的结构多样性建模；报告中提到的 normal / vacancy / vacancy-line 类任务必须理解为原文定义的数据标签。", size=15, color=COLORS["ink"], bold=True, fill="FFFFFF", line=COLORS["line"])
    card(sl, emu(0.85), emu(2.35), emu(3.55), emu(2.25), "为什么标签重要", "图网络只是在给定标签边界下学习结构差异；如果标签是 synthetic 或假设标签，指标不能解释为真实缺陷识别能力。", "FFFFFF", COLORS["red"])
    card(sl, emu(4.85), emu(2.35), emu(3.55), emu(2.25), "文献评价重点", "关注图表示是否比直接图像/弱结构表示更能捕捉局部结构多样性。", COLORS["pale_blue"], COLORS["navy"])
    card(sl, emu(8.85), emu(2.35), emu(3.55), emu(2.25), "复现启示", "没有原始数据和源码时，优先复现工程链路与可审计证据，而不是冒充数值复现。", COLORS["pale_green"], COLORS["green"])
    sl.text(emu(0.85), emu(5.15), emu(11.55), emu(0.7), "本项目采用 TEM ImageNet v1.3 作为替代图像来源，因此后续所有分类指标都只解释为 synthetic pipeline / 坐标通路诊断。", size=16, color=COLORS["red"], bold=True, fill=COLORS["pale_red"], line=COLORS["red"])
    sl.footer()

    # 7
    sl = add("文献图构建思想：邻接关系让“局部结构”成为模型输入", "图表示")
    sl.add_bg(); sl.header()
    sl.image("outputs/stage3_corrected/graph_overlays/14167_graph_overlay.png", emu(0.75), emu(1.55), emu(4.6), emu(4.55), "graph overlay")
    card(sl, emu(5.65), emu(1.65), emu(3.0), emu(1.45), "从点到图", "先定位原子中心，再构造平面近邻图，保留局部拓扑。", COLORS["pale_blue"], COLORS["navy"])
    card(sl, emu(5.65), emu(3.32), emu(3.0), emu(1.45), "从全图到样本", "以中心节点为锚，提取 hop-k 局部子图，形成可训练样本。", COLORS["pale_green"], COLORS["green"])
    card(sl, emu(9.05), emu(1.65), emu(3.15), emu(3.12), "为什么适合缺陷", "点缺陷和线缺陷都不是单个像素现象，而是局部邻接、距离、方向与强度共同变化。", "FFFFFF", COLORS["orange"])
    sl.text(emu(0.78), emu(6.14), emu(4.4), emu(0.28), "图为本项目 corrected Delaunay graph overlay，用作方法示意。", size=9, color=COLORS["muted"], bold=True, margin=0)
    sl.footer()

    # 8
    sl = add("模型思想：EGNN 让坐标信息进入图学习，而不是只看节点强度", "模型思路")
    sl.add_bg(); sl.header()
    sl.rect(emu(0.85), emu(1.65), emu(3.0), emu(3.7), COLORS["pale_blue"], line=COLORS["navy"], radius="roundRect")
    sl.text(emu(1.05), emu(1.95), emu(2.6), emu(0.5), "节点特征", size=18, color=COLORS["navy"], bold=True, align="ctr", margin=0)
    sl.text(emu(1.05), emu(2.65), emu(2.6), emu(1.2), "灰度 patch\n局部强度\n中心上下文", size=15, color=COLORS["ink"], align="ctr", margin=0)
    sl.rect(emu(4.55), emu(1.65), emu(3.0), emu(3.7), COLORS["pale_green"], line=COLORS["green"], radius="roundRect")
    sl.text(emu(4.75), emu(1.95), emu(2.6), emu(0.5), "图结构", size=18, color=COLORS["green"], bold=True, align="ctr", margin=0)
    sl.text(emu(4.75), emu(2.65), emu(2.6), emu(1.2), "邻接边\n局部拓扑\n子图结构", size=15, color=COLORS["ink"], align="ctr", margin=0)
    sl.rect(emu(8.25), emu(1.65), emu(3.0), emu(3.7), COLORS["pale_orange"], line=COLORS["orange"], radius="roundRect")
    sl.text(emu(8.45), emu(1.95), emu(2.6), emu(0.5), "坐标通路", size=18, color=COLORS["orange"], bold=True, align="ctr", margin=0)
    sl.text(emu(8.45), emu(2.65), emu(2.6), emu(1.2), "相对坐标\n距离关系\n几何扰动", size=15, color=COLORS["ink"], align="ctr", margin=0)
    sl.line(emu(3.85), emu(3.5), emu(0.7), COLORS["orange"], 3)
    sl.line(emu(7.55), emu(3.5), emu(0.7), COLORS["orange"], 3)
    sl.text(emu(1.6), emu(5.75), emu(9.7), emu(0.45), "复现中的 Stage 8/8b 正是围绕“坐标通路是否真的被模型利用”展开诊断。", size=16, color=COLORS["ink"], bold=True, fill="FFFFFF", line=COLORS["line"])
    sl.footer()

    # 9
    sl = add("文献贡献：把显微结构学习从像素任务推进到结构对象任务", "文献贡献")
    sl.add_bg(); sl.header()
    card(sl, emu(0.8), emu(1.55), emu(3.55), emu(2.0), "表示层贡献", "用 graph representation 明确表达原子级邻接、局部拓扑和坐标关系。", COLORS["pale_blue"], COLORS["navy"])
    card(sl, emu(4.85), emu(1.55), emu(3.55), emu(2.0), "建模层贡献", "让图神经网络直接处理局部结构样本，降低直接像素分类的结构歧义。", COLORS["pale_green"], COLORS["green"])
    card(sl, emu(8.9), emu(1.55), emu(3.55), emu(2.0), "科研范式贡献", "提示 STEM+ML 需要结构量化、metadata 和可复现实验记录支撑。", COLORS["pale_orange"], COLORS["orange"])
    sl.text(emu(0.8), emu(4.15), emu(11.65), emu(1.1), "对本项目最重要的启发：复现不应只追最终 F1，而应把从图像到结构样本的中间对象逐步固定、检查和记录。", size=22, color=COLORS["ink"], bold=True, fill="FFFFFF", line=COLORS["line"])
    sl.footer()

    # 10
    sl = add("文献局限与复现切入点：没有原始链路时，先复现结构化流程", "文献评价")
    sl.add_bg(); sl.header()
    card(sl, emu(0.85), emu(1.65), emu(5.35), emu(3.7), "难以直接数值复现", "本项目未获得原文源码和原始数据；因此不能严肃声称复现原文 MoS2 vacancy / vacancy-line 的真实分类指标。", COLORS["pale_red"], COLORS["red"])
    card(sl, emu(6.75), emu(1.65), emu(5.35), emu(3.7), "可复现的工程核心", "可以复现图表示思想：替代 TEM 图像、原子中心、Delaunay 图、局部 graph sample、节点特征、相对坐标和 EGNN 诊断。", COLORS["pale_green"], COLORS["green"])
    sl.text(emu(0.85), emu(5.75), emu(11.25), emu(0.45), "这一定义直接决定了后续汇报口径：工程级复现 + ARA 证据链，而不是原文数值复现。", size=16, color=COLORS["ink"], bold=True, fill="FFFFFF", line=COLORS["line"])
    sl.footer()

    # 11
    sl = add("复现目标：跑通工程链路，并把每一步变成可审计证据", "复现范围")
    sl.add_bg(); sl.header()
    flow(sl, 0.68, emu(1.55), ["选图", "坐标修正", "构图", "样本", "标签", "训练", "诊断"], [COLORS["pale_blue"], COLORS["pale_blue"], COLORS["pale_green"], COLORS["pale_green"], COLORS["pale_orange"], COLORS["pale_orange"], COLORS["pale_red"]], box_w=1.42, gap=0.22)
    metric(sl, emu(0.85), emu(3.1), emu(2.35), emu(1.35), "12", "人工确认 TEM 图像", COLORS["navy"], "TEM ImageNet v1.3")
    metric(sl, emu(3.55), emu(3.1), emu(2.35), emu(1.35), "958", "graph samples", COLORS["green"], "Stage 4")
    metric(sl, emu(6.25), emu(3.1), emu(2.35), emu(1.35), "2502", "synthetic samples", COLORS["orange"], "Stage 5/7")
    metric(sl, emu(8.95), emu(3.1), emu(2.35), emu(1.35), "10", "failure records", COLORS["red"], "F001-F010")
    sl.text(emu(0.85), emu(5.2), emu(11.3), emu(0.58), "ARA 体现从这里开始：每个数字都有对应文件、每个失败都有编号、每个修正都有有效链路和作废链路。", size=17, color=COLORS["ink"], bold=True, fill="FFFFFF", line=COLORS["line"])
    sl.footer("资料：reports/SUBMISSION_CHECKLIST.md；ara_export/MANIFEST.yaml")

    # 12
    sl = add("数据替代与选图：先保证图像可定位、可构图，再进入模型", "Stage 1")
    sl.add_bg(); sl.header()
    sl.image("data/selected_raw/images/13231.png", emu(0.75), emu(1.58), emu(3.35), emu(3.35), "selected image")
    sl.image("data/selected_raw/images/13411.png", emu(4.35), emu(1.58), emu(3.35), emu(3.35), "selected image")
    card(sl, emu(8.15), emu(1.58), emu(3.9), emu(1.45), "选图原则", "优先保留原子柱可辨、position 文件可用于中心参考、后续图构建可 QA 的图像。", COLORS["pale_blue"], COLORS["navy"])
    card(sl, emu(8.15), emu(3.27), emu(3.9), emu(1.45), "ARA 记录", "selected_images.csv、contact sheet、manual review template 固化了数据选择过程。", COLORS["pale_green"], COLORS["green"])
    sl.text(emu(0.78), emu(5.35), emu(11.4), emu(0.52), "边界：TEM ImageNet 替代图像不提供真实 normal / vacancy / line defect 标签，不能用于真实缺陷性能声明。", size=15, color=COLORS["red"], bold=True, fill=COLORS["pale_red"], line=COLORS["red"])
    sl.footer("证据：outputs/stage1/selected_images.csv；data/selected_raw/images/")

    # 13
    sl = add("关键失败之一：position 坐标解释错误，必须先修正再构图", "Stage 2")
    sl.add_bg(); sl.header()
    sl.image("outputs/stage2b/alignment_overlays/14167_alignment_compare.png", emu(0.65), emu(1.45), emu(5.6), emu(4.65), "alignment compare")
    sl.image("outputs/stage2c/corrected_overlays/14167_corrected_overlay.png", emu(6.55), emu(1.45), emu(3.0), emu(3.1), "corrected overlay")
    card(sl, emu(9.75), emu(1.45), emu(2.55), emu(1.45), "失败", "`raw_xy` overlay 不能准确压到原子柱中心。", COLORS["pale_red"], COLORS["red"])
    card(sl, emu(9.75), emu(3.12), emu(2.55), emu(1.45), "修正", "人工复核后统一采用 `swapped_yx`。", COLORS["pale_green"], COLORS["green"])
    sl.text(emu(6.55), emu(4.85), emu(5.75), emu(0.65), "ARA 价值：旧 Stage 2/3 被显式作废，后续有效链路从 Stage 2c corrected centers 开始。", size=15, color=COLORS["ink"], bold=True, fill="FFFFFF", line=COLORS["line"])
    sl.footer("证据：outputs/stage2b/alignment_scores.csv；outputs/stage2c/corrected_centers_summary.csv")

    # 14
    sl = add("构图结果：corrected Delaunay graph 成为后续样本的有效输入", "Stage 3")
    sl.add_bg(); sl.header()
    sl.image("outputs/stage3_corrected/graph_overlays/13231_graph_overlay.png", emu(0.75), emu(1.45), emu(4.6), emu(4.55), "graph")
    card(sl, emu(5.75), emu(1.55), emu(3.0), emu(1.55), "有效链路", "outputs/stage3_corrected/graphs 来自 Stage 2c corrected centers。", COLORS["pale_green"], COLORS["green"])
    card(sl, emu(5.75), emu(3.35), emu(3.0), emu(1.55), "作废链路", "旧 outputs/stage3 基于错误 raw_xy centers，保留但不能作为有效输入。", COLORS["pale_red"], COLORS["red"])
    card(sl, emu(9.1), emu(1.55), emu(3.0), emu(3.35), "人工 QA", "08092 sparse、13825 chain-like 等失败样本保留为 QA-only / failure-case，而不是混入主训练。", "FFFFFF", COLORS["orange"])
    sl.footer("证据：outputs/stage3_corrected/graph_stats.csv；manual_graph_qa.csv")

    # 15
    sl = add("局部 graph sample：复现了文献图表示的工程核心", "Stage 4-5")
    sl.add_bg(); sl.header()
    sl.image("outputs/stage4/graph_sample_examples.png", emu(0.65), emu(1.45), emu(5.3), emu(4.25), "samples")
    metric(sl, emu(6.25), emu(1.55), emu(2.15), emu(1.25), "958", "总 graph samples", COLORS["navy"], "")
    metric(sl, emu(8.65), emu(1.55), emu(2.15), emu(1.25), "834", "主训练候选", COLORS["green"], "")
    metric(sl, emu(6.25), emu(3.05), emu(2.15), emu(1.25), "9D", "节点灰度特征", COLORS["orange"], "3x3 patch")
    metric(sl, emu(8.65), emu(3.05), emu(2.15), emu(1.25), "rel", "相对坐标", COLORS["teal"], "center-normalized")
    sl.text(emu(6.25), emu(4.75), emu(5.7), emu(0.58), "Stage 5 / Stage 7 都基于同一批 parent samples 构造 synthetic labels，用于测试工程通路。", size=15, color=COLORS["ink"], bold=True, fill="FFFFFF", line=COLORS["line"])
    sl.footer("证据：outputs/stage4/graph_samples_summary.csv；outputs/stage5/synthetic_dataset_summary.csv")

    # 16
    sl = add("Intensity synthetic task 暴露 domain shift：高训练分数不等于真实泛化", "Stage 6-6b")
    sl.add_bg(); sl.header()
    sl.image("outputs/stage6/egnn_ablation_barplot.png", emu(0.65), emu(1.45), emu(4.25), emu(3.05), "stage6 ablation")
    sl.image("outputs/stage6b/normal_failure_cases.png", emu(0.65), emu(4.78), emu(4.25), emu(1.45), "failure cases")
    card(sl, emu(5.25), emu(1.45), emu(3.2), emu(1.4), "现象", "test normal_f1 = 0；test normal 大多被预测为 point_defect_like。", COLORS["pale_red"], COLORS["red"])
    card(sl, emu(5.25), emu(3.1), emu(3.2), emu(1.4), "诊断", "normal test mean feature 低于 train：0.646 vs 0.884。", COLORS["pale_orange"], COLORS["orange"])
    card(sl, emu(8.8), emu(1.45), emu(3.35), emu(3.05), "结论", "这是 synthetic intensity label 与 image-level split 的 domain shift 证据，不能解释为真实缺陷识别失败或成功。", "FFFFFF", COLORS["navy"])
    sl.text(emu(5.25), emu(5.1), emu(6.9), emu(0.58), "ARA 体现：失败被保留为 F008，并反向推动 Stage 7/8b 改做 geometry-sensitive 诊断。", size=15, color=COLORS["ink"], bold=True, fill="FFFFFF", line=COLORS["line"])
    sl.footer("证据：outputs/stage6b/stage6b_diagnostic_report.md")

    # 17
    sl = add("Geometry synthetic task：坐标通路可以被验证，但不能外推到真实缺陷", "Stage 7-8b")
    sl.add_bg(); sl.header()
    sl.image("outputs/stage8b/geometry_stat_distribution.png", emu(0.65), emu(1.45), emu(3.8), emu(3.25), "geometry distribution")
    sl.image("outputs/stage8b/enhanced_geometry_egnn_ablation_barplot.png", emu(4.75), emu(1.45), emu(3.65), emu(3.25), "enhanced ablation")
    bar(sl, emu(8.75), emu(1.75), "RandomForest statistics", 0.8986, 1.0, COLORS["green"], "macro F1 0.899")
    bar(sl, emu(8.75), emu(2.45), "Enhanced EGNN with coords", 1.0000, 1.0, COLORS["navy"], "macro F1 1.000")
    bar(sl, emu(8.75), emu(3.15), "Enhanced EGNN without coords", 0.1667, 1.0, COLORS["red"], "macro F1 0.167")
    sl.text(emu(0.75), emu(5.15), emu(11.55), emu(0.78), "解释：Stage 7 的 geometry signal 是可分的；增强坐标注入后，模型能利用坐标。边界：这是 engineered synthetic task，不是真实 vacancy 识别。", size=15, color=COLORS["ink"], bold=True, fill="FFFFFF", line=COLORS["line"])
    sl.footer("证据：outputs/stage8b/geometry_stats_baseline_metrics.csv；enhanced_geometry_egnn_ablation_summary.csv")

    # 18
    sl = add("ARA 在复现链路中的体现：不是口号，而是每一步可追踪", "ARA 贯穿")
    sl.add_bg(); sl.header()
    flow(sl, 0.72, emu(1.55), ["SPEC", "TASK_GRAPH", "EVIDENCE", "FAILURES", "CLAIMS", "SKILLS"], [COLORS["pale_blue"], COLORS["pale_blue"], COLORS["pale_green"], COLORS["pale_red"], COLORS["pale_orange"], COLORS["pale_green"]], box_w=1.65, gap=0.25)
    card(sl, emu(0.85), emu(3.0), emu(3.55), emu(2.0), "证据化", "每个阶段保留输入、输出、指标、可视化和摘要报告。", "FFFFFF", COLORS["navy"])
    card(sl, emu(4.85), emu(3.0), emu(3.55), emu(2.0), "失败资产化", "坐标解析错误、domain shift、弱坐标注入都进入 failure registry。", "FFFFFF", COLORS["red"])
    card(sl, emu(8.85), emu(3.0), emu(3.55), emu(2.0), "声明边界", "哪些能写进汇报、哪些必须禁止，由 CLAIMS / limitations 固化。", "FFFFFF", COLORS["orange"])
    sl.text(emu(0.85), emu(5.62), emu(11.55), emu(0.52), "因此 ARA 在这里的作用是把“复现过程”变成可审计科研对象，而不是只交一份跑过的代码。", size=16, color=COLORS["ink"], bold=True, fill="FFFFFF", line=COLORS["line"])
    sl.footer("证据：ara/REPRODUCTION_TRACE.md；ara/FAILURE_REGISTRY.md；ara/CLAIMS.md；ara/SKILLS/")

    # 19
    sl = add("汇报口径：能声明什么，不能声明什么", "声明边界")
    sl.add_bg(); sl.header()
    sl.rect(emu(0.75), emu(1.5), emu(5.65), emu(4.85), COLORS["pale_green"], line=COLORS["green"], radius="roundRect")
    sl.text(emu(1.0), emu(1.82), emu(5.1), emu(0.38), "可以声明", size=18, color=COLORS["green"], bold=True, margin=0)
    sl.bullet_list(emu(1.0), emu(2.35), emu(5.05), emu(3.45), [
        "跑通 TEM image -> graph sample -> EGNN 诊断链路",
        "发现并修正 raw_xy / swapped_yx 坐标解释问题",
        "复现 graph representation 的工程核心",
        "用 Stage 8b 验证增强坐标输入可被模型利用",
        "形成 ARA trace / evidence / claims / failures / skills",
    ], size=12, color=COLORS["ink"])
    sl.rect(emu(6.85), emu(1.5), emu(5.65), emu(4.85), COLORS["pale_red"], line=COLORS["red"], radius="roundRect")
    sl.text(emu(7.1), emu(1.82), emu(5.1), emu(0.38), "不能声明", size=18, color=COLORS["red"], bold=True, margin=0)
    sl.bullet_list(emu(7.1), emu(2.35), emu(5.05), emu(3.45), [
        "不能说识别了真实 TEM 缺陷",
        "不能把 synthetic labels 等同于 vacancy ground truth",
        "不能说复现了原文真实 MoS2 vacancy F1",
        "不能说当前模型具备真实材料缺陷识别能力",
        "不能把 Stage 8 随机结果解释为坐标无用",
    ], size=12, color=COLORS["ink"])
    sl.footer("证据：reports/SUBMISSION_CHECKLIST.md；ara/CLAIMS.md")

    # 20
    sl = add("总结：文献给出结构图学习路线，复现给出可审计工程基线", "总结与下一步")
    sl.add_bg(); sl.header()
    card(sl, emu(0.85), emu(1.45), emu(3.55), emu(2.0), "文献收获", "atomic-resolution microscopy 的 ML 关键不只是图像分类，而是结构量化与图表示。", COLORS["pale_blue"], COLORS["navy"])
    card(sl, emu(4.85), emu(1.45), emu(3.55), emu(2.0), "复现收获", "工程链路已跑通；关键失败被定位、修正并纳入证据链。", COLORS["pale_green"], COLORS["green"])
    card(sl, emu(8.85), emu(1.45), emu(3.55), emu(2.0), "ARA 收获", "把复现过程组织成 trace、failure registry、claims 和 reusable skills。", COLORS["pale_orange"], COLORS["orange"])
    sl.text(emu(0.85), emu(4.05), emu(11.55), emu(0.42), "下一步优先级", size=18, color=COLORS["ink"], bold=True, margin=0)
    sl.bullet_list(emu(0.95), emu(4.65), emu(11.2), emu(1.25), [
        "引入真实含缺陷 TEM 图像与专家/人工标签",
        "在真实 normal / vacancy / line defect 标签上重新训练",
        "加入 ResNet patch baseline 与更接近原文的 EGNN 对照",
        "继续用 ARA 记录新增实验、失败模式和声明边界",
    ], size=14, color=COLORS["ink"])
    sl.footer()

    return slides


def rels_for_presentation(slide_count: int) -> str:
    rels = ['<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>']
    for i in range(slide_count):
        rels.append(f'<Relationship Id="rId{i + 2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i + 1}.xml"/>')
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  {''.join(rels)}
</Relationships>"""


def presentation_xml(slide_count: int) -> str:
    sld_ids = []
    for i in range(slide_count):
        sld_ids.append(f'<p:sldId id="{256 + i}" r:id="rId{i + 2}"/>')
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
                xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>
  <p:sldIdLst>{''.join(sld_ids)}</p:sldIdLst>
  <p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}" type="screen16x9"/>
  <p:notesSz cx="6858000" cy="9144000"/>
  <p:defaultTextStyle/>
</p:presentation>"""


def update_content_types(original: bytes, slide_count: int, media_exts: set[str]) -> bytes:
    text = original.decode("utf-8")
    text = re.sub(r'<Override PartName="/ppt/slides/slide\d+\.xml" ContentType="application/vnd\.openxmlformats-officedocument\.presentationml\.slide\+xml"\s*/>', "", text)
    defaults = []
    for ext, ctype in {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
    }.items():
        if ext in media_exts and f'Extension="{ext}"' not in text:
            defaults.append(f'<Default Extension="{ext}" ContentType="{ctype}"/>')
    overrides = "".join(
        f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        for i in range(1, slide_count + 1)
    )
    text = text.replace("</Types>", "".join(defaults) + overrides + "</Types>")
    return text.encode("utf-8")


def build_pptx(slides: list[SlideBuilder]):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    media_exts = set()
    with ZipFile(TEMPLATE, "r") as zin, ZipFile(FINAL_PPTX, "w", ZIP_DEFLATED) as zout:
        skip_prefixes = ("ppt/slides/",)
        for item in zin.infolist():
            name = item.filename
            if name == "ppt/presentation.xml" or name == "ppt/_rels/presentation.xml.rels":
                continue
            if name.startswith(skip_prefixes):
                continue
            if name == "[Content_Types].xml":
                continue
            zout.writestr(item, zin.read(name))
        content_types = update_content_types(zin.read("[Content_Types].xml"), len(slides), set(["png"]))
        zout.writestr("[Content_Types].xml", content_types)
        zout.writestr("ppt/presentation.xml", presentation_xml(len(slides)))
        zout.writestr("ppt/_rels/presentation.xml.rels", rels_for_presentation(len(slides)))
        for slide in slides:
            zout.writestr(f"ppt/slides/slide{slide.idx}.xml", slide.xml())
            zout.writestr(f"ppt/slides/_rels/slide{slide.idx}.xml.rels", slide.rels_xml())
            for mi, src in enumerate(slide.media, start=1):
                ext = src.suffix.lower().lstrip(".") or "png"
                media_exts.add(ext)
                zout.write(src, f"ppt/media/image_s{slide.idx}_{mi}.{ext}")


def build_preview(slides: list[SlideBuilder]):
    rows = []
    for sl in slides:
        rows.append(
            f"""
            <section>
              <div class="num">{sl.idx:02d}</div>
              <h2>{esc(sl.title)}</h2>
              <p>{esc(sl.kicker)}</p>
            </section>
            """
        )
    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>TEM Graph ARA PPT Preview</title>
<style>
body {{ margin: 0; font-family: "Microsoft YaHei", Arial, sans-serif; background: #eef2f7; color: #0B2E59; }}
.grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; padding: 18px; }}
section {{ aspect-ratio: 16 / 9; background: white; border: 1px solid #d7dee8; border-radius: 8px; padding: 14px; position: relative; box-sizing: border-box; box-shadow: 0 6px 16px rgba(11,46,89,.08); }}
.num {{ position: absolute; right: 12px; top: 10px; color: #6B7280; font-size: 12px; font-weight: 700; }}
h2 {{ font-size: 18px; line-height: 1.25; margin: 18px 0 10px; font-weight: 700; }}
p {{ font-size: 12px; color: #12388E; font-weight: 700; }}
</style>
</head>
<body><div class="grid">{''.join(rows)}</div></body>
</html>"""
    PREVIEW_HTML.write_text(html_text, encoding="utf-8")


def qa(slides: list[SlideBuilder]):
    with ZipFile(FINAL_PPTX, "r") as zf:
        names = zf.namelist()
        slide_xml = [n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)]
        media = [n for n in names if n.startswith("ppt/media/")]
        assert len(slide_xml) == len(slides), (len(slide_xml), len(slides))
        assert media, "no media embedded"
        for n in media:
            assert zf.getinfo(n).file_size > 0, n
        all_slide_text = "\n".join(zf.read(f"ppt/slides/slide{i}.xml").decode("utf-8") for i in range(1, len(slides) + 1))
        assert "Microsoft YaHei" in all_slide_text
        forbidden = ["template DNA", "production planning table", "internal route", "mockup family"]
        for f in forbidden:
            assert f not in all_slide_text, f
    print(f"OK slides={len(slides)} media={len(media)} pptx={FINAL_PPTX}")
    print(f"Preview={PREVIEW_HTML}")


def main():
    if not TEMPLATE.exists():
        raise FileNotFoundError(TEMPLATE)
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    if PREVIEW_DIR.exists():
        shutil.rmtree(PREVIEW_DIR)
    slides = make_slides()
    build_pptx(slides)
    build_preview(slides)
    qa(slides)


if __name__ == "__main__":
    main()
