"""Generate Pure-Vector Chinese Flowcharts for Chiral NPE Tokenization on (S)-Propranolol.

Produces two publication-grade pure-white Chinese versions in `D:/molecule/汇报材料/`:
1. `Chiral_NPE分词流程图_S普萘洛尔_中文版.{svg,pdf,png}`
   - 1:1 faithful Chinese localization of the (S)-Propranolol Chiral NPE diagram.
2. `Chiral_NPE分词流程图_S普萘洛尔_中文含SMILES与Token版.{svg,pdf,png}`
   - Annotated Chinese version including exact canonical isomeric SMILES, `vocab_3k.json`
     template SMILES for #492/#298/#208/#282, Stage-1 unordered token set, Stage-2 site-pair
     pointers, and deterministic `++1` SAFE assembly string.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

OUT_DIR = Path(r"D:\molecule\汇报材料")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_SANS = "Microsoft YaHei, PingFang SC, Arial, Helvetica, sans-serif"
FONT_LATIN = "Arial, Helvetica, sans-serif"
FONT_MONO = "Consolas, Arial, Microsoft YaHei, monospace"


def _extract_rdkit_svg_inner(svg_text: str) -> str:
    """Strip outer <svg> wrapper and white background <rect> from RDKit MolDraw2DSVG output."""
    # Remove XML declaration and comments
    s = re.sub(r"<\?xml[^>]*\?>", "", svg_text)
    s = re.sub(r"<!--.*?-->", "", s, flags=re.DOTALL)
    # Extract inner content of <svg ...>...</svg>
    m = re.search(r"<svg[^>]*>(.*)</svg>", s, flags=re.DOTALL)
    inner = m.group(1) if m else s
    # Remove opaque background rect if present
    inner = re.sub(
        r"<rect[^>]*style=['\"][^'\"]*opacity:\s*1\.0;fill:#FFFFFF[^'\"]*['\"][^>]*/?>",
        "",
        inner,
    )
    return inner.strip()


def render_full_propranolol_svg(width: int = 356, height: int = 216) -> str:
    """Render (S)-Propranolol with 4 motif pastel halos and M=3 burgundy bond-cleavage marks."""
    smi = "CC(C)NC[C@H](O)COc1cccc2ccccc12"
    mol = Chem.MolFromSmiles(smi)
    AllChem.Compute2DCoords(mol)
    Chem.WedgeMolBonds(mol, mol.GetConformer())

    lavender = (0.910, 0.902, 0.961)   # #E8E6F5 for M1 & M4
    rose_pink = (0.973, 0.855, 0.906)  # #F8DAE7 for chiral M2
    mint = (0.855, 0.949, 0.890)       # #DAF2E3 for ether M3

    hl_atoms: dict[int, tuple[float, float, float]] = {}
    for u in [0, 1, 2, 3]:
        hl_atoms[u] = lavender
    for u in [4, 5, 6]:
        hl_atoms[u] = rose_pink
    for u in [7, 8]:
        hl_atoms[u] = mint
    for u in range(9, 19):
        hl_atoms[u] = lavender

    # Highlight ONLY internal motif bonds so the 3 cleaved inter-motif bonds [3, 6, 8] stay crisp
    hl_bonds: dict[int, tuple[float, float, float]] = {}
    for b in mol.GetBonds():
        bi = b.GetIdx()
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if bi in (3, 6, 8):
            continue
        if u in (0, 1, 2, 3) and v in (0, 1, 2, 3):
            hl_bonds[bi] = lavender
        elif u in (4, 5, 6) and v in (4, 5, 6):
            hl_bonds[bi] = rose_pink
        elif u in (7, 8) and v in (7, 8):
            hl_bonds[bi] = mint
        elif u >= 9 and v >= 9:
            hl_bonds[bi] = lavender

    hl_radii = {u: 0.38 for u in hl_atoms}

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.useBWAtomPalette()
    opts.bondLineWidth = 2.1
    opts.highlightBondWidthMultiplier = 16
    opts.fillHighlights = True
    opts.padding = 0.06
    opts.minFontSize = 14
    opts.maxFontSize = 20

    drawer.DrawMolecule(
        mol,
        highlightAtoms=list(hl_atoms.keys()),
        highlightAtomColors=hl_atoms,
        highlightBonds=list(hl_bonds.keys()),
        highlightBondColors=hl_bonds,
        highlightAtomRadii=hl_radii,
    )
    drawer.FinishDrawing()
    inner = _extract_rdkit_svg_inner(drawer.GetDrawingText())

    # Compute exact SVG midpoints and perpendicular burgundy cleavage slashes for bonds (3,4), (5,7), (8,9)
    # Slightly bias midpoint away from heteroatoms N(3) and O(8) so cut mark never touches atom text
    cut_specs = [
        (3, 4, 0.56),  # N3 -- C4 (bias slightly toward C4)
        (5, 7, 0.50),  # C5 -- C7
        (8, 9, 0.56),  # O8 -- C9 (bias slightly toward C9)
    ]
    slashes = []
    half_len = 11.5
    for u, v, t in cut_specs:
        pu = drawer.GetDrawCoords(u)
        pv = drawer.GetDrawCoords(v)
        mx = pu.x * (1.0 - t) + pv.x * t
        my = pu.y * (1.0 - t) + pv.y * t
        dx = pv.x - pu.x
        dy = pv.y - pu.y
        norm = math.hypot(dx, dy) or 1.0
        # Perpendicular unit vector
        nx = -dy / norm
        ny = dx / norm
        x1 = mx - nx * half_len
        y1 = my - ny * half_len
        x2 = mx + nx * half_len
        y2 = my + ny * half_len
        slashes.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="#881E56" stroke-width="2.5" stroke-linecap="round" />'
        )
    return inner + "\n" + "\n".join(slashes)


def render_motif_svg(
    template_smi: str,
    width: int = 164,
    height: int = 164,
    bw_palette: bool = False,
    highlight_chiral: bool = False,
    padding: float = 0.12,
) -> str:
    """Render an individual ported motif from `vocab_3k.json` with `*1`, `*2` labels."""
    mol = Chem.MolFromSmiles(template_smi)
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 0 and a.GetAtomMapNum() > 0:
            slot = a.GetAtomMapNum()
            a.SetAtomMapNum(0)
            a.SetProp("atomLabel", f"*{slot}")
    AllChem.Compute2DCoords(mol)
    Chem.WedgeMolBonds(mol, mol.GetConformer())

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    if bw_palette:
        opts.useBWAtomPalette()
    opts.bondLineWidth = 2.2
    opts.padding = padding
    opts.minFontSize = 15
    opts.maxFontSize = 21

    if highlight_chiral:
        rose_pink = (0.965, 0.825, 0.886)
        # In O[C@@H](C[*:1])[*:2], atoms 1 ([C@@H]) and 2 (C) are the chiral carbon & methylene
        hl_atoms = {1: rose_pink, 2: rose_pink}
        b12 = mol.GetBondBetweenAtoms(1, 2).GetIdx()
        hl_bonds = {b12: rose_pink}
        hl_radii = {1: 0.36, 2: 0.34}
        opts.highlightBondWidthMultiplier = 14
        opts.fillHighlights = True
        drawer.DrawMolecule(
            mol,
            highlightAtoms=[1, 2],
            highlightAtomColors=hl_atoms,
            highlightBonds=[b12],
            highlightBondColors=hl_bonds,
            highlightAtomRadii=hl_radii,
        )
    else:
        drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return _extract_rdkit_svg_inner(drawer.GetDrawingText())


def build_clean_chinese_svg() -> str:
    """Build 1:1 clean Chinese version (`1280 x 468` viewBox, `183mm x 66.9mm` physical)."""
    vb_w, vb_h = 1280, 468
    w_mm = 183.0
    h_mm = w_mm * vb_h / vb_w  # 66.91 mm

    full_mol_svg = render_full_propranolol_svg(358, 218)
    m1_svg = render_motif_svg("CC(C)N[*:1]", 164, 162, bw_palette=False, padding=0.13)
    m2_svg = render_motif_svg("O[C@@H](C[*:1])[*:2]", 164, 162, bw_palette=True, highlight_chiral=True, padding=0.13)
    m3_svg = render_motif_svg("C(O[*:2])[*:1]", 164, 148, bw_palette=False, padding=0.15)
    m4_svg = render_motif_svg("C1=CC=C2C(=C1)C=CC=C2[*:1]", 164, 168, bw_palette=True, padding=0.14)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" '
        f'viewBox="0 0 {vb_w} {vb_h}">',
        f'<rect id="bg" x="0" y="0" width="{vb_w}" height="{vb_h}" fill="#FFFFFF" />',
        # Top Title
        f'<g id="c:header">'
        f'<text x="16" y="31" font-family="{FONT_SANS}" font-size="17.2" font-weight="bold" fill="#881E56">'
        f'Chiral NPE 分词器：通过编号连接位点（*1, *2）无损保留立体手性</text>'
        f'</g>',
        # Left Input Card
        '<g id="n:input-drug">',
        '<rect x="16" y="50" width="382" height="404" rx="12" fill="#FFFFFF" stroke="#C8C3D0" stroke-width="1.4" />',
        f'<text x="207" y="84" text-anchor="middle" font-family="{FONT_SANS}" font-size="15.4" font-weight="bold" fill="#1C1227">'
        '输入手性药物：(S)-普萘洛尔 ((S)-Propranolol)</text>',
        f'<g id="g:mol-full" transform="translate(28, 118)">{full_mol_svg}</g>',
        f'<text x="207" y="390" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.6" fill="#4E475B">'
        '酒红切线：切开 M = 3 条跨基序单键</text>',
        f'<text x="207" y="424" text-anchor="middle" font-family="{FONT_SANS}" font-size="14.2" font-weight="bold" fill="#881E56">'
        '19 个重原子 → L = 4 个基序（95.4% 手性精确重构）</text>',
        '</g>',
        # Center Step Arrow
        '<g id="e:chiral-npe-cut">',
        '<circle cx="451" cy="195" r="13.5" fill="#881E56" />',
        f'<text x="451" y="200" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.5" font-weight="bold" fill="#FFFFFF">1</text>',
        f'<text x="451" y="226" text-anchor="middle" font-family="{FONT_SANS}" font-size="14.2" font-weight="bold" fill="#1C1227">Chiral NPE</text>',
        '<line x1="412" y1="239" x2="483" y2="239" stroke="#881E56" stroke-width="2.8" stroke-linecap="round" />',
        '<polygon points="481,233.2 493,239 481,244.8" fill="#881E56" />',
        f'<text x="451" y="261" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.0" fill="#4E475B">切键并标记位点</text>',
        '</g>',
    ]

    cards = [
        {
            "id": "n:motif-m1",
            "x": 504,
            "fill": "#FAF9FC",
            "stroke": "#C8C3D0",
            "sw": "1.4",
            "title": "基序 M1 (#492)",
            "title_fill": "#2A2438",
            "mol_svg": m1_svg,
            "mol_dy": 118,
            "name": "异丙胺片段",
            "sub": "1 个连接位点 (*1)",
            "sub_fill": "#4E475B",
            "sub_weight": "normal",
        },
        {
            "id": "n:motif-m2-chiral",
            "x": 698,
            "fill": "#FCF2F7",
            "stroke": "#881E56",
            "sw": "2.4",
            "title": "手性基序 M2 (#298)",
            "title_fill": "#881E56",
            "mol_svg": m2_svg,
            "mol_dy": 118,
            "name": "(S)-手性中心片段",
            "sub": "锁定楔形键与 *1, *2",
            "sub_fill": "#881E56",
            "sub_weight": "bold",
        },
        {
            "id": "n:motif-m3",
            "x": 892,
            "fill": "#F4FAF6",
            "stroke": "#B7D1C1",
            "sw": "1.4",
            "title": "基序 M3 (#208)",
            "title_fill": "#2A2438",
            "mol_svg": m3_svg,
            "mol_dy": 125,
            "name": "醚键连接臂",
            "sub": "2 个连接位点 (*1, *2)",
            "sub_fill": "#4E475B",
            "sub_weight": "normal",
        },
        {
            "id": "n:motif-m4",
            "x": 1086,
            "fill": "#FAF9FC",
            "stroke": "#C8C3D0",
            "sw": "1.4",
            "title": "基序 M4 (#282)",
            "title_fill": "#2A2438",
            "mol_svg": m4_svg,
            "mol_dy": 115,
            "name": "萘环母核",
            "sub": "1 个连接位点 (*1)",
            "sub_fill": "#4E475B",
            "sub_weight": "normal",
        },
    ]

    for c in cards:
        x = c["x"]
        xc = x + 90
        parts.extend([
            f'<g id="{c["id"]}">',
            f'<rect x="{x}" y="50" width="180" height="336" rx="12" fill="{c["fill"]}" '
            f'stroke="{c["stroke"]}" stroke-width="{c["sw"]}" />',
            f'<text x="{xc}" y="84" text-anchor="middle" font-family="{FONT_SANS}" '
            f'font-size="15.0" font-weight="bold" fill="{c["title_fill"]}">{escape(c["title"])}</text>',
            f'<g transform="translate({x + 8}, {c["mol_dy"]})">{c["mol_svg"]}</g>',
            f'<text x="{xc}" y="328" text-anchor="middle" font-family="{FONT_SANS}" '
            f'font-size="14.8" font-weight="bold" fill="#1C1227">{escape(c["name"])}</text>',
            f'<text x="{xc}" y="357" text-anchor="middle" font-family="{FONT_SANS}" '
            f'font-size="13.2" font-weight="{c["sub_weight"]}" fill="{c["sub_fill"]}">{escape(c["sub"])}</text>',
            '</g>',
        ])

    # Bottom Ground-Truth Site Pairs Bar
    parts.extend([
        '<g id="n:site-pairs">',
        '<rect x="504" y="400" width="762" height="54" rx="10" fill="#F5F3F9" stroke="#C8C3D0" stroke-width="1.4" />',
        f'<text x="885" y="432" text-anchor="middle" font-family="{FONT_SANS}" font-size="14.6" font-weight="bold" fill="#1C1227">'
        '真实连接位点配对 (M = 3)：(M1:*1 — M2:*1) · (M2:*2 — M3:*1) · (M3:*2 — M4:*1)</text>',
        '</g>',
        '</svg>',
    ])
    return "\n".join(parts)


def build_annotated_tokens_chinese_svg() -> str:
    """Build annotated Chinese version with exact SMILES & Stage-1/Stage-2 Token representation (`1280 x 556`)."""
    vb_w, vb_h = 1280, 556
    w_mm = 183.0
    h_mm = w_mm * vb_h / vb_w

    full_mol_svg = render_full_propranolol_svg(294, 198)
    m1_svg = render_motif_svg("CC(C)N[*:1]", 184, 150, bw_palette=False, padding=0.13)
    m2_svg = render_motif_svg("O[C@@H](C[*:1])[*:2]", 184, 150, bw_palette=True, highlight_chiral=True, padding=0.13)
    m3_svg = render_motif_svg("C(O[*:2])[*:1]", 184, 138, bw_palette=False, padding=0.15)
    m4_svg = render_motif_svg("C1=CC=C2C(=C1)C=CC=C2[*:1]", 184, 152, bw_palette=True, padding=0.14)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" '
        f'viewBox="0 0 {vb_w} {vb_h}">',
        f'<rect id="bg" x="0" y="0" width="{vb_w}" height="{vb_h}" fill="#FFFFFF" />',
        # Top Title
        f'<g id="c:header">'
        f'<text x="14" y="31" font-family="{FONT_SANS}" font-size="17.2" font-weight="bold" fill="#881E56">'
        f'Chiral NPE 分词与两阶段 Token 编码实例：(S)-普萘洛尔 (vocab_3k 真实词表)</text>'
        f'</g>',
        # Left Input Card
        '<g id="n:input-drug">',
        '<rect x="14" y="50" width="314" height="404" rx="12" fill="#FFFFFF" stroke="#C8C3D0" stroke-width="1.4" />',
        f'<text x="171" y="82" text-anchor="middle" font-family="{FONT_SANS}" font-size="14.6" font-weight="bold" fill="#1C1227">'
        '输入手性药物：(S)-普萘洛尔</text>',
        f'<g id="g:mol-full" transform="translate(24, 108)">{full_mol_svg}</g>',
        # SMILES badge inside left card
        '<rect x="24" y="330" width="294" height="34" rx="6" fill="#FAF5F8" stroke="#E2CBD8" stroke-width="1.0" />',
        f'<text x="171" y="352" text-anchor="middle" font-family="{FONT_LATIN}" font-size="13.0" font-weight="bold" fill="#881E56">'
        'CC(C)NC[C@H](O)COc1cccc2ccccc12</text>',
        f'<text x="171" y="392" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.0" fill="#4E475B">'
        '酒红切线：切开 M = 3 条跨基序单键</text>',
        f'<text x="171" y="424" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.4" font-weight="bold" fill="#881E56">'
        '19 个重原子 → L = 4 个基序 (95.4% 精确)</text>',
        '</g>',
        # Center Step Arrow
        '<g id="e:chiral-npe-cut">',
        '<circle cx="366" cy="195" r="13.0" fill="#881E56" />',
        f'<text x="366" y="200" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.2" font-weight="bold" fill="#FFFFFF">1</text>',
        f'<text x="366" y="226" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.6" font-weight="bold" fill="#1C1227">Chiral NPE</text>',
        '<line x1="336" y1="239" x2="389" y2="239" stroke="#881E56" stroke-width="2.6" stroke-linecap="round" />',
        '<polygon points="387,233.5 398,239 387,244.5" fill="#881E56" />',
        f'<text x="366" y="261" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.6" fill="#4E475B">切键标记</text>',
        '</g>',
    ]

    cards = [
        {
            "id": "n:motif-m1",
            "x": 404,
            "fill": "#FAF9FC",
            "stroke": "#C8C3D0",
            "sw": "1.4",
            "title": "基序 M1 (#492)",
            "title_fill": "#2A2438",
            "mol_svg": m1_svg,
            "mol_dy": 106,
            "name": "异丙胺片段",
            "sub": "1 个单键位点 (*1)",
            "sub_fill": "#4E475B",
            "sub_weight": "normal",
            "smi_lines": ["CC(C)N[*:1]"],
            "pill_bg": "#FFFFFF",
            "pill_stroke": "#D6D1DF",
            "smi_size": "13.2",
        },
        {
            "id": "n:motif-m2-chiral",
            "x": 622,
            "fill": "#FCF2F7",
            "stroke": "#881E56",
            "sw": "2.4",
            "title": "手性基序 M2 (#298)",
            "title_fill": "#881E56",
            "mol_svg": m2_svg,
            "mol_dy": 106,
            "name": "(S)-手性中心片段",
            "sub": "锁定楔形键与 *1, *2",
            "sub_fill": "#881E56",
            "sub_weight": "bold",
            "smi_lines": ["O[C@@H](C[*:1])[*:2]"],
            "pill_bg": "#FFFFFF",
            "pill_stroke": "#D99AB8",
            "smi_size": "13.0",
        },
        {
            "id": "n:motif-m3",
            "x": 840,
            "fill": "#F4FAF6",
            "stroke": "#B7D1C1",
            "sw": "1.4",
            "title": "基序 M3 (#208)",
            "title_fill": "#2A2438",
            "mol_svg": m3_svg,
            "mol_dy": 112,
            "name": "醚键连接臂",
            "sub": "2 个单键位点 (*1, *2)",
            "sub_fill": "#4E475B",
            "sub_weight": "normal",
            "smi_lines": ["C(O[*:2])[*:1]"],
            "pill_bg": "#FFFFFF",
            "pill_stroke": "#B7D1C1",
            "smi_size": "13.2",
        },
        {
            "id": "n:motif-m4",
            "x": 1058,
            "fill": "#FAF9FC",
            "stroke": "#C8C3D0",
            "sw": "1.4",
            "title": "基序 M4 (#282)",
            "title_fill": "#2A2438",
            "mol_svg": m4_svg,
            "mol_dy": 104,
            "name": "萘环母核 (凯库勒式)",
            "sub": "1 个单键位点 (*1)",
            "sub_fill": "#4E475B",
            "sub_weight": "normal",
            "smi_lines": ["C1=CC=C2C(=C1)C=CC=C2[*:1]"],
            "pill_bg": "#FFFFFF",
            "pill_stroke": "#D6D1DF",
            "smi_size": "12.6",
        },
    ]

    for c in cards:
        x = c["x"]
        xc = x + 104
        smi_lines = c["smi_lines"]
        smi_svg = (
            f'<text x="{xc}" y="355" text-anchor="middle" font-family="{FONT_LATIN}" '
            f'font-size="{c["smi_size"]}" font-weight="bold" fill="#1C1227">{escape(smi_lines[0])}</text>'
        )
        parts.extend([
            f'<g id="{c["id"]}">',
            f'<rect x="{x}" y="50" width="208" height="336" rx="12" fill="{c["fill"]}" '
            f'stroke="{c["stroke"]}" stroke-width="{c["sw"]}" />',
            f'<text x="{xc}" y="82" text-anchor="middle" font-family="{FONT_SANS}" '
            f'font-size="14.8" font-weight="bold" fill="{c["title_fill"]}">{escape(c["title"])}</text>',
            f'<g transform="translate({x + 12}, {c["mol_dy"]})">{c["mol_svg"]}</g>',
            f'<text x="{xc}" y="292" text-anchor="middle" font-family="{FONT_SANS}" '
            f'font-size="14.4" font-weight="bold" fill="#1C1227">{escape(c["name"])}</text>',
            f'<text x="{xc}" y="317" text-anchor="middle" font-family="{FONT_SANS}" '
            f'font-size="12.8" font-weight="{c["sub_weight"]}" fill="{c["sub_fill"]}">{escape(c["sub"])}</text>',
            f'<rect x="{x + 5}" y="333" width="198" height="34" rx="6" fill="{c["pill_bg"]}" '
            f'stroke="{c["pill_stroke"]}" stroke-width="1.0" />',
            smi_svg,
            '</g>',
        ])

    # Stage 2 Site-Pairing Bar under the 4 cards
    parts.extend([
        '<g id="n:site-pairs">',
        '<rect x="404" y="402" width="862" height="52" rx="10" fill="#F5F3F9" stroke="#C8C3D0" stroke-width="1.4" />',
        f'<text x="835" y="433" text-anchor="middle" font-family="{FONT_SANS}" font-size="14.4" font-weight="bold" fill="#1C1227">'
        '第二阶段连接位点配对 (M = 3)：(M1:*1 — M2:*1) · (M2:*2 — M3:*1) · (M3:*2 — M4:*1)</text>',
        '</g>',
        # Full-Width Bottom Token & ++1 SAFE Assembly Strip
        '<g id="n:token-summary">',
        '<rect x="14" y="468" width="1252" height="74" rx="10" fill="#FAF8FC" stroke="#D5C8DC" stroke-width="1.3" />',
        f'<text x="34" y="496" font-family="{FONT_SANS}" font-size="13.4" fill="#1C1227">'
        '<tspan font-weight="bold" fill="#881E56">第一阶段无序基序集合 Token IDs：</tspan>'
        '<tspan font-weight="bold" fill="#1C1227">{ #492, #298, #208, #282 }  </tspan>'
        '<tspan fill="#4E475B">（无位置编码，任意打乱顺序完全等价；若为镜像 (R)-对映体，仅 #298 切换为 #333）</tspan>'
        '</text>',
        f'<text x="34" y="526" font-family="{FONT_SANS}" font-size="13.2" fill="#1C1227">'
        '<tspan font-weight="bold" fill="#2F6B4F">确定性 ++1 闭合环号拼接 (SAFE)：</tspan>'
        '<tspan font-weight="bold" fill="#1C1227">CC(C)N%(101).O[C@@H](C%(101))%(102).C(O%(103))%(102).C1=CC=C2C(=C1)C=CC=C2%(103)  </tspan>'
        '<tspan font-weight="bold" fill="#881E56">→ 100% 还原 (S)-构型</tspan>'
        '</text>',
        '</g>',
        '</svg>',
    ])
    return "\n".join(parts)


def main() -> None:
    clean_svg = build_clean_chinese_svg()
    ET.fromstring(clean_svg.encode("utf-8"))  # Verify strict XML well-formedness
    p1 = OUT_DIR / "Chiral_NPE分词流程图_S普萘洛尔_中文版.svg"
    p1.write_text(clean_svg, encoding="utf-8")
    print("Wrote:", p1)

    annot_svg = build_annotated_tokens_chinese_svg()
    ET.fromstring(annot_svg.encode("utf-8"))
    p2 = OUT_DIR / "Chiral_NPE分词流程图_S普萘洛尔_中文含SMILES与Token版.svg"
    p2.write_text(annot_svg, encoding="utf-8")
    print("Wrote:", p2)


if __name__ == "__main__":
    main()
