#!/usr/bin/env python3
"""Programmatic generator for the minimalist monochrome README banner SVG.

Produces assets/banner.svg (1280x380) depicting three core concepts:
  01. Tabletop / Board Games (Go grid + stones, hex tile, strategy card stack)
  02. Reinforcement Learning & Tree Search (MCTS optimal policy path + Elo convergence curve)
  03. Modular Agent Skills (layered SKILL.md blueprint cards + gated workflow + terminal prompt)

Zero external dependencies (Python 3.9+ stdlib only).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

OUT_PATH = Path(__file__).resolve().parent / "banner.svg"

FONT_SANS = "-apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"
FONT_MONO = "'SFMono-Regular', 'JetBrains Mono', 'Menlo', 'Monaco', 'Consolas', monospace"


def hex_points(cx: float, cy: float, r: float, angle_offset_deg: float = 30.0) -> str:
    pts: List[str] = []
    for i in range(6):
        ang = math.radians(60.0 * i + angle_offset_deg)
        pts.append(f"{cx + r * math.cos(ang):.2f},{cy + r * math.sin(ang):.2f}")
    return " ".join(pts)


def four_point_spark(cx: float, cy: float, r_outer: float, r_inner: float) -> str:
    pts: List[str] = []
    for i in range(8):
        ang = math.radians(45.0 * i - 90.0)
        r = r_outer if i % 2 == 0 else r_inner
        pts.append(f"{cx + r * math.cos(ang):.2f},{cy + r * math.sin(ang):.2f}")
    return " ".join(pts)


def build_tabletop_motif() -> str:
    """Card 1 (x=556..748, art y=94..256): Grid + Go stones + Hex tile + Card stack."""
    lines: List[str] = ['  <g id="motif-tabletop">']

    # Subtle hex tiles below grid (represents Eurogame hex maps)
    hx, hy, hr = 602.0, 223.0, 21.0
    lines.append(
        f'    <polygon points="{hex_points(hx, hy, hr)}" fill="#F5F5F5" '
        f'stroke="#8C8C8C" stroke-width="1.2"/>'
    )
    lines.append(
        f'    <polygon points="{hex_points(hx + 37.0, hy + 7.0, 15.0)}" fill="none" '
        f'stroke="#BDBDBD" stroke-width="1.1" stroke-dasharray="3 2.5"/>'
    )
    lines.append(f'    <circle cx="{hx:.1f}" cy="{hy:.1f}" r="2.4" fill="#737373"/>')

    # Crisp 4x4 abstract board grid (top-left of art area)
    gx, gy, cell, n = 576.0, 108.0, 21.0, 4
    size = cell * n
    lines.append(
        f'    <rect x="{gx:.1f}" y="{gy:.1f}" width="{size:.1f}" height="{size:.1f}" '
        f'fill="#FFFFFF" stroke="#111111" stroke-width="1.4"/>'
    )
    for i in range(1, n):
        pos_x = gx + i * cell
        pos_y = gy + i * cell
        lines.append(
            f'    <line x1="{pos_x:.1f}" y1="{gy:.1f}" x2="{pos_x:.1f}" y2="{gy + size:.1f}" '
            f'stroke="#CFCFCF" stroke-width="1"/>'
        )
        lines.append(
            f'    <line x1="{gx:.1f}" y1="{pos_y:.1f}" x2="{gx + size:.1f}" y2="{pos_y:.1f}" '
            f'stroke="#CFCFCF" stroke-width="1"/>'
        )

    # Go / abstract stones on intersections (black & white contrast)
    black_stones: List[Tuple[int, int]] = [(1, 1), (2, 1), (2, 2)]
    white_stones: List[Tuple[int, int]] = [(1, 2), (3, 1), (1, 3)]
    for col, row in black_stones:
        cx, cy = gx + col * cell, gy + row * cell
        lines.append(f'    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.2" fill="#111111"/>')
    for col, row in white_stones:
        cx, cy = gx + col * cell, gy + row * cell
        lines.append(
            f'    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.8" fill="#FFFFFF" '
            f'stroke="#111111" stroke-width="1.5"/>'
        )

    # Strategy Card stack (right side of art area, overlapping cleanly)
    # Back card (tilted)
    lines.append('    <g transform="translate(702, 184) rotate(7)">')
    lines.append(
        '      <rect x="-27" y="-39" width="54" height="78" rx="5.5" '
        'fill="#F2F2F2" stroke="#737373" stroke-width="1.2"/>'
    )
    lines.append('    </g>')
    # Front card (upright, crisp white + black border)
    lines.append('    <g transform="translate(692, 180)">')
    lines.append(
        '      <rect x="-28" y="-40" width="56" height="80" rx="5.5" '
        'fill="#FFFFFF" stroke="#111111" stroke-width="1.6"/>'
    )
    lines.append(
        '      <rect x="-22" y="-34" width="44" height="68" rx="3" '
        'fill="none" stroke="#E0E0E0" stroke-width="1"/>'
    )
    # Minimal geometric diamond emblem + corner pips
    lines.append(
        '      <polygon points="0,-13 10,0 0,13 -10,0" fill="#111111"/>'
    )
    lines.append(
        '      <polygon points="0,-6 4.5,0 0,6 -4.5,0" fill="#FFFFFF"/>'
    )
    lines.append('      <circle cx="-15" cy="-26" r="2.2" fill="#111111"/>')
    lines.append('      <circle cx="15" cy="26" r="2.2" fill="#111111"/>')
    lines.append('      <line x1="-12" y1="20" x2="8" y2="20" stroke="#A3A3A3" stroke-width="1.4" stroke-linecap="round"/>')
    lines.append('    </g>')

    lines.append("  </g>")
    return "\n".join(lines)


def build_rl_motif() -> str:
    """Card 2 (x=794..986, art y=94..256): MCTS policy tree + RL reward/Elo curve."""
    lines: List[str] = ['  <g id="motif-rl">']

    # MCTS / Search tree coordinates
    root = (890.0, 114.0)
    l1 = [(838.0, 150.0), (890.0, 150.0), (942.0, 150.0)]
    l2 = [
        (816.0, 184.0), (854.0, 184.0),   # children of l1[0]
        (882.0, 184.0), (912.0, 184.0),   # children of l1[1]
        (934.0, 184.0), (964.0, 184.0),   # children of l1[2]
    ]

    # Non-optimal / pruned branches (thin light gray)
    pruned_edges = [
        (root, l1[0]), (root, l1[1]),
        (l1[0], l2[0]), (l1[0], l2[1]),
        (l1[1], l2[2]), (l1[1], l2[3]),
        (l1[2], l2[4]),
    ]
    for (x1, y1), (x2, y2) in pruned_edges:
        lines.append(
            f'    <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#CCCCCC" stroke-width="1.2"/>'
        )

    # Optimal selected trajectory pi* (bold crisp black)
    opt_edges = [(root, l1[2]), (l1[2], l2[5])]
    for (x1, y1), (x2, y2) in opt_edges:
        lines.append(
            f'    <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#111111" stroke-width="2.2"/>'
        )

    # Secondary explored nodes
    for x, y in [l1[0], l1[1]]:
        lines.append(
            f'    <circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#FFFFFF" '
            f'stroke="#737373" stroke-width="1.3"/>'
        )
    for x, y in l2[:5]:
        lines.append(
            f'    <circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="#FFFFFF" '
            f'stroke="#A3A3A3" stroke-width="1.2"/>'
        )

    # Root node (with subtle search halo) & highlighted optimal path nodes
    lines.append(
        f'    <circle cx="{root[0]:.1f}" cy="{root[1]:.1f}" r="10.5" fill="none" '
        f'stroke="#111111" stroke-width="1" stroke-dasharray="2.5 2"/>'
    )
    lines.append(f'    <circle cx="{root[0]:.1f}" cy="{root[1]:.1f}" r="5.8" fill="#111111"/>')
    lines.append(f'    <circle cx="{l1[2][0]:.1f}" cy="{l1[2][1]:.1f}" r="5.2" fill="#111111"/>')
    lines.append(
        f'    <circle cx="{l2[5][0]:.1f}" cy="{l2[5][1]:.1f}" r="4.8" fill="#111111"/>'
    )

    # Crisp micro label on optimal branch
    lines.append(
        f'    <text x="955" y="135" font-family="{FONT_MONO}" font-size="9.5" '
        f'font-weight="600" fill="#111111">π*</text>'
    )

    # Subtle separator rule before convergence sparkline
    lines.append('    <line x1="816" y1="200" x2="964" y2="200" stroke="#EFEFEF" stroke-width="1"/>')

    # RL Reward / Elo Convergence Curve (bottom section of Card 2)
    ax_x0, ax_y0 = 820.0, 244.0
    ax_x1, ax_y1 = 962.0, 206.0
    # Axes
    lines.append(
        f'    <polyline points="{ax_x0:.1f},{ax_y1:.1f} {ax_x0:.1f},{ax_y0:.1f} {ax_x1:.1f},{ax_y0:.1f}" '
        f'fill="none" stroke="#BDBDBD" stroke-width="1.1"/>'
    )
    # Dashed target ceiling line
    lines.append(
        f'    <line x1="{ax_x0:.1f}" y1="217" x2="{ax_x1:.1f}" y2="217" '
        f'stroke="#DCDCDC" stroke-width="1" stroke-dasharray="3 3"/>'
    )
    # Subtle gray area fill under curve
    curve_path = "M 822 241 C 846 240, 858 230, 882 226 C 906 222, 924 218, 956 216"
    lines.append(
        f'    <path d="{curve_path} L 956 244 L 822 244 Z" fill="#F0F0F0"/>'
    )
    # Solid black convergence curve
    lines.append(
        f'    <path d="{curve_path}" fill="none" stroke="#111111" stroke-width="2" stroke-linecap="round"/>'
    )
    lines.append('    <circle cx="956" cy="216" r="3.2" fill="#111111"/>')
    lines.append(
        f'    <text x="826" y="213" font-family="{FONT_MONO}" font-size="8.5" fill="#737373">V(s)</text>'
    )
    lines.append(
        f'    <text x="958" y="239" text-anchor="end" font-family="{FONT_MONO}" font-size="8.5" fill="#737373">ELO ↑</text>'
    )

    lines.append("  </g>")
    return "\n".join(lines)


def build_skill_motif() -> str:
    """Card 3 (x=1032..1224, art y=94..256): Layered modular SKILL.md cards + prompt + checks."""
    lines: List[str] = ['  <g id="motif-skill">']

    # Back extensible ghost card (signifies plug-in skill family)
    lines.append(
        '    <rect x="1074" y="110" width="124" height="118" rx="8" '
        'fill="#F5F5F5" stroke="#A3A3A3" stroke-width="1.2" stroke-dasharray="3.5 3"/>'
    )

    # Front main Skill card
    sx, sy, sw, sh = 1058.0, 122.0, 126.0, 120.0
    lines.append(
        f'    <rect x="{sx:.1f}" y="{sy:.1f}" width="{sw:.1f}" height="{sh:.1f}" rx="8" '
        f'fill="#FFFFFF" stroke="#111111" stroke-width="1.6"/>'
    )

    # Dark header bar inside Skill card (using clean clip-free rounded top via path)
    hdr_h = 28.0
    r = 8.0
    hdr_path = (
        f"M {sx:.1f} {sy + hdr_h:.1f} "
        f"L {sx:.1f} {sy + r:.1f} "
        f"Q {sx:.1f} {sy:.1f} {sx + r:.1f} {sy:.1f} "
        f"L {sx + sw - r:.1f} {sy:.1f} "
        f"Q {sx + sw:.1f} {sy:.1f} {sx + sw:.1f} {sy + r:.1f} "
        f"L {sx + sw:.1f} {sy + hdr_h:.1f} Z"
    )
    lines.append(f'    <path d="{hdr_path}" fill="#111111"/>')
    lines.append(
        f'    <text x="{sx + 11:.1f}" y="{sy + 18:.1f}" font-family="{FONT_MONO}" '
        f'font-size="10.5" font-weight="700" fill="#FAFAFA">&gt;_ SKILL.md</text>'
    )

    # Structured gated workflow rows inside Skill card (checkmarks + bars)
    row_specs = [
        (166.0, 68.0, True),
        (190.0, 52.0, True),
        (214.0, 60.0, False),
    ]
    for ry, bar_w, checked in row_specs:
        bx = sx + 14.0
        if checked:
            lines.append(
                f'    <rect x="{bx:.1f}" y="{ry - 7:.1f}" width="13" height="13" rx="3" fill="#111111"/>'
            )
            lines.append(
                f'    <polyline points="{bx + 3.2:.1f},{ry - 0.5:.1f} {bx + 5.7:.1f},{ry + 2.2:.1f} {bx + 10.0:.1f},{ry - 3.6:.1f}" '
                f'fill="none" stroke="#FFFFFF" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'
            )
            bar_color = "#262626"
        else:
            lines.append(
                f'    <rect x="{bx:.1f}" y="{ry - 7:.1f}" width="13" height="13" rx="3" '
                f'fill="#FFFFFF" stroke="#111111" stroke-width="1.3"/>'
            )
            lines.append(
                f'    <circle cx="{bx + 6.5:.1f}" cy="{ry - 0.5:.1f}" r="2.2" fill="#111111"/>'
            )
            bar_color = "#A3A3A3"
        lines.append(
            f'    <rect x="{bx + 21:.1f}" y="{ry - 3.5:.1f}" width="{bar_w:.1f}" height="6" rx="3" fill="{bar_color}"/>'
        )

    # Crisp 4-point agent spark emblem in bottom-right corner of card
    lines.append(
        f'    <polygon points="{four_point_spark(1168.0, 224.0, 9.5, 2.8)}" fill="#111111"/>'
    )

    lines.append("  </g>")
    return "\n".join(lines)


def build_svg() -> str:
    card_specs = [
        (556, "01", "TABLETOP"),
        (794, "02", "RL &amp; SEARCH"),
        (1032, "03", "AGENT SKILL"),
    ]

    cards_svg: List[str] = []
    for cx, num, label in card_specs:
        # Subtle crisp architectural offset shadow
        cards_svg.append(
            f'    <rect x="{cx + 4}" y="64" width="192" height="196" rx="11" fill="#EDEDED"/>'
        )
        # Main card surface
        cards_svg.append(
            f'    <rect x="{cx}" y="60" width="192" height="196" rx="11" '
            f'fill="#FFFFFF" stroke="#181818" stroke-width="1.3"/>'
        )
        # Header divider
        cards_svg.append(
            f'    <line x1="{cx}" y1="92" x2="{cx + 192}" y2="92" stroke="#E8E8E8" stroke-width="1"/>'
        )
        # Header number & label
        cards_svg.append(
            f'    <text x="{cx + 14}" y="80" font-family="{FONT_MONO}" font-size="10" '
            f'font-weight="700" fill="#737373">{num}</text>'
        )
        cards_svg.append(
            f'    <text x="{cx + 34}" y="80" font-family="{FONT_MONO}" font-size="10.5" '
            f'font-weight="700" letter-spacing="0.9" fill="#111111">{label}</text>'
        )
        # Tiny top-right corner dot
        cards_svg.append(f'    <circle cx="{cx + 178}" cy="76" r="2.2" fill="#D4D4D4"/>')

    # Connecting arrows between the 3 cards
    arrows_svg: List[str] = []
    for ax_start, ax_end in [(752, 788), (990, 1026)]:
        arrows_svg.append(
            f'    <line x1="{ax_start}" y1="158" x2="{ax_end - 5}" y2="158" '
            f'stroke="#111111" stroke-width="1.5"/>'
        )
        arrows_svg.append(
            f'    <polygon points="{ax_end},158 {ax_end - 7},154 {ax_end - 7},162" fill="#111111"/>'
        )

    # Corner registration ticks (+)
    crosshairs: List[str] = []
    for rx, ry in [(24, 24), (1256, 24), (24, 356), (1256, 356)]:
        crosshairs.append(
            f'    <line x1="{rx - 5}" y1="{ry}" x2="{rx + 5}" y2="{ry}" stroke="#B5B5B5" stroke-width="1"/>'
        )
        crosshairs.append(
            f'    <line x1="{rx}" y1="{ry - 5}" x2="{rx}" y2="{ry + 5}" stroke="#B5B5B5" stroke-width="1"/>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 380" width="1280" height="380" role="img" aria-label="Board Game AI Skills — Minimalist monochrome banner connecting Tabletop Games, Reinforcement Learning &amp; Search, and Modular Agent Skills">
  <defs>
    <pattern id="dot-grid" width="24" height="24" patternUnits="userSpaceOnUse">
      <circle cx="12" cy="12" r="0.85" fill="#DFDFDF"/>
    </pattern>
  </defs>

  <!-- Outer Editorial Monochrome Card -->
  <rect x="1" y="1" width="1278" height="378" rx="14" fill="#FAFAFA" stroke="#111111" stroke-width="1.5"/>
  <rect x="24" y="24" width="1232" height="332" rx="6" fill="url(#dot-grid)"/>

  <!-- Corner Registration Marks -->
  <g id="registration-marks">
{chr(10).join(crosshairs)}
  </g>

  <!-- Vertical Layout Hairline -->
  <line x1="516" y1="48" x2="516" y2="302" stroke="#E2E2E2" stroke-width="1"/>

  <!-- Left Editorial Identity -->
  <g id="editorial-left">
    <!-- Top Kicker Pill -->
    <rect x="56" y="46" width="218" height="24" rx="12" fill="#FFFFFF" stroke="#111111" stroke-width="1.1"/>
    <circle cx="71" cy="58" r="3.4" fill="#111111"/>
    <text x="83" y="61.5" font-family="{FONT_MONO}" font-size="10.2" font-weight="600" letter-spacing="1.2" fill="#111111">AGENT SKILL SUITE · V0.1</text>

    <!-- Display Title -->
    <text x="54" y="136" font-family="{FONT_SANS}" font-size="48" font-weight="800" letter-spacing="-1.2" fill="#0B0B0B">BOARD GAME</text>
    <text x="54" y="190" font-family="{FONT_SANS}" font-size="48" font-weight="800" letter-spacing="-1.2" fill="#0B0B0B">AI SKILLS</text>

    <!-- Accent Rule & Subtitle -->
    <rect x="56" y="208" width="44" height="2.5" fill="#111111"/>
    <text x="56" y="236" font-family="{FONT_SANS}" font-size="14.5" font-weight="400" fill="#4A4A4A">Universal methodology for tabletop AI engineering.</text>

    <!-- Modular Skill Family Chips -->
    <rect x="56" y="262" width="160" height="34" rx="7" fill="#111111"/>
    <text x="136" y="283" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" letter-spacing="0.8" fill="#FAFAFA">01 / ARCHITECT</text>

    <line x1="221" y1="279" x2="235" y2="279" stroke="#111111" stroke-width="1.3"/>
    <polygon points="239,279 233,275.5 233,282.5" fill="#111111"/>

    <rect x="244" y="262" width="146" height="34" rx="7" fill="#FFFFFF" stroke="#111111" stroke-width="1.4"/>
    <text x="317" y="283" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" letter-spacing="0.8" fill="#111111">02 / TRAINER</text>
  </g>

  <!-- Right 3-Stage Conceptual Diagram -->
  <g id="pipeline-cards">
{chr(10).join(cards_svg)}
  </g>

  <g id="pipeline-arrows">
{chr(10).join(arrows_svg)}
  </g>

{build_tabletop_motif()}

{build_rl_motif()}

{build_skill_motif()}

  <!-- Closed Feedback Loop Under Cards -->
  <g id="feedback-loop">
    <path d="M 1128 260 L 1128 286 Q 1128 294 1120 294 L 660 294 Q 652 294 652 286 L 652 267" fill="none" stroke="#737373" stroke-width="1.2" stroke-dasharray="4 3.5"/>
    <polygon points="652,261 648.5,268 655.5,268" fill="#737373"/>
    <rect x="808" y="283" width="164" height="20" rx="10" fill="#FAFAFA" stroke="#BDBDBD" stroke-width="1"/>
    <text x="890" y="296.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" font-weight="600" letter-spacing="0.9" fill="#525252">M0 → M4 CLOSED LOOP</text>
  </g>

  <!-- Minimalist Footer Strip -->
  <g id="footer-strip">
    <line x1="56" y1="324" x2="1224" y2="324" stroke="#E2E2E2" stroke-width="1"/>
    <text x="56" y="346" font-family="{FONT_MONO}" font-size="10" font-weight="500" letter-spacing="1.1" fill="#666666">ALPHA-BETA · NNUE · KATAGO · ALPHAZERO · IS-MCTS · PPO · CFR · GBDT</text>
    <text x="1224" y="346" text-anchor="end" font-family="{FONT_MONO}" font-size="10" font-weight="600" letter-spacing="1.0" fill="#111111">OPEN METHODOLOGY · ZERO-DEP SCRIPTS</text>
  </g>
</svg>
"""
    return svg


def main() -> int:
    svg = build_svg()
    OUT_PATH.write_text(svg, encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(svg)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
