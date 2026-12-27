"""Labelling rules in one place: writes docs/labelling_rules.md, docs/img/rule_*.svg and web/rules.json.

    python -m tools.build_rules

The drawings are simple figures made here, not frames from the test videos, so nobody sees a test frame
labelled before the labelling is done.
"""
from __future__ import annotations

import json

from sitecam.paths import ROOT

COL = {"person": "#4aa3ff", "helmet": "#19c37d", "no": "#ff4d4f", "vest": "#ffb020", "novest": "#d66bff", "ignore": "#9aa0a6"}


def rect(x, y, w, h, c, dash=False, label=""):
    d = ' stroke-dasharray="6 4"' if dash else ""
    t = f'<text x="{x + 2}" y="{y - 4}" font-size="11" fill="{COL[c]}" font-family="sans-serif">{label}</text>' if label else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="{COL[c]}" stroke-width="2.5"{d}/>{t}'


def man(cx, top, h, head="helmet", vest=True, faint=False):
    """A standing figure of height h whose highest point is at `top`. head: helmet, hair or beanie."""
    u = h / 100
    f = lambda v: round(v * u, 1)
    skin, dark = "#c98f6b", "#3d4350"
    body = "#d7f23c" if vest else "#6b7a8f"
    fade = ' opacity=".35"' if faint else ""
    g = [f'<g transform="translate({cx},{top})"{fade}>']
    g.append(f'<rect x="{-f(9)}" y="{f(52)}" width="{f(8)}" height="{f(48)}" fill="{dark}"/><rect x="{f(1)}" y="{f(52)}" width="{f(8)}" height="{f(48)}" fill="{dark}"/>')
    g.append(f'<rect x="{-f(17)}" y="{f(20)}" width="{f(6)}" height="{f(32)}" rx="{f(3)}" fill="#7d8797"/><rect x="{f(11)}" y="{f(20)}" width="{f(6)}" height="{f(32)}" rx="{f(3)}" fill="#7d8797"/>')
    g.append(f'<rect x="{-f(11)}" y="{f(18)}" width="{f(22)}" height="{f(36)}" rx="{f(3)}" fill="{body}"/>')
    if vest:
        g.append(f'<rect x="{-f(11)}" y="{f(32)}" width="{f(22)}" height="{f(4)}" fill="#e8e8e8"/><rect x="{-f(11)}" y="{f(43)}" width="{f(22)}" height="{f(4)}" fill="#e8e8e8"/>')
    g.append(f'<ellipse cx="0" cy="{f(9.5)}" rx="{f(6)}" ry="{f(7.5)}" fill="{skin}"/>')
    if head == "helmet":
        g.append(f'<path d="M{-f(8)} {f(8)} A{f(8)} {f(8)} 0 0 1 {f(8)} {f(8)} L{f(10.5)} {f(9)} L{-f(8)} {f(9)} Z" fill="#fff" stroke="#888" stroke-width="1"/>')
    elif head == "beanie":
        g.append(f'<path d="M{-f(6.5)} {f(8)} A{f(6.5)} {f(8)} 0 0 1 {f(6.5)} {f(8)} Z" fill="#26304a"/>')
    else:
        g.append(f'<path d="M{-f(6)} {f(8)} A{f(6)} {f(7)} 0 0 1 {f(6)} {f(8)} L{f(4)} {f(5)} L{-f(4)} {f(5)} Z" fill="#2b2017"/>')
    return "".join(g) + "</g>"


def svg(inner, w=360, h=220):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">'
            f'<rect width="{w}" height="{h}" fill="#eef1f4"/>{inner}</svg>')


def cross(x, y):
    return f'<path d="M{x} {y}l14 14m0 -14l-14 14" stroke="{COL["no"]}" stroke-width="4"/>'


def fence(x, y, w, h):
    return "".join(f'<rect x="{x + i}" y="{y}" width="4" height="{h}" fill="#a9b0b8"/>' for i in range(0, w, 14)) + \
        f'<rect x="{x}" y="{y}" width="{w}" height="6" fill="#a9b0b8"/>'


RULES = [
    ("person", "Person (key 1)", "人（按 1）",
     "Box everything you can see of the person, from the top of the helmet to the feet. Leave out tools, ladders and shadows.",
     "框住这个人看得见的全部，从安全帽顶到脚。工具、梯子、影子不要框进去。",
     svg(man(110, 25, 170) + rect(78, 22, 64, 176, "person", label="person")
         + man(260, 25, 170) + '<rect x="288" y="60" width="50" height="6" fill="#8a5a2b"/>' + rect(228, 22, 114, 176, "person", True) + cross(312, 26))),
    ("helmet", "Helmet (key 2)", "戴了安全帽（按 2）",
     "Box the shell and its brim only, not the face. Any colour counts.",
     "只框帽壳和帽檐，不框脸。什么颜色都算。",
     svg(man(180, 20, 380) + rect(148, 17, 74, 40, "helmet", label="helmet"))),
    ("no_helmet", "No helmet (key 3)", "没戴安全帽（按 3）",
     "Box the whole head from the hair to the chin. A woolly hat, a cap or a hood without a helmet is still \"no helmet\". A helmet held in the hand does not count; do not box it.",
     "框整个头，从头发到下巴。毛线帽、棒球帽、兜帽都不是安全帽，照样标“没戴”。手里拎着安全帽也算没戴，手里那顶不用框。",
     svg(man(105, 20, 340, "hair") + rect(80, 18, 50, 64, "no", label="no helmet") + man(255, 20, 340, "beanie") + rect(230, 18, 50, 64, "no", label="no helmet"))),
    ("vest", "Vest (key 4) and no vest (key 5)", "穿了反光衣（按 4）和没穿（按 5）",
     "Vest: box the bright garment on the upper body. Jackets and orange suits in high-visibility colours count; box only the part above the hips. No vest: box the upper body from the neck to the hips.",
     "穿了：框上半身那件亮色衣服。反光外套、橙色连体服也算，只框到胯。没穿：框上半身，从脖子到胯。",
     svg(man(105, 20, 190) + rect(82, 52, 46, 72, "vest", label="vest") + man(255, 20, 190, vest=False) + rect(222, 52, 66, 72, "novest", label="no vest"))),
    ("hidden", "Partly hidden", "被挡住一部分",
     "Box only what you can see. Do not guess where the legs are.",
     "只框看得见的部分，不要猜被挡住的腿在哪。",
     svg(man(180, 20, 190) + fence(90, 118, 190, 100) + rect(144, 17, 72, 102, "person", label="person") + rect(163, 17, 38, 22, "helmet"))),
    ("unclear", "You cannot tell", "看不清就不标",
     "If you cannot see for certain whether there is a helmet, draw the person and no head box. The same goes for the vest. That person is then left out of the helmet score. Never guess.",
     "看不准有没有戴帽子，就只框人，不框头；反光衣同理。这个人就不计入安全帽的成绩。不要猜。",
     svg(man(180, 30, 175) + '<rect x="140" y="20" width="80" height="44" fill="#5c7d4f"/><circle cx="150" cy="24" r="18" fill="#6d9160"/><circle cx="208" cy="28" r="20" fill="#6d9160"/>' + rect(148, 62, 64, 144, "person", label="person, no head box") + rect(160, 64, 40, 62, "vest"))),
    ("small", "Too small, or a crowd", "太小，或者挤成一团",
     "Skip people under 80 px tall; the page shows the height while you draw and turns grey below the limit. If people overlap so much that you cannot separate them, draw one \"ignore\" area (key 6) over the group.",
     "高度不到 80 像素的人跳过；画框时页面会显示高度，不够就变灰。几个人叠在一起分不开，就用“忽略区”（按 6）整个盖住。",
     svg(man(70, 90, 44) + man(100, 96, 40) + '<text x="42" y="160" font-size="12" font-family="sans-serif" fill="#555">under 80 px: skip</text>'
         + man(230, 60, 120) + man(246, 64, 118) + man(262, 58, 122) + man(276, 66, 116) + rect(200, 54, 104, 130, "ignore", True, "ignore"))),
    ("not_person", "Not a person", "不是人",
     "Do not box a jacket hanging on a post, a poster, a reflection or a dummy.",
     "挂在杆子上的衣服、海报、倒影、假人都不框。",
     svg('<rect x="176" y="40" width="8" height="160" fill="#8a5a2b"/><rect x="146" y="66" width="68" height="74" rx="8" fill="#d7f23c"/><rect x="146" y="92" width="68" height="8" fill="#e8e8e8"/><rect x="146" y="114" width="68" height="8" fill="#e8e8e8"/>' + rect(140, 60, 80, 86, "person", True) + cross(196, 66))),
    ("unusable", "Unusable picture", "这张不能用",
     "Press U for a title card, or when two scenes are blended into each other. A spare frame is added at the end. An ordinary picture without people is usable: just press Enter.",
     "片头字幕，或两个画面叠在一起，按 U，后面会自动补一张。画面正常只是没有人，那是能用的，直接按回车。",
     svg(man(120, 20, 180) + man(190, 50, 120, faint=True) + man(260, 10, 200, "hair", False, True)
         + '<rect x="40" y="90" width="280" height="70" fill="#7aa06a" opacity=".45"/>')),
]


def outputs() -> dict[str, str]:
    """Path (relative to the repo) -> text. The test compares these with the files."""
    md = ["# Labelling rules / 标注规则", "",
          "Read once before starting; press H on the labelling page to see them again. "
          "The same rules hold for every frame. If a case is not covered, choose \"cannot tell\".", "",
          "开始前看一遍，标注页上按 H 随时再看。每一张都按同一套规则来；没写到的情况，一律当“看不清”。", "",
          "**Not for the test of the fifth version.** That one has its own rules in [labelling_rules_5.md](labelling_rules_5.md); there a picture without people is unusable, for example.", "",
          "**第五版的测试不用这一份，**用 [labelling_rules_5.md](labelling_rules_5.md)；两份有不同的地方，比如那边没有人的画面算“不能用”。", ""]
    out = {}
    for i, (key, en, zh, ten, tzh, pic) in enumerate(RULES, 1):
        out[f"docs/img/rule_{i}_{key}.svg"] = pic + "\n"
        md += [f"## {i}. {en} / {zh}", "", f"![{en}](img/rule_{i}_{key}.svg)", "", ten, "", tzh, ""]
    md += ["Dashed boxes with a cross are wrong examples. / 虚线加叉的是错误示范。", ""]
    out["docs/labelling_rules.md"] = "\n".join(md)
    out["web/rules.json"] = json.dumps(
        [{"key": k, "en": en, "zh": zh, "text_en": a, "text_zh": b, "svg": s} for k, en, zh, a, b, s in RULES],
        ensure_ascii=False, indent=1) + "\n"
    return out


def main() -> None:
    for name, text in outputs().items():
        p = ROOT / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(RULES)} rules written")


if __name__ == "__main__":
    main()
