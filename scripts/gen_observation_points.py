"""Write the step-by-step versions of the Session 10 observation diagram.

The source is assets/images/observation-points.svg, which is written by hand.
It holds the program and six numbered markers. Each marker is a group with
the id p1 to p6, and each line of the key is a group with the id k1 to k6.

This script writes nine more files beside the source:

  grounded-inbox-refine.svg             the program alone, with no marker
  grounded-inbox-unseen.svg             the program with three callouts: the
        facts that Session 9 wanted from a run and could not see

  observation-points-1.svg ... -6.svg   one for each section of the deck:
        the markers before the section's own are plain, its own marker has a
        gold ring, and the later markers are faint
  observation-points-tools.svg          every marker plain, and the key names
        the tool that shows each point

Run it from the repository root after a change to the source:

    python scripts/gen_observation_points.py
"""

import pathlib
import re

IMAGES = pathlib.Path(__file__).parent.parent / "assets" / "images"
SOURCE = IMAGES / "observation-points.svg"

TOOLS = [
    ("One model call: the prompt and the raw reply", "dspy.inspect_history"),
    ("Every model call: the tokens and the cost", "track_usage"),
    ("The loop: each attempt, its reward and its hint", "a callback"),
    ("The search: the passages that came back", "dspy.Tool and the callback"),
    ("The whole run: every step, in order, with its time", "MLflow tracing"),
    ("The reply as it forms, token by token", "dspy.streamify"),
]

NOW_STYLE = "      .now .dot { stroke: #f5a623; stroke-width: 4; }\n      .now .key { font-weight: bold; }\n"


def step_version(svg: str, current: int) -> str:
    """Markers before `current` stay plain, `current` gets a ring, later ones fade."""
    svg = svg.replace("    </style>", NOW_STYLE + "    </style>")
    for number in range(1, 7):
        for prefix in ("p", "k"):
            tag = f'<g id="{prefix}{number}">'
            if number == current:
                svg = svg.replace(tag, f'<g id="{prefix}{number}" class="now">')
            elif number > current:
                svg = svg.replace(tag, f'<g id="{prefix}{number}" opacity="0.18">')
    return svg


def tools_version(svg: str) -> str:
    """Replace the two-column key with one column that names the tool for each point."""
    start = svg.index("  <!-- ===================== the key")
    end = svg.index("  <!-- legend of box kinds -->")
    rows = ['  <!-- ===================== the key ===================== -->\n',
            '  <text x="30" y="482" font-size="13" font-weight="bold" fill="#8e44ad">'
            'What we observe, and the tool that shows it</text>\n']
    for number, (what, tool) in enumerate(TOOLS, 1):
        y = 480 + 28 * number
        rows.append(f'  <circle class="dot" cx="40" cy="{y}" r="11"/>'
                    f'<text class="num" x="40" y="{y + 4.5}">{number}</text>\n'
                    f'  <text class="key" x="60" y="{y + 5}">{what}</text>\n'
                    f'  <text x="470" y="{y + 5}" font-size="14" font-family="Menlo, Consolas, monospace" '
                    f'font-weight="bold" fill="#8e44ad">{tool}</text>\n')
    svg = svg[:start] + "".join(rows) + "\n" + svg[end:]
    # The key is 84 units taller, so move the legend of box kinds and grow the page.
    legend = svg.index("  <!-- legend of box kinds -->")
    moved = re.sub(r' y="(\d+)"', lambda m: f' y="{int(m.group(1)) + 84}"', svg[legend:])
    svg = svg[:legend] + moved
    return svg.replace('viewBox="0 0 1000 620" width="1000" height="620"',
                       'viewBox="0 0 1000 704" width="1000" height="704"').replace(
        '<rect x="0" y="0" width="1000" height="620" fill="#fefefe"/>',
        '<rect x="0" y="0" width="1000" height="704" fill="#fefefe"/>')


# The three facts that Session 9 could not see: (text, x of the box, x of the leader, y of the target).
UNSEEN = [
    (["What did the hint say?"], 330, 470, 384),
    (["How many attempts", "did the loop make?"], 535, 620, 398),
    (["What did the", "model calls cost?"], 740, 785, 384),
]

UNSEEN_STYLE = """      .ask   { fill: #fff3e0; stroke: #d9822b; stroke-width: 2; }
      .asktx { font-size: 14px; font-weight: bold; fill: #8a4b08; text-anchor: middle; }
      .lead  { fill: none; stroke: #d9822b; stroke-width: 2.2; marker-end: url(#arrow-o); }
"""

UNSEEN_MARKER = """    <marker id="arrow-o" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#d9822b"/>
    </marker>
"""


def program_only(svg: str, extra: str = "", height: int = 470) -> str:
    """Drop the markers and the key. Keep the program and the legend of box kinds."""
    start = svg.index("  <!-- ===================== the observation points")
    end = svg.index("  <!-- legend of box kinds -->")
    legend = re.sub(r' y="(\d+)"', lambda m: f' y="{int(m.group(1)) - 620 + height}"', svg[end:])
    svg = svg[:start] + extra + legend
    return svg.replace('viewBox="0 0 1000 620" width="1000" height="620"',
                       f'viewBox="0 0 1000 {height}" width="1000" height="{height}"').replace(
        '<rect x="0" y="0" width="1000" height="620" fill="#fefefe"/>',
        f'<rect x="0" y="0" width="1000" height="{height}" fill="#fefefe"/>')


def unseen_version(svg: str) -> str:
    """The program with one callout for each fact that Session 9 could not see."""
    rows = ["  <!-- ===================== what Session 9 could not see ===================== -->\n"]
    for lines, box_x, lead_x, target_y in UNSEEN:
        rows.append(f'  <path class="lead" d="M {lead_x} 432 V {target_y}"/>\n'
                    f'  <rect class="ask" x="{box_x}" y="432" width="190" height="{20 + 18 * len(lines)}" rx="8"/>\n')
        for number, line in enumerate(lines):
            rows.append(f'  <text class="asktx" x="{box_x + 95}" y="{453 + 18 * number}">{line}</text>\n')
    svg = program_only(svg, "".join(rows) + "\n", height=540)
    svg = svg.replace("    <style>", UNSEEN_MARKER + "    <style>").replace("    </style>", UNSEEN_STYLE + "    </style>")
    return svg.replace("and the six places where Session 10 observes it",
                       "and three facts that Session 9 could not see")


def main():
    source = SOURCE.read_text()
    (IMAGES / "grounded-inbox-refine.svg").write_text(
        program_only(source).replace(", and the six places where Session 10 observes it", ""))
    (IMAGES / "grounded-inbox-unseen.svg").write_text(unseen_version(source))
    for current in range(1, 7):
        (IMAGES / f"observation-points-{current}.svg").write_text(step_version(source, current))
    (IMAGES / "observation-points-tools.svg").write_text(tools_version(source))
    print("wrote 9 files to", IMAGES)


if __name__ == "__main__":
    main()
