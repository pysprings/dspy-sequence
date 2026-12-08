"""Write the step-by-step versions of the Session 10 observation diagram.

The source is assets/images/observation-points.svg, which is written by hand.
It holds the program and six numbered markers. Each marker is a group with
the id p1 to p6, and each line of the key is a group with the id k1 to k6.

This script writes seven more files beside the source:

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


def main():
    source = SOURCE.read_text()
    for current in range(1, 7):
        (IMAGES / f"observation-points-{current}.svg").write_text(step_version(source, current))
    (IMAGES / "observation-points-tools.svg").write_text(tools_version(source))
    print("wrote 7 files to", IMAGES)


if __name__ == "__main__":
    main()
