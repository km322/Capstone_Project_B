"""Build the Task 4 + 5 Keynote deck from figures/: one titled slide per figure, saved as .key and exported to .pdf.

Drives Keynote with osascript. Re-running overwrites both files. Run make_figures.py first.
Run: /opt/homebrew/anaconda3/bin/python build_keynote.py
"""

import shutil
import subprocess
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
KEY = HERE.parent / "Capstone_1B_Task4_5.key"
PDF = HERE.parent / "Capstone_1B_Task4_5.pdf"

SLIDES = [
    ("01_profile_check.png", "Our TGLF matches the given answers at every radius"),
    ("02_database_inputs.png", "Database: 13 radial clouds, nothing in between"),
    ("03_nbasis.png", "NBASIS 4 / 2 (scan_db's setting) cuts core heat flux about 5x"),
    ("04_accuracy.png", "CVAE RMSE is 2.3 to 4x below the best baseline on validation and Team A"),
    ("05_parity_team_a.png", "CVAE tracks TGLF on 3,856 unseen Team A cases"),
    ("06_test_radii.png", "Between database radii: close, except r/a 0.375"),
    ("07_coverage_curve.png", "Bars honest at database radii; heat-flux bars too narrow at test radii"),
    ("08_coverage_per_radius.png", "Constant bars drop to 40% at the edge; CVAE stays 81 to 99%"),
    ("09_error_per_radius.png", "Ion heat flux has the heaviest error tail, worst at the edge"),
]
WIDTH, HEIGHT = 1920, 1080
MARGIN = 80
TITLE = {"top": 40, "height": 100, "font": "HelveticaNeue-Medium", "size": 46, "color": "{8738, 8738, 8738}"}
IMAGE = {"top": 160, "width": WIDTH - 2 * MARGIN}


def quoted(text):
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def height(figure):
    """Image height on the slide: the full width at the PNG's own aspect, so shorter figures keep the same top."""
    width, tall = Image.open(FIGURES / figure).size
    return round(IMAGE["width"] * tall / width)


def script():
    """AppleScript that builds, saves, exports and closes the deck."""
    slides = []
    for figure, title in SLIDES:
        slides.append(f"""
        set s to make new slide at end of slides of doc with properties {{base slide:master slide "Title Only" of doc}}
        tell s
            set t to default title item
            set object text of t to {quoted(title)}
            set font of object text of t to {quoted(TITLE["font"])}
            set size of object text of t to {TITLE["size"]}
            set color of object text of t to {TITLE["color"]}
            set position of t to {{{MARGIN}, {TITLE["top"]}}}
            set width of t to {IMAGE["width"]}
            set height of t to {TITLE["height"]}
            make new image with properties {{file:POSIX file {quoted(str(FIGURES / figure))}, position:{{{MARGIN}, {IMAGE["top"]}}}, width:{IMAGE["width"]}, height:{height(figure)}}}
        end tell""")
    return f"""
tell application "Keynote"
    repeat with d in (get documents)
        if name of d starts with {quoted(KEY.stem)} then close d saving no
    end repeat
    set doc to make new document with properties {{document theme:theme "Basic White", width:{WIDTH}, height:{HEIGHT}}}
    set firstSlide to slide 1 of doc
    {"".join(slides)}
    delete firstSlide
    save doc in POSIX file {quoted(str(KEY))}
    export doc to POSIX file {quoted(str(PDF))} as PDF with properties {{PDF image quality:Good}}
    set n to count of slides of doc
    close doc saving no
    return n
end tell
"""


if __name__ == "__main__":
    missing = [f for f, _ in SLIDES if not (FIGURES / f).is_file()]
    if missing:
        raise SystemExit(f"missing figures (run make_figures.py): {missing}")
    for path in (KEY, PDF):
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    result = subprocess.run(["osascript", "-e", script()], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(result.stderr)
    print(f"{result.stdout.strip()} slides -> {KEY.name}, {PDF.name}")
