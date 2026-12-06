"""Build the five-page course report with pdfLaTeX and the NeurIPS style."""

import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


REPORT_DIR = Path(__file__).resolve().parent
REPORT_NAME = "CIS5190_News_Source_Classification_Report.pdf"


def ablation_macros():
    path = REPORT_DIR.parent / "News-Source-Mixture" / "run" / "style_ablation.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    validation = data["validation"]
    values = {}
    for prefix, key in (("Fox", "FoxNews"), ("NBC", "NBC"), ("All", "all")):
        counts = validation[key]
        values[f"{prefix}Rows"] = f"{counts['rows']:,}"
        values[f"{prefix}NoStyle"] = f"{counts['without_style_correct']:,}"
        values[f"{prefix}Full"] = f"{counts['full_correct']:,}"
        values[f"{prefix}Change"] = rf"\({counts['full_correct'] - counts['without_style_correct']:+d}\)"

    overall = validation["all"]
    for name, key in (("FullAccuracy", "full_correct"), ("NoStyleAccuracy", "without_style_correct")):
        values[name] = rf"{100 * overall[key] / overall['rows']:.2f}\%"
    for prefix, label in (("Fox", "FoxNews"), ("NBC", "NBC")):
        widths = data["slug_width_counts"][label]
        values[f"{prefix}AtSeventy"] = str(widths["equal_to_70"])
        values[f"{prefix}OverSeventy"] = str(widths["over_70"])

    return "".join(rf"\newcommand{{\{name}}}{{{value}}}" + "\n" for name, value in values.items())


def main():
    with TemporaryDirectory(prefix="news-report-") as directory:
        build = Path(directory)
        for source in ("report.tex", "neurips_2026.sty"):
            shutil.copyfile(REPORT_DIR / source, build / source)
        (build / "ablation_values.tex").write_text(ablation_macros(), encoding="ascii")

        command = ["pdflatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode", "report.tex"]
        for _ in range(2):
            result = subprocess.run(command, cwd=build, check=False, capture_output=True, text=True)
            if result.returncode != 0:
                raise SystemExit(result.stdout + result.stderr)
        shutil.copyfile(build / "report.pdf", REPORT_DIR / REPORT_NAME)


if __name__ == "__main__":
    main()
