"""Use an existing Matplotlib font bundle when available; no font install needed."""
import importlib.util
from pathlib import Path

spec = importlib.util.find_spec("matplotlib")
if spec and spec.origin:
    fonts = Path(spec.origin).parent / "mpl-data/fonts/ttf"
    if (fonts / "DejaVuSerif.ttf").exists():
        serif = (f"[Path={{{fonts}/}},Extension=.ttf,"
                 "UprightFont=*,BoldFont=*-Bold,ItalicFont=*-Italic,"
                 "BoldItalicFont=*-BoldItalic]{DejaVuSerif}")
        mono = (f"[Path={{{fonts}/}},Extension=.ttf,"
                "UprightFont=*,BoldFont=*-Bold,ItalicFont=*-Oblique,"
                "BoldItalicFont=*-BoldOblique]{DejaVuSansMono}")
        Path(__file__).with_name("local_fonts.tex").write_text(
            "\\setmainfont" + serif + "\n\\setsansfont" + serif
            + "\n\\setmonofont" + mono + "\n")
