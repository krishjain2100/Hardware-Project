#!/usr/bin/env python3
"""Generate Beamer notes and a rehearsal script from content.md (stdlib only)."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def tex_escape(text):
    mapping = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(mapping.get(c, c) for c in text)


def main():
    content = (ROOT / "content.md").read_text(encoding="utf-8")
    slides = re.split(r"(?m)^## ", content)[1:]
    note_tex = ["% Generated from content.md by prepare_notes.py.",
                r"\newcommand{\speakernote}[1]{\csname speakernote#1\endcsname}"]
    rehearsal = ["# Speaker notes — rehearsal", "",
                 "31 timed slides, 1,350 seconds (22:30) total.",
                 "The script leaves room to point to diagrams and pause between ideas.", ""]
    schedule = ["| Slide | Duration | Window |", "|---|---:|---|"]
    total = 0
    talk_words = 0
    for slide in slides:
        title = slide.splitlines()[0]
        key = title.split(" — ", 1)[0]
        duration = re.search(r"Duration: (\d+) seconds \| Window: (.+)", slide)
        seconds, window = int(duration[1]), duration[2]
        total += seconds
        notes = re.search(r"### Speaker notes\n(.*?)\n### Evidence", slide, re.S)[1].strip()
        if seconds:
            talk_words += len(notes.split())
        note_tex.append(r"\expandafter\newcommand\csname speakernote" + key + r"\endcsname{\note{"
                        + r"\textbf{" + tex_escape(title) + "}\\\\ "
                        + tex_escape(f"{seconds} seconds | {window}")
                        + r"\par\medskip\footnotesize " + tex_escape(notes) + "}}")
        rehearsal.extend([f"## {title}", "", f"**{seconds} seconds · {window}**", "", notes, ""])
        schedule.append(f"| {title} | {seconds}s | {window} |")
    assert total == 1350, f"Expected 22:30, found {total} seconds"
    assert len(slides) == 31, f"Expected 31 slides, found {len(slides)}"
    (ROOT / "notes.tex").write_text("\n".join(note_tex) + "\n", encoding="utf-8")
    (ROOT / "speaker_notes.md").write_text("\n".join(rehearsal[:5] + [""] + schedule + [""] + rehearsal[5:]), encoding="utf-8")
    print(f"Generated {len(slides)} notes; main talk {total}s, {talk_words} spoken words.")


if __name__ == "__main__":
    main()
