#!/usr/bin/env python3
"""Download Google's mini Speech Commands archive and extract a small subset."""
from pathlib import Path
import argparse,urllib.request,zipfile
URL="https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"
CLASSES=("yes","no","up","down","left","right","go","stop")
ROOT=Path(__file__).resolve().parent; ARCHIVE=ROOT/"mini_speech_commands.zip"
ap=argparse.ArgumentParser();ap.add_argument("--per-class",type=int,default=2);ap.add_argument("--output",type=Path,default=ROOT/"samples"/"speech_commands")
a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
if not ARCHIVE.exists():
    print("downloading",URL);urllib.request.urlretrieve(URL,ARCHIVE)
with zipfile.ZipFile(ARCHIVE) as z:
    for label in CLASSES:
        names=[n for n in z.namelist() if n.startswith("mini_speech_commands/"+label+"/") and n.endswith(".wav")][:a.per_class]
        dst=a.output/label;dst.mkdir(exist_ok=True)
        for n in names: (dst/Path(n).name).write_bytes(z.read(n))
print("extracted",a.per_class,"files for each of",CLASSES,"to",a.output)
