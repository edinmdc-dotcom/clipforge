"""Build a synthetic test video (horizontal 1920x1080, ~3 min) for clipforge.

Everything is generated locally: speech comes from ffmpeg's built-in flite TTS
(two voices), visuals are a still photo with slow camera moves plus text slides
(slides contain no faces, so they exercise the blurred-background fallback).

    python scripts/make_sample.py PHOTO.jpg samples/sample_podcast.mp4

The photo used for the bundled test is "men recording podcast in studio" by
Austin Distel on Unsplash (Unsplash License).
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

HOST, GUEST = "awb", "slt"

# (speaker, visual, line). visual: "slide:<text>" or "photo:<pan>" (pan = left|right|in)
SCRIPT = [
    (HOST, "slide:THE FOCUS SHOW|Episode 12", "Welcome back to the Focus Show. Today my guest studied how people spend their attention for ten years."),
    (GUEST, "photo:in", "Thanks for having me. I want to start with something uncomfortable. Most people do not have a productivity problem. They have an attention problem."),
    (GUEST, "photo:in", "Here is the number that changed my life. The average person checks their phone ninety six times a day. That is once every ten minutes, for every waking hour."),
    (GUEST, "photo:right", "And every check has a cost. After an interruption, it takes your brain about twenty three minutes to fully return to deep work. Do the math. Most of us never get there at all."),
    (HOST, "photo:left", "So what did you actually do about it?"),
    (GUEST, "photo:in", "I ran a simple experiment. For thirty days, I put my phone in another room from nine to twelve every morning. No apps, no tricks, just distance."),
    (GUEST, "photo:right", "The first three days were awful. I felt anxious, like I was missing something important. But I was not missing anything. Nobody needed me in those three hours."),
    (GUEST, "photo:in", "By the end of the month, I had written more than in the previous six months combined. Not because I worked harder, but because I finally worked without breaks in my thinking."),
    (HOST, "slide:96 CHECKS A DAY|= one every 10 minutes", "Let me pause there, because that is a big claim."),
    (GUEST, "photo:left", "It is. And I do not want people to quit their phones. That is not realistic. The goal is to decide when your attention is for sale, and when it is not."),
    (GUEST, "photo:in", "Here is my rule. Protect the first three hours of your day like they are a meeting with your most important client. Because they are. That client is your future self."),
    (HOST, "photo:right", "What about people who cannot disappear for three hours? Parents, people with demanding jobs?"),
    (GUEST, "photo:in", "Start with twenty five minutes. One timer, one task, phone out of reach. Twenty five minutes of real focus beats a whole day of half attention. Small is not weak. Small is how habits start."),
    (GUEST, "photo:right", "And here is the part nobody tells you. Boredom is not the enemy. Boredom is the doorway. Every great idea I have had arrived in a moment when I had nothing to scroll."),
    (HOST, "slide:YOUR ATTENTION|is the product", "That might be the best line we have had on this show."),
    (GUEST, "photo:in", "So my challenge to everyone listening is simple. Tomorrow morning, before you open a single app, do one thing that matters for twenty five minutes. Then tell me how it felt. I promise you will not go back."),
    (HOST, "slide:THANKS FOR WATCHING", "That is all for today. Thank you for listening, and see you next week."),
]

W, H, FPS = 1920, 1080, 30
PAUSE_S = 0.45
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    return float(out.strip())


def tts(text: str, voice: str, out: Path, tmp: Path) -> None:
    txt = tmp / (out.stem + ".txt")
    txt.write_text(text)
    run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"flite=textfile={txt}:voice={voice}",
         "-af", f"aresample=48000,apad=pad_dur={PAUSE_S}", "-ac", "2", str(out)])


def visual(spec: str, dur: float, photo: Path, out: Path) -> None:
    kind, arg = spec.split(":", 1)
    frames = max(1, round(dur * FPS))
    if kind == "slide":
        lines = arg.split("|")
        draw = []
        for i, line in enumerate(lines):
            size = 110 if i == 0 else 64
            y = f"(h/2)-{140 - i * 170}"
            safe = line.replace(":", r"\:").replace("'", "")
            draw.append(f"drawtext=fontfile={FONT}:text='{safe}':fontsize={size}:fontcolor=white:x=(w-text_w)/2:y={y}")
        vf = ",".join(draw)
        run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c=0x1b2a4a:s={W}x{H}:r={FPS}:d={dur:.3f}",
             "-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", str(out)])
    else:
        # Slow camera move over the photo (scaled to 2x so the pan has room).
        if arg == "in":
            z, x, y = "1+0.0006*on", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
        elif arg == "left":
            z, x, y = "1.15", f"(iw-iw/zoom)*(1-on/{frames})", "ih/2-(ih/zoom/2)"
        else:
            z, x, y = "1.15", f"(iw-iw/zoom)*(on/{frames})", "ih/2-(ih/zoom/2)"
        vf = (f"scale={W * 2}:-2,zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s={W}x{H}:fps={FPS},"
              f"format=yuv420p")
        run(["ffmpeg", "-y", "-loop", "1", "-i", str(photo), "-vf", vf, "-frames:v", str(frames),
             "-c:v", "libx264", "-preset", "veryfast", str(out)])


def main(photo: Path, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        parts = []
        for i, (voice, spec, text) in enumerate(SCRIPT):
            a = tmp / f"a{i:02d}.wav"
            v = tmp / f"v{i:02d}.mp4"
            tts(text, voice, a, tmp)
            visual(spec, duration(a), photo, v)
            p = tmp / f"p{i:02d}.mp4"
            run(["ffmpeg", "-y", "-i", str(v), "-i", str(a), "-c:v", "copy", "-c:a", "aac", "-shortest", str(p)])
            parts.append(p)
            print(f"  part {i + 1}/{len(SCRIPT)} ({duration(a):.1f}s)")
        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{p}'\n" for p in parts))
        run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-r", str(FPS),
             "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out)])
    print(f"wrote {out} ({duration(out):.1f}s)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
