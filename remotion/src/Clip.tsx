import React, { useMemo } from "react";
import {
  AbsoluteFill,
  Audio,
  Easing,
  interpolate,
  OffthreadVideo,
  Sequence,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { displayText, paginate, type Page } from "./captions";
import type { ClipProps } from "./types";

const FONT =
  "'Inter Display', 'Inter', 'Montserrat', 'Arial Black', 'Helvetica Neue', 'DejaVu Sans', sans-serif";
const HIGHLIGHT = "#FFE14D";
const EMPHASIS = "#5CFF9D";

// Platform-safe area: TikTok / Reels / Shorts put UI along the bottom (caption,
// music, buttons) and the right edge (like / comment / share), plus a top bar.
const SAFE = { top: 220, bottom: 480, left: 90, right: 150 };

/** Punch-in zoom envelope for one emphasised word. */
function punch(frame: number, startF: number, endF: number): number {
  if (frame < startF - 2 || frame > endF + 14) return 0;
  const rise = interpolate(frame, [startF - 2, startF + 3], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.out(Easing.cubic),
  });
  const fall = interpolate(frame, [endF, endF + 14], [1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.inOut(Easing.cubic),
  });
  return Math.min(rise, fall);
}

/** Quick zoom + blur + flash around a hard cut (0 far from a cut, 1 at the cut). */
function cutPulse(frame: number, cutF: number): number {
  const d = frame - cutF;
  if (d < -3 || d > 7) return 0;
  return d < 0
    ? interpolate(d, [-3, 0], [0, 1], { easing: Easing.in(Easing.quad) })
    : interpolate(d, [0, 7], [1, 0], { easing: Easing.out(Easing.quad) });
}

export const Clip: React.FC<ClipProps> = ({ video, words, cuts, title, credit, sfx }) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();
  const t = frame / fps;

  const pages = useMemo(() => paginate(words), [words]);
  const emphasised = useMemo(
    () =>
      words
        .filter((w) => w.emphasis)
        .map((w) => ({ s: Math.round(w.start * fps), e: Math.round(w.end * fps) })),
    [words, fps],
  );
  // Pops only on emphasised words that are at least 1.5 s apart (subtle, not spammy).
  const popFrames = useMemo(() => {
    const out: number[] = [];
    for (const e of emphasised) if (!out.length || e.s - out[out.length - 1] > fps * 1.5) out.push(e.s);
    return out;
  }, [emphasised, fps]);
  const cutFrames = useMemo(() => cuts.map((c) => Math.round(c * fps)), [cuts, fps]);

  // Camera: a very slow push-in, plus punch-ins on emphasised words, plus cut pulses.
  const drift = interpolate(frame, [0, durationInFrames], [1.0, 1.035]);
  const punchAmt = emphasised.reduce((m, e) => Math.max(m, punch(frame, e.s, e.e)), 0);
  const pulse = cutFrames.reduce((m, c) => Math.max(m, cutPulse(frame, c)), 0);
  // Intro: open on a quick zoom-out so the first frame already has motion.
  const intro = interpolate(frame, [0, 8], [0.08, 0], {
    extrapolateRight: "clamp",
    easing: Easing.out(Easing.cubic),
  });
  const scale = drift + 0.07 * punchAmt + 0.1 * pulse + intro;

  return (
    <AbsoluteFill style={{ backgroundColor: "black", fontFamily: FONT }}>
      <AbsoluteFill style={{ transform: `scale(${scale})`, filter: pulse > 0.05 ? `blur(${pulse * 6}px)` : undefined }}>
        <OffthreadVideo src={staticFile(video)} />
      </AbsoluteFill>

      {/* White flash on cuts */}
      {pulse > 0 && <AbsoluteFill style={{ backgroundColor: "white", opacity: 0.28 * pulse }} />}

      {title && <TitleCard title={title} />}
      {credit && <Credit credit={credit} />}
      <Captions pages={pages} t={t} frame={frame} fps={fps} />

      {/* Sound effects (royalty-free, from ./assets/sfx) */}
      {sfx.whoosh &&
        cutFrames.map((c) => (
          <Sequence key={`w${c}`} from={Math.max(0, c - 6)} durationInFrames={20}>
            <Audio src={staticFile(sfx.whoosh!)} volume={0.55} />
          </Sequence>
        ))}
      {sfx.whooshOut && title && (
        <Sequence from={Math.round(fps * 2.6)} durationInFrames={15}>
          <Audio src={staticFile(sfx.whooshOut)} volume={0.35} />
        </Sequence>
      )}
      {sfx.pop && title && (
        <Sequence from={2} durationInFrames={6}>
          <Audio src={staticFile(sfx.pop)} volume={0.5} />
        </Sequence>
      )}
      {sfx.pop &&
        popFrames.map((f) => (
          <Sequence key={`p${f}`} from={Math.max(0, f - 1)} durationInFrames={6}>
            <Audio src={staticFile(sfx.pop!)} volume={0.28} />
          </Sequence>
        ))}
    </AbsoluteFill>
  );
};

const Captions: React.FC<{ pages: Page[]; t: number; frame: number; fps: number }> = ({ pages, t, frame, fps }) => {
  const page = pages.find((p) => t >= p.start && t < p.end);
  if (!page) return null;
  const pageStartF = Math.round(page.start * fps);
  const enter = spring({ frame: frame - pageStartF, fps, config: { damping: 14, stiffness: 220, mass: 0.6 } });

  return (
    <AbsoluteFill
      style={{
        top: 1920 - SAFE.bottom - 330,
        bottom: SAFE.bottom,
        left: SAFE.left,
        right: SAFE.right,
        height: "auto",
        width: "auto",
        alignItems: "center",
        justifyContent: "center",
      }}
    >
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "center",
          alignItems: "center",
          columnGap: 46,
          rowGap: 4,
          transform: `scale(${0.82 + 0.18 * enter}) translateY(${(1 - enter) * 24}px)`,
          opacity: Math.min(1, enter * 1.6),
        }}
      >
        {page.words.map((w, i) => {
          const active = t >= w.start && t < (page.words[i + 1]?.start ?? page.end);
          const wordF = Math.round(w.start * fps);
          const bump = active ? spring({ frame: frame - wordF, fps, config: { damping: 12, stiffness: 300, mass: 0.5 } }) : 0;
          const color = active ? HIGHLIGHT : w.emphasis ? EMPHASIS : "white";
          return (
            <span
              key={`${w.start}-${i}`}
              style={{
                fontSize: w.emphasis ? 104 : 92,
                fontWeight: 900,
                lineHeight: 1.08,
                letterSpacing: -1,
                color,
                transform: `scale(${1 + 0.08 * bump}) rotate(${active ? -1.5 * bump : 0}deg)`,
                display: "inline-block",
                WebkitTextStroke: "14px black",
                paintOrder: "stroke fill",
                textShadow: "0 8px 22px rgba(0,0,0,0.55)",
              }}
            >
              {displayText(w.text)}
            </span>
          );
        })}
      </div>
    </AbsoluteFill>
  );
};

const TitleCard: React.FC<{ title: string }> = ({ title }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const inS = spring({ frame: frame - 2, fps, config: { damping: 13, stiffness: 180 } });
  const out = interpolate(frame, [fps * 2.7, fps * 3.1], [1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  if (out <= 0) return null;
  return (
    <AbsoluteFill style={{ top: SAFE.top + 40, left: SAFE.left, right: SAFE.right, height: "auto", alignItems: "center" }}>
      <div
        style={{
          backgroundColor: "white",
          color: "black",
          fontWeight: 900,
          fontSize: 58,
          lineHeight: 1.12,
          padding: "22px 34px",
          borderRadius: 26,
          textAlign: "center",
          maxWidth: 800,
          boxShadow: "0 14px 40px rgba(0,0,0,0.45)",
          transform: `scale(${inS * (0.9 + 0.1 * out)}) rotate(${(1 - inS) * -4}deg)`,
          opacity: out,
        }}
      >
        {title}
      </div>
    </AbsoluteFill>
  );
};

const Credit: React.FC<{ credit: string }> = ({ credit }) => (
  <AbsoluteFill style={{ top: SAFE.top - 90, left: SAFE.left, right: SAFE.right, height: "auto", alignItems: "center" }}>
    <div
      style={{
        color: "rgba(255,255,255,0.92)",
        fontSize: 34,
        fontWeight: 700,
        padding: "8px 20px",
        borderRadius: 999,
        backgroundColor: "rgba(0,0,0,0.38)",
        textShadow: "0 2px 6px rgba(0,0,0,0.6)",
      }}
    >
      Credit: {credit}
    </div>
  </AbsoluteFill>
);
