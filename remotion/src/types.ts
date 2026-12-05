export type CaptionWord = {
  text: string;
  /** seconds from clip start */
  start: number;
  end: number;
  emphasis?: boolean;
};

export type ClipProps = {
  /** file name of the reframed 1080x1920 base clip inside the bundle's public dir */
  video: string;
  durationInFrames: number;
  words: CaptionWord[];
  /** hard cuts in the base clip (seconds from clip start) */
  cuts: number[];
  title: string | null;
  credit: string | null;
  sfx: { whoosh: string | null; whooshOut: string | null; pop: string | null };
};

export const defaultClipProps: ClipProps = {
  video: "base.mp4",
  durationInFrames: 300,
  words: [],
  cuts: [],
  title: null,
  credit: null,
  sfx: { whoosh: null, whooshOut: null, pop: null },
};
