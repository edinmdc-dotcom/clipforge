import React from "react";
import { Composition } from "remotion";
import { Clip } from "./Clip";
import { defaultClipProps, type ClipProps } from "./types";

export const FPS = 30;

export const RemotionRoot: React.FC = () => (
  <Composition
    id="Clip"
    component={Clip}
    width={1080}
    height={1920}
    fps={FPS}
    durationInFrames={defaultClipProps.durationInFrames}
    defaultProps={defaultClipProps}
    calculateMetadata={({ props }: { props: ClipProps }) => ({
      durationInFrames: Math.max(1, Math.round(props.durationInFrames)),
    })}
  />
);
