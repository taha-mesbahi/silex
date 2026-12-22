---
name: Silex
description: A bilingual local chat with measured inference speed alongside each reply.
colors:
  hot: "#ff8659"
  hot-hover: "#ffab87"
  on-hot: "#241611"
  mint: "#6be0c2"
  violet: "#b8abff"
  ground: "#12131b"
  header: "#161822"
  panel: "#1a1c27"
  composer: "#1e212e"
  line: "#303341"
  ink: "#f2f3f7"
  muted: "#a6a9bc"
typography:
  display:
    fontFamily: "Space, system-ui, sans-serif"
    fontSize: "clamp(2.1rem, 3.8vw, 3.5rem)"
    fontWeight: 550
    lineHeight: 1.12
    letterSpacing: "-0.04em"
  rate:
    fontFamily: "Space, system-ui, sans-serif"
    fontSize: "46px"
    fontWeight: 500
    lineHeight: 1.1
    letterSpacing: "-0.04em"
  title:
    fontFamily: "Space, system-ui, sans-serif"
    fontSize: "20px"
    fontWeight: 600
    letterSpacing: "-0.025em"
  group:
    fontFamily: "Space, system-ui, sans-serif"
    fontSize: "17px"
    fontWeight: 600
  author:
    fontFamily: "Space, system-ui, sans-serif"
    fontSize: "16px"
    fontWeight: 650
  suggestion:
    fontFamily: "Space, system-ui, sans-serif"
    fontSize: "16px"
    fontWeight: 500
  body:
    fontFamily: "system-ui, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.7
  button:
    fontFamily: "system-ui, sans-serif"
    fontSize: "14px"
    fontWeight: 550
    lineHeight: 1.5
  value:
    fontFamily: "ui-monospace, SFMono-Regular, Consolas, monospace"
    fontSize: "13px"
    fontWeight: 400
  code:
    fontFamily: "ui-monospace, SFMono-Regular, Consolas, monospace"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.65
rounded:
  track: "4px"
  button: "9px"
  code: "10px"
  send: "12px"
  composer: "16px"
spacing:
  xs: "8px"
  sm: "12px"
  md: "16px"
  lg: "24px"
  xl: "32px"
components:
  send:
    backgroundColor: "{colors.hot}"
    textColor: "{colors.on-hot}"
    rounded: "{rounded.send}"
    size: "40px"
  send-hover:
    backgroundColor: "{colors.hot-hover}"
  new-chat:
    textColor: "{colors.ink}"
    typography: "{typography.button}"
    rounded: "{rounded.button}"
    padding: "8px 12px"
  language:
    textColor: "{colors.muted}"
    typography: "{typography.value}"
    rounded: "{rounded.button}"
    padding: "6px"
  suggestion:
    textColor: "{colors.ink}"
    typography: "{typography.suggestion}"
    padding: "15px 4px"
    width: "100%"
  suggestion-hover:
    textColor: "{colors.hot}"
  composer:
    backgroundColor: "{colors.composer}"
    textColor: "{colors.ink}"
    rounded: "{rounded.composer}"
    padding: "16px 16px 12px"
  throughput:
    textColor: "{colors.mint}"
    typography: "{typography.rate}"
  performance-strip:
    backgroundColor: "{colors.panel}"
    width: "100%"
    padding: "11px 20px"
---

# Design System: Silex

## Overview

**Creative North Star: "The local inference console"**

Silex leaves space for a single conversation. The first prompt replaces the welcome screen with a transcript, keeping the composer in place. The orange bars beside the name return above the welcome question and give way to a small orange author label as the model replies.

The performance panel keeps its shape while the data changes. The chart starts with three guides. A mint line appears as the engine reports its speed. The rate, timing and context figures stay visible after generation ends so the reader can inspect the result at leisure.

**Key Characteristics:**

- One reading column with a persistent composer.
- Orange for the model and its main action, mint for throughput, violet for context and focus.
- Tabular figures with visible units and an explicit empty state.
- English and French labels that fit the same controls.

## Colors

### Primary

**Hot orange** identifies Silex in the mark, reply author, active generation dot and output limit notice. The send and stop control uses dark ink on orange and lightens on hover.

### Secondary

**Mint** connects the ready indicator, performance icon, rate, units and chart. The trace has a faint fill beneath it so the line stays legible against dashed guides.

### Tertiary

**Violet** marks the model and suggestion icons, the fraction of context in use and keyboard focus. The composer takes a violet border when a control inside it has focus.

### Neutral

**Graphite** grounds the conversation. Slightly lighter tones separate the header, performance panel and composer. **Cool white** carries the text, **muted lavender** carries hints and axes, and thin slate lines separate turns.

**The measured speed rule.** Leave the rate as a dash until the engine reports at least two output tokens. Draw the trace only after two speed samples arrive.

## Typography

The bundled Space Grotesk face is registered as `Space`. Its tight spacing gives the welcome question and speed figure similar emphasis. The smaller panel titles, author names and suggested prompts also use this face.

Use the system sans serif for conversation text and controls. Limit replies to a comfortable line length (74ch) and give code blocks their own horizontal scroll. Use the platform monospace stack for code, units, detail values, the language switch and the output limit.

**The numeric alignment rule.** Use tabular figures for the rate and detail values. Align each detail value to the right of its label and keep the rate and its unit on a common baseline.

## Layout

On desktop the header (74px) spans the viewport. The conversation takes the remaining width beside a separately scrolling panel (340px to 415px, targeting 27vw). The welcome screen, transcript and composer share a centered column (86% wide, up to 740px). Suggested prompts stop earlier (570px). Leave room between turns (24px above and below) and keep related controls close (8px gaps).

For short desktop windows (up to 820px high), tighten panel spacing and reduce the chart height (64px) and rate (37px). Keep the composer outside the scrolling transcript.

At narrow widths (860px and below), the header shrinks (64px) and the conversation widens (90%). The performance panel becomes an expandable strip above the chat. The expanded panel scrolls within a height limit (54dvh). At phone widths (440px and below), tighten the header and strip. On the smallest screens (375px and below), drop the pulse icon to preserve room for the readings.

## Elevation & Depth

All surfaces are flat. Tonal changes and fine borders separate the header, transcript, composer and performance panel. Opening the strip gives the panel space in the layout. There are no drop shadows.

## Shapes

The mark consists of three orange bars with angled ends. Use the same silhouette at both sizes. Utility icons have thin rounded strokes. Square corners keep suggestion rows flush with their dividers. Rounded controls sit inside the more gently curved composer.

## Components

### Header

Keep the active model next to the wordmark. Truncate long model names with an ellipsis. On desktop, pair connection state with a text label and a colored dot. The language switch shows the language it will select. New chat retains its accessible name when only the plus icon fits.

### Suggested prompts

Each row has a violet subject icon and a muted arrow. Hover changes the prompt to orange. Selecting a row fills and focuses the composer so the user can edit the prompt before sending.

### Composer and buttons

The textarea grows with the draft (up to 150px). Keep the output limit below it on the left and the send arrow on the right. During generation the arrow becomes a stop square in the same position. Disable New chat until generation ends. Put errors above the field and the local inference notice below it.

Buttons transition color and background (160ms, ease-out). Disabled buttons use half opacity. Keyboard focus adds a violet outline (2px, offset by 3px) to buttons and the selector. The textarea uses the enclosing focus border.

### Transcript

Left-align both speakers and separate turns with a fine line. Keep the copy control opposite each author. After copying, show a check for a moment (1.2s). Display an output limit notice and token count below a truncated reply.

### Performance

Plot average decode speed by token. Reset the samples for each prompt. The mobile strip pairs speed with time to first token. Expand it to see the plot, timing, draft acceptance, context and engine details. The violet context bar tracks prompt plus completion tokens against capacity. Its width eases over 250ms. Respect reduced motion by disabling transitions.

## Do's and Don'ts

### Do

- **Do** keep the stop control in the same place as the send control.
- **Do** let French prompts wrap between the two icons and format readings for the selected language.
- **Do** pair the context bar with a token count and percentage.

### Don't

- **Don't** fill an empty graph with sample data or turn missing measurements into zeros.
- **Don't** let the performance panel cover the composer.
- **Don't** load typefaces from a remote service.
