# YouTube drafts: Mixture of Experts, from scratch

Seven narrated videos, one draft each: title, description (chapters included), tags and a
thumbnail line. Each description is complete on its own, ready to paste into YouTube Studio.

| Part | Video | Draft |
| --- | --- | --- |
| Introduction | `media/intro_manim_narrated.mp4` (0:45) | [00_introduction.md](00_introduction.md) |
| 1 | `media/01_architecture_manim_narrated.mp4` (0:53) | [01_architecture.md](01_architecture.md) |
| 2 | `media/02_how_it_works_manim_narrated.mp4` (0:45) | [02_how_it_works.md](02_how_it_works.md) |
| 3 | `media/03_training_moe_narrated.mp4` (1:05) | [03_training_moe.md](03_training_moe.md) |
| 4 | `media/04_training_moe_noaux_narrated.mp4` (1:05) | [04_training_moe_noaux.md](04_training_moe_noaux.md) |
| 5 | `media/05_inference_manim_narrated.mp4` (0:36) | [05_inference.md](05_inference.md) |
| 6 | `media/06_model_diagram_manim_narrated.mp4` (0:46) | [06_model_diagram.md](06_model_diagram.md) |
| 7 | `media/07_why_moe_manim_narrated.mp4` (0:37) | [07_why_moe.md](07_why_moe.md) |
| Conclusion | `media/conclusion_manim_narrated.mp4` (0:42) | [08_conclusion.md](08_conclusion.md) |

## Settings for all seven

- **Playlist:** "Mixture of Experts, from scratch", in part order.
- **Category:** Education. **Audience:** not made for kids. **Language:** English.
- **Altered or synthetic content:** the narration is an AI voice. YouTube asks
  creators to disclose realistic AI-generated content, and says the label does not limit reach
  or monetization; its examples do not settle stock AI narration either way, so ticking it is
  the safe choice. The descriptions also say so in their credits.
- **Chapters:** each description lists three. YouTube needs the first at 0:00, at least three,
  and each at least 10 seconds long (the last one too), so short scenes are merged.
- **Links:** after uploading, replace each `[link]` with the part's URL; YouTube does not
  allow angle brackets in descriptions, so none are used.
- **Thumbnails:** `thumbnails/`, one 1280×720 JPEG per video, under 2 MB, numbered and
  labelled in the playlist's live order (Part 6 is "Why MoE", Part 7 the diagram).
  `moe-spam thumbnails` draws them again from the rendered videos. Upload each on its
  video's Details page, under Thumbnail.
- **End screen:** a "next part" element works (every video is over 25 seconds), but it covers
  the last 5 to 20 seconds, where each video shows its takeaway; 5 seconds is the gentlest.
- **Captions:** YouTube's automatic captions will likely mishear "C-L-S" (the `[CLS]` token).
  The narration's exact lines and timings are known, so exact caption files can be made.
