"""Narration for the Manim videos: lines on their beats, spoken by ElevenLabs, muxed in.

lines: what is said, how a voice should say it, and how long that should take.
timeline: when each line starts (its beat's first frame) and how long it may last.
speech: the ElevenLabs text-to-speech API, and a cache so no line is paid for twice.
track: clips decoded, laid on silence as long as the video, and muxed into a copy.
narrator: all of it for one video: plan, record what is missing, check the fit, mux.
scripts: what each video says, built from the same inputs as the video.
"""
