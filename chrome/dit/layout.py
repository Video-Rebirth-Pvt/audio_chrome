"""Which segments a sample contributes to the packed sequence. Training and inference both build sequences here.

T2A is ``[text | audio L | audio R]`` with the ears on the w positions of a ``StereoW`` policy. S5 registers a
layout with video segments (keyframes, targets); the packer and the DiT stay unchanged.

    layout = build_layout(cfg["layout"])
    seq = layout.pack(text_lens=[12, 40], frames=[400, 160], channels=2)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

from chrome.dit.packing import PackedSequence, Segment, pack, t2a_ref_segments, t2a_segments
from chrome.dit.rope import build_stereo_w

_LAYOUTS: dict[str, type["Layout"]] = {}


def register_layout(name: str):
    def wrap(cls):
        _LAYOUTS[name] = cls
        return cls

    return wrap


class Layout(ABC):
    supports_ref: bool = False

    @abstractmethod
    def segments(self, text_len: int, frames: int, channels: int) -> list[Segment]: ...

    def pack(
        self,
        text_lens: Sequence[int],
        frames: Sequence[int],
        channels: int | Sequence[int],
        ref_frames: Sequence[int] | None = None,
    ) -> PackedSequence:
        if isinstance(channels, int):
            channels = [channels] * len(frames)
        if ref_frames is not None and any(int(r) > 0 for r in ref_frames):
            raise ValueError(f"layout {type(self).__name__} does not support ref_frames; use layout.kind=t2a_ref")
        return pack([self.segments(int(l), int(f), int(c)) for l, f, c in zip(text_lens, frames, channels)])


@register_layout("t2a")
class T2ALayout(Layout):
    def __init__(self, stereo_w: Mapping):
        self.stereo = build_stereo_w(stereo_w)

    def segments(self, text_len, frames, channels):
        return t2a_segments(text_len, frames, self.stereo.values(channels))


@register_layout("t2a_ref")
class T2ARefLayout(Layout):
    """T2A layout with optional per-sample clean reference audio (zero-shot voice cloning).

    Samples with ``ref_frames == 0`` produce identical segments to ``T2ALayout`` so ref and non-ref
    samples can be freely mixed in the same packed sequence.
    """

    supports_ref: bool = True

    def __init__(self, stereo_w: Mapping, ref_pos: str = "negative", ref_gap: int = 64):
        if ref_pos not in ("negative", "gap"):
            raise ValueError(f"ref_pos must be negative|gap, got {ref_pos!r}")
        self.stereo = build_stereo_w(stereo_w)
        self.ref_pos = str(ref_pos)
        self.ref_gap = int(ref_gap)

    def segments(self, text_len: int, frames: int, channels: int, ref_frames: int = 0) -> list[Segment]:
        return t2a_ref_segments(
            text_len, frames, ref_frames, self.stereo.values(channels), ref_pos=self.ref_pos, ref_gap=self.ref_gap
        )

    def pack(
        self,
        text_lens: Sequence[int],
        frames: Sequence[int],
        channels: int | Sequence[int],
        ref_frames: Sequence[int] | None = None,
    ) -> PackedSequence:
        if isinstance(channels, int):
            channels = [channels] * len(frames)
        refs = [0] * len(frames) if ref_frames is None else [int(r) for r in ref_frames]
        return pack(
            [self.segments(int(l), int(f), int(c), int(r)) for l, f, c, r in zip(text_lens, frames, channels, refs)]
        )


def build_layout(cfg: Mapping) -> Layout:
    """From the ``layout`` section: ``kind`` (default t2a) plus the class arguments."""
    cfg = dict(cfg)
    kind = str(cfg.pop("kind", "t2a"))
    if kind not in _LAYOUTS:
        raise KeyError(f"unknown layout {kind!r}; known: {sorted(_LAYOUTS)}")
    return _LAYOUTS[kind](**cfg)
