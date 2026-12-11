"""Rendering: exact-frame lossless segments -> assembled master -> Instagram-ready deliverables."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from . import color as colormod
from .config import Config
from .imaging import load_image
from .motion import crop_filter, kenburns_frames
from .timeline import Timeline, TimelineClip
from .util import ToolError, run

SEG_FMT = "yuv420p10le"
TRANSITION_FRAMES_30 = {"whip": 6, "zoom": 8, "flash": 4, "crossfade": 12}
XFADE = {"whip": "smoothleft", "zoom": "zoomin", "flash": "fadewhite", "crossfade": "fade"}


def transition_frames(kind: str, fps: int) -> int:
    if kind == "cut":
        return 0
    n = round(TRANSITION_FRAMES_30[kind] * fps / 30)
    return max(2, n + (n % 2))


@dataclass
class Segment:
    clip: TimelineClip
    pre: int  # handle frames before the nominal start (half of the incoming transition)
    post: int  # handle frames after the nominal end (half of the outgoing transition)
    path: Path

    @property
    def frames(self) -> int:
        return self.clip.frames + self.pre + self.post


@dataclass
class RenderResult:
    reel: Path | None
    nomusic: Path
    cover: Path
    master: Path
    text_boxes: list[dict] = field(default_factory=list)
    encoder: str = "libx264"


def plan_segments(tl: Timeline, work: Path) -> list[Segment]:
    segs = []
    clips = tl.clips
    for k, c in enumerate(clips):
        pre = c.transition_frames // 2 if k > 0 and c.transition_in != "cut" else 0
        nxt = clips[k + 1] if k + 1 < len(clips) else None
        post = nxt.transition_frames // 2 if nxt is not None and nxt.transition_in != "cut" else 0
        segs.append(Segment(clip=c, pre=pre, post=post, path=work / f"seg_{k:03d}.nut"))
    return segs


def _seg_out_args(frames: int) -> list[str]:
    return ["-frames:v", str(frames), "-c:v", "ffv1", "-level", "3", "-g", "1", "-pix_fmt", SEG_FMT,
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]


def render_video_segment(seg: Segment, tl: Timeline, cfg: Config) -> None:
    c, fps = seg.clip, tl.fps
    asset = {"path": c.source, "hdr": c.color.kind if c.color.kind in ("hlg", "pq") else "sdr",
             "log_profile": c.color.kind if c.color.kind.startswith("apple_log") else None}
    it = colormod.InputTransform(kind=c.color.kind, lut=Path(c.color.lut) if c.color.lut else None)
    if it.kind.startswith("apple_log") and it.lut is None:
        it = colormod.input_transform(asset, cfg.color, cfg.cache_dir)
    chain = colormod.transform_chain(it, cfg.color, out_fmt=SEG_FMT)
    start = c.source_in_s - seg.pre / fps * c.speed
    lead_pad = 0
    if start < 0:
        lead_pad = round(-start / c.speed * fps)
        start = 0.0
    src_dur = seg.frames / fps * c.speed + 1.0
    path = [[t + seg.pre / fps, x] for t, x in c.crop_x] or [[0.0, 0.5]]
    vf = [*chain, f"setpts=(PTS-STARTPTS)/{c.speed:.6f}", f"fps={fps}",
          crop_filter(c.source_width or tl.width, c.source_height or tl.height, tl.width, tl.height, path),
          f"scale={tl.width}:{tl.height}:flags=lanczos", "setsar=1", f"format={SEG_FMT}",
          colormod.BT709_PARAMS, "tpad=stop_mode=clone:stop_duration=3"]
    if lead_pad:
        vf.append(f"tpad=start_mode=clone:start={lead_pad}")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", *colormod.hw_args(cfg.color, it), "-ss", f"{start:.6f}",
           "-t", f"{src_dur:.6f}", "-i", c.source, "-map", "0:v:0", "-an", "-vf", ",".join(vf),
           *_seg_out_args(seg.frames), seg.path]
    run(cmd)


def render_photo_segment(seg: Segment, tl: Timeline, cfg: Config) -> None:
    c, fps = seg.clip, tl.fps
    img = load_image(Path(c.source), max_side=max(tl.width, tl.height) * 3)
    subject = c.crop_x[0][1] if c.crop_x else 0.5
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
           f"{tl.width}x{tl.height}", "-r", str(fps), "-i", "-", "-vf",
           f"scale=out_color_matrix=bt709:out_range=tv,format={SEG_FMT},{colormod.BT709_PARAMS}",
           *_seg_out_args(seg.frames), str(seg.path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in kenburns_frames(img, tl.width, tl.height, c.motion, subject, seg.frames):
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        err = proc.stderr.read()
        if proc.wait() != 0:
            raise ToolError(f"photo segment failed: {err.decode(errors='replace')[-1500:]}")
    finally:
        if proc.poll() is None:
            proc.kill()


def count_frames(path: Path) -> int:
    res = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
               "stream=nb_read_frames", "-of", "csv=p=0", path])
    return int(res.stdout.decode().strip().split(",")[0])


def assemble(segs: list[Segment], tl: Timeline, overlays: list[tuple[Path, int, int, bool]], out: Path) -> None:
    """Concat/xfade segments, then composite text overlays (png, first_frame, last_frame, fade)."""
    fps = tl.fps
    inputs: list[str] = []
    for s in segs:
        inputs += ["-i", str(s.path)]
    for png, _, _, _ in overlays:
        inputs += ["-loop", "1", "-framerate", str(fps), "-i", str(png)]
    parts = []
    for k in range(len(segs)):
        parts.append(f"[{k}:v]setpts=PTS-STARTPTS,settb=1/{fps},fps={fps}[s{k}]")
    # group runs of hard cuts into concat blocks; join blocks with xfade at accent transitions
    blocks: list[list[int]] = [[0]]
    for k in range(1, len(segs)):
        if segs[k].clip.transition_in == "cut":
            blocks[-1].append(k)
        else:
            blocks.append([k])
    acc_label, acc_frames = None, 0
    for b, ks in enumerate(blocks):
        if len(ks) == 1:
            label = f"s{ks[0]}"
        else:
            label = f"b{b}"
            parts.append("".join(f"[s{k}]" for k in ks) + f"concat=n={len(ks)}:v=1:a=0,settb=1/{fps}[{label}]")
        frames = sum(segs[k].frames for k in ks)
        if acc_label is None:
            acc_label, acc_frames = label, frames
            continue
        c = segs[ks[0]].clip
        d = c.transition_frames
        offset = (acc_frames - d) / fps
        nxt = f"x{b}"
        parts.append(f"[{acc_label}][{label}]xfade=transition={XFADE[c.transition_in]}:duration={d / fps:.6f}:"
                     f"offset={offset:.6f},settb=1/{fps}[{nxt}]")
        acc_label, acc_frames = nxt, acc_frames + frames - d
    cur = acc_label
    for i, (_, first, last, fade) in enumerate(overlays):
        idx = len(segs) + i
        ov = f"o{i}"
        f = f"[{idx}:v]format=rgba"
        if fade:
            t0, t1 = first / fps, (last + 1) / fps
            f += f",fade=t=in:st={t0:.4f}:d=0.15:alpha=1,fade=t=out:st={max(t0, t1 - 0.2):.4f}:d=0.2:alpha=1"
        parts.append(f + f"[{ov}]")
        parts.append(f"[{cur}][{ov}]overlay=0:0:enable='between(n,{first},{last})':eof_action=pass:format=auto[v{i}]")
        cur = f"v{i}"
    parts.append(f"[{cur}]format={SEG_FMT},{colormod.BT709_PARAMS}[vout]")
    graph = ";".join(parts)
    out.with_suffix(".filtergraph.txt").write_text(graph)
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", *inputs, "-filter_complex", graph,
         "-map", "[vout]", *_seg_out_args(tl.total_frames), str(out)])


def prepare_music(tl: Timeline, cfg: Config, out: Path) -> dict:
    """Trim, fade and two-pass loudness-normalise the music window to exactly the reel duration."""
    m = tl.music
    dur = tl.total_frames / tl.fps
    rc = cfg.reel
    fades = (f"afade=t=in:st=0:d={rc.fade_in_s:.3f},"
             f"afade=t=out:st={max(0.0, dur - rc.fade_out_s):.3f}:d={rc.fade_out_s:.3f}")
    base = ["ffmpeg", "-nostdin", "-v", "info", "-y", "-ss", f"{m.start_s:.6f}", "-t", f"{dur + 0.5:.6f}", "-i", m.path]
    # 0.5 dB of extra true-peak headroom: AAC encoding adds inter-sample overs.
    target = f"I={rc.loudness_lufs}:TP={rc.true_peak_db - 0.5}:LRA=11"
    res = run([*base, "-af", f"apad,atrim=0:{dur:.6f},{fades},loudnorm={target}:print_format=json", "-f", "null", "-"])
    txt = res.stderr.decode(errors="replace")
    meas = json.loads(txt[txt.rfind("{"): txt.rfind("}") + 1])
    ln = (f"loudnorm={target}:measured_I={meas['input_i']}:measured_TP={meas['input_tp']}:"
          f"measured_LRA={meas['input_lra']}:measured_thresh={meas['input_thresh']}:offset={meas['target_offset']}:"
          "linear=true:print_format=summary")
    run([*base, "-af", f"apad,atrim=0:{dur:.6f},{fades},{ln},aresample=48000,atrim=0:{dur:.6f}",
         "-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le", str(out)])
    return meas


def encode(master: Path, audio: Path | None, out: Path, tl: Timeline, cfg: Config, encoder: str) -> None:
    rc = cfg.reel
    vargs: list[str]
    pre: list[str] = []
    if encoder == "vaapi":
        codec = "h264_vaapi" if rc.vaapi_codec == "h264" else "hevc_vaapi"
        pre = ["-vaapi_device", rc.vaapi_device]
        vargs = ["-vf", "format=nv12,hwupload", "-c:v", codec, "-rc_mode", "CQP", "-qp", "18",
                 "-g", str(2 * tl.fps)]
        if codec == "hevc_vaapi":
            vargs += ["-tag:v", "hvc1"]
    else:
        vargs = ["-c:v", "libx264", "-preset", rc.preset, "-crf", str(rc.crf), "-profile:v", "high",
                 "-pix_fmt", "yuv420p", "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
                 "-g", str(2 * tl.fps), "-bf", "2"]
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", *pre, "-i", str(master)]
    if audio:
        cmd += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0"]
    else:
        cmd += ["-map", "0:v:0"]
    cmd += [*vargs, "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-r", str(tl.fps), "-fps_mode", "cfr", "-frames:v", str(tl.total_frames)]
    if audio:
        cmd += ["-c:a", "aac", "-b:a", rc.audio_bitrate, "-ar", "48000"]
    cmd += ["-movflags", "+faststart", str(out)]
    run(cmd)


def make_cover(segs: list[Segment], tl: Timeline, hero_slot: int, title: str, cfg: Config, out: Path) -> list[dict]:
    from .text import TextItem, render_overlay

    seg = next((s for s in segs if s.clip.slot == hero_slot), segs[0])
    frame = seg.pre + seg.clip.frames // 2
    raw = out.with_suffix(".raw.png")
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(seg.path), "-vf", f"select=eq(n\\,{frame})",
         "-frames:v", "1", "-update", "1", str(raw)])
    img = Image.open(raw).convert("RGBA")
    raw.unlink(missing_ok=True)
    boxes = []
    if title:
        ov, bx = render_overlay(tl.width, tl.height, [TextItem(text=title, role="title", anchor="center")], cfg)
        img = Image.alpha_composite(img, ov)
        boxes = [b.__dict__ for b in bx]
    img.convert("RGB").save(out, quality=92)
    return boxes


def render_timeline(tl: Timeline, reel_dir: Path, cfg: Config, *, encoder: str | None = None,
                    keep_work: bool = False, hero_slot: int = 0) -> RenderResult:
    from .text import TextItem, render_overlay

    encoder = encoder or cfg.reel.encoder
    work = reel_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    segs = plan_segments(tl, work)

    def one(seg: Segment):
        if seg.clip.kind == "video":
            render_video_segment(seg, tl, cfg)
        else:
            render_photo_segment(seg, tl, cfg)
        return seg

    with ThreadPoolExecutor(max_workers=max(1, cfg.reel.render_workers)) as ex:
        list(ex.map(one, segs))
    for s in segs:
        n = count_frames(s.path)
        if n != s.frames:
            raise ToolError(f"segment {s.path.name}: {n} frames rendered, expected {s.frames}")

    # text overlays (hook on the first ~1.5 s, place labels on their slots)
    overlays: list[tuple[Path, int, int, bool]] = []
    boxes: list[dict] = []
    if tl.hook_text:
        hook_frames = max(tl.clips[0].frames, round(1.5 * tl.fps))
        hook_frames = min(hook_frames, round(2.5 * tl.fps), tl.total_frames)
        im, bx = render_overlay(tl.width, tl.height, [TextItem(text=tl.hook_text, role="hook", anchor="upper")], cfg)
        p = work / "ov_hook.png"
        im.save(p)
        overlays.append((p, 0, hook_frames - 1, False))
        boxes += [{**b.__dict__, "first": 0, "last": hook_frames - 1} for b in bx]
    for c in tl.clips:
        if c.label and c.slot > 0:
            im, bx = render_overlay(tl.width, tl.height, [TextItem(text=c.label, role="label", anchor="lower")], cfg)
            p = work / f"ov_label_{c.slot:03d}.png"
            im.save(p)
            last = c.start_frame + min(c.frames, round(1.6 * tl.fps)) - 1
            overlays.append((p, c.start_frame, last, True))
            boxes += [{**b.__dict__, "first": c.start_frame, "last": last} for b in bx]

    master = work / "master.nut"
    assemble(segs, tl, overlays, master)
    n = count_frames(master)
    if n != tl.total_frames:
        raise ToolError(f"master has {n} frames, expected {tl.total_frames}")

    nomusic = reel_dir / "reel_nomusic.mp4"
    reel = None
    if tl.music:
        audio = work / "music.wav"
        meas = prepare_music(tl, cfg, audio)
        (reel_dir / "loudness.json").write_text(json.dumps(meas, indent=1))
        reel = reel_dir / "reel.mp4"
        encode(master, audio, reel, tl, cfg, encoder)
        run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(reel), "-map", "0:v:0", "-c", "copy",
             "-movflags", "+faststart", str(nomusic)])
    else:
        encode(master, None, nomusic, tl, cfg, encoder)
    cover = reel_dir / "cover.jpg"
    boxes += [{**b, "first": -1, "last": -1, "cover": True}
              for b in make_cover(segs, tl, hero_slot, tl.hook_text or tl.title, cfg, cover)]
    if not keep_work:
        shutil.rmtree(work, ignore_errors=True)
    return RenderResult(reel=reel, nomusic=nomusic, cover=cover, master=master, text_boxes=boxes, encoder=encoder)


def ffmpeg_version() -> str:
    out = run(["ffmpeg", "-version"]).stdout.decode()
    m = re.search(r"ffmpeg version (\S+)", out)
    return m.group(1) if m else "unknown"
