def _read_version():
  """Single source of truth for ``__version__``.

  Prefers the ``version`` file sitting next to this script (the canonical
  source-of-truth for source-tree runs and PyInstaller binaries that bundle
  it via the spec's ``datas``). Falls back to installed-package metadata
  only when the file isn't present — i.e. the pip-install-without-data path.

  Source-tree-first avoids a subtle drift: a stale ``*.egg-info`` directory
  left over from an old ``pip install -e .`` would otherwise shadow the
  current ``version`` file and report the old number.
  """
  try:
    import os as _os
    version_path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'version')
    with open(version_path) as _vf:
      return _vf.read().strip()
  except OSError:
    pass
  try:
    from importlib.metadata import version as _pkg_version, PackageNotFoundError
    try:
      return _pkg_version('describealaign')
    except PackageNotFoundError:
      pass
  except ImportError:
    pass
  return 'unknown'


__version__ = _read_version()
del _read_version

# combines videos with matching audio files (e.g. audio descriptions)
# input: video or folder of videos and an audio file or folder of audio files
# output: videos in a folder "videos_with_ad", with aligned segments of the audio replaced
# this script aligns the new audio to the video using the video's old audio

'''
Copyright (C) 2023  Julian Brown

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
'''

VIDEO_EXTENSIONS = set(['mp4', 'mkv', 'avi', 'mov', 'webm', 'm4v', 'flv', 'vob'])
AUDIO_EXTENSIONS = set(['mp3', 'm4a', 'opus', 'wav', 'aac', 'flac', 'ac3', 'mka'])
PLOT_ALIGNMENT_TO_FILE = True

TIMESTEPS_PER_SECOND = 10  # factors must be subset of (2, 3, 5, 7)
TIMESTEP_SIZE_SECONDS = 1. / TIMESTEPS_PER_SECOND
AUDIO_SAMPLE_RATE = 44100
DITHER_PERIOD_STEPS = 10
MAX_RATE_RATIO_DIFF_ALIGN = .1
MIN_DURATION_TO_REPLACE_SECONDS = 2
JUST_NOTICEABLE_DIFF_IN_FREQ_RATIO = .005
MIN_STRETCH_OFFSET = 30
# The pitch-preserving stretch correlates windows of this many samples and
# needs three of them. A shorter replaced segment (a millisecond connector the
# gap fill marked, Heartland S10E14) is interpolated instead; a pitch shift
# that brief is inaudible.
STRETCH_WINDOW_SAMPLES = 512
MIN_STRETCH_INPUT_SAMPLES = 3 * STRETCH_WINDOW_SAMPLES - 1
# Interleave window for the output muxes, in microseconds. The muxes used to
# pass max_interleave_delta=0, which tells libavformat to keep buffering until
# it holds a packet for EVERY output stream. A Blu-ray remux with a dozen sparse
# PGS subtitle tracks (some silent for minutes, some empty) then made ffmpeg
# buffer the whole 25 GB source in RAM: measured 5.2 GB after 95 s, and inside
# describarr's 7 GiB container the kernel killed ffmpeg on every PAL-rate remux
# (Snow White and the Huntsman, The Hangover, Horrible Bosses 2, 2026-09-15).
# 30 s bounds the buffer to a few hundred MB at Blu-ray bitrates while still
# absorbing the late subtitle packets the old setting was guarding against.
MUX_MAX_INTERLEAVE_DELTA_US = 30_000_000
# Pass 2 of align() re-scores every candidate line sample-by-sample with a
# weak per-sample match quality and pays a flat penalty to jump between lines.
# When the two inputs are different cuts of the same film, a line the pass-1
# hash matcher confirmed over tens of seconds can lose to "stay on the old
# line, then skip" — the skip costs the same whether it drops 0.1 s or 30 s
# of narration, while a wrong line keeps collecting small positive scores
# through non-distinctive content. Every pass-2 sample that pass 1 actually
# matched (a point of the fitted line cluster) earns this bonus, so a line
# backed by N confirmed matches is worth N * bonus to the path and cannot be
# skipped cheaply. Chosen so ~100 confirmed matches (~35 s of matched
# content) outweigh one line jump. Verified on Scary Movie 3 (unrated video
# vs theatrical TTS description): misplaced narration 19.5 s -> 0, dropped
# description 33 s -> 2.8 s; single-cut alignments are unaffected because a
# constant added along the only line changes no decision.
CONFIRMED_MATCH_BONUS = 10.0

# Crossfade applied at the boundary between an AD-replaced span and an
# original-audio span (segments skipped because their slope/duration falls
# outside the replace thresholds). Without this, broadcast-source AD vs
# streaming-source video produces audible "AD voice → raw episode audio →
# AD voice" pop transitions at every commercial-break seam.
SEAM_CROSSFADE_SECONDS = 0.2
# How far back from a replaced→non-replaced boundary to scan the AD audio
# for a natural silence point so the crossfade lands between words, not
# mid-word.
SEAM_LOOKBACK_SECONDS = 2.0
# Hard cap on how far the silence search can move the seam earlier — even
# if a quieter window exists further back, advancing the seam by more than
# this much risks losing meaningful narration. Tuned so brief AD pauses
# (typical word/phrase boundaries) still register, but full sentences of
# active narration cannot be silenced.
MAX_SEAM_ADVANCE_SECONDS = 0.5
# Window length used for silence detection. 100 ms RMS gates out individual
# voiced consonants and 11–20 ms transients, so the detector responds to
# real pauses between words/phrases rather than glottal stops or brief
# inter-syllable dips.
SEAM_SILENCE_WINDOW_SECONDS = 0.1
# Hop between successive silence-detect windows (50% overlap of the 100 ms
# integration window).
SEAM_SILENCE_HOP_SECONDS = 0.05
# Absolute RMS-amplitude threshold (in raw int16 units) below which a
# 100 ms window is considered silent. ~ -40 dBFS for normalized audio,
# loose enough to catch room tone with a quiet narrator breath but tight
# enough that ordinary speech (which sits well above this) never matches.
# AD producers' silences typically read at -50 dBFS or below.
SEAM_SILENCE_RMS_THRESHOLD = 327.0
# A candidate window must also be at least this many dB below the lookback
# region's median RMS — guards against false positives in quiet but
# continuously narrated regions where every window registers below the
# absolute threshold.
SEAM_SILENCE_REL_DB = 12.0


class AlignmentMismatchError(RuntimeError):
  """
  Raised when describealaign cannot align the inputs. Carries a structured
  diagnostic so consumers (describarr, the GUI, tests) can show users a
  reason instead of "Alignment failed, are the input files mismatched?".
  """
  def __init__(self, message, diagnostic):
    super().__init__(message)
    self.diagnostic = diagnostic


def diagnose_alignment_failure(video_energy, audio_desc_energy):
  """
  Inspect energy envelopes at a failure point and try to identify a likely
  cause. Returns a dict ready to print/log:

    {"summary": str, "duration_ratio": float, "energy_ratio": float,
     "video_quiet_fraction": float, "audio_quiet_fraction": float}

  Heuristics here are intentionally conservative — false-positive
  classifications would mislead the user. When nothing matches a known
  pattern, ``summary`` is a generic "could not classify" line and the
  caller can fall back to the raw numbers.
  """
  # Energies are produced by `get_energy()`: 105-decimation followed by
  # `[::decimation2]` with decimation2=2, so length ≈ duration_seconds * 210
  # (AUDIO_SAMPLE_RATE / 105 / 2 = 44100 / 105 / 2 = 210). Using 420 here
  # silently halved every duration reported in the diagnostic line.
  v_dur = len(video_energy) / 210.0
  a_dur = len(audio_desc_energy) / 210.0
  ratio = a_dur / v_dur if v_dur > 0 else 0.0

  # "quiet" mask matches the not_quiet threshold the algorithm itself uses.
  QUIET = 0.5
  v_quiet = float(np.mean(video_energy <= QUIET)) if len(video_energy) else 0.0
  a_quiet = float(np.mean(audio_desc_energy <= QUIET)) if len(audio_desc_energy) else 0.0

  v_mean = float(np.mean(video_energy)) if len(video_energy) else 0.0
  a_mean = float(np.mean(audio_desc_energy)) if len(audio_desc_energy) else 0.0
  energy_ratio = (a_mean / v_mean) if v_mean > 0 else 0.0

  if ratio < 0.5:
    summary = (f"AD audio is {ratio:.2f}× the video duration "
               f"({a_dur/60:.1f} min vs {v_dur/60:.1f} min) — likely wrong "
               f"episode, truncated AD, or a multi-episode video paired "
               f"with a single-episode AD.")
  elif ratio > 2.0:
    summary = (f"AD audio is {ratio:.2f}× the video duration "
               f"({a_dur/60:.1f} min vs {v_dur/60:.1f} min) — likely a "
               f"full-season AD against a single episode video.")
  elif a_quiet > 0.9:
    summary = (f"AD audio is {a_quiet*100:.0f}% silence — likely an empty "
               f"or corrupted AD file.")
  elif v_quiet > 0.9:
    summary = (f"Video audio is {v_quiet*100:.0f}% silence — the source "
               f"video may have its primary audio track missing or muted.")
  elif energy_ratio < 0.05:
    summary = (f"AD audio is {energy_ratio:.3f}× the video energy — much "
               f"quieter than expected; verify this is a real AD recording, "
               f"not a music-only or commentary track.")
  elif energy_ratio > 20.0:
    summary = (f"AD audio is {energy_ratio:.1f}× the video energy — much "
               f"louder than expected; possible normalization/clipping issue.")
  elif 0.95 <= ratio <= 1.05 and 0.2 <= a_quiet <= 0.7:
    summary = ("Durations and energy levels look reasonable — the AD and "
               "video may simply not be matching content.")
  else:
    summary = "No obvious cause from energy analysis."

  return {
    "summary": summary,
    "duration_ratio": ratio,
    "video_duration_minutes": v_dur / 60.0,
    "audio_duration_minutes": a_dur / 60.0,
    "energy_ratio": energy_ratio,
    "video_quiet_fraction": v_quiet,
    "audio_quiet_fraction": a_quiet,
  }


def is_passthrough_alignment(audio_desc_times, video_times, median_slope,
                             slope_tolerance=0.001):
  """
  Return True if the alignment is a near-identity map: median slope ~1.0
  and every per-segment slope ~1.0. In that case the AD already aligns
  with video to within rounding noise — no stretch needed, the original
  AD file can be muxed bit-perfect with at most a constant ``itsoffset``.

  Defaults to a 0.1% tolerance: tight enough that any real PAL/NTSC drift
  (4.27%) or commercial-break-seam slope (>10%) disqualifies, but loose
  enough that ordinary sample-level rounding noise doesn't.
  """
  if abs(median_slope - 1.0) > slope_tolerance:
    return False
  for i in range(len(video_times) - 1):
    v_diff = video_times[i + 1] - video_times[i]
    a_diff = audio_desc_times[i + 1] - audio_desc_times[i]
    if v_diff <= 0 or a_diff <= 0:
      continue
    if abs((a_diff / v_diff) - 1.0) > slope_tolerance:
      return False
  return True


# Passthrough copies the recording in whole at one offset, so the description
# track starts and stops where the recording does. A recording that starts late
# or stops early leaves the track short of the video's own sound, and a player
# ends the file when the track it is playing ends (Captain Underpants, checked
# 2026-11-11: 37 of 39 episodes' description tracks stopped 53 s early, and an
# episode never moved on to the next). The render path fills those ends from
# the video's own sound instead. This much is allowed at each end.
PASSTHROUGH_MAX_END_GAP_SECONDS = 1.0
# How far the copied stream's stored timing may differ from the sound the
# alignment read: a copy that plays this much off puts the narration this much
# off the picture for the whole file. Measured on real recordings 2026-11-25
# (AudioVault and LivingAudio MP3s, iPlayer M4As): a lead of at most 25 ms
# (one MP3 frame of encoder delay), a span at most 57 ms from the decoded
# length, and no jump between packets.
PASSTHROUGH_MAX_TIMING_SKEW_SECONDS = 0.1
# A whole recording's packets read in seconds on a local disk; this only stops
# a read that has hung.
COPIED_SPAN_READ_TIMEOUT_SECONDS = 600


def _passthrough_end_gaps(audio_desc_times, video_times, copy_lead, copy_span, video_audio_seconds):
  """
  How far a passthrough description track would start after, and stop
  before, the video's own sound, in seconds; negative where it overhangs.

  Passthrough places the recording's file at video_times[0] -
  audio_desc_times[0] (write_passthrough_media_to_disk delays whichever input
  starts first), and the copied stream plays *copy_lead* after its file's
  start for *copy_span* (see _copied_stream_span). So the gap at the start is
  that offset plus the lead, and the gap at the end is what is left of the
  video's sound after the offset, the lead and the span.
  """
  offset = video_times[0] - audio_desc_times[0]
  start_gap = offset + copy_lead
  end_gap = video_audio_seconds - offset - copy_lead - copy_span
  return start_gap, end_gap


def _copied_stream_span(audio_desc_file, audio_stream=0):
  """
  (lead, span, drift) of the recording's first audio stream, the one
  passthrough copies, read from its packets on its file's own timeline: how
  long after the file's start its first packet plays, how long from there to
  the end of its last packet, and the furthest its stored timing strays from
  running on packet by packet (a single step between one packet's end and the
  next one's start, or many small ones added up), in seconds. None when they
  cannot be read.

  ffmpeg moves each input to start at 0 before muxing, so a stream that
  starts later than its file keeps that delay in the output. Packets are
  read as a stream of lines and only the earliest start and latest end
  kept, so a long recording costs no memory.

  *audio_stream* reads another of the file's audio streams the same way
  (``_decode_container_track`` checks a video's own track with it).
  """
  try:
    probe = ffmpeg.probe(audio_desc_file, cmd=get_ffprobe())
    file_start = float(probe['format'].get('start_time') or 0.0)
  except (ffmpeg.Error, ValueError, KeyError, TypeError, OSError):
    return None
  command = [get_ffprobe(), '-v', 'error', '-select_streams', f'a:{audio_stream}',
             '-show_entries', 'packet=pts_time,duration_time', '-of', 'csv=p=0', audio_desc_file]
  try:
    reader = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
  except OSError:
    return None
  # A read that hangs (a stalled network share) is stopped rather than holding up the run.
  watchdog = threading.Timer(COPIED_SPAN_READ_TIMEOUT_SECONDS, reader.kill)
  watchdog.start()
  try:
    return _read_copied_span(reader, file_start)
  finally:
    watchdog.cancel()
    if reader.poll() is None:
      reader.kill()
      reader.wait()


def _read_copied_span(reader, file_start):
  """_copied_stream_span's reading of ffprobe's packet lines from *reader*."""
  first_start = None
  last_end = None
  expected_next = None
  # How far the stored timing has moved from running on packet by packet, in
  # total so far, and the furthest it has been: sixty 20 ms gaps that sixty
  # 20 ms overlaps later undo leave the ends right and the middle 1.2 s off.
  accumulated = 0.0
  drift = 0.0
  # Each line is "pts_time,duration_time"; ffprobe prints them in that order.
  for line in reader.stdout:
    fields = line.strip().split(',')
    try:
      start = float(fields[0])
    except (ValueError, IndexError):
      continue
    try:
      length = float(fields[1])
    except (ValueError, IndexError):
      length = 0.0
    if not (np.isfinite(start) and np.isfinite(length)):
      continue
    if expected_next is not None:
      step = start - expected_next
      accumulated += step
      drift = max(drift, abs(step), abs(accumulated))
    expected_next = start + length
    first_start = start if first_start is None else min(first_start, start)
    last_end = start + length if last_end is None else max(last_end, start + length)
  if reader.wait() != 0 or first_start is None:
    return None
  return first_start - file_start, last_end - first_start, drift


def _copy_matches_decode(copied_span, recording_seconds):
  """
  Whether passthrough's copy of the recording would play the way it was
  aligned. The alignment reads the recording's samples from its first one,
  ignoring the stored timestamps (damaged ones in broadcast-rip MP3s are why);
  the copy keeps them. So the copied stream must start with its file (one
  stored with a delay, like an .mka whose first track begins 5 s in, comes
  out that late) and its stored span must match its decoded length
  (timestamps that stall or stretch move the copy against the alignment), and
  its stored timing must never stray from running on packet by packet (a
  jump, or small slips adding up, even ones undone later, puts everything in
  between off), each within PASSTHROUGH_MAX_TIMING_SKEW_SECONDS. A span that
  could not be read (*copied_span* None) does not match.
  """
  if copied_span is None:
    return False
  lead, span, drift = copied_span
  return (abs(lead) <= PASSTHROUGH_MAX_TIMING_SKEW_SECONDS
          and abs(span - recording_seconds) <= PASSTHROUGH_MAX_TIMING_SKEW_SECONDS
          and drift <= PASSTHROUGH_MAX_TIMING_SKEW_SECONDS)


def _passthrough_decision(audio_desc_times, video_times, median_slope, stretch_audio,
                          has_audio_extension, refinement=None, recording_seconds=None,
                          video_audio_seconds=None, copied_span=None):
  """
  Whether combine() muxes the recording untouched at one constant offset.

  Passthrough plays the whole recording at video_times[0] - audio_desc_times[0],
  whatever the map's shape, and is_passthrough_alignment() only checks each
  segment's slope, so on its own it would let a bent map (pass 3) or a map that
  drifts within that slope tolerance be rendered as a straight line. When pass 3
  ran, passthrough also needs nothing bent and the constant-offset map measured
  no worse than the map itself (refinement["passthrough_ok"], set by align()).
  With pass 3 off, or with nothing it could measure, the decision is 2.2.8's.
  Given both lengths (*recording_seconds*, the recording's decoded length,
  and *video_audio_seconds*, the video's own sound's), it also needs the
  copied stream (*copied_span*, from _copied_stream_span) to play the way it
  was aligned (_copy_matches_decode) and to reach both ends of the video's
  sound within PASSTHROUGH_MAX_END_GAP_SECONDS, measured from the copy's own
  bounds so the two allowances do not add up (_passthrough_end_gaps).
  """
  if not stretch_audio or has_audio_extension:
    return False
  if not is_passthrough_alignment(audio_desc_times, video_times, median_slope):
    return False
  if recording_seconds is not None and video_audio_seconds is not None:
    if not _copy_matches_decode(copied_span, recording_seconds):
      return False
    lead, span, _ = copied_span
    start_gap, end_gap = _passthrough_end_gaps(audio_desc_times, video_times, lead, span,
                                               video_audio_seconds)
    if start_gap > PASSTHROUGH_MAX_END_GAP_SECONDS or end_gap > PASSTHROUGH_MAX_END_GAP_SECONDS:
      return False
  if not refinement or not refinement.get("applied"):
    return True
  if refinement.get("bent", 0):
    return False
  if refinement.get("chains", 0) == 0:
    # pass 3 measured nothing (every replaced stretch under ~4 s): it has no
    # evidence either way, so the decision is 2.2.8's
    return True
  return refinement.get("passthrough_ok") is True


import time
import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import os
import glob
import itertools
from pathlib import Path
import sys
from typing import Optional
import numpy as np
import ffmpeg
import platformdirs
import static_ffmpeg
import scipy.signal
import scipy.optimize
import scipy.interpolate
import scipy.sparse
import configparser
import traceback
import multiprocessing
import platform
import natsort
from collections import defaultdict
from sortedcontainers import SortedList
import hashlib
import subprocess
import threading
import uuid

try:
  import wx
  gui_font = (11, wx.FONTFAMILY_SWISS, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL, False, "Arial")
except ImportError:
  wx = None

gui_update_interval_ms = 100
gui_background_color_dark = (28, 30, 35)
gui_background_color_light = (170, 182, 211)

IS_RUNNING_WINDOWS = platform.system() == 'Windows'
if IS_RUNNING_WINDOWS:
  default_output_dir = 'videos_with_ad'
  default_alignment_dir = 'alignment_plots'
else:
  default_output_dir = os.path.expanduser('~') + '/videos_with_ad'
  default_alignment_dir = os.path.expanduser('~') + '/alignment_plots'

def ensure_folders_exist(dirs):
  for folder in dirs:
    if not os.path.isdir(folder):
      print(f"Directory not found, creating it: {folder}")
      os.makedirs(folder)

def get_sorted_filenames(path, extensions, alt_extensions=set([])):
  # path could be three different things: a file, a directory, a list of files
  if type(path) is list:
    files = [os.path.abspath(file) for file in path]
    for file in files:
      if not os.path.isfile(file):
        raise RuntimeError(f"No file found at input path:\n  {file}")
  else:
    path = os.path.abspath(path)
    if os.path.isdir(path):
      files = glob.glob(glob.escape(path) + "/*")
      if len(files) == 0:
        raise RuntimeError(f"Empty input directory:\n  {path}")
    else:
      if not os.path.isfile(path):
        raise RuntimeError(f"No file or directory found at input path:\n  {path}")
      files = [path]
  files = [file for file in files if os.path.splitext(file)[1][1:] in extensions | alt_extensions]
  if len(files) == 0:
    error_msg = [f"No files with valid extensions found at input path:\n  {path}",
                 "Did you accidentally put the audio filepath before the video filepath?",
                 "The video path should be the first positional input, audio second.",
                 "Or maybe you need to add a new extension to this script's regex?",
                 f"valid extensions for this input are:\n  {extensions}"]
    raise RuntimeError("\n".join(error_msg))
  files = natsort.os_sorted(files)
  has_alt_extensions = [0 if os.path.splitext(file)[1][1:] in extensions else 1 for file in files]
  return files, has_alt_extensions

# ffmpeg command error handler
def run_ffmpeg_command(command, err_msg):
  try:
    return command.run(capture_stdout=True, capture_stderr=True, cmd=get_ffmpeg())
  except ffmpeg.Error as e:
    print("  ERROR: ffmpeg failed to " + err_msg)
    print("FFmpeg error:")
    print(e.stderr.decode('utf-8'))
    raise

def run_async_ffmpeg_command(command, media_arr, err_msg):
  # Stream int16 samples to ffmpeg's stdin in fixed-size chunks rather than
  # materializing the whole (channels * samples * 2) bytes object up front.
  # The old single-`communicate(media_arr.astype(int16).T.tobytes())` call
  # peaked at ~2x the waveform size in transient memory (int16 copy + bytes
  # buffer) on top of the still-resident float32 array — enough to OOM on
  # multi-hour content. Chunked write holds at most CHUNK_SAMPLES * 2 bytes
  # at a time.
  #
  # A background thread drains stderr concurrently so a long ffmpeg run
  # writing more than the pipe-buffer to stderr (rare with loglevel=error,
  # but possible on a sustained warning stream) cannot deadlock against
  # our stdin-write loop.
  import threading as _t
  chunk_samples = 1 << 20  # ≈24s of stereo @ 44.1 kHz; ~4 MB int16 per chunk
  stderr_chunks: list = []

  def _drain_stderr(proc):
    if proc.stderr is None:
      return
    try:
      while True:
        buf = proc.stderr.read(4096)
        if not buf:
          break
        stderr_chunks.append(buf)
    except (OSError, ValueError):
      pass

  try:
    ffmpeg_caller = command.run_async(pipe_stdin=True, pipe_stderr=True,
                                      quiet=False, cmd=get_ffmpeg())
    stderr_thread = _t.Thread(target=_drain_stderr, args=(ffmpeg_caller,), daemon=True)
    stderr_thread.start()
    media_arr_T = media_arr.T  # view (samples, channels); no copy
    try:
      for start in range(0, media_arr_T.shape[0], chunk_samples):
        raw = media_arr_T[start:start + chunk_samples]
        # Sanitise before the int16 cast: a NaN sample silently casts to
        # an undefined int16 (often the minimum, -32768) → loud digital
        # pop; a sample outside int16 range wraps. Non-finite values can
        # leak in from interpolation residue, optimisation noise, or any
        # divide-by-zero we missed. nan_to_num + clip is cheap and
        # eliminates the whole class of "one bad sample blows up the
        # output" failure modes the peak limiter (which itself can be
        # bypassed by a NaN peak) doesn't catch.
        safe = np.nan_to_num(raw, nan=0.0, posinf=32767.0, neginf=-32768.0)
        chunk = np.clip(safe, -32768.0, 32767.0).astype(np.int16)
        ffmpeg_caller.stdin.write(chunk.tobytes())
    except BrokenPipeError:
      # ffmpeg died early; wait() below surfaces the real return code.
      pass
    finally:
      try:
        ffmpeg_caller.stdin.close()
      except OSError:
        pass
      # Reap the child and join the stderr drain from the finally, not after
      # it: a non-BrokenPipe write failure (OSError, a numpy error in the
      # sanitise step, …) would otherwise propagate straight past wait() and
      # leave ffmpeg as an un-reaped zombie with the stderr thread still alive.
      returncode = ffmpeg_caller.wait()
      stderr_thread.join(timeout=5.0)
    err = b''.join(stderr_chunks)
    if returncode != 0:
      print("  ERROR: ffmpeg failed to " + err_msg)
      print("FFmpeg error:")
      if err:
        print(err.decode('utf-8', errors='replace'))
      raise ChildProcessError(f'FFmpeg returned {returncode}.')
  except ffmpeg.Error as e:
    print("  ERROR: ffmpeg failed to " + err_msg)
    print("FFmpeg error:")
    print(e.stderr.decode('utf-8'))
    raise

def get_ffmpeg_version():
  ffmpeg_command = ffmpeg.input('').output('', version='')
  stdout, _ = run_ffmpeg_command(ffmpeg_command, "get version information")
  # strip out leading letter n indicating nightly build (e.g. static_ffmpeg's linux build)
  version_string = stdout.decode('utf-8', errors='replace').split('version ')[1].lstrip('n')
  version_major = float(version_string[:2])
  return version_major

# Default parsed-audio cache directory. Override via the
# DESCRIBEALAIGN_AUDIO_CACHE_DIR environment variable.
def _default_audio_cache_dir():
  custom = os.environ.get('DESCRIBEALAIGN_AUDIO_CACHE_DIR')
  if custom:
    return custom
  return str(platformdirs.user_cache_path(appname='describealaign', ensure_exists=False) / 'audio')

# Total cache size cap (bytes). When writing a new entry would exceed this,
# the oldest-by-mtime entries are evicted until the new write fits.
# Overridable because a movie-scale entry is ~2.4 GB: under the 4 GB default
# two movies can't coexist, so a stretch-path re-parse (meant to be a cache
# hit) evicts and re-decodes. Long-movie deployments should set the env to
# ~3x their largest entry.
AUDIO_CACHE_SIZE_BYTES = int(os.environ.get('DESCRIBEALAIGN_AUDIO_CACHE_BYTES',
                                            4 * 1024 * 1024 * 1024))


def _audio_cache_key(media_file, num_channels, honor_pts=True, audio_stream=0):
  """Cache key combining (canonical path, mtime, size, sample-rate, channels).

  mtime+size catches every edit short of a file being rewritten with the
  exact same length and timestamp — won't happen in any real workflow.

  The two decode modes (see ``_stream_decode_to_npy``) produce different
  sample streams for timestamp-damaged files, so each gets a key of its own.
  The default mode's key changed in 2.3.2: an entry made before then may hold
  a decode that runs far longer than its file (see
  ``_decode_container_track``), so those entries are never handed back. They
  age out of the cache like any other.

  A track other than the first (``audio_stream``) is different audio from the
  same file, so it gets a key of its own; the first's key names no track.
  Without this a file decoded once for its first track would hand that track
  back when another is asked for."""
  abs_path = os.path.abspath(media_file)
  try:
    st = os.stat(abs_path)
  except OSError:
    return None
  fingerprint = f"{abs_path}|{st.st_size}|{st.st_mtime_ns}|{AUDIO_SAMPLE_RATE}|{num_channels}"
  fingerprint += "|guarded" if honor_pts else "|seq"
  if audio_stream:
    fingerprint += f"|a{audio_stream}"
  return hashlib.sha256(fingerprint.encode('utf-8')).hexdigest()[:32]


def _evict_until_fits(cache_dir, incoming_size_bytes):
  """Evict oldest entries until the cache (post-add) fits under the cap."""
  if not os.path.isdir(cache_dir):
    return
  entries = []
  for name in os.listdir(cache_dir):
    if not name.endswith('.npy'):
      continue
    path = os.path.join(cache_dir, name)
    try:
      st = os.stat(path)
    except OSError:
      continue
    entries.append((st.st_mtime, st.st_size, path))
  total = sum(sz for _, sz, _ in entries)
  if total + incoming_size_bytes <= AUDIO_CACHE_SIZE_BYTES:
    return
  entries.sort()  # oldest first
  for _, sz, path in entries:
    if total + incoming_size_bytes <= AUDIO_CACHE_SIZE_BYTES:
      break
    try:
      os.remove(path)
      total -= sz
    except OSError:
      pass


# Streamed-decode chunk sizes. The read chunk is deliberately modest: peak
# resident memory during a decode is ~3x this (raw bytes + the int16 view's
# float32 conversion during the transpose pass), regardless of file length.
_DECODE_READ_BYTES = 8 * 1024 * 1024
_DECODE_COPY_FRAMES = 4 * 1024 * 1024


def _stream_decode_to_npy(media_file, num_channels, npy_path, honor_pts=True, audio_stream=0,
                          anchor_start=True):
  """Decode the first audio track of *media_file* to a ``(channels, samples)``
  C-order float32 ``.npy`` at *npy_path*, never holding the track in memory.

  ffmpeg's s16le output is streamed to an interleaved int16 scratch file in
  frame-aligned chunks (a carry buffer preserves any partial frame across
  short reads), then transposed+converted into the .npy in bounded pieces.
  The .npy layout matches what ``np.save`` historically wrote for these
  arrays, so pre-existing cache entries stay readable.

  ``honor_pts=True`` conforms the output to the stream's timestamps
  (``aresample=async=1`` silence-fills PTS gaps, ``first_pts=0`` anchors the
  start) — required for a container's audio track, which must stay on the
  video timeline. ``honor_pts=False`` decodes frames sequentially and
  ignores timestamps entirely: the right mode for a standalone AD file,
  whose PTS carry no meaning for alignment and, when damaged, make async
  gap-filling inflate the decode with minutes of fabricated silence.

  ``anchor_start=False`` (with ``honor_pts=True``) drops ``first_pts=0``:
  gaps are still filled, but a track that starts after its file is no longer
  padded up to its start, and neither is a gap that falls exactly where the
  track changes format. It is what ``_decode_container_track`` falls back on
  for a track that changes format partway through.

  Returns the per-channel sample count. Raises RuntimeError on ffmpeg
  failure, a trailing partial frame, or an empty decode.
  """
  bytes_per_frame = 2 * num_channels
  output_kwargs = dict(format='s16le', acodec='pcm_s16le', map=f'0:a:{audio_stream}',
                       ac=num_channels, ar=AUDIO_SAMPLE_RATE, loglevel='error')
  if honor_pts:
    output_kwargs['af'] = 'aresample=async=1:first_pts=0' if anchor_start else 'aresample=async=1'
  ffmpeg_command = ffmpeg.input(media_file).output('-', **output_kwargs)
  args = ffmpeg_command.compile(cmd=get_ffmpeg())
  proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

  # stderr is drained concurrently so a chatty ffmpeg can never fill the pipe
  # and deadlock against our stdout reads.
  stderr_chunks = []
  def _drain_stderr():
    while True:
      block = proc.stderr.read(65536)
      if not block:
        return
      stderr_chunks.append(block)
  drainer = threading.Thread(target=_drain_stderr, daemon=True)
  drainer.start()

  raw_path = npy_path + '.raw'
  tmp_npy = npy_path + '.part'
  n_frames = 0
  carry = b''
  try:
    with open(raw_path, 'wb') as raw:
      while True:
        block = proc.stdout.read(_DECODE_READ_BYTES)
        if not block:
          break
        if carry:
          block = carry + block
          carry = b''
        usable = len(block) - (len(block) % bytes_per_frame)
        if usable != len(block):
          carry = block[usable:]
          block = block[:usable]
        if block:
          raw.write(block)
          n_frames += len(block) // bytes_per_frame
    proc.stdout.close()
    returncode = proc.wait()
    drainer.join(timeout=30)
    if returncode != 0:
      stderr_text = b''.join(stderr_chunks).decode('utf-8', errors='replace')
      print("  ERROR: ffmpeg failed to parse audio from input file: " + media_file)
      print("FFmpeg error:")
      print(stderr_text)
      raise RuntimeError(f"ffmpeg exited {returncode} decoding {media_file}")
    if carry:
      raise RuntimeError(
          f"ffmpeg emitted a trailing partial PCM frame ({len(carry)} bytes) for {media_file}")
    if n_frames == 0:
      raise RuntimeError(f"ffmpeg produced no audio samples for {media_file}")

    # Transpose interleaved (frames, channels) int16 into the (channels,
    # frames) float32 .npy, in bounded slices.
    raw_map = np.memmap(raw_path, dtype=np.int16, mode='r', shape=(n_frames, num_channels))
    out_map = np.lib.format.open_memmap(tmp_npy, mode='w+', dtype=np.float32,
                                        shape=(num_channels, n_frames))
    for start in range(0, n_frames, _DECODE_COPY_FRAMES):
      stop = min(start + _DECODE_COPY_FRAMES, n_frames)
      out_map[:, start:stop] = raw_map[start:stop, :].T.astype(np.float32)
    out_map.flush()
    del out_map, raw_map
    os.replace(tmp_npy, npy_path)
  finally:
    if proc.poll() is None:
      proc.kill()
      proc.wait()
    for leftover in (raw_path, tmp_npy):
      try:
        os.remove(leftover)
      except OSError:
        pass
  return n_frames


# A container track's decode ends where the track does, so it cannot run past
# its file by more than a packet or so (0.03 s on the files measured). Past
# this many seconds over, the decode is taken to be inflated.
_DECODE_OVERRUN_SECONDS = 1.0

# The piecewise decode does not pad a track up to a late start, so it only
# stands in for the first decode when the track starts this close to its file.
_PIECEWISE_MAX_LEAD_SECONDS = 0.05

# How close a decode must come to the length of its track's own packets to be
# taken as that track, whole and in place.
_PIECEWISE_MATCH_SECONDS = 0.1


def _probe_file_seconds(media_file):
  """How long *media_file* runs, in seconds as ffprobe reports it. None when
  that cannot be read. Never raises."""
  try:
    probe = ffmpeg.probe(media_file, cmd=get_ffprobe())
    seconds = float(probe['format']['duration'])
  except Exception:
    return None
  return seconds if np.isfinite(seconds) and seconds > 0 else None


def _decode_container_track(media_file, num_channels, npy_path, audio_stream=0):
  """Decode a container's audio track onto its video's timeline (the
  ``honor_pts=True`` decode of ``_stream_decode_to_npy``) and catch the case
  where that decode comes out longer than the file.

  ffmpeg rebuilds its filter graph when a track changes format partway
  through: a broadcast capture that goes from surround to stereo for a break,
  or an AC-3 stream whose downmix levels change (a damaged frame is enough).
  Each rebuild starts a new resampler, and ``first_pts=0`` makes that
  resampler pad silence from zero up to the moment of the change. The decode
  then runs longer than the file, with everything after each change pushed
  late, and an alignment made against it puts the description in the wrong
  place.

  So the decode's length is checked against the file's. One that runs past it
  is decoded again without ``first_pts``, which pads nothing at a rebuild.
  That decode still fills a hole in the timestamps, except one that falls
  exactly at a change of format, and it does not pad a track up to a late
  start. So it replaces the first decode only when the track starts with its
  file and the second decode comes to the length of the track's own packets
  (see ``_copied_stream_span``). In every other case the first decode stands,
  as it did before this check existed: the file's length or the packets
  cannot be read, the track starts late, or the second decode fails or is
  not the track's length. A first decode that is itself the length of the
  track's packets stands too (the file's stated length is what is off).
  Never raises on its own account: only the first decode's errors pass
  through.

  Returns the per-channel sample count of the decode left at *npy_path*.
  """
  n_frames = _stream_decode_to_npy(media_file, num_channels, npy_path, True, audio_stream)
  duration = _probe_file_seconds(media_file)
  decoded = n_frames / AUDIO_SAMPLE_RATE
  if duration is None or decoded <= duration + _DECODE_OVERRUN_SECONDS:
    return n_frames
  print(f"  decode of {os.path.basename(media_file)} ran {decoded:.1f}s, past the file's {duration:.1f}s "
        f"(ffmpeg pads silence in where a track changes format partway)")
  try:
    span = _copied_stream_span(media_file, audio_stream)
  except Exception:
    span = None
  if span is None:
    print("  its track's packets cannot be read, so the decode is kept as it is")
    return n_frames
  lead, track_seconds, _ = span
  if abs(decoded - (lead + track_seconds)) <= _PIECEWISE_MATCH_SECONDS:
    print(f"  its track's packets do run {lead + track_seconds:.1f}s, so the decode is kept as it is")
    return n_frames
  if abs(lead) > _PIECEWISE_MAX_LEAD_SECONDS:
    print("  its track does not start with the file, so the decode is kept as it is")
    return n_frames
  retry_path = npy_path + '.piecewise'
  try:
    try:
      retry_frames = _stream_decode_to_npy(media_file, num_channels, retry_path, True, audio_stream,
                                           anchor_start=False)
    except (RuntimeError, OSError) as exc:
      print(f"  decoding it again without that padding failed ({exc}); the first decode is kept")
      return n_frames
    retried = retry_frames / AUDIO_SAMPLE_RATE
    if abs(retried - track_seconds) > _PIECEWISE_MATCH_SECONDS:
      print(f"  decoded again without that padding it ran {retried:.1f}s for a track of "
            f"{track_seconds:.1f}s; the first decode is kept")
      return n_frames
    os.replace(retry_path, npy_path)
    print(f"  decoded again without that padding: {retried:.1f}s")
    return retry_frames
  finally:
    try:
      os.remove(retry_path)
    except OSError:
      pass


# Frames per slice for scratch copies and other bounded in-place passes over
# (channels, samples) arrays: 8M frames = 64 MB of dirty float32 stereo per
# slice, flushed as we go so dirty pages never pile up against a container
# memory cap.
_BOUNDED_PASS_FRAMES = 8 * 1024 * 1024

# WSOLA backpointer tables smaller than this stay anonymous (TV-episode
# segments — fast, no file churn); anything bigger is disk-backed.
_DP_TABLE_ANON_LIMIT_BYTES = 64 * 1024 * 1024


def _writable_scratch_copy(src_arr, scratch_dir, tag):
  """Copy *src_arr* ((channels, samples)) into a writable disk-backed memmap
  under *scratch_dir*, in bounded slices.

  The stretch path mutates audio in place (gain match, segment replacement,
  peak limit). Mutating a cache-backed mapping would permanently corrupt the
  decode cache, so mutations happen on these scratch copies instead. Returns
  ``(memmap, path)``; the caller owns the file's lifetime.
  """
  path = os.path.join(scratch_dir, f'.tmp.describealaign_{tag}_{uuid.uuid4().hex}.npy')
  out = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=src_arr.shape)
  total = src_arr.shape[1]
  for start in range(0, total, _BOUNDED_PASS_FRAMES):
    stop = min(start + _BOUNDED_PASS_FRAMES, total)
    out[:, start:stop] = src_arr[:, start:stop]
    out.flush()
  return out, path


# read audio from file with ffmpeg into a read-only disk-backed memmap
def parse_audio_from_file(media_file, num_channels=2, cache_dir=None, honor_pts=True, audio_stream=0):
  # retrieve one audio track (the first, unless audio_stream names another),
  # injecting silence/trimming to force timestamps to match up
  # for example, when the video starts before the audio this fills that starting gap with silence

  # The returned array is a READ-ONLY np.memmap: its pages live in the file
  # cache (reclaimable under memory pressure) instead of anonymous RSS, which
  # is what lets a 3-hour movie's audio "fit" a hard container memory cap.
  # Callers that need to mutate samples must copy to their own writable
  # memmap first (see the stretch branch in combine()).

  # Cache hit avoids the ~60s ffmpeg-decode step on a 45-minute episode —
  # critical for any retry or tweak-and-rerun workflow.
  if cache_dir is None:
    cache_dir = _default_audio_cache_dir()
  cache_key = _audio_cache_key(media_file, num_channels, honor_pts, audio_stream)
  cache_path = os.path.join(cache_dir, f"{cache_key}.npy") if cache_key else None
  if cache_path and os.path.exists(cache_path):
    try:
      cached_arr = np.load(cache_path, mmap_mode='r')
      # Touch mtime so the LRU eviction sees this as recently used.
      os.utime(cache_path, None)
      print(f"  audio cache hit ({os.path.basename(media_file)})")
      return cached_arr
    except (ValueError, OSError) as exc:
      print(f"  audio cache read failed, re-decoding: {exc}")

  os.makedirs(cache_dir, exist_ok=True)
  if cache_path is None:
    # Unstatable input can't be cache-keyed; decode to a uniquely-named work
    # file in the same directory. It's .npy-suffixed, so the LRU eviction
    # reclaims it like any other entry.
    cache_path = os.path.join(cache_dir, f"work_{uuid.uuid4().hex}.npy")

  decode_target = cache_path + '.decode'
  try:
    if honor_pts:
      _decode_container_track(media_file, num_channels, decode_target, audio_stream)
    else:
      _stream_decode_to_npy(media_file, num_channels, decode_target, honor_pts, audio_stream)
    _evict_until_fits(cache_dir, os.path.getsize(decode_target))
    os.replace(decode_target, cache_path)
  finally:
    try:
      os.remove(decode_target)
    except OSError:
      pass

  return np.load(cache_path, mmap_mode='r')


# Tolerance (percentage points off the median rate) inside which a per-segment
# rate counts as "on the stable trunk." Tight enough that commercial-break
# slope artifacts are excluded, loose enough that PAL/NTSC drift (~4.27%) sits
# entirely inside one trunk.
_STABLE_RATE_TOLERANCE_PP = 0.3


def _compute_report_data(audio_times, video_times, median_slope):
  """
  Distil the alignment arrays into the structure both report formats render
  from. Returned as a dict so the field names stay self-documenting at the
  call sites and the .txt + .json paths never disagree on a value.

  Keys:
    segment_records:           per-segment dicts (rate_pct + time ranges)
    median_rate_pct:           video→audio rate delta as a percentage
    stable_fraction_pct:       fraction of runtime within tolerance of median
    video_offset:              video_times[0] - audio_times[0]
    version_hash:              short content hash of this source file
  """
  median_rate_pct = (median_slope - 1.0) * 100.0
  segment_records = []
  total_dur = 0.0
  stable_dur = 0.0
  for i in range(len(video_times) - 1):
    seg_dur = video_times[i + 1] - video_times[i]
    audio_dur = audio_times[i + 1] - audio_times[i]
    # Skip degenerate segments in either axis. A zero/negative audio delta
    # comes from a non-monotonic alignment pair; dividing by it raised
    # ZeroDivisionError and crashed the entire report + diagnostic write.
    if seg_dur <= 0 or audio_dur <= 0:
      continue
    slope = seg_dur / audio_dur
    rate_pct = (slope - 1.0) * 100.0
    segment_records.append({
      "rate_pct": rate_pct,
      "video_start_sec": float(video_times[i]),
      "video_end_sec": float(video_times[i + 1]),
      "audio_start_sec": float(audio_times[i]),
      "audio_end_sec": float(audio_times[i + 1]),
    })
    total_dur += seg_dur
    if abs(rate_pct - median_rate_pct) <= _STABLE_RATE_TOLERANCE_PP:
      stable_dur += seg_dur
  stable_fraction_pct = (100.0 * stable_dur / total_dur) if total_dur > 0 else 0.0
  return {
    "segment_records": segment_records,
    "median_rate_pct": median_rate_pct,
    "stable_fraction_pct": stable_fraction_pct,
    "video_offset": video_times[0] - audio_times[0],
    "version_hash": get_version_hash(os.path.abspath(__file__)),
  }


def _format_hms(seconds):
  """Render seconds as ``H:MM:SS.sss`` for the .txt report's segment lines."""
  minutes, seconds = divmod(seconds, 60)
  hours, minutes = divmod(minutes, 60)
  return f"{hours:2.0f}:{minutes:02.0f}:{seconds:06.3f}"


def _try_render_alignment_plot(plot_filename_no_ext, path, audio_times, video_times,
                               similarity_percent, stretch_audio):
  """
  Render the alignment scatter+line plot to ``<plot_filename_no_ext>.png``.

  Best-effort: if matplotlib isn't installed, this is a no-op so headless
  installs (e.g. the describarr server container) still get the .txt/.json
  reports written by ``_write_alignment_reports``.
  """
  try:
    import matplotlib.pyplot as plt
  except ImportError:
    return

  downsample = 20
  plot_path = path[::downsample]
  video_times_full, audio_times_full, _cluster_indices, quals, _cum_quals = plot_path.T
  scatter_color = [.2, .4, .8]
  lcs_rgba = np.zeros((len(quals), 4))
  lcs_rgba[:, :3] = np.array(scatter_color)[None, :]
  lcs_rgba[:, 3] = np.clip(quals * 400. / len(quals), 0, 1)
  audio_offsets = audio_times_full - video_times_full
  plt.switch_backend('Agg')
  plt.scatter(video_times_full / 60., audio_offsets, s=3, c=lcs_rgba, label='Matches')
  audio_offsets = audio_times - video_times

  def expand_limits(start, end, ratio=.01):
    average = (end + start) / 2.
    half_diff = (end - start) / 2.
    half_diff *= (1 + ratio)
    return (average - half_diff, average + half_diff)

  plt.xlim(expand_limits(*(0, np.max(video_times) / 60.)))
  plt.ylim(expand_limits(*(np.min(audio_offsets) - 10 * TIMESTEP_SIZE_SECONDS,
                           np.max(audio_offsets) + 10 * TIMESTEP_SIZE_SECONDS), .05))
  if stretch_audio:
    plt.plot(video_times / 60., audio_offsets, 'r-', lw=.5, label='Replaced Audio')
    audio_times_unreplaced = []
    video_times_unreplaced = []
    for i in range(len(video_times) - 1):
      slope = (audio_times[i + 1] - audio_times[i]) / (video_times[i + 1] - video_times[i])
      if abs(1 - slope) > MAX_RATE_RATIO_DIFF_ALIGN:
        video_times_unreplaced.extend(video_times[i:i + 2])
        audio_times_unreplaced.extend(audio_times[i:i + 2])
        video_times_unreplaced.append(video_times[i + 1])
        audio_times_unreplaced.append(np.nan)
    if len(video_times_unreplaced) > 0:
      video_times_unreplaced = np.array(video_times_unreplaced)
      audio_times_unreplaced = np.array(audio_times_unreplaced)
      audio_offsets = audio_times_unreplaced - video_times_unreplaced
      plt.plot(video_times_unreplaced / 60., audio_offsets, 'c-', lw=1, label='Original Audio')
  else:
    plt.plot(video_times / 60., audio_offsets, 'r-', lw=1, label='Combined Media')
  plt.xlabel('Original Video Time (minutes)')
  plt.ylabel('Original Audio Description Offset (seconds behind video)')
  plt.title(f"Alignment - Media Similarity {similarity_percent:.2f}%")
  plt.legend().legend_handles[0].set_color(scatter_color)
  plt.tight_layout()
  plt.savefig(plot_filename_no_ext + '.png', dpi=400)
  plt.clf()


def _refinement_summary(refinement):
  """Lines for the console and the .txt report saying what pass 3 did and how
  the alignment measured; none when pass 3 did not run."""
  if not refinement or not refinement.get("applied"):
    return []
  lines = [f"Refinement: bent {refinement.get('bent', 0)} of {refinement.get('stretches', 0)} stretches "
           f"over {refinement.get('bent_seconds', 0.):.0f} s of the recording, largest correction "
           f"{refinement.get('max_correction_ms', 0.):.0f} ms"]
  for label, key in (("Sync check", "sync_check"), ("Sync check, pass 2's map", "sync_check_line")):
    check = refinement.get(key)
    if check:
      confirmed = (f"; {check['confirmed_pct']:.1f}% of the video confirmed within {SYNC_WITHIN_MS:.0f} ms"
                   if "confirmed_pct" in check else "")
      lines.append(f"{label}: {check['anchored_pct']:.1f}% of {check['points']} points anchored; "
                   f"{check['within_pct']:.1f}% within {SYNC_WITHIN_MS:.0f} ms, "
                   f"{check['over_pct']:.2f}% over {SYNC_FAR_OFF_MS:.0f} ms{confirmed}")
  return lines


def _refinement_record(refinement):
  """Pass 3's counts for the JSON report: {"applied": false} when it did not run."""
  if not refinement or not refinement.get("applied"):
    return {"applied": False}
  return {key: refinement.get(key) for key in
          ("applied", "chains", "stretches", "bent", "refused", "bent_seconds", "max_correction_ms")}


def _sync_check_record(refinement, passthrough):
  """The sync check of the map actually output: the constant-offset map when the
  recording was muxed by passthrough, else the map rendered; None without pass 3."""
  if not refinement or not refinement.get("applied"):
    return None
  if passthrough and refinement.get("sync_check_passthrough"):
    return refinement["sync_check_passthrough"]
  return refinement.get("sync_check")


def _write_alignment_reports(plot_filename_no_ext, report_data, similarity_percent,
                             stretch_audio, no_pitch_correction, refinement=None, passthrough=False):
  """
  Write the .txt and .json reports describarr (and any other downstream tool)
  consumes. Both files render from the same in-memory structure so consumers
  picking either format see identical numbers.
  """
  segment_records = report_data["segment_records"]
  version_hash = report_data["version_hash"]
  stable_fraction_pct = report_data["stable_fraction_pct"]
  median_rate_pct = report_data["median_rate_pct"]
  video_offset = report_data["video_offset"]
  parameters = {"stretch_audio": stretch_audio, "no_pitch_correction": no_pitch_correction}

  with open(plot_filename_no_ext + '.txt', 'w') as file:
    print(f"Parameters: {parameters}", file=file)
    print(f"Version Hash: {version_hash}", file=file)
    print(f"Input file similarity: {similarity_percent:.2f}%", file=file)
    # Stable Trunk Fraction is the cleaner signal for "alignment is
    # structurally correct" on PAL/NTSC sources, whose pitch shift drags the
    # similarity score down while still producing ~99% stable trunk.
    print(f"Stable Trunk Fraction: {stable_fraction_pct:.2f}%", file=file)
    print("Main changes needed to video to align it to audio input:", file=file)
    print(f"Start Offset: {-video_offset:.2f} seconds", file=file)
    print(f"Median Rate Change: {median_rate_pct:.2f}%", file=file)
    for line in _refinement_summary(refinement):
      print(line, file=file)
    for seg in segment_records:
      print(f"Rate change of {seg['rate_pct']:8.1f}% from {_format_hms(seg['video_start_sec'])} to "
            f"{_format_hms(seg['video_end_sec'])} aligning with audio from "
            f"{_format_hms(seg['audio_start_sec'])} to {_format_hms(seg['audio_end_sec'])}",
            file=file)

  json_report = {
    "version": __version__,
    "version_hash": version_hash,
    "parameters": parameters,
    "similarity_pct": float(similarity_percent),
    "stable_trunk_fraction_pct": float(stable_fraction_pct),
    "median_rate_pct": float(median_rate_pct),
    "start_offset_sec": float(-video_offset),
    "segments": segment_records,
    "refined_segments": report_data.get("refined_segment_records", segment_records),
    "refinement": _refinement_record(refinement),
    "sync_check": _sync_check_record(refinement, passthrough),
    "sync_check_line": (refinement or {}).get("sync_check_line"),
    "passthrough": bool(passthrough),
  }
  import json as _json
  with open(plot_filename_no_ext + '.json', 'w') as file:
    _json.dump(json_report, file, indent=2)


def _write_failure_sidecar(alignment_dir, video_file, diagnostic):
  """Write ``<alignment_dir>/<video-basename>.fail.json`` describing why an
  alignment failed, mirroring the success ``.json`` report's location.

  Consumed by describarr (and any downstream automation) to surface an
  actionable cause to the user. The schema is intentionally small and stable:
  ``error`` (machine code), ``summary`` (human string), and the raw
  ``diagnostic`` numbers. Best-effort — a problem writing the sidecar must
  never mask the original AlignmentMismatchError.
  """
  try:
    ensure_folders_exist([alignment_dir])
    base = os.path.splitext(os.path.split(video_file)[1])[0]
    sidecar_path = os.path.join(alignment_dir, base + '.fail.json')
    summary = diagnostic.get('summary', '') if isinstance(diagnostic, dict) else ''
    payload = {
      "version": __version__,
      "error": "alignment_mismatch",
      "summary": summary,
      "diagnostic": diagnostic if isinstance(diagnostic, dict) else {},
    }
    import json as _json
    with open(sidecar_path, 'w') as file:
      _json.dump(payload, file, indent=2)
  except Exception:
    pass


def plot_alignment(plot_filename_no_ext, path, audio_times, video_times, similarity_percent,
                   median_slope, stretch_audio, no_pitch_correction, refinement=None,
                   passthrough=False):
  """
  Write the alignment PNG (best-effort, requires matplotlib) and the .txt +
  .json reports (always). The reports are what describarr and other
  downstream tooling consume; the PNG is for human-eyeball debugging.

  audio_times/video_times are the map rendered. The reports' "segments" and
  the figures computed from them stay pass 2's line map, as before pass 3
  existed; the rendered map is "refined_segments".
  """
  refinement = refinement or {}
  line_audio = refinement.get("line_audio_times", audio_times)
  line_video = refinement.get("line_video_times", video_times)
  report_data = _compute_report_data(line_audio, line_video, median_slope)
  report_data["refined_segment_records"] = _compute_report_data(audio_times, video_times, median_slope)["segment_records"]
  _try_render_alignment_plot(plot_filename_no_ext, path, audio_times, video_times,
                             similarity_percent, stretch_audio)
  _write_alignment_reports(plot_filename_no_ext, report_data, similarity_percent,
                           stretch_audio, no_pitch_correction, refinement=refinement,
                           passthrough=passthrough)

def _replace_mask(audio_desc_times, video_times):
  """
  Which segments of a map replace_aligned_segments() fills with the recording:
  at least MIN_DURATION_TO_REPLACE_SECONDS of video at a rate within
  MAX_RATE_RATIO_DIFF_ALIGN, both measured in whole samples, plus any shorter
  segment sitting between two replaced ones (filled in order, so two short
  segments in a row stay unreplaced). The renderer and pass 3 both use this one
  function, so the refinement can never disagree with what is rendered.
  """
  x_samples = (np.asarray(audio_desc_times) * AUDIO_SAMPLE_RATE).astype(int)
  y_samples = (np.asarray(video_times) * AUDIO_SAMPLE_RATE).astype(int)
  diff_x_samples = np.diff(x_samples)
  diff_y_samples = np.diff(y_samples)
  with np.errstate(divide='ignore', invalid='ignore'):
    slopes = diff_x_samples / diff_y_samples
  num_segments = len(x_samples) - 1
  replace_mask = np.array([
    (diff_y_samples[i] >= MIN_DURATION_TO_REPLACE_SECONDS * AUDIO_SAMPLE_RATE
     and np.abs(1 - slopes[i]) <= MAX_RATE_RATIO_DIFF_ALIGN)
    for i in range(num_segments)
  ], dtype=bool)
  # Fill short skipped segments that sit fully inside a continuous run of
  # replaced segments. Without this, alignment-slope jitter in the middle
  # of continuous narration can fragment a single AD region into multiple
  # sub-segments where any sub-segment shorter than
  # MIN_DURATION_TO_REPLACE_SECONDS is dropped — punching audible holes
  # of original program audio through active narration. The slope gate
  # still blocks fundamentally-bad alignments (>10 % rate change), so we
  # only fill segments that are short by *duration*.
  for i in range(1, num_segments - 1):
    if replace_mask[i]:
      continue
    if not (replace_mask[i - 1] and replace_mask[i + 1]):
      continue
    if diff_y_samples[i] >= MIN_DURATION_TO_REPLACE_SECONDS * AUDIO_SAMPLE_RATE:
      continue
    if np.abs(1 - slopes[i]) > MAX_RATE_RATIO_DIFF_ALIGN:
      continue
    replace_mask[i] = True
  return replace_mask


def _replaced_recording_samples(audio_desc_times, video_times):
  """
  The recording's samples the renderer places, as merged [start, end) runs.
  Pass 3 must leave these exactly as they were: it may move where a sample
  lands in the video, never which samples are used.
  """
  replace_mask = _replace_mask(audio_desc_times, video_times)
  x_samples = (np.asarray(audio_desc_times) * AUDIO_SAMPLE_RATE).astype(int)
  runs = []
  for i in np.flatnonzero(replace_mask):
    start, end = int(x_samples[i]), int(x_samples[i + 1])
    if runs and start <= runs[-1][1]:
      runs[-1][1] = max(runs[-1][1], end)
    else:
      runs.append([start, end])
  return runs


def _require_segments_inside_video(y_samples, replace_mask, video_length):
  """
  Stop with a message that says what is wrong when a segment the renderer is
  to replace asks for video sound that isn't there. A start before 0 would be
  read as counted from the end of the array, so the segment's slice comes out
  empty or short, and one that ends past the last sample has less room than it
  fills: either way the failure used to be numpy's "could not broadcast input
  array", which says nothing about the map.
  """
  for i in np.flatnonzero(replace_mask):
    start, end = int(y_samples[i]), int(y_samples[i + 1])
    if start < 0 or end > video_length:
      raise RuntimeError(f"The alignment places the recording outside the video's sound: segment {i} "
                         f"covers video samples {start} to {end}, and the video has {video_length}.")


# use the smooth alignment to replace runs of video sound with corresponding described audio
def replace_aligned_segments(video_arr, audio_desc_arr, audio_desc_times, video_times, no_pitch_correction,
                             scratch_dir=None):
  # perform quadratic interpolation of the audio description's waveform
  # this allows it to be stretched to match the corresponding video segment
  #
  # Sample points are generated per chunk (same values np.linspace would
  # produce: start + i*step, endpoint excluded) and results are written
  # straight into `out`. The old shape — one full-segment float64 linspace,
  # a list of every interpolated chunk, then np.hstack — held three
  # movie-sized arrays at once for a single-segment film (PAL drift stretches
  # the whole movie in one piece).
  def audio_desc_arr_interp(start, stop, num, out):
    chunk_size = 10**5
    step = (stop - start) / num
    for begin in range(0, num, chunk_size):
      end = min(begin + chunk_size, num)
      chunk = np.arange(begin, end, dtype=np.float64) * step + start
      interp_bounds = (max(int(chunk[0]-2), 0),
                       min(int(chunk[-1]+2), audio_desc_arr.shape[1]))
      interp = scipy.interpolate.interp1d(np.arange(*interp_bounds),
                                          audio_desc_arr[:,slice(*interp_bounds)],
                                          copy=False, bounds_error=False, fill_value=0,
                                          kind='quadratic', assume_sorted=True)
      # Keep float32: post-gain AD samples routinely exceed float16's 65504
      # ceiling (any gain >= 2× on a peaked source overflows to +/-inf,
      # which the downstream peak limiter then turns into a divide-by-inf
      # that zeros the entire output). The memory savings of float16 are
      # negligible vs. video_arr itself; correctness wins.
      out[:, begin:end] = interp(chunk).astype(np.float32)
  
  # yields matrices of pearson correlations indexed by the first window's start and
  # the second window's offset from the first window
  # the output matrix is truncated to the valid square with positive offsets
  # if negative=True, it is truncated to the valid square with negative offsets
  # subsequent yields are the adjacent square following the previously yielded one
  def get_pearson_corrs_generator(input, negative, jumps, window_size=STRETCH_WINDOW_SAMPLES):
    # processing the entire vector at once is faster, but uses too much memory
    # instead, parse the input vector in pieces with a recursive call
    max_cached_chunks = 50
    cut = max_cached_chunks * window_size
    if input.shape[1] > (max_cached_chunks + 2) * 1.1 * window_size:
      is_first_iter = True
      while True:
        output_start = 0 if is_first_iter else 1
        is_last_iter = (input.shape[1] <= (max_cached_chunks + 2) * 1.1 * window_size)
        output_end = None if is_last_iter else max_cached_chunks
        input_end = None if is_last_iter else (cut + window_size)
        yield from itertools.islice(get_pearson_corrs_generator(input[:,:input_end], negative, jumps),
                                    output_start, output_end)
        if is_last_iter:
          return
        input = input[:,cut-window_size:]
        is_first_iter = False
    if input.shape[1] < 3 * window_size - 1:
      raise RuntimeError("Invalid state in Pearson generator.")
    pearson_corrs = np.zeros((len(jumps), input.shape[1] - window_size + 1)) - np.inf
    # calculate dot products of pairs of windows (i.e. autocorrelation)
    # avoids redundant calculations by substituting differences in the cumulative sum of products
    self_corr = np.sum(input.astype(np.float32)**2, axis=0)
    corr_cumsum = np.cumsum(self_corr, dtype=np.float64)
    corr_cumsum[window_size:] -= corr_cumsum[:-window_size]
    window_rms = corr_cumsum[window_size-1:]
    epsilon = 1e-4 * max(1, np.max(window_rms))
    window_rms = np.sqrt(window_rms + epsilon)
    for jump_index, jump in enumerate(jumps):
      autocorrelation = np.sum(input[:,jump:].astype(np.float32) * input[:,:input.shape[1]-jump], axis=0)
      autocorr_cumsum = np.cumsum(autocorrelation, dtype=np.float64)
      autocorr_cumsum[window_size:] -= autocorr_cumsum[:-window_size]
      if negative:
        pearson_corrs[jump_index, jump:] = autocorr_cumsum[window_size-1:] + epsilon
        pearson_corrs[jump_index, jump:] /= window_rms[:len(window_rms)-jump]
      else:
        pearson_corrs[jump_index, :pearson_corrs.shape[1]-jump] = autocorr_cumsum[window_size-1:] + epsilon
        pearson_corrs[jump_index, :pearson_corrs.shape[1]-jump] /= window_rms[jump:]
    # divide by RMS of constituent windows to get Pearson correlations
    pearson_corrs = pearson_corrs / window_rms[None,:]
    pearson_corrs = pearson_corrs.T
    for chunk_index in range(0, input.shape[1] // window_size):
      yield pearson_corrs[chunk_index*window_size:(chunk_index+1)*window_size]
  
  def stretch(input, output, window_size=STRETCH_WINDOW_SAMPLES, max_drift=512*3):
    drift_window_size = max_drift * 2 + 1
    num_input_samples = input.shape[1]
    num_output_samples = output.shape[1]
    total_offset_samples = num_output_samples - num_input_samples
    jumps = [506, 451, 284, 410, 480, 379, 308, 430, 265, 494]
    # use all jumps when given unreachable or difficult to reach offsets (i.e. Frobenius coin problem)
    # otherwise, skip most jumps to trade off a little performance for a lot of speed
    if abs(total_offset_samples) < 10000:
      if abs(total_offset_samples) > 1000:
        jumps.extend([MIN_STRETCH_OFFSET + offset for offset in (2**np.arange(8))-1])
      else:
        jumps = range(MIN_STRETCH_OFFSET, window_size)
    num_windows = (num_input_samples // window_size)
    window_to_offset = lambda window_index: (total_offset_samples * \
                                             min((num_windows - 1), max(0, window_index))) // (num_windows - 1)
    # note the absolute value in the drift
    # the following calculations also use the absolute value of the jumps
    # their signs flip together, so this saves on casework in the code
    # after the optimal route is determined, the sign of the jumps will be reintroduced
    window_to_offset_diff = lambda window_index: abs(window_to_offset(window_index) - \
                                                     window_to_offset(window_index - 1))
    # A PAL-drift film stretches as ONE segment, so this DP table is
    # (runtime/window_size, 1025) int16 — ~1.3 GB for a 2h movie. The DP
    # writes rows forward and the backtrack reads them once in reverse, both
    # kind to paging, so back the table with a scratch file when it's big.
    # open_memmap's fresh file reads as zeros, matching np.zeros. TV-sized
    # segments stay anonymous and fast.
    bp_bytes = num_windows * drift_window_size * 2
    if scratch_dir is not None and bp_bytes > _DP_TABLE_ANON_LIMIT_BYTES \
       and not IS_RUNNING_WINDOWS:
      bp_path = os.path.join(scratch_dir, f'.tmp.describealaign_dp_{uuid.uuid4().hex}.npy')
      backpointers = np.lib.format.open_memmap(bp_path, mode='w+', dtype=np.int16,
                                               shape=(num_windows, drift_window_size))
      # POSIX unlink-while-mapped: the mapping stays valid, the namespace
      # entry is gone, and the space is reclaimed at unmap — no cleanup
      # path to maintain. (Windows can't delete a mapped file, hence the
      # platform guard above.)
      try:
        os.remove(bp_path)
      except OSError:
        pass
    else:
      backpointers = np.zeros((num_windows, drift_window_size), dtype=np.int16)
    best_jump_locations = np.zeros((num_windows, len(jumps)), dtype=np.int16)
    cum_loss = np.zeros((3, drift_window_size)) + np.inf
    cum_loss[1:, max_drift] = 0
    last_offset_diff = 0
    # if the output needs to be longer than the input, we need to jump backwards in the input
    pearson_corrs_generator = get_pearson_corrs_generator(input, (total_offset_samples > 0), jumps)
    for window_index in range(num_windows):
      corrs = next(pearson_corrs_generator)
      # for each jump distance, determine the best input index in the window to make that jump
      best_jump_locations[window_index] = np.argmax(corrs, axis=0)
      best_jump_losses = 1 - corrs[best_jump_locations[window_index], np.arange(corrs.shape[1])]
      offset_diff = window_to_offset_diff(window_index)
      offset_diff2 = offset_diff + last_offset_diff
      offset_jump_losses = np.zeros((len(jumps)+1, drift_window_size)) + np.inf
      # consider not jumping at all, copying the loss from the corresponding offset one window back
      offset_jump_slice = slice(None, offset_jump_losses.shape[1] - offset_diff)
      offset_jump_losses[0,offset_jump_slice] = cum_loss[(window_index-1)%3,offset_diff:]
      for jump_index, jump in enumerate(jumps):
        truncation_amount = offset_diff2 - jump
        offset_jump_slice = slice(jump, drift_window_size - max(0, truncation_amount))
        cum_loss_slice = slice(offset_diff2, drift_window_size + min(0, truncation_amount))
        # consider jumping the given distance from two windows back
        # a window is skipped when jumping to prevent overlapping crossfades
        offset_jump_losses[jump_index+1, offset_jump_slice] = cum_loss[(window_index-2)%3, cum_loss_slice] + \
                                                              best_jump_losses[jump_index]
      best_jumps = np.argmin(offset_jump_losses, axis=0)
      backpointers[window_index] = best_jumps
      cum_loss[window_index%3] = offset_jump_losses[best_jumps, np.arange(offset_jump_losses.shape[1])]
      last_offset_diff = offset_diff
    drift = max_drift
    best_jumps = []
    skip_window = False
    for window_index in range(num_windows - 1, -1, -1):
      drift += window_to_offset_diff(window_index + 1)
      if skip_window:
        skip_window = False
        continue
      best_jump_index = backpointers[window_index, drift] - 1
      if best_jump_index == -1:
        continue
      best_jump = jumps[best_jump_index]
      jump_input_index = window_index * window_size + \
                         best_jump_locations[window_index, best_jump_index].item()
      drift -= best_jump
      skip_window = True
      best_jumps.append((jump_input_index, best_jump))
    best_jumps = best_jumps[::-1]
    best_jumps = np.array(best_jumps)
    # reintroduce the sign of the jump distances
    # if the output is longer, use backwards jumps in the input to duplicate samples
    # if the output is shorter, use forwards jumps in the input to remove samples
    if total_offset_samples > 0:
      best_jumps[:,1] *= -1
    jump_input_indices = best_jumps[:,0]
    jump_distances = best_jumps[:,1]
    # calculate starts and ends of segments that will be copied from input to output
    input_starts = np.concatenate(([0], jump_input_indices + jump_distances))
    input_ends = np.concatenate((jump_input_indices, [input.shape[1]]))
    chunk_lengths = input_ends - input_starts
    output_ends = np.cumsum(chunk_lengths)
    output_starts = np.concatenate(([0], output_ends[:-1]))
    bump = scipy.signal.windows.hann(2 * window_size + 1)
    bump_head = bump[:window_size]
    bump_tail = bump[window_size:-1]
    output[:,:window_size] = input[:,:window_size]
    for in_start, in_end, out_start, out_end in zip(input_starts, input_ends, output_starts, output_ends):
      output[:,out_start:out_start+window_size] *= bump_tail
      output[:,out_start:out_start+window_size] += input[:,in_start:in_start+window_size] * bump_head
      output[:,out_start+window_size:out_end+window_size] = input[:,in_start+window_size:in_end+window_size]
  
  x = audio_desc_times
  y = video_times
  x_samples = (x * AUDIO_SAMPLE_RATE).astype(int)
  y_samples = (y * AUDIO_SAMPLE_RATE).astype(int)
  diff_x_samples = np.diff(x_samples)
  diff_y_samples = np.diff(y_samples)
  slopes = diff_x_samples / diff_y_samples
  total_offset_samples = diff_y_samples - diff_x_samples
  y_midpoint_samples = (y_samples[:-1] + y_samples[1:]) // 2
  progress_update_interval = (video_arr.shape[1] // 100) + 1
  last_progress_update = -1
  _stretch_start = time.monotonic()
  num_segments = len(x) - 1
  replace_mask = _replace_mask(audio_desc_times, video_times)
  _require_segments_inside_video(y_samples, replace_mask, video_arr.shape[1])

  # Snapshot the original video audio at every AD-region boundary BEFORE the
  # main loop overwrites it, so we can equal-power crossfade the seam later.
  fade_samples_max = int(SEAM_CROSSFADE_SECONDS * AUDIO_SAMPLE_RATE)

  # For each replaced→non-replaced boundary, scan the last SEAM_LOOKBACK_SECONDS
  # of the AD audio for an *actual* silent window — not just the quietest
  # 11 ms slice, which can land mid-narration on a stop consonant or
  # inter-syllable dip and cause the crossfade to overwrite the AD tail
  # with original program audio. A candidate must:
  #   - integrate over a 100 ms RMS window (long enough to gate out
  #     consonants but short enough to catch real word-boundary pauses),
  #   - sit below an absolute RMS floor (ordinary speech never qualifies),
  #   - sit at least SEAM_SILENCE_REL_DB below the local-median RMS,
  #   - not advance the seam by more than MAX_SEAM_ADVANCE_SECONDS.
  # When multiple windows qualify we prefer the *latest* one (closest to
  # the nominal end), so we trim the smallest amount of AD tail necessary
  # to land on a pause.
  silence_win = int(SEAM_SILENCE_WINDOW_SECONDS * AUDIO_SAMPLE_RATE)
  silence_hop = max(1, int(SEAM_SILENCE_HOP_SECONDS * AUDIO_SAMPLE_RATE))
  max_advance_x = int(MAX_SEAM_ADVANCE_SECONDS * AUDIO_SAMPLE_RATE)
  abs_rms_threshold = SEAM_SILENCE_RMS_THRESHOLD
  rel_db_threshold = SEAM_SILENCE_REL_DB
  silence_adjusted_end = {}  # segment index → (adj_y_sample, adj_x_sample)
  for i in range(num_segments - 1):
    if not replace_mask[i] or replace_mask[i + 1]:
      continue
    end_x, end_y = int(x_samples[i + 1]), int(y_samples[i + 1])
    slope = slopes[i]
    if slope <= 0:
      continue
    # Search range: cap the lookback so the seam can't advance more than
    # MAX_SEAM_ADVANCE_SECONDS no matter how far back true silence is.
    lookback_x = min(int(SEAM_LOOKBACK_SECONDS * AUDIO_SAMPLE_RATE), max_advance_x)
    search_start = max(int(x_samples[i]) + silence_win, end_x - lookback_x)
    if search_start + silence_win >= end_x:
      continue
    # Compute per-window RMS across the lookback range.
    positions = list(range(search_start, end_x - silence_win + 1, silence_hop))
    if not positions:
      continue
    rms_values = []
    for pos in positions:
      chunk = audio_desc_arr[:, pos:pos + silence_win].astype(np.float32)
      rms_values.append(float(np.sqrt(np.mean(chunk ** 2))))
    rms_arr = np.asarray(rms_values, dtype=np.float64)
    median_rms = float(np.median(rms_arr))
    rel_threshold = median_rms * (10.0 ** (-rel_db_threshold / 20.0))
    qualifies = (rms_arr < abs_rms_threshold) & (rms_arr < rel_threshold)
    if not np.any(qualifies):
      continue
    # Prefer the latest qualifying window — minimises how much AD tail we
    # discard while still landing on actual silence.
    qualifying_indices = np.flatnonzero(qualifies)
    best_idx = int(qualifying_indices[-1])
    best_x = positions[best_idx] + silence_win // 2
    if best_x >= end_x - fade_samples_max:
      continue
    offset_x = end_x - best_x
    # Require the post-adjustment AD region to retain at least 2× the fade
    # length so start- and end-fades cannot overlap each other.
    adj_y = max(int(y_samples[i]) + 2 * fade_samples_max,
                end_y - int(offset_x / slope))
    if adj_y < end_y - fade_samples_max:
      silence_adjusted_end[i] = (adj_y, best_x)

  saved_at_starts = []     # (sample_index, original_chunk)
  saved_at_ends = []       # (e, original_chunk at [e-n:e])
  saved_tail_restores = [] # (adj_e, nominal_e, original_chunk) — undo AD tail after adjustment
  for i in range(num_segments):
    if not replace_mask[i]:
      continue
    is_prev_replaced = i > 0 and replace_mask[i - 1]
    is_next_replaced = i + 1 < num_segments and replace_mask[i + 1]
    if not is_prev_replaced:
      s = int(y_samples[i])
      n = min(fade_samples_max, int(diff_y_samples[i]))
      if n > 0:
        saved_at_starts.append((s, video_arr[:, s:s + n].copy()))
    if not is_next_replaced:
      adj = silence_adjusted_end.get(i)
      nominal_e = int(y_samples[i + 1])
      if adj is not None:
        e = adj[0]
        tail_len = nominal_e - e
        if tail_len > 0:
          saved_tail_restores.append((e, nominal_e, video_arr[:, e:nominal_e].copy()))
      else:
        e = nominal_e
      n = min(fade_samples_max, e - int(y_samples[i]))
      if n > 0:
        saved_at_ends.append((e, video_arr[:, e - n:e].copy()))

  for i in range(num_segments):
    if not replace_mask[i]:
      continue
    video_arr_slice = video_arr[:,slice(*y_samples[i:i+2])]
    progress = int(y_midpoint_samples[i] // progress_update_interval)
    if progress > last_progress_update:
      last_progress_update = progress
      elapsed = time.monotonic() - _stretch_start
      eta_str = f"ETA {elapsed * (100 - progress) / progress:4.0f}s" if progress > 0 else "ETA --"
      print(f"  stretching audio:{progress:3d}%  {eta_str}            \r", end='')
    audio_desc_arr_slice = audio_desc_arr[:,slice(*x_samples[i:i+2])]
    # only apply pitch correction if the difference would be noticeable
    if no_pitch_correction or np.abs(1 - slopes[i]) <= JUST_NOTICEABLE_DIFF_IN_FREQ_RATIO or \
       abs(total_offset_samples[i]) < MIN_STRETCH_OFFSET or \
       audio_desc_arr_slice.shape[1] < MIN_STRETCH_INPUT_SAMPLES:
      # construct a stretched audio description waveform using the quadratic interpolator
      audio_desc_arr_interp(float(x_samples[i]), float(x_samples[i+1]),
                            int(diff_y_samples[i]), video_arr_slice)
    else:
      stretch(audio_desc_arr_slice, video_arr_slice)

  # Restore original video audio between the silence-adjusted end and the
  # nominal segment end, undoing the AD replacement in that tail region so
  # the crossfade lands at a natural pause rather than mid-word.
  for adj_e, nominal_e, tail_chunk in saved_tail_restores:
    video_arr[:, adj_e:nominal_e] = tail_chunk

  # Equal-power crossfade at every AD-region boundary.
  # ad_gain² + orig_gain² = sin²(θ) + cos²(θ) = 1, so for uncorrelated
  # signals the combined power stays constant through the fade — no -3 dB
  # midpoint dip that would make the narrator's voice sound like it's
  # ducking under the seam. The previous implementation used sin²/cos²
  # gains which sum to 1 in *amplitude* (constant amplitude, not constant
  # power), producing the audible dip. Correlated material can show a
  # transient peak with true equal-power, which the no-upward-gain
  # peak-clamp in combine() handles gracefully.
  for s, original_chunk in saved_at_starts:
    n = original_chunk.shape[1]
    theta = (0.5 * np.pi) * np.linspace(0., 1., n, dtype=np.float32)
    ad_gain = np.sin(theta).astype(np.float32)
    orig_gain = np.cos(theta).astype(np.float32)
    video_arr[:, s:s + n] = video_arr[:, s:s + n] * ad_gain + original_chunk * orig_gain
  for e, original_chunk in saved_at_ends:
    n = original_chunk.shape[1]
    theta = (0.5 * np.pi) * np.linspace(0., 1., n, dtype=np.float32)
    ad_gain = np.cos(theta).astype(np.float32)
    orig_gain = np.sin(theta).astype(np.float32)
    video_arr[:, e - n:e] = video_arr[:, e - n:e] * ad_gain + original_chunk * orig_gain

# Convert piece-wise linear fit to ffmpeg expression for editing video frame timestamps
def encode_fit_as_ffmpeg_expr(audio_desc_times, video_times, video_offset):
  # PTS is the input frame's presentation timestamp, which is when frames are displayed
  # TB is the timebase, which is how many seconds each unit of PTS corresponds to
  # the output value of the expression will be the frame's new PTS
  setts_cmd = ['TS']
  # each segment of the linear fit can be encoded as a single clip function
  setts_cmd.append('+(0')
  x = audio_desc_times
  y = video_times
  diff_x = np.diff(x)
  diff_y = np.diff(y)
  slopes = diff_x / diff_y
  for i in range(len(audio_desc_times) - 1):
    setts_cmd.append(f'+clip(TS-{y[i]-video_offset:.4f}/TB,0,{max(0,diff_y[i]):.4f}/TB)*{slopes[i]-1:.9f}')
  setts_cmd.append(')')
  setts_cmd = ''.join(setts_cmd)
  return setts_cmd

def get_ffmpeg():
  return static_ffmpeg.run._get_or_fetch_platform_executables_else_raise_no_lock()[0]

def get_ffprobe():
  return static_ffmpeg.run._get_or_fetch_platform_executables_else_raise_no_lock()[1]

def get_key_frame_data(video_file, time=None, entry='pts_time'):
  interval = f'%+{max(60,time+40)}' if time is not None else '%'
  key_frames = ffmpeg.probe(video_file, cmd=get_ffprobe(), select_streams='V', show_frames=None, 
                            skip_frame='nokey', read_intervals=interval,
                            show_entries='frame='+entry)['frames']
  return np.array([float(frame[entry]) for frame in key_frames if entry in frame])

# finds the average timestamp of (i.e. midpoint between) the key frames on either side of input time
def get_closest_key_frame_time(video_file, time):
  key_frame_times = get_key_frame_data(video_file, time)
  key_frame_times = key_frame_times if len(key_frame_times) > 0 else np.array([0])
  prev_key_frame_times = key_frame_times[key_frame_times <= time]
  prev_key_frame = np.max(prev_key_frame_times) if len(prev_key_frame_times) > 0 else time
  next_key_frame_times = key_frame_times[key_frame_times > time]
  next_key_frame = np.min(next_key_frame_times) if len(next_key_frame_times) > 0 else time
  return (prev_key_frame + next_key_frame) / 2.

# Subtitle codecs whose timestamps live inside the packet itself rather than
# in the container — ffmpeg's `setts` bitstream filter is a no-op or worse
# on these, so we never apply it. They are preserved unchanged (and in the
# stretch_video path they will be inherently out of sync; the alignment
# user must choose stretch_audio if their source has bitmap subtitles).
_BITMAP_SUBTITLE_CODECS = frozenset({
  'hdmv_pgs_subtitle',
  'dvd_subtitle',
  'dvb_subtitle',
  'xsub',
})


def _probe_stream_layout(video_file):
  """Return a layout dict describing every stream we care about preserving.

  Keys:
    audio_titles:    list[str] of per-audio-stream titles ('' if untagged)
    audio_languages: list[str] of per-audio-stream language tags ('' if untagged)
    subtitle_codecs: list[str] of per-subtitle-stream codec_name values
    n_attachment:    int, count of attachment streams (fonts etc.)
  """
  probe = ffmpeg.probe(video_file, cmd=get_ffprobe())
  audio_titles = []
  audio_languages = []
  subtitle_codecs = []
  n_attachment = 0
  for s in probe['streams']:
    ctype = s.get('codec_type')
    if ctype == 'audio':
      audio_titles.append(s.get('tags', {}).get('title', ''))
      audio_languages.append(s.get('tags', {}).get('language', ''))
    elif ctype == 'subtitle':
      subtitle_codecs.append(s.get('codec_name', ''))
    elif ctype == 'attachment':
      n_attachment += 1
  return {
    'audio_titles': audio_titles,
    'audio_languages': audio_languages,
    'subtitle_codecs': subtitle_codecs,
    'n_attachment': n_attachment,
  }


# What ffmpeg writes when it is told no language, and the absent tag. Neither
# says what the audio is in.
_UNDETERMINED_LANGUAGES = frozenset({'', 'und'})


def ad_language_code(value):
  """argparse type for --ad_language: a three-letter ISO 639-2 code, e.g. eng."""
  code = value.strip().lower()
  if len(code) != 3 or not (code.isascii() and code.isalpha()):
    raise argparse.ArgumentTypeError(f"not a three-letter ISO 639-2 language code: {value!r}")
  return code


def _ad_track_language(layout, ad_language=None, audio_stream=0):
  """The language to give the AD track, or None to leave it unlabelled.

  An explicit ad_language wins. Otherwise the AD takes the language of the
  video's audio track the alignment matched against (the first, unless
  audio_stream names another): for almost every description, the language it
  is narrated in.

  An unlabelled AD track is not harmless. A player that chooses subtitles by
  comparing the audio's language with the viewer's (Jellyfin's Smart mode)
  reads no language as foreign, and turns on full subtitles in the viewer's own
  language over audio they already understand.
  """
  if ad_language:
    return ad_language
  languages = layout.get('audio_languages') or []
  matched = (languages[audio_stream] if audio_stream < len(languages) else '').strip().lower()
  return None if matched in _UNDETERMINED_LANGUAGES else matched


def audio_stream_index(value):
  """argparse type for --audio_stream: a 0-based index among the audio streams."""
  try:
    index = int(value)
  except ValueError:
    raise argparse.ArgumentTypeError(f"not a whole number: {value!r}")
  if index < 0:
    raise argparse.ArgumentTypeError(f"must be 0 or more: {value!r}")
  return index


def _check_audio_stream(video_file, audio_stream):
  """Refuse a track the file does not have, before any decode."""
  n_audio = len(_probe_stream_layout(video_file)['audio_titles'])
  if audio_stream >= n_audio:
    raise RuntimeError(f"--audio_stream {audio_stream}, but {os.path.basename(video_file)} "
                       f"has {n_audio} audio stream{'' if n_audio == 1 else 's'}")


def _label_ad_track(out_kwargs, language):
  """Title the AD track and, when the language is known, label it.

  Every mux below maps the AD first, so it is output stream 0. ffmpeg-python
  emits one flag per keyword and turns a list value into a single string, so
  the second tag on that stream goes through the equivalent `s:0` specifier
  rather than a second `s:a:0`.
  """
  out_kwargs['metadata:s:a:0'] = 'title=AD'
  if language:
    out_kwargs['metadata:s:0'] = f'language={language}'


def _set_audio_dispositions(out_kwargs, n_audio, audio_stream=0, keep_original_default=False):
  """Flag the AD track as a description, and say which track plays by default.

  The AD is output audio stream 0 and the video's own audio follows it, so the
  video's track i is output stream i + 1. By default the AD is the default
  track and every original track is not.

  With keep_original_default, the original track the AD was aligned against
  (audio_stream) stays the default and the AD is only flagged as a description.
  A player that goes by the default flag then starts on the programme's own
  sound, and a listener who wants the description picks the AD track.
  Jellyfin, for one, ignores the visual_impaired flag and breaks a tie between
  two tracks in the same language with the default flag. A video with no audio
  of its own has nothing else to play, so its AD stays the default.
  """
  original_is_default = keep_original_default and n_audio > 0
  if original_is_default:
    out_kwargs['disposition:a:0'] = 'visual_impaired'
  else:
    out_kwargs['disposition:a:0'] = 'default+visual_impaired'
  default_original = audio_stream if audio_stream < n_audio else 0
  for i in range(n_audio):
    if original_is_default and i == default_original:
      out_kwargs[f'disposition:a:{i + 1}'] = 'default'
    else:
      out_kwargs[f'disposition:a:{i + 1}'] = '0'


def write_passthrough_media_to_disk(output_filename, video_file, audio_desc_file, video_offset,
                                    ad_language=None, audio_stream=0, keep_original_default=False):
  """
  Mux the AD source file directly into the output, bit-perfect, with at
  most a constant ``itsoffset`` to handle the start delay. No decode, no
  stretch, no re-encode. Used when ``is_passthrough_alignment`` returned
  True — same-rate inputs that aligned naturally at slope ~1.0.

  Output structure mirrors the stretch_audio path: AD is track 0 with the
  visual-impaired/descriptions disposition; the original audio + subtitle
  streams are preserved alongside. MKV attachments (fonts referenced by
  ASS/SSA subtitles) are also copied through.
  """
  layout = _probe_stream_layout(video_file)
  audio_stream_titles = layout['audio_titles']
  n_audio = len(audio_stream_titles)
  n_subtitle = len(layout['subtitle_codecs'])
  n_attachment = layout['n_attachment']

  ad_input = ffmpeg.input(audio_desc_file, itsoffset=f'{max(0, video_offset):.6f}')
  original = ffmpeg.input(video_file,
                          itsoffset=f'{max(0, -video_offset):.6f}', dn=None)
  out_kwargs = {
    'acodec': 'copy', 'vcodec': 'copy', 'scodec': 'copy',
    'max_interleave_delta': str(MUX_MAX_INTERLEAVE_DELTA_US), 'loglevel': 'error',
  }
  _label_ad_track(out_kwargs, _ad_track_language(layout, ad_language, audio_stream))
  _set_audio_dispositions(out_kwargs, n_audio, audio_stream, keep_original_default)
  for i, title in enumerate(audio_stream_titles):
    label = title or ('original' if n_audio == 1 else f'audio {i + 1}')
    out_kwargs[f'metadata:s:a:{i + 1}'] = f'title={label}'
  # Map only the AD file's first audio stream — an MP3/M4A AD source can
  # legitimately ship with embedded cover art (a JPEG video stream), and
  # the bare `ad_input` would map that as an extra output video stream
  # ahead of the real one. Hardware decoders / library scanners then
  # treat the cover art as the primary video.
  streams = [ad_input['a:0'], original['v']]
  if n_audio > 0:
    streams.append(original['a'])
  if n_subtitle > 0:
    streams.append(original['s'])
  if n_attachment > 0:
    streams.append(original['t'])
    # MKV expects attachments to be stream-copied explicitly; without
    # `c:t copy` ffmpeg sometimes tries to pick an encoder for font
    # attachments and the whole mux fails.
    out_kwargs['c:t'] = 'copy'
  write_command = ffmpeg.output(*streams, output_filename, **out_kwargs).overwrite_output()
  run_ffmpeg_command(write_command, f"write output file: {output_filename}")


# outputs a new media file with the replaced audio (which includes audio descriptions)
def write_replaced_media_to_disk(output_filename, media_arr, video_file=None, audio_desc_file=None,
                                 setts_cmd=None, video_offset=None, after_start_key_frame=None,
                                 median_slope=1., ad_language=None, audio_stream=0,
                                 keep_original_default=False):
  # probe source video for the full preservable stream layout (audio titles,
  # subtitle codecs, attachment count) so every track is mapped through.
  if video_file is not None:
    layout = _probe_stream_layout(video_file)
    audio_stream_titles = layout['audio_titles']
    subtitle_codecs = layout['subtitle_codecs']
    n_attachment = layout['n_attachment']
    ad_track_language = _ad_track_language(layout, ad_language, audio_stream)
  else:
    audio_stream_titles = []
    subtitle_codecs = []
    n_attachment = 0
    ad_track_language = None
  n_audio = len(audio_stream_titles)
  n_subtitle = len(subtitle_codecs)

  # if a media array is given, stretch_audio is enabled and media_arr should be added to the video
  if media_arr is not None:
    media_input = ffmpeg.input('pipe:', format='s16le', acodec='pcm_s16le', ac=2, ar=AUDIO_SAMPLE_RATE)
    # if no video file is given, the input "video" was an audio file and the output should be too
    if video_file is None:
      write_command = ffmpeg.output(media_input, output_filename, loglevel='error').overwrite_output()
    else:
      original_video = ffmpeg.input(video_file, dn=None)
      # max_interleave_delta: a bounded window (see MUX_MAX_INTERLEAVE_DELTA_US).
      # The original code used 0 to dodge an .mkv "Starting new cluster due to
      # timestamp" freeze (https://reddit.com/r/ffmpeg/comments/efddfs/), but 0
      # means "buffer until every stream has a packet" and that is unbounded RAM
      # on remuxes with sparse subtitle tracks.
      out_kwargs = {
        'acodec': 'copy', 'vcodec': 'copy', 'scodec': 'copy',
        'max_interleave_delta': str(MUX_MAX_INTERLEAVE_DELTA_US), 'loglevel': 'error',
        'c:a:0': 'aac',
      }
      _label_ad_track(out_kwargs, ad_track_language)
      _set_audio_dispositions(out_kwargs, n_audio, audio_stream, keep_original_default)
      for i, title in enumerate(audio_stream_titles):
        label = title or ('original' if n_audio == 1 else f'audio {i + 1}')
        out_kwargs[f'metadata:s:a:{i + 1}'] = f'title={label}'
      # media_input here is the raw-PCM pipe — exactly one stream, no
      # cover art risk. The AD-side cover-art guard lives in the other
      # branches (passthrough + stretch_video).
      streams = [media_input, original_video['v']]
      if n_audio > 0:
        streams.append(original_video['a'])
      if n_subtitle > 0:
        streams.append(original_video['s'])
      if n_attachment > 0:
        streams.append(original_video['t'])
        out_kwargs['c:t'] = 'copy'
      write_command = ffmpeg.output(*streams, output_filename, **out_kwargs).overwrite_output()
    run_async_ffmpeg_command(write_command, media_arr, f"write output file: {output_filename}")
  else:
    start_offset = video_offset - after_start_key_frame
    media_input = ffmpeg.input(audio_desc_file, itsoffset=f'{max(0, start_offset):.6f}')
    original_video = ffmpeg.input(video_file, ss=f'{after_start_key_frame:.6f}',
                                  itsoffset=f'{max(0, -start_offset):.6f}', dn=None)
    # wav files don't have codecs compatible with most video containers, so we convert to aac
    audio_codec = 'copy' if os.path.splitext(audio_desc_file)[1] != '.wav' else 'aac'
    # flac audio may only have experimental support in some video containers (e.g. mp4)
    standards = 'normal' if os.path.splitext(audio_desc_file)[1] != '.flac' else 'experimental'
    # stretch subtitle durations along with video so they don't overlap or have gaps
    sub_stretch = f':duration=\'DURATION*{1./median_slope:.6f}\''
    # add frag_keyframe flag to prevent some players from ignoring audio/video start offsets
    # set both pts and dts simultaneously in video manually, as ts= does not do the same thing
    out_kwargs = {
      'acodec': 'copy', 'c:a:0': audio_codec, 'vcodec': 'copy', 'scodec': 'copy',
      'max_interleave_delta': str(MUX_MAX_INTERLEAVE_DELTA_US), 'loglevel': 'error',
      'strict': standards, 'movflags': 'frag_keyframe',
      'bsf:v': f'setts=pts=\'{setts_cmd}\':dts=\'{setts_cmd}\'',
    }
    _label_ad_track(out_kwargs, ad_track_language)
    _set_audio_dispositions(out_kwargs, n_audio, audio_stream, keep_original_default)
    # Apply the subtitle retime filter ONLY to text-based subtitles. Bitmap
    # subtitle codecs (PGS/DVDSub/etc) carry their own presentation timestamps
    # inside the packets — ffmpeg's `setts` bitstream filter either errors
    # ungracefully or silently drops them. The video is being timestretched
    # so bitmap subs will be inherently desynced in this branch, but at least
    # the data survives intact rather than crashing the whole mux.
    for sub_idx, codec_name in enumerate(subtitle_codecs):
      if codec_name and codec_name in _BITMAP_SUBTITLE_CODECS:
        continue
      out_kwargs[f"bsf:s:{sub_idx}"] = f"setts=ts='{setts_cmd}'" + sub_stretch
    for i, title in enumerate(audio_stream_titles):
      label = title or ('original' if n_audio == 1 else f'audio {i + 1}')
      # retime each original audio track to stay in sync with the adjusted video timestamps
      out_kwargs[f'bsf:a:{i + 1}'] = f"setts=ts='{setts_cmd}'"
      out_kwargs[f'metadata:s:a:{i + 1}'] = f'title={label}'
    # In this branch media_input IS the AD file (the `else` branch above,
    # where media_arr is None). Same cover-art hazard as the passthrough
    # mux: bare `media_input` maps every stream in the AD file. Restrict
    # to the first audio stream so an MP3-with-cover-art doesn't smuggle
    # a video stream ahead of the real one.
    streams = [media_input['a:0'], original_video['v']]
    if n_audio > 0:
      streams.append(original_video['a'])
    if n_subtitle > 0:
      streams.append(original_video['s'])
    if n_attachment > 0:
      streams.append(original_video['t'])
      out_kwargs['c:t'] = 'copy'
    write_command = ffmpeg.output(*streams, output_filename, **out_kwargs).overwrite_output()
    run_ffmpeg_command(write_command, f"write output file: {output_filename}")

def get_static_ffmpeg_version():
  # if running from compiled binary, assume correct version of static_ffmpeg
  if "__compiled__" in globals() or getattr(sys, 'frozen', False):
    return 3
  import importlib.metadata
  static_ffmpeg_version = importlib.metadata.version('static_ffmpeg')
  return float(static_ffmpeg_version[:2])

# check whether static_ffmpeg has already installed ffmpeg and ffprobe
def is_ffmpeg_installed():
  ffmpeg_dir = static_ffmpeg.run.get_platform_dir()
  indicator_file = os.path.join(ffmpeg_dir, "installed.crumb")
  if not os.path.exists(indicator_file):
    return False
  # Prefer reading the version from static_ffmpeg's installed.crumb (a single
  # line whose URL embeds the version, e.g. "...ffmpeg_bins/raw/main/v8.0/...").
  # Falls back to invoking ffmpeg if the crumb format ever changes.
  version = None
  try:
    with open(indicator_file, 'r') as f:
      install_info = f.readline()
    version = float(install_info.split('ffmpeg_bins/raw/main/v')[1].split('/')[0])
  except (IndexError, ValueError, OSError):
    try:
      version = get_ffmpeg_version()
    except Exception:
      version = None
  if version is not None and version < 6:
    print("Old ffmpeg version detected, updating to newer version...")
    os.remove(indicator_file)
    return False
  return True

def get_energy(arr):
  # downsample of 105, hann size 15, downsample by 2 gives 210 samples per second, ~65 halfwindows/second
  decimation = 105
  decimation2 = 2
  arr_clip = arr[:,:(arr.shape[1] - (arr.shape[1] % decimation))].reshape(arr.shape[0], -1, decimation)
  energy = np.einsum('ijk,ijk->j', arr_clip, arr_clip, dtype=np.float32) / (decimation * arr.shape[0])
  hann_window = scipy.signal.windows.hann(15)[1:-1].astype(np.float32)
  hann_window /= np.sum(hann_window)
  energy_smooth = np.convolve(energy, hann_window, mode='same')
  energy_smooth = np.log10(1 + energy_smooth) / 2.
  return energy_smooth[::decimation2]

# Chunk length for get_zero_crossings, a multiple of its 210-sample window so
# per-window counts never span a chunk seam. ~10.5M frames = ~21 MB of bool
# temporaries per chunk for stereo (the unchunked version allocated two
# full-length bool arrays — movie-sized).
_XINGS_CHUNK_FRAMES = 210 * 50_000


def get_zero_crossings(arr):
  num_channels = arr.shape[0]
  usable = arr.shape[1] - (arr.shape[1] % 210)
  window_counts = []
  prev_signbit = None
  for start in range(0, usable, _XINGS_CHUNK_FRAMES):
    stop = min(start + _XINGS_CHUNK_FRAMES, usable)
    signbits = np.signbit(arr[:, start:stop])
    # A crossing at a chunk seam compares against the previous chunk's last
    # sample, exactly as the unchunked diff did; the first sample of the
    # whole track compares against an implicit False, also as before.
    prepend = False if prev_signbit is None else prev_signbit[:, None]
    xings = np.diff(signbits, prepend=prepend, axis=-1)
    prev_signbit = signbits[:, -1]
    xings_clip = xings.reshape(num_channels, -1, 210)
    window_counts.append(np.sum(np.abs(xings_clip), axis=(0, 2)).astype(np.float32))
  zero_crossings = np.concatenate(window_counts) if window_counts \
      else np.zeros(0, dtype=np.float32)
  if num_channels == 1:
    zero_crossings *= 2
  hann_window = scipy.signal.windows.hann(15)[1:-1].astype(np.float32)
  hann_window = hann_window / np.sum(hann_window)
  zero_crossings_smooth = np.convolve(zero_crossings, hann_window, mode='same')
  return zero_crossings_smooth

def downsample_blur(arr, downsample, blur):
  hann_window = scipy.signal.windows.hann(downsample*blur+2)[1:-1].astype(np.float32)
  hann_window = hann_window / np.sum(hann_window)
  arr = arr[:len(arr)-(len(arr)%downsample)]
  return sum((np.convolve(arr[i::downsample], hann_window[i::downsample],
                          mode='same') for i in range(downsample)))

def get_freq_bands(arr):
  arr = np.mean(arr, axis=0) if arr.shape[0] > 1 else arr[0]
  arr = arr[:len(arr)-(len(arr)%210)]
  downsamples = [5, 7, 6]
  decimation = 1
  freq_bands = []
  for downsample in downsamples:
    if downsample == downsamples[-1]:
      band_bottom = np.array(0).reshape(1)
    else:
      band_bottom = downsample_blur(arr, downsample, 3)
    decimation *= downsample
    arr = arr.reshape(-1, downsample)
    band_energy = sum(((arr[:,i] - band_bottom) ** 2 for i in range(downsample)))
    freq_band = downsample_blur(band_energy, (210 // decimation), 15) / 210
    freq_band = np.log10(1 + freq_band) / 2.
    freq_bands.append(freq_band)
    arr = band_bottom
  return freq_bands

def confirmed_match_bonuses(confirmed_x, start, length, bonus=None):
  """
  Per-sample pass-2 bonus for one candidate line.

  ``confirmed_x`` are the (rounded, integer) audio indices of the pass-1
  matches that make up the line's cluster; ``start`` is the first audio
  index of the line's extended range and ``length`` its sample count.
  Returns a float array of ``length`` with ``bonus`` at every confirmed index
  that falls inside the range and 0 elsewhere. Indices outside the range are
  ignored rather than wrapped.
  """
  if bonus is None:
    bonus = CONFIRMED_MATCH_BONUS
  bonuses = np.zeros(length)
  idx = np.asarray(confirmed_x, dtype=int) - int(start)
  idx = idx[(idx >= 0) & (idx < length)]
  bonuses[idx] = bonus
  return bonuses

# Points per slice when the pass-2 DP turns its candidate arrays back into
# Python scalars; keeps those temporary lists to a few MB.
_PASS2_DP_BLOCK_POINTS = 1 << 14

def _pass2_candidates(xs, ys, cluster_ids, quals, bonuses):
  """
  Flatten pass 2's per-line candidate points into arrays in DP order.

  Each argument is a list with one array per line cluster, in cluster order:
  audio indices (int), video positions (float), the cluster's index, match
  quality and confirmed-match bonus. The lists are consumed (cleared) so each
  column's per-cluster blocks are freed as soon as it has been flattened.

  Keeps the first point per (audio index, int(video position)) in cluster
  order -- what the old seen_points set did -- and returns
  ``(i, j, cluster, qual, bonus)`` ordered by (i, j), the order the old code
  walked its per-index lists in after sorting them.

  These used to be Python tuples in one list per audio index, plus a set of
  every key: several hundred bytes a point. A fragmented alignment (a donor
  with act-level time compression) gives hundreds of clusters, each padded
  by extend_radius on both sides, so millions of points and 4-7 GB on a
  45-minute episode. The arrays cost 40 bytes a point, and the DP's
  backpointers another 40.
  """
  # dtype is enforced, not just used for the empty case: np.arange gives
  # int32 indices on Windows under numpy 1.x, and the composite key below
  # would overflow int32.
  def flatten(blocks, dtype):
    out = np.concatenate(blocks, dtype=dtype) if blocks else np.zeros(0, dtype=dtype)
    blocks.clear()
    return out

  i = flatten(xs, np.int64)
  j = flatten(ys, np.float64)
  cluster = flatten(cluster_ids, np.int64)
  if not np.all(np.isfinite(j)):
    raise RuntimeError("Non-finite video position in pass 2 candidates.")
  if len(i) == 0:
    return i, j, cluster, flatten(quals, np.float64), flatten(bonuses, np.float64)

  # int() truncates toward zero, and so does astype(int64). One composite key
  # per (i, int(j)); np.unique's return_index gives each key's first
  # occurrence, i.e. the earliest cluster, and the keys come back sorted.
  j_int = j.astype(np.int64)
  j_base = int(j_int.min())
  span = int(j_int.max()) - j_base + 1
  key = (i - int(i.min())) * span + (j_int - j_base)
  del j_int
  _, first = np.unique(key, return_index=True)
  del key
  i, j, cluster = i[first], j[first], cluster[first]
  qual = flatten(quals, np.float64)[first]
  bonus = flatten(bonuses, np.float64)[first]

  # Sorted by (i, int(j)) with one point per pair, so j strictly increases
  # within each i: the old per-index sort never reached its tiebreakers and
  # this order is exactly the order it produced.
  same_i = i[1:] == i[:-1]
  if np.any(same_i & (j[1:] <= j[:-1])):
    raise RuntimeError("Pass 2 candidates are not strictly ordered.")
  return i, j, cluster, qual, bonus

def _find_pass2_point(cand_i, cand_j, i, j):
  """Index of the candidate at (i, j), or -1: the old backpointers-dict lookup."""
  # prev_cache hands i back as a float. Searching the int array with a float
  # makes numpy cast the whole array on every call, so search with the int;
  # a key that isn't a whole number can't match, as it couldn't in the dict.
  if not float(i).is_integer():
    return -1
  i = int(i)
  lo = int(np.searchsorted(cand_i, i, side='left'))
  hi = int(np.searchsorted(cand_i, i, side='right'))
  if lo == hi:
    return -1
  k = lo + int(np.searchsorted(cand_j[lo:hi], j, side='left'))
  if k < hi and cand_j[k] == j:
    return k
  return -1

def _pass2_path(cand_i, cand_j, cand_cluster, cand_qual, cand_bonus,
                num_clusters, num_audio, num_video):
  """
  Pass 2's monotonic path search over the candidates from _pass2_candidates.

  The loop body is the original one. Its backpointers dict, keyed by (j, i),
  is now a (points, 5) array indexed by candidate position, and the path walk
  finds each predecessor by binary search instead of a dict lookup. Returns
  the same array the dict version built.
  """
  best_so_far = SortedList(key=lambda x:x[0])
  best_so_far.add((0, 0, -1, 0, 0))  # video_index, audio_desc_index, cluster_index, qual, cum_qual
  clusters_best_so_far = [(0, 0, 0, -1000) for cluster in range(num_clusters)]
  num_points = len(cand_i)
  backpointers = np.empty((num_points, 5))
  prev_cache = np.full((num_video, 5), -np.inf)
  prev_cache[0] = (0, 0, -1, 0, 0)  # video_index, audio_desc_index, cluster_index, qual, cum_qual
  # Smallest j at each audio index (the first of its run, since candidates
  # are ordered by (i, j)), then the minimum over every later index.
  min_points = np.full(num_audio, np.inf)
  if num_points:
    run_starts = np.flatnonzero(np.concatenate(([True], cand_i[1:] != cand_i[:-1])))
    min_points[cand_i[run_starts]] = cand_j[run_starts]
  forward_min = np.minimum.accumulate(min_points[::-1])[::-1].tolist()
  del min_points
  for start in range(0, num_points, _PASS2_DP_BLOCK_POINTS):
    stop = min(start + _PASS2_DP_BLOCK_POINTS, num_points)
    block = zip(range(start, stop), cand_i[start:stop].tolist(), cand_j[start:stop].tolist(),
                cand_cluster[start:stop].tolist(), cand_qual[start:stop].tolist(),
                cand_bonus[start:stop].tolist())
    for point_index, i, j, cluster_index, qual, bonus in block:
      cur_index = best_so_far.bisect_right((j,))
      prev_j, prev_i, prev_cluster_index, prev_qual, best_prev_cum_qual = best_so_far[cur_index-1]
      cluster_last = clusters_best_so_far[cluster_index]
      if cluster_last[3] >= best_prev_cum_qual:
        prev_j, prev_i, prev_qual, best_prev_cum_qual = cluster_last
        prev_cluster_index = cluster_index
      for prev_j_temp in range(max(0, int(j) - 2), int(j) + 1):
        prev_node = prev_cache[prev_j_temp].tolist()
        if cluster_index != prev_node[2]:
          prev_node[4] -= 100 + 100 * ((j - prev_node[0]) - (i - prev_node[1])) ** 2
        if prev_node[1] >= (i - 2) and \
           prev_node[0] <= j and \
           prev_node[4] >= best_prev_cum_qual:
          prev_j, prev_i, prev_cluster_index, prev_qual, best_prev_cum_qual = prev_node
      # The bonus steers the path (cum_qual) only; the stored per-node qual
      # stays the raw match quality so similarity_percent is unchanged.
      cum_qual = best_prev_cum_qual + qual + bonus
      prev_cache[int(j)] = (j, i, cluster_index, qual, cum_qual)
      cum_qual_jump = cum_qual - 1000
      if best_so_far[cur_index-1][4] < cum_qual_jump:
        while (cur_index < len(best_so_far)) and (best_so_far[cur_index][4] <= cum_qual_jump):
          del best_so_far[cur_index]
        best_so_far.add((j, i, cluster_index, qual, cum_qual_jump))
      if forward_min[i] == j and cur_index > 1:
        del best_so_far[:cur_index-1]
      cum_qual_cluster_jump = cum_qual - 50
      if cluster_last[3] < cum_qual_cluster_jump:
        clusters_best_so_far[cluster_index] = (j, i, qual, cum_qual_cluster_jump)
      backpointers[point_index] = (prev_j, prev_i, prev_cluster_index, prev_qual, best_prev_cum_qual)

  path = [best_so_far[-1]]
  while True:
    point_index = _find_pass2_point(cand_i, cand_j, path[-1][1], path[-1][0])
    if point_index < 0:
      break
    path.append(tuple(backpointers[point_index].tolist()))
  path.pop()
  path.reverse()
  return np.array(path)


# Pass 3: follow a recording whose speed bends inside pass 2's straight lines.
#
# Pass 2 pieces the map together from straight line clusters. A broadcast whose
# time compression changes within an act bends between those lines, and the map
# is off by up to the gap: Law & Order: SVU S01E07 (2026-10-16), measured by
# speech, was 0.38 s late at 17:22, inside a 33 s piece at 5.24 %, and in sync
# on either side. Pass 3 measures, every quarter second along the stretches the
# renderer replaces, how far from the map the recording's features match the
# video best, and bends the map only where strong, consistent measurements say
# it is off. A map that measures right is left exactly as pass 2 made it.
# Frames here are pass 2's, 210 a second.
REFINE_FRAMES_PER_SECOND = 210
REFINE_GRID_FRAMES = 52               # a measurement every ~0.25 s of the recording
REFINE_HALF_WINDOW_FRAMES = 105       # each sums pass 2's qual over +-0.5 s
REFINE_MAX_LAG_FRAMES = 314           # searching +-1.5 s around the map
REFINE_LAG_STEP_FRAMES = 2            # lags every 2 frames; a parabola finds the peak between them
REFINE_SUM_STEP_FRAMES = 2            # quals summed on every second frame, scaled to a full sum
REFINE_LAG_CHANGE_COST = 2.0          # path: per frame the lag moves between measurements
REFINE_LAG_COST = 0.25                # path: per frame of lag per measurement (toward the map)
REFINE_RIVAL_FRAMES = 10              # a rival peak is at least this far from the best
REFINE_ANCHOR_MARGIN = 80.0           # an anchor's best lag beats every rival by this much
REFINE_AGREE_FRAMES = 3               # and agrees this closely with the path
REFINE_ACTIVATE_FRAMES = 6.0          # ~29 ms: smaller corrections are left alone
# anchors a stretch needs, by its largest correction in frames: ~100 ms, ~300 ms, more
REFINE_EVIDENCE = ((21.0, 4), (63.0, 8), (float('inf'), 16))
REFINE_SETTLE_FRAMES = 1.0            # a stretch extends outward until the correction is this small
REFINE_MAX_EXTEND_POINTS = 8          # but by 2 s at most each side
REFINE_MIN_NODE_GAP_SECONDS = 2.1     # added nodes keep this far apart on both axes (the renderer replaces >= 2 s)
REFINE_TOLERANCE_FRAMES = 1.5         # added nodes follow the correction this closely (~7 ms)
REFINE_CHAIN_GAP_SECONDS = 2.0        # connectors shorter than this on both axes join runs into one chain
REFINE_PIN_RATE = 0.04                # a correction eased to 0 at a chain's end adds at most 4 % rate
REFINE_IMPROVEMENT = 0.8              # a bend must cut its anchors' mean error to 80 % or less
REFINE_KEEP_EVIDENCE = 0.9            # and keep a usable peak at 90 % of them
SYNC_WITHIN_MS = 40.0                 # an anchor this close confirms the map
SYNC_FAR_OFF_MS = 120.0               # an anchor this far off contradicts it


def _refine_chains(audio_desc_times, video_times, replace_mask):
  """
  (first node, last node) of each chain: a run of replaced segments, joined to
  the next run across a connector shorter than REFINE_CHAIN_GAP_SECONDS on both
  axes (pass 2's junction between two lines; the renderer's own line between
  short and long). Inside a chain a connector moves rigidly with the node before
  it, so joining runs never changes one. A real hole, where one side has
  seconds the other lacks, ends a chain.
  """
  runs = []
  start = None
  for segment, replaced in enumerate(list(replace_mask) + [False]):
    if replaced and start is None:
      start = segment
    elif not replaced and start is not None:
      runs.append([start, segment])
      start = None
  chains = []
  for first, last in runs:
    if chains:
      audio_gap = audio_desc_times[first] - audio_desc_times[chains[-1][1]]
      video_gap = video_times[first] - video_times[chains[-1][1]]
      if audio_gap < REFINE_CHAIN_GAP_SECONDS and video_gap < REFINE_CHAIN_GAP_SECONDS:
        chains[-1][1] = last
        continue
    chains.append([first, last])
  return chains


def _refine_interpolable(audio_frames, video_frames):
  """The nodes that increase on both axes, for interpolation: pass 2 can leave a
  pair a few samples backwards where two lines meet."""
  keep = [0]
  for node in range(1, len(audio_frames)):
    if audio_frames[node] > audio_frames[keep[-1]] and video_frames[node] > video_frames[keep[-1]]:
      keep.append(node)
  return audio_frames[keep], video_frames[keep]


def _refine_scores(audio_features, video_features, map_audio_frames, map_video_frames, grid_frames):
  """
  scores[point, lag]: pass 2's qual between the recording and the video, summed
  over +-REFINE_HALF_WINDOW_FRAMES around each grid point, with the video read
  at the map's position plus the lag. Returns (scores, lags in frames).

  Lags step by REFINE_LAG_STEP_FRAMES and quals are summed on every
  REFINE_SUM_STEP_FRAMES-th frame, scaled back to a full sum: the features are
  smoothed over ~15 frames, so this finds the exhaustive search's peaks for a
  quarter of the work. Both feature arrays are (frames, 3) float32.
  """
  half = REFINE_HALF_WINDOW_FRAMES
  step = REFINE_SUM_STEP_FRAMES
  lags = np.arange(-REFINE_MAX_LAG_FRAMES, REFINE_MAX_LAG_FRAMES + 1, REFINE_LAG_STEP_FRAMES)
  num_video = len(video_features)
  first_frame = int(max(0, grid_frames[0] - half))
  end_frame = int(min(len(audio_features), grid_frames[-1] + half + 1))
  frames = np.arange(first_frame, end_frame, step)
  mapped = np.interp(frames, map_audio_frames, map_video_frames)
  audio = audio_features[frames]
  window_starts = np.searchsorted(frames, grid_frames - half, side='left')
  window_ends = np.searchsorted(frames, grid_frames + half, side='right')
  scores = np.empty((len(grid_frames), len(lags)))
  for lag_index, lag in enumerate(lags):
    positions = mapped + lag
    inside = (positions >= 0) & (positions < num_video - 1)
    lower = np.clip(np.floor(positions).astype(np.int64), 0, num_video - 2)
    fraction = (positions - lower).astype(np.float32)[:, None]
    video = video_features[lower] * (1 - fraction) + video_features[lower + 1] * fraction
    quals = np.sum(-.5 - np.log10(1e-4 + np.abs(audio - video)), axis=1)
    quals = np.where(inside, quals, -50.)
    cumulative = np.concatenate(([0.], np.cumsum(quals, dtype=np.float64)))
    scores[:, lag_index] = (cumulative[window_ends] - cumulative[window_starts]) * step
  return scores, lags


def _refine_path(scores, lags):
  """
  One lag per grid point, maximising the summed scores less
  REFINE_LAG_CHANGE_COST per frame the lag moves between points and
  REFINE_LAG_COST per frame of lag at each point. The best previous lag under
  an L1 penalty comes from two running maxima, one from each end, so a step
  costs O(lags) rather than O(lags squared).
  """
  num_points, num_lags = scores.shape
  index = np.arange(num_lags)
  change_cost = REFINE_LAG_CHANGE_COST * (lags[1] - lags[0]) if num_lags > 1 else 0.
  prior = -REFINE_LAG_COST * np.abs(lags)
  totals = scores[0] + prior
  back = np.empty((num_points, num_lags), dtype=np.int32)
  back[0] = index
  for point in range(1, num_points):
    rising = totals + change_cost * index
    best_rising = np.maximum.accumulate(rising)
    from_below = np.maximum.accumulate(np.where(rising == best_rising, index, 0))
    falling = (totals - change_cost * index)[::-1]
    best_falling = np.maximum.accumulate(falling)
    from_above = (num_lags - 1) - np.maximum.accumulate(np.where(falling == best_falling, index, 0))[::-1]
    below_value = best_rising - change_cost * index
    above_value = best_falling[::-1] + change_cost * index
    use_below = below_value >= above_value
    back[point] = np.where(use_below, from_below, from_above)
    totals = scores[point] + prior + np.where(use_below, below_value, above_value)
  path = np.empty(num_points, dtype=np.int64)
  path[-1] = int(np.argmax(totals))
  for point in range(num_points - 1, 0, -1):
    path[point - 1] = back[point, path[point]]
  return path


def _refine_peaks(scores, lags, path=None):
  """
  For each grid point: the best lag in frames (a parabola through its
  neighbours places it between lag steps), how far its score beats every rival
  at least REFINE_RIVAL_FRAMES away, and whether it is an anchor: beats them by
  REFINE_ANCHOR_MARGIN, is not at the edge of the search, and, when a path is
  given, agrees with it within REFINE_AGREE_FRAMES, so a strong but isolated
  false peak is not one.
  """
  num_points, num_lags = scores.shape
  rows = np.arange(num_points)
  best = np.argmax(scores, axis=1)
  peak = scores[rows, best]
  rivals = np.abs(lags[None, :] - lags[best][:, None]) > REFINE_RIVAL_FRAMES
  margin = peak - np.where(rivals, scores, -np.inf).max(axis=1)
  lag = lags[best].astype(float)
  inner = (best > 0) & (best < num_lags - 1)
  left = scores[rows[inner], best[inner] - 1]
  right = scores[rows[inner], best[inner] + 1]
  curvature = left - 2 * peak[inner] + right
  with np.errstate(divide='ignore', invalid='ignore'):
    shift = np.where(curvature < 0, 0.5 * (left - right) / curvature, 0.)
  lag[inner] += np.clip(shift, -.5, .5) * REFINE_LAG_STEP_FRAMES
  at_edge = np.abs(lags[best]) >= REFINE_MAX_LAG_FRAMES - 5
  anchor = (margin >= REFINE_ANCHOR_MARGIN) & ~at_edge
  if path is not None:
    anchor &= np.abs(lags[best] - lags[path]) <= REFINE_AGREE_FRAMES
  return lag, margin, anchor


def _refine_running_median(values, width):
  half = width // 2
  return np.array([np.median(values[max(0, i - half):i + half + 1]) for i in range(len(values))])


def _refine_correction(lag, anchor):
  """
  The correction through the anchors at every grid point (a running median over
  them, interpolated between), and the [first, last] grid points of each
  stretch worth bending: where it reaches REFINE_ACTIVATE_FRAMES and enough
  anchors carry it (REFINE_EVIDENCE: more for a larger correction), extended
  outward until it settles.
  """
  num_points = len(lag)
  if anchor.sum() < REFINE_EVIDENCE[0][1]:
    return np.zeros(num_points), []
  curve = np.interp(np.arange(num_points), np.flatnonzero(anchor), _refine_running_median(lag[anchor], 5))
  active = np.abs(curve) >= REFINE_ACTIVATE_FRAMES
  stretches = []
  point = 0
  while point < num_points:
    if not active[point]:
      point += 1
      continue
    start = point
    while point < num_points and active[point]:
      point += 1
    end = point - 1
    largest = np.max(np.abs(curve[start:end + 1]))
    needed = next(count for limit, count in REFINE_EVIDENCE if largest <= limit)
    if anchor[start:end + 1].sum() < needed:
      continue
    # extend outward while the correction is still settling
    low, high = start, end
    while low > 0 and start - low < REFINE_MAX_EXTEND_POINTS and abs(curve[low - 1]) > REFINE_SETTLE_FRAMES:
      low -= 1
    while high < num_points - 1 and high - end < REFINE_MAX_EXTEND_POINTS and abs(curve[high + 1]) > REFINE_SETTLE_FRAMES:
      high += 1
    if stretches and low <= stretches[-1][1] + 1:
      stretches[-1][1] = high
    else:
      stretches.append([low, high])
  return curve, stretches


def _refine_stretch_correction(curve, low, high):
  """The correction for one stretch: the curve from its first grid point to its
  last, exactly 0 outside. It falls to 0 between the stretch's edge and the next
  grid point, so a slip that runs right up to a junction is corrected up to it."""
  correction = np.zeros(len(curve))
  correction[low:high + 1] = curve[low:high + 1]
  return correction


def _refine_pinned(correction, low, high):
  """
  The stretch's correction eased to 0 at the end of the chain it reaches, so
  the chain's end node, and the hole beyond it, stay where pass 2 put them. The
  ramp is long enough that the rate it adds stays under REFINE_PIN_RATE.
  """
  pinned = correction.copy()
  last_point = len(correction) - 1
  per_point = REFINE_PIN_RATE * REFINE_GRID_FRAMES
  if high == last_point:
    length = max(REFINE_MAX_EXTEND_POINTS, int(np.ceil(abs(correction[high]) / per_point)))
    start = max(low, high - length)
    pinned[start:high + 1] *= np.linspace(1., 0., high - start + 1)
  if low == 0:
    length = max(REFINE_MAX_EXTEND_POINTS, int(np.ceil(abs(correction[low]) / per_point)))
    end = min(high, low + length)
    pinned[low:end + 1] *= np.linspace(0., 1., end - low + 1)
  return pinned


def _refine_simplify(points, values, tolerance):
  """Douglas-Peucker: the indices of the points a polyline needs to stay within
  tolerance of values."""
  keep = np.zeros(len(points), dtype=bool)
  keep[0] = keep[-1] = True
  pending = [(0, len(points) - 1)]
  while pending:
    start, end = pending.pop()
    if end <= start + 1:
      continue
    chord = values[start] + (values[end] - values[start]) * (points[start + 1:end] - points[start]) / (points[end] - points[start])
    error = np.abs(values[start + 1:end] - chord)
    worst = int(np.argmax(error))
    if error[worst] > tolerance:
      middle = start + 1 + worst
      keep[middle] = True
      pending.append((start, middle))
      pending.append((middle, end))
  return list(np.flatnonzero(keep))


def _refine_spacing(audio_points, video_points, keep, min_gap):
  """Drop interior points, the cheapest first, until every neighbouring pair is
  at least min_gap apart on both axes."""
  keep = list(keep)
  while len(keep) > 2:
    gaps = np.minimum(np.diff(audio_points[keep]), np.diff(video_points[keep]))
    if gaps.min() >= min_gap:
      break
    shortest = int(np.argmin(gaps))
    candidates = [index for index in (shortest, shortest + 1) if 0 < index < len(keep) - 1]
    if not candidates:
      break
    def cost(index):
      start, end = keep[index - 1], keep[index + 1]
      span = audio_points[start:end + 1]
      chord = video_points[start] + (video_points[end] - video_points[start]) * (span - audio_points[start]) / (audio_points[end] - audio_points[start])
      return np.max(np.abs(video_points[start:end + 1] - chord))
    del keep[min(candidates, key=cost)]
  return keep


def _refine_long_segments(video_times, replace_mask):
  """Replaced segments the renderer replaces on their own length (not short ones it fills)."""
  return np.asarray(replace_mask, dtype=bool) & (np.diff(video_times) >= MIN_DURATION_TO_REPLACE_SECONDS)


def _refine_junctions(audio_desc_times, video_times, replace_mask, first, last, start_seconds, end_seconds):
  """The end nodes of the short segments (junctions between two of pass 2's lines,
  short ones the renderer fills) inside a chain that overlap a stretch."""
  long_segment = _refine_long_segments(video_times, replace_mask)
  return {node + 1 for node in range(first, last)
          if not long_segment[node]
          and audio_desc_times[node + 1] >= start_seconds and audio_desc_times[node] <= end_seconds}


def _refine_bend(audio_desc_times, video_times, replace_mask, first, last, grid_seconds, correction_seconds,
                 rigid=frozenset()):
  """
  The chain's nodes first..last, moved along the video axis by the correction
  at their place in the recording (exactly 0 outside the stretch, so those nodes
  keep their values bit for bit), with nodes added inside long replaced segments
  where the correction curves. A node listed in rigid ends a short segment that
  must keep its shape: it moves with the node before it, so that segment's
  length and rate on both axes stay as they were. A node never moves along the
  recording axis. Returns (audio, video, added).
  """
  def correction_at(seconds):
    return np.interp(seconds, grid_seconds, correction_seconds,
                     left=correction_seconds[0], right=correction_seconds[-1])
  long_segment = _refine_long_segments(video_times, replace_mask)
  audio, video, added = [], [], []
  correction = 0.
  for node in range(first, last + 1):
    if node == first or node not in rigid:
      correction = correction_at(audio_desc_times[node])
    audio.append(audio_desc_times[node])
    video.append(video_times[node] + correction)
    added.append(False)
    if node == last or not long_segment[node]:
      continue
    start, end = audio_desc_times[node], audio_desc_times[node + 1]
    if end - start < 2 * REFINE_MIN_NODE_GAP_SECONDS:
      continue
    inner = grid_seconds[(grid_seconds > start) & (grid_seconds < end)]
    if len(inner) == 0 or not np.any(correction_at(inner) != 0):
      continue
    points = np.concatenate(([start], inner, [end]))
    corrections = correction_at(points)
    corrections[0] = correction
    slope = (video_times[node + 1] - video_times[node]) / (end - start)
    bent = video_times[node] + slope * (points - start) + corrections
    keep = _refine_simplify(points, corrections, REFINE_TOLERANCE_FRAMES / REFINE_FRAMES_PER_SECOND)
    keep = _refine_spacing(points, bent, keep, REFINE_MIN_NODE_GAP_SECONDS)
    for index in keep[1:-1]:
      audio.append(float(points[index]))
      video.append(float(bent[index]))
      added.append(True)
  return np.array(audio), np.array(video), np.array(added, dtype=bool)


def _refine_splice(audio_desc_times, video_times, first, last, chain_audio, chain_video):
  """The whole map with nodes first..last replaced by the chain's new nodes."""
  audio = np.concatenate((audio_desc_times[:first], chain_audio, audio_desc_times[last + 1:]))
  video = np.concatenate((video_times[:first], chain_video, video_times[last + 1:]))
  return audio, video


def _refine_leaves_video(old_video, chain_video, video_end):
  """
  Whether a bend moves a node out of the video: before its first moment, or
  past video_end, its last. The renderer has no video sound there to replace.
  A node pass 2 itself left outside may stay where it is, but go no further.
  """
  earliest = min(0., float(np.min(old_video)))
  latest = max(video_end, float(np.max(old_video)))
  return bool(np.min(chain_video) < earliest or np.max(chain_video) > latest)


def _refine_refusal(audio_desc_times, video_times, first, last, chain_audio, chain_video, added,
                    video_end=None):
  """
  Why a bend may not be kept, or None. Node order: every neighbouring pair of
  pass-2 nodes that increased on both axes still does (a pair pass 2 left
  backwards stays as it was), and every added node sits strictly between its
  neighbours. Coverage: the recording samples the renderer places are exactly
  the same runs, to the sample. Inside the video: when video_end (the video's
  last moment, in seconds) is given, no node leaves the video.
  """
  original = np.flatnonzero(~added)
  old_audio = audio_desc_times[first:last + 1]
  old_video = video_times[first:last + 1]
  if video_end is not None and _refine_leaves_video(old_video, chain_video, video_end):
    return "outside the video"
  increased = (np.diff(old_audio) > 0) & (np.diff(old_video) > 0)
  still = (np.diff(chain_audio[original]) > 0) & (np.diff(chain_video[original]) > 0)
  if np.any(increased & ~still):
    return "node order"
  touches_added = added[1:] | added[:-1]
  if np.any(touches_added & ((np.diff(chain_audio) <= 0) | (np.diff(chain_video) <= 0))):
    return "node order"
  if first > 0 and audio_desc_times[first - 1] < old_audio[0] and video_times[first - 1] < old_video[0] \
     and not video_times[first - 1] < chain_video[0]:
    return "node order"
  if last + 1 < len(video_times) and old_audio[-1] < audio_desc_times[last + 1] \
     and old_video[-1] < video_times[last + 1] and not chain_video[-1] < video_times[last + 1]:
    return "node order"
  new_audio, new_video = _refine_splice(audio_desc_times, video_times, first, last, chain_audio, chain_video)
  if _replaced_recording_samples(new_audio, new_video) != _replaced_recording_samples(audio_desc_times, video_times):
    return "replaced samples"
  return None


def _refine_verdict(before_lag, after_lag, after_margin):
  """
  Whether a bend measured better, judged at the anchors it was built from (not
  at whichever points measure well afterwards, which could hide points the bend
  made worse): a usable peak must remain at REFINE_KEEP_EVIDENCE of them, their
  mean error must fall to REFINE_IMPROVEMENT of what it was, and none of them
  that was within SYNC_FAR_OFF_MS may end up past it (anchor by anchor, so
  fixing one bad anchor cannot pay for spoiling a good one). Returns the
  refusal reason, or None.
  """
  if len(before_lag) == 0:
    return "no anchors"
  usable = after_margin >= REFINE_ANCHOR_MARGIN / 2
  if np.mean(usable) < REFINE_KEEP_EVIDENCE:
    return "lost evidence"
  if np.mean(np.abs(after_lag)) > REFINE_IMPROVEMENT * np.mean(np.abs(before_lag)):
    return "measured no better"
  far_frames = SYNC_FAR_OFF_MS / 1000. * REFINE_FRAMES_PER_SECOND
  if np.any((np.abs(after_lag) > far_frames) & (np.abs(before_lag) <= far_frames)):
    return "measured no better"
  return None


def _refine_passthrough_verdict(line_lag, offset_lag, offset_margin):
  """
  Whether the constant offset passthrough would mux measures as well as the
  map, at the map's own anchors: a usable peak must remain at
  REFINE_KEEP_EVIDENCE of them (a weak peak that happens to sit near zero
  supports nothing), no fewer may be within SYNC_WITHIN_MS, and none within
  SYNC_FAR_OFF_MS may end up past it. Returns (ok, tally), the tally counting
  only the positions whose peak stayed usable.
  """
  usable = offset_margin >= REFINE_ANCHOR_MARGIN / 2
  tally = _sync_tally(offset_lag, usable)
  if len(line_lag) == 0 or np.mean(usable) < REFINE_KEEP_EVIDENCE:
    return False, tally
  within_frames = SYNC_WITHIN_MS / 1000. * REFINE_FRAMES_PER_SECOND
  far_frames = SYNC_FAR_OFF_MS / 1000. * REFINE_FRAMES_PER_SECOND
  if tally["within_40ms"] < int(np.sum(np.abs(line_lag) <= within_frames)):
    return False, tally
  if np.any(usable & (np.abs(offset_lag) > far_frames) & (np.abs(line_lag) <= far_frames)):
    return False, tally
  return True, tally


def _sync_tally(lag, anchor):
  error_ms = np.abs(lag[anchor]) / REFINE_FRAMES_PER_SECOND * 1000.
  return {"points": int(len(lag)), "anchors": int(np.sum(anchor)),
          "within_40ms": int(np.sum(error_ms <= SYNC_WITHIN_MS)),
          "over_120ms": int(np.sum(error_ms > SYNC_FAR_OFF_MS))}


def _sync_add(total, part):
  for key, value in part.items():
    total[key] = total.get(key, 0) + value
  return total


def sync_check_percentages(tally, video_seconds=None):
  """
  The share of points anchored, of anchors within 40 ms and over 120 ms, and
  how much of the whole video is confirmed: anchors within 40 ms, a grid step of
  the recording each, against the video's length. Points are only measured
  where the map replaces, so a recording that matches nothing but the opening
  theme another episode shares is anchored at nearly every point it has and
  confirms only the theme's minute of the video (Phineas and Ferb S02E27 against
  "The Beak", 2026-10-16: 99 % anchored, 8 % of the video confirmed).
  """
  points = tally.get("points", 0)
  anchors = tally.get("anchors", 0)
  confirmed_seconds = tally.get("within_40ms", 0) * REFINE_GRID_FRAMES / REFINE_FRAMES_PER_SECOND
  result = {**tally,
            "anchored_pct": 100. * anchors / points if points else 0.,
            "within_pct": 100. * tally.get("within_40ms", 0) / anchors if anchors else 0.,
            "over_pct": 100. * tally.get("over_120ms", 0) / anchors if anchors else 0.,
            "confirmed_seconds": confirmed_seconds}
  if video_seconds:
    result["video_seconds"] = float(video_seconds)
    result["confirmed_pct"] = min(100., 100. * confirmed_seconds / video_seconds)
  return result


def refine_alignment(audio_desc_times, video_times, audio_desc_features, video_features, median_slope=None,
                     video_end=None):
  """
  Pass 3. Returns (audio_desc_times, video_times, report): the map, bent where
  the recording measures off it and otherwise exactly as given, and a report:
  how many chains and stretches were measured and bent, why any were refused,
  "sync_check" measured on the map returned, "sync_check_line" on the map as
  given, and, when nothing was bent and the map would be muxed at a constant
  offset, whether that constant-offset map measures as well ("passthrough_ok",
  with "sync_check_passthrough").
  """
  audio_desc_times = np.asarray(audio_desc_times, dtype=float)
  video_times = np.asarray(video_times, dtype=float)
  audio_features = np.ascontiguousarray(audio_desc_features, dtype=np.float32)
  video_features = np.ascontiguousarray(video_features, dtype=np.float32)
  fps = REFINE_FRAMES_PER_SECOND
  report = {"applied": True, "chains": 0, "stretches": 0, "bent": 0, "refused": {},
            "bent_seconds": 0., "max_correction_ms": 0.,
            "line_audio_times": audio_desc_times.copy(), "line_video_times": video_times.copy()}
  replace_mask = _replace_mask(audio_desc_times, video_times)
  map_audio, map_video = _refine_interpolable(audio_desc_times * fps, video_times * fps)
  # A bend may not move a node past the video's last moment, or before 0.
  # align() gives the moment pass 2 caps its own last node at, which it reads
  # from the energy array. The features here are cut to the shortest of three
  # and can be a frame shorter than that, so their length is only the answer
  # for a caller that has no cap to give.
  if video_end is None:
    video_end = (len(video_features) - 1) / fps
  line_tally, final_tally = {}, {}
  measured = []                 # per chain: (first, last, grid frames, best lags, anchors) on the given map
  bent_chains = []              # (first, last, chain audio, chain video)
  for first, last in _refine_chains(audio_desc_times, video_times, replace_mask):
    grid = np.arange(np.ceil(audio_desc_times[first] * fps + REFINE_HALF_WINDOW_FRAMES),
                     np.floor(audio_desc_times[last] * fps - REFINE_HALF_WINDOW_FRAMES) + 1,
                     REFINE_GRID_FRAMES).astype(np.int64)
    if len(grid) < 2 * REFINE_EVIDENCE[0][1]:
      continue
    report["chains"] += 1
    scores, lags = _refine_scores(audio_features, video_features, map_audio, map_video, grid)
    lag, margin, anchor = _refine_peaks(scores, lags, _refine_path(scores, lags))
    measured.append((first, last, grid, lag, anchor))
    tally = _sync_tally(lag, anchor)
    _sync_add(line_tally, tally)
    curve, stretches = _refine_correction(lag, anchor)
    grid_seconds = grid / fps
    total = np.zeros(len(grid))
    rigid = frozenset()
    for low, high in stretches:
      report["stretches"] += 1
      correction = _refine_stretch_correction(curve, low, high)
      # Bend freely first. If that would change what the renderer replaces, keep
      # the junctions inside the stretch rigid; and at a chain's end, ease the
      # correction to 0 so the hole beyond keeps its shape too. Easing is also
      # what keeps a chain that starts or ends with the video inside it: a
      # recording 39 ms ahead of the video at its start would otherwise have
      # its first node moved to before the video begins.
      junctions = _refine_junctions(audio_desc_times, video_times, replace_mask, first, last,
                                    grid_seconds[low], grid_seconds[high])
      attempts = [(correction, rigid), (correction, rigid | junctions)]
      if low == 0 or high == len(grid) - 1:
        attempts.append((_refine_pinned(correction, low, high), rigid | junctions))
      for attempt, attempt_rigid in attempts:
        trial = total + attempt
        chain_audio, chain_video, added = _refine_bend(audio_desc_times, video_times, replace_mask,
                                                       first, last, grid_seconds, trial / fps, attempt_rigid)
        reason = _refine_refusal(audio_desc_times, video_times, first, last, chain_audio, chain_video, added,
                                 video_end=video_end)
        if reason is None:
          break
      if reason is None:
        # judge it at the anchors it was built from, around the stretch
        around = np.arange(max(low - 2, 0), min(high + 3, len(grid)))
        positions = around[anchor[around]]
        if len(positions) == 0:
          reason = "no anchors"
        else:
          new_audio, new_video = _refine_splice(audio_desc_times, video_times, first, last, chain_audio, chain_video)
          trial_audio, trial_video = _refine_interpolable(new_audio * fps, new_video * fps)
          after_scores, _ = _refine_scores(audio_features, video_features, trial_audio, trial_video, grid[positions])
          after_lag, after_margin, _ = _refine_peaks(after_scores, lags)
          reason = _refine_verdict(lag[positions], after_lag, after_margin)
      if reason is not None:
        report["refused"][reason] = report["refused"].get(reason, 0) + 1
        continue
      total = trial
      rigid = attempt_rigid
      report["bent"] += 1
      report["bent_seconds"] += float((grid[high] - grid[low]) / fps)
      report["max_correction_ms"] = max(report["max_correction_ms"], float(np.max(np.abs(attempt)) / fps * 1000))
    if not np.any(total != 0):
      _sync_add(final_tally, tally)
      continue
    chain_audio, chain_video, added = _refine_bend(audio_desc_times, video_times, replace_mask,
                                                   first, last, grid_seconds, total / fps, rigid)
    bent_chains.append((first, last, chain_audio, chain_video))
  # assemble the bent chains into the map
  refined_audio, refined_video = audio_desc_times, video_times
  for first, last, chain_audio, chain_video in reversed(bent_chains):
    refined_audio, refined_video = _refine_splice(refined_audio, refined_video, first, last, chain_audio, chain_video)
  if bent_chains and _replaced_recording_samples(refined_audio, refined_video) \
     != _replaced_recording_samples(audio_desc_times, video_times):
    # every stretch was checked on its own; this should never happen, and if it
    # does the map pass 2 made is the safe answer
    report["refused"]["assembly"] = report["refused"].get("assembly", 0) + 1
    report["bent"] = 0
    bent_chains = []
    refined_audio, refined_video = audio_desc_times, video_times
    final_tally = dict(line_tally)
  # measure the bent chains again on the map returned
  if bent_chains:
    final_audio, final_video = _refine_interpolable(refined_audio * fps, refined_video * fps)
    bent_firsts = {first for first, _, _, _ in bent_chains}
    for first, last, grid, lag, anchor in measured:
      if first not in bent_firsts:
        continue
      scores, lags = _refine_scores(audio_features, video_features, final_audio, final_video, grid)
      lag, _, anchor = _refine_peaks(scores, lags, _refine_path(scores, lags))
      _sync_add(final_tally, _sync_tally(lag, anchor))
  video_seconds = len(video_features) / fps
  report["sync_check_line"] = sync_check_percentages(line_tally, video_seconds) if line_tally else None
  report["sync_check"] = sync_check_percentages(final_tally, video_seconds) if final_tally else None
  report["passthrough_ok"] = None
  # nothing bent: would the constant offset that passthrough muxes measure as well?
  if not bent_chains and measured and median_slope is not None:
    slope = median_slope if .1 <= median_slope <= 10 else 1.
    if is_passthrough_alignment(audio_desc_times, video_times, slope):
      offset_frames = (video_times[0] - audio_desc_times[0]) * fps
      constant_audio = np.array([0., float(len(audio_features))])
      constant_video = constant_audio + offset_frames
      line_lags, offset_lags, offset_margins = [], [], []
      for _, _, grid, lag, anchor in measured:
        positions = np.flatnonzero(anchor)
        if len(positions) == 0:
          continue
        scores, lags = _refine_scores(audio_features, video_features, constant_audio, constant_video, grid[positions])
        offset_lag, offset_margin, _ = _refine_peaks(scores, lags)
        line_lags.append(lag[positions])
        offset_lags.append(offset_lag)
        offset_margins.append(offset_margin)
      if line_lags:
        ok, passthrough_tally = _refine_passthrough_verdict(
            np.concatenate(line_lags), np.concatenate(offset_lags), np.concatenate(offset_margins))
      else:
        ok, passthrough_tally = False, {"anchors": 0, "within_40ms": 0, "over_120ms": 0}
      report["passthrough_ok"] = ok
      passthrough_tally["points"] = line_tally.get("points", 0)
      report["sync_check_passthrough"] = sync_check_percentages(passthrough_tally, video_seconds)
  return refined_audio, refined_video, report


def align(video_features, audio_desc_features, video_energy, audio_desc_energy, refine=True,
          refinement=None):
  """
  Map the recording onto the video: pass 1 matches hashed features, pass 2
  pieces the map together from straight lines, and pass 3 (unless refine is
  False) bends it where the recording's speed changes inside a line. Returns
  (audio times, video times, similarity %, pass 2's path, median slope); when a
  dict is given as refinement, pass 3's report is put in it.
  """
  samples_per_node = 210 // TIMESTEPS_PER_SECOND
  hann_window_unnormed = scipy.signal.windows.hann(2*samples_per_node+1)[1:-1]
  hann_window = hann_window_unnormed / np.sum(hann_window_unnormed)
  get_mean = lambda arr: np.convolve(hann_window, arr, mode='same')
  get_uniform_norm = lambda arr: np.convolve(np.ones(hann_window.shape), arr ** 2, mode='valid') ** .5
  def get_uniform_norms(features):
    return [np.clip(get_uniform_norm(feature), .001, None) for feature in features]
  
  print("  memorizing video...        \r", end='')
  video_features_mean_sub = [feature - get_mean(feature) for feature in video_features]
  audio_desc_features_mean_sub = [feature - get_mean(feature) for feature in audio_desc_features]
  video_uniform_norms = get_uniform_norms(video_features_mean_sub)
  audio_desc_uniform_norms = get_uniform_norms(audio_desc_features_mean_sub)
  
  num_bins = 7
  bin_spacing = 6
  bins_width = (num_bins - 1) * bin_spacing + 1
  bins_start = samples_per_node - 1 - (bins_width // 2)
  bins_end = bins_start + bins_width
  video_dicts = [defaultdict(set) for feature in video_features_mean_sub]
  edges = np.array(np.meshgrid(*([np.arange(2)]*num_bins), indexing='ij')).reshape(num_bins,-1).T
  bin_offsets = []
  for edge in edges:
    bin_offset = np.array(np.meshgrid(*[np.arange(x+1) for x in edge], indexing='ij'))
    bin_offsets.append(np.dot(bin_offset.reshape(num_bins,-1)[::-1].T, 7**np.arange(num_bins)))
  
  for video_dict, feature, norm in zip(video_dicts, video_features_mean_sub, video_uniform_norms):
    bins = np.hstack([feature[bins_start+i:-bins_end+i+1, None] for i in bin_spacing * np.arange(num_bins)])
    bins /= norm[:,None]
    bins = 8 * bins + 3.3
    np.clip(bins, 0, 6, out=bins)
    bin_offset_indices = np.dot(((bins % 1) > .6), 2**np.arange(num_bins))
    bins = np.dot(np.floor(bins).astype(int), 7**np.arange(num_bins)).tolist()
    not_quiet = (video_energy[:-len(hann_window)] > .5)
    for i in np.arange(len(video_energy) - len(hann_window))[not_quiet].tolist()[::4]:
      bin = bins[i]
      for bin_offset in bin_offsets[bin_offset_indices[i]].tolist():
        video_dict[bin + bin_offset].add(i)
  
  print("  matching audio...  \r", end='')
  audio_desc_bins = []
  audio_desc_bin_offset_indices = []
  for feature, norm in zip(audio_desc_features_mean_sub, audio_desc_uniform_norms):
    bins = np.hstack([feature[bins_start+i:-bins_end+i+1, None] for i in bin_spacing * np.arange(num_bins)])
    bins /= norm[:,None]
    bins = 8 * bins + 3.5
    bins = np.floor(bins).astype(int)
    np.clip(bins, 0, 6, out=bins)
    audio_desc_bins.append(np.dot(bins, 7**np.arange(num_bins)).tolist())
  del feature
  del norm
  del bins
  
  def pairwise_intersection(set1, set2, set3):
    return (set1 & set2).union((set1 & set3), (set2 & set3))
  def triwise_intersection(set1, set2, set3, set4, set5):
    set123 = pairwise_intersection(set1, set2, set3)
    return (set123 & set4) | (set123 & set5)
  best_so_far = SortedList(key=lambda x:x[0])
  best_so_far.add((-1,-1,0))
  backpointers = {}
  not_quiet = (audio_desc_energy[:-len(hann_window)] > .5)
  for i in np.arange(len(audio_desc_energy) - len(hann_window))[not_quiet].tolist():
    match_sets = [video_dict[bins[i]] for bins, video_dict in zip(audio_desc_bins, video_dicts)]
    common = triwise_intersection(*match_sets)
    match_points = []
    for video_index in common:
      prob = 1
      for j in range(3):
        corr = np.dot(audio_desc_features_mean_sub[j][i:i+2*samples_per_node-1],
                      video_features_mean_sub[j][video_index:video_index+2*samples_per_node-1])
        corr /= audio_desc_uniform_norms[j][i] * video_uniform_norms[j][video_index]
        prob *= max(1e-8, (1 - corr))  # Naive Bayes probability
      prob = prob ** 2.9  # empirically determined, ranges from 2.5-3.4
      if prob > 1e-8:
        continue
      qual = min(50, (prob / 1e-12) ** (-1. / 3))  # remove Naive Bayes assumption
      match_points.append((video_index, qual))
    audio_desc_index = i
    for video_index, qual in sorted(match_points):
      cur_index = best_so_far.bisect_right((video_index,))
      prev_video_index, prev_audio_desc_index, prev_cum_qual = best_so_far[cur_index-1]
      cum_qual = prev_cum_qual + qual
      while (cur_index < len(best_so_far)) and (best_so_far[cur_index][2] <= cum_qual):
        del best_so_far[cur_index]
      best_so_far.add((video_index, audio_desc_index, cum_qual))
      backpointers[(video_index, audio_desc_index)] = (prev_video_index, prev_audio_desc_index)
  del video_dicts
  del video_dict
  del audio_desc_bins
  del video_features_mean_sub
  del audio_desc_features_mean_sub
  del video_uniform_norms
  del audio_desc_uniform_norms
  path = [best_so_far[-1][:2]]
  while path[-1][:2] in backpointers:
    # failsafe to prevent an infinite loop that should never happen anyways
    if len(path) > 10**8:
      raise RuntimeError("Infinite Loop Encountered!")
    path.append(backpointers[path[-1][:2]])
  path.pop()
  path.reverse()
  if len(path) < max(min(len(video_energy), len(audio_desc_energy)) / 500., 5 * 210):
    diag = diagnose_alignment_failure(video_energy, audio_desc_energy)
    raise AlignmentMismatchError(
      f"Alignment failed in pass 1 (matched only {len(path)} points). {diag['summary']}",
      diagnostic=diag,
    )
  y, x = np.array(path).T
  
  half_hann_window = hann_window[:samples_per_node-1] / np.sum(hann_window[:samples_per_node-1])
  half_samples_per_node = samples_per_node // 2
  fit_delay = samples_per_node + half_samples_per_node - 2
  diff_by = lambda arr, offset=half_samples_per_node: arr[offset:] - arr[:-offset]
  def get_continuity_err(x, y, deriv=False):
    x_smooth_future = np.convolve(x, half_hann_window, mode='valid')
    y_smooth_future = np.convolve(y, half_hann_window, mode='valid')
    slopes_future = diff_by(y_smooth_future) / diff_by(x_smooth_future)
    offsets_future = y_smooth_future[:-half_samples_per_node] - \
                     x_smooth_future[:-half_samples_per_node] * slopes_future
    x_smooth_past = np.convolve(x, half_hann_window[::-1], mode='valid')
    y_smooth_past = np.convolve(y, half_hann_window[::-1], mode='valid')
    slopes_past = diff_by(y_smooth_past) / diff_by(x_smooth_past)
    offsets_past = y_smooth_past[half_samples_per_node:] - \
                   x_smooth_past[half_samples_per_node:] * slopes_past
    continuity_err = np.full(len(x) - (1 if deriv else 0), np.inf)
    fit_delay_offset = fit_delay - (1 if deriv else 0)
    continuity_err[:-fit_delay_offset] = np.abs(slopes_future * x[:-fit_delay] + \
                                                offsets_future - y[:-fit_delay])
    continuity_err[fit_delay_offset:] = np.minimum(continuity_err[fit_delay_offset:],
                                                   np.abs(slopes_past * x[fit_delay:] + \
                                                          offsets_past - y[fit_delay:]))
    return continuity_err
  
  print("  refining match: pass 1 of 2...\r", end='')
  continuity_err = get_continuity_err(x, y)
  errs = (continuity_err < 3)
  x = x[errs]
  y = y[errs]
  
  audio_desc_features_scaled = []
  video_features_scaled = []
  for video_feature, audio_desc_feature in zip(video_features, audio_desc_features):
    audio_desc_feature_std = np.std(audio_desc_feature)
    # A zero-variance feature (constant/silent audio band) makes the two
    # divisions below produce inf/NaN and poisons the L1 slope fit with
    # garbage coordinates. Such a feature carries no alignment signal, so fall
    # back to a unit scale and let it contribute nothing rather than explode.
    if not np.isfinite(audio_desc_feature_std) or audio_desc_feature_std < 1e-9:
      audio_desc_feature_std = 1.0
    scale_factor = np.linalg.lstsq(video_feature[y][:,None], audio_desc_feature[x], rcond=None)[0]
    audio_desc_features_scaled.append(audio_desc_feature / audio_desc_feature_std)
    video_features_scaled.append(video_feature * scale_factor / audio_desc_feature_std)
  audio_desc_features_scaled = np.array(list(zip(*(audio_desc_features_scaled[:3]))))
  video_features_scaled = np.array(list(zip(*(video_features_scaled[:3]))))
  
  smooth_x = get_mean(x)
  smooth_y = get_mean(y)
  slopes = np.diff(smooth_y) / np.diff(smooth_x)
  offsets = smooth_y[:-1] - smooth_x[:-1] * slopes
  err_y = slopes * x[:-1] + offsets - y[:-1]
  compressed_x, compressed_y = [], []
  def extend_all(index, compress=False, num=70):
    compressed_x.extend([np.mean(x[index:index+num])] if compress else x[index:index+num])
    compressed_y.extend([np.mean(y[index:index+num])] if compress else y[index:index+num])
  # Head + body + tail compression of the x/y arrays. The body loop walks in
  # 70-sample strides starting at 10; the tail extend below picks up whatever
  # sits past the last full stride. Pre-seeding `last_i` to (loop_start -
  # stride) keeps the tail correct when the loop range is empty (very short
  # inputs), where otherwise `i` would be unbound and the tail would crash
  # with NameError instead of returning a clean AlignmentMismatchError.
  HEAD_LEN = 10
  STRIDE = 70
  TAIL_GAP = 80  # loop stops STRIDE+TAIL_GAP samples before len(x)
  extend_all(0, num=HEAD_LEN)
  last_i = HEAD_LEN - STRIDE
  for i in range(HEAD_LEN, len(x) - TAIL_GAP, STRIDE):
    extend_all(i, compress=np.all(np.abs(err_y[i:i + STRIDE]) < 3))
    last_i = i
  extend_all(last_i + STRIDE)
  
  x = compressed_x
  y = compressed_y
  
  match_dict = defaultdict(list)
  x_unique = [-1]
  for audio_desc_index, video_index in zip(x, y):
    match_dict[audio_desc_index].append(video_index)
    if audio_desc_index != x_unique[-1]:
      x_unique.append(audio_desc_index)
  x = np.array(x_unique[1:])
  y = np.array([np.mean(match_dict[audio_desc_index]) for audio_desc_index in x])
  
  # L1-Minimization to solve the alignment problem using a linear program
  # the absolute value functions needed for "absolute error" can be represented
  # in a linear program by splitting variables into positive and negative pieces
  # and constraining each to be positive (done by default in scipy's linprog)
  num_fit_points = len(x)
  x_diffs = np.diff(x)
  y_diffs = np.diff(y)
  jump_cost_base = 10.
  jump_costs = np.full(num_fit_points - 1, jump_cost_base)
  continuity_err = get_continuity_err(x, y, deriv=True)
  jump_costs /= np.maximum(1, np.sqrt(continuity_err / 3.))
  rate_change_jump_costs = np.full(num_fit_points - 1, .001)
  rate_change_costs = np.full(num_fit_points - 2, jump_cost_base * 4000)
  shot_noise_costs = np.full(num_fit_points, .01)
  shot_noise_jump_costs = np.full(num_fit_points - 1, 3)
  shot_noise_bound = 2.
  c = np.hstack([np.ones(2 * num_fit_points),
                 jump_costs,
                 jump_costs,
                 shot_noise_costs,
                 shot_noise_costs,
                 shot_noise_jump_costs,
                 shot_noise_jump_costs,
                 rate_change_jump_costs,
                 rate_change_jump_costs,
                 rate_change_costs,
                 rate_change_costs,
                 [0,]])
  fit_err_coeffs = scipy.sparse.diags([-1. / x_diffs,
                                        1. / x_diffs],
                                      offsets=[0,1],
                                      shape=(num_fit_points - 1, num_fit_points)).tocsc()
  jump_coeffs = scipy.sparse.diags([ 1. / x_diffs],
                                   offsets=[0],
                                   shape=(num_fit_points - 1, num_fit_points - 1)).tocsc()
  A_eq1 = scipy.sparse.hstack([ fit_err_coeffs,
                               -fit_err_coeffs,
                                jump_coeffs,
                               -jump_coeffs,
                                scipy.sparse.csc_matrix((num_fit_points - 1, 2 * num_fit_points)),
                                jump_coeffs,
                               -jump_coeffs,
                                jump_coeffs,
                               -jump_coeffs,
                                scipy.sparse.csc_matrix((num_fit_points - 1, 2 * num_fit_points - 4)),
                                np.ones((num_fit_points - 1, 1))])
  A_eq2 = scipy.sparse.hstack([ scipy.sparse.csc_matrix((num_fit_points - 1, 4 * num_fit_points - 2)),
                                scipy.sparse.diags([-1., 1.], offsets=[0, 1],
                                                   shape=(num_fit_points - 1, num_fit_points)).tocsc(),
                                scipy.sparse.diags([1., -1.], offsets=[0, 1],
                                                   shape=(num_fit_points - 1, num_fit_points)).tocsc(),
                               -scipy.sparse.eye(num_fit_points - 1),
                                scipy.sparse.eye(num_fit_points - 1),
                                scipy.sparse.csc_matrix((num_fit_points - 1, 4 * num_fit_points - 6)),
                                scipy.sparse.csc_matrix((num_fit_points - 1, 1))])
  slope_change_coeffs = scipy.sparse.diags([-1. / x_diffs[:-1],
                                             1. / x_diffs[1:]],
                                           offsets=[0,1],
                                           shape=(num_fit_points - 2, num_fit_points - 1)).tocsc()
  A_eq3 = scipy.sparse.hstack([scipy.sparse.csc_matrix((num_fit_points - 2, 8 * num_fit_points - 4)),
                               slope_change_coeffs,
                               -slope_change_coeffs,
                               -scipy.sparse.eye(num_fit_points - 2),
                               scipy.sparse.eye(num_fit_points - 2),
                               scipy.sparse.csc_matrix((num_fit_points - 2, 1))])
  A_eq = scipy.sparse.vstack([A_eq1, A_eq2, A_eq3])
  b_eq = y_diffs / x_diffs
  b_eq = np.hstack((b_eq, np.zeros(2 * num_fit_points - 3)))
  bounds = [[0, None]] * (4 * num_fit_points - 2) + \
           [[0, shot_noise_bound]] * (2 * num_fit_points) + \
           [[0, None]] * (6 * num_fit_points - 8) + \
           [[None, None]]
  fit = scipy.optimize.linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs-ds')
  # if dual simplex solver encounters numerical problems, retry with interior point solver
  if not fit.success and fit.status == 4:
    fit = scipy.optimize.linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs-ipm')
  if not fit.success:
    print(fit)
    raise RuntimeError("Smooth Alignment L1-Min Optimization Failed!")
  
  # combine positive and negative components of variables
  fit_err = fit.x[                  :  num_fit_points  ] - \
            fit.x[  num_fit_points  :2*num_fit_points  ]
  slope_jumps = fit.x[8*num_fit_points-4: 9*num_fit_points-5] - \
                fit.x[9*num_fit_points-5:10*num_fit_points-6]
  median_slope = fit.x[-1]
  slopes = median_slope + (slope_jumps / x_diffs)
  
  # subtract fit errors from nodes to retrieve the smooth fit's coordinates
  smooth_path = [(x, y) for x,y in zip(x, y - fit_err)]
  
  print("  refining match: pass 2 of 2...\r", end='')
  slopes_plus_ends = np.hstack((slopes[:1], slopes, slopes[-1:]))
  extensions = []
  extend_radius = 210 * 30  # +/- 30 seconds
  video_interp = scipy.interpolate.make_interp_spline(np.arange(len(video_features_scaled)),
                                                      video_features_scaled, k=1)
  colinear_dict = defaultdict(list)
  for i, (x, y) in enumerate(smooth_path):
    for slope in slopes_plus_ends[i:i+2]:
      if (slope < .1) or (slope > 10):
        continue
      offset = y - slope * x
      colinear_dict[(round(slope, 6), int(round(offset, 0)))].append((x, y))
  line_clusters = []
  added_keys = set()
  for (slope, offset), indices in sorted(colinear_dict.items(), key=lambda x: -len(x[1])):
    if (slope, offset) in added_keys:
      continue
    line_clusters.append(indices)
    added_keys.add((slope, offset))
    del colinear_dict[(slope, offset)]
    for (slope2, offset2), indices2 in list(colinear_dict.items()):
      if (abs(indices2[ 0][1] - (indices2[ 0][0] * slope + offset)) < 3) and \
         (abs(indices2[-1][1] - (indices2[-1][0] * slope + offset)) < 3):
        line_clusters[-1].extend(colinear_dict[(slope2, offset2)])
        added_keys.add((slope2, offset2))
        del colinear_dict[(slope2, offset2)]
  line_clusters = [sorted(cluster) for cluster in line_clusters]
  line_clusters = [x for x in line_clusters if (abs(x[0][0] - x[-1][0]) > 10) and len(x) > 5]
  
  for i, cluster in enumerate(line_clusters):
    x, y = np.array(cluster).T
    linear_fit = np.linalg.lstsq(np.hstack((np.ones((len(x), 1)), x[:, None])), y, rcond=None)[0]
    line_clusters[i] = (x, linear_fit[0], linear_fit[1])
  
  def get_x_limits(x, offset, slope, extend_horiz=extend_radius, buffer_vert=4):
    limits = (max(int(x[0])  - extend_horiz, 0),
              min(int(x[-1]) + extend_horiz, len(audio_desc_features_scaled) - 1))
    limits = (max(limits[0], int(np.ceil((buffer_vert - offset) / slope))),
              min(limits[1], int(np.floor((len(video_features_scaled) - buffer_vert - offset) / slope))))
    return limits
  def get_audio_video_matches(limits, slope, offset):
    x = np.arange(*limits)
    y = slope * x + offset
    audio_match = audio_desc_features_scaled[slice(*limits)]
    video_match = video_interp(y)
    return x, y, audio_match, video_match
  
  audio_desc_max_energy = np.max(audio_desc_features_scaled[:,0])
  video_max_energy = np.max(video_features_scaled[:,0])
  cand_xs, cand_ys, cand_cluster_ids, cand_quals, cand_bonuses = [], [], [], [], []
  for cluster_index, (x, offset, slope) in enumerate(line_clusters):
    confirmed_x = np.round(x).astype(int)
    limits = get_x_limits(x, offset, slope, extend_horiz=0)
    if limits[1] < limits[0] + 5:
      continue
    if limits[1] > limits[0] + 100:
      x, y, audio_match, video_match = get_audio_video_matches(limits, slope, offset)
      video_match_err = audio_match[1:-1] - video_match[1:-1]
      valid_matches = np.mean(video_match_err, axis=-1) < 0.1
      if np.count_nonzero(valid_matches) > 50:
        video_match_diff = (video_match[2:] - video_match[:-2]) / 2.
        video_match_err = video_match_err[valid_matches]
        video_match_diff = video_match_diff[valid_matches]
        x_valid = x[1:-1][valid_matches][:,None]
        A = video_match_diff.reshape(-1,1)
        linear_fit, residual, _, _ = np.linalg.lstsq(A, video_match_err.flat, rcond=None)
        explained_err_ratio = 1 - (residual / np.sum(video_match_err ** 2))
        stds_above_noise_mean = np.sqrt(explained_err_ratio * np.prod(video_match_err.shape)) - 1.
        if stds_above_noise_mean > 8 and abs(linear_fit[0]) < 2:
          offset += linear_fit[0]
    limits = get_x_limits(x, offset, slope)
    x, y, audio_match, video_match = get_audio_video_matches(limits, slope, offset)
    quals = np.sum(-.5 - np.log10(1e-4 + np.abs(audio_match - video_match)), axis=1)
    quals *= np.clip(video_match[:,0] + 2.5 - video_max_energy, 0, 1)
    quals += np.clip(audio_match[:,0] + 2.5 - audio_desc_max_energy, 0, 1) * .1
    energy_diffs = audio_match[:,0] - video_match[:,0]
    bonuses = confirmed_match_bonuses(confirmed_x, limits[0], len(x))
    cand_xs.append(x)
    cand_ys.append(y)
    cand_cluster_ids.append(np.full(len(x), cluster_index, dtype=np.int64))
    cand_quals.append(quals)
    cand_bonuses.append(bonuses)
  del video_interp
  candidates = _pass2_candidates(cand_xs, cand_ys, cand_cluster_ids, cand_quals, cand_bonuses)
  path = _pass2_path(*candidates, num_clusters=len(line_clusters),
                     num_audio=len(audio_desc_features_scaled), num_video=len(video_features_scaled))
  del candidates
  if len(path) < max(min(len(video_energy), len(audio_desc_energy)) / 500., 5 * 210):
    diag = diagnose_alignment_failure(video_energy, audio_desc_energy)
    raise AlignmentMismatchError(
      f"Alignment failed in pass 2 (refined to only {len(path)} points). {diag['summary']}",
      diagnostic=diag,
    )
  y, x, cluster_indices, quals, cum_quals = path.T
  
  nondescription = ((quals == 0) | (quals > .3))
  similarity_ratio_x = float(len(set(x[nondescription]))) / len(audio_desc_features_scaled)
  similarity_ratio_y = float(len(set(y[nondescription]))) / len(video_features_scaled)
  similarity_percent = 100 * max(similarity_ratio_x, similarity_ratio_y)
  
  nodes = []
  if cluster_indices[0] == cluster_indices[1]:
    nodes.append((x[0], y[0]))
  for i in range(len(x) - 1):
    if cluster_indices[i] != cluster_indices[i+1]:
      nodes.append((x[i] - .1, y[i] - .1))
      nodes.append((x[i+1] + .1, y[i+1] + .1))
  if cluster_indices[-2] == cluster_indices[-1]:
    nodes.append((x[-1], y[-1]))
  x, y = np.array(nodes).T / 210.
  
  if (x[1] - x[0]) > 2:
    slope_start = (y[1] - y[0]) / (x[1] - x[0])
    x[0] = 0
    y[0] = y[1] - (x[1] * slope_start)
    if y[0] < 0:
      x[0] = x[1] - (y[1] / slope_start)
      y[0] = 0
  # the video's last moment: the last node is capped here, and pass 3 is held to it too
  video_end = (len(video_energy) - 1) / 210.
  if (x[-1] - x[-2]) > 2:
    slope_end = (y[-1] - y[-2]) / (x[-1] - x[-2])
    x[-1] = ((len(audio_desc_energy) - 1) / 210.)
    y[-1] = y[-2] + ((x[-1] - x[-2]) * slope_end)
    if y[-1] > video_end:
      y[-1] = video_end
      x[-1] = x[-2] + ((y[-1] - y[-2]) / slope_end)
  
  path[:,:2] /= 210.
  if refine:
    print("  refining match: pass 3...      \r", end='')
    x, y, report = refine_alignment(x, y, audio_desc_features_scaled, video_features_scaled, median_slope,
                                    video_end=video_end)
  else:
    report = {"applied": False}
  if refinement is not None:
    refinement.update(report)
  return x, y, similarity_percent, path, median_slope

# combines videos with matching audio files (e.g. audio descriptions)
# this is the main function of this script, it calls the other functions in order
def combine(video, audio, stretch_audio=False, yes=False, prepend="ad_", no_pitch_correction=False,
            output_dir=default_output_dir, alignment_dir=default_alignment_dir, dry_run=False,
            ad_language=None, audio_stream=0, no_refine=False, keep_original_default=False):
  video_files, has_audio_extensions = get_sorted_filenames(video, VIDEO_EXTENSIONS, AUDIO_EXTENSIONS)
  
  if yes == False and sum(has_audio_extensions) > 0:
    print("")
    print("One or more audio files found in video input. Was this intentional?")
    print("If not, press ctrl+c to kill this script.")
    input("If this was intended, press Enter to continue...")
    print("")
  audio_desc_files, _ = get_sorted_filenames(audio, AUDIO_EXTENSIONS)
  if len(video_files) != len(audio_desc_files):
    error_msg = ["Number of valid files in input paths are not the same.",
                 f"The video path has {len(video_files)} files",
                 f"The audio path has {len(audio_desc_files)} files"]
    raise RuntimeError("\n".join(error_msg))
  
  print("")
  ensure_folders_exist([output_dir])
  if PLOT_ALIGNMENT_TO_FILE:
    ensure_folders_exist([alignment_dir])
  
  print("")
  for (video_file, audio_desc_file) in zip(video_files, audio_desc_files):
    print(os.path.split(video_file)[1])
    print(os.path.split(audio_desc_file)[1])
    print("")
  if yes == False:
    print("Are the above input file pairings correct?")
    print("If not, press ctrl+c to kill this script.")
    input("If they are correct, press Enter to continue...")
    print("")
  
  # if ffmpeg isn't installed, install it
  if not is_ffmpeg_installed():
    if get_static_ffmpeg_version() < 3:
      print(f"  ERROR: outdated static_ffmpeg version")
      raise ImportError("static_ffmpeg must be at least version 3.0")
    print("Downloading and installing ffmpeg (media editor, 50 MB download)...")
    get_ffmpeg()
    if not is_ffmpeg_installed():
      raise RuntimeError("Failed to install ffmpeg.")
    print("Successfully installed ffmpeg.")
  
  print("Processing files:")

  for file_idx, (video_file, audio_desc_file, has_audio_extension) in enumerate(
      zip(video_files, audio_desc_files, has_audio_extensions)):
    # Output filename (and extension) is the same as input, except the prepend and directory
    output_filename = prepend + os.path.split(video_file)[1]
    output_filename = os.path.join(output_dir, output_filename)
    print(f"File {file_idx + 1}/{len(video_files)}: {os.path.split(video_file)[1]}")
    print(f" -> {output_filename}")

    if (not stretch_audio) and has_audio_extension:
      raise RuntimeError("Argument --stretch_audio is required when both inputs are audio files.")

    if os.path.exists(output_filename) and os.path.getsize(output_filename) > 1e5:
      print("   output file already exists, skipping...")
      continue

    # print warning if output file's full path is longer than Windows MAX_PATH (260)
    full_output_filename = os.path.abspath(output_filename)
    if IS_RUNNING_WINDOWS and len(full_output_filename) >= 260:
      print("  WARNING: very long output path, ffmpeg may fail...")

    num_channels = 2 if stretch_audio else 1
    if audio_stream:
      _check_audio_stream(video_file, audio_stream)
    # Sequential feature extraction: decode one file, distil its (small)
    # features, release the mapping before touching the next file. Alignment
    # itself only needs the features, so no full-length audio stays resident
    # across align(). The stretch branch re-opens the audio afterwards — an
    # instant cache hit — and only when the alignment actually needs it.
    _t = time.monotonic()
    print("  reading video file...\r", end='')
    video_arr = parse_audio_from_file(video_file, num_channels, audio_stream=audio_stream)
    video_audio_seconds = video_arr.shape[1] / AUDIO_SAMPLE_RATE
    print(f"  read video ({time.monotonic() - _t:.1f}s)          ")

    _t = time.monotonic()
    print("  computing video features... \r", end='')
    video_energy = get_energy(video_arr)
    video_zero_crossings = get_zero_crossings(video_arr)
    video_freq_bands = get_freq_bands(video_arr)
    video_features = [video_energy, video_zero_crossings] + video_freq_bands
    print(f"  computed video features ({time.monotonic() - _t:.1f}s)          ")

    del video_arr

    _t = time.monotonic()
    print("  reading audio file...       \r", end='')
    # honor_pts=False: the AD file's own timestamps are irrelevant (alignment
    # maps AD samples to video time itself), and broadcast-rip MP3s with
    # damaged PTS otherwise get silence-stuffed into a multiple of their real
    # length by the async resampler, poisoning the alignment.
    audio_desc_arr = parse_audio_from_file(audio_desc_file, num_channels, honor_pts=False)
    recording_seconds = audio_desc_arr.shape[1] / AUDIO_SAMPLE_RATE
    print(f"  read audio ({time.monotonic() - _t:.1f}s)          ")

    _t = time.monotonic()
    print("  computing audio features...\r", end='')
    audio_desc_energy = get_energy(audio_desc_arr)
    audio_desc_zero_crossings = get_zero_crossings(audio_desc_arr)
    audio_desc_freq_bands = get_freq_bands(audio_desc_arr)
    audio_desc_features = [audio_desc_energy, audio_desc_zero_crossings] + audio_desc_freq_bands
    print(f"  computed audio features ({time.monotonic() - _t:.1f}s)          ")

    del audio_desc_arr

    _t = time.monotonic()
    refinement = {}
    try:
      outputs = align(video_features, audio_desc_features, video_energy, audio_desc_energy,
                      refine=not no_refine, refinement=refinement)
    except AlignmentMismatchError as err:
      # Persist the structured failure diagnosis next to where the success
      # report would have gone (<basename>.fail.json) so an automated consumer
      # like describarr can tell the user *why* it failed (wrong episode,
      # silent AD, …) instead of a bare "alignment failed".
      if PLOT_ALIGNMENT_TO_FILE:
        _write_failure_sidecar(alignment_dir, video_file, err.diagnostic)
      raise
    audio_desc_times, video_times, similarity_percent, path, median_slope = outputs
    print(f"  aligned ({time.monotonic() - _t:.1f}s)          ")
    for line in _refinement_summary(refinement):
      print(f"  {line}")
    
    del video_energy, video_zero_crossings, video_freq_bands, video_features
    del audio_desc_energy, audio_desc_zero_crossings, audio_desc_freq_bands, audio_desc_features
    
    if similarity_percent < 20:
      print(f"  WARNING: similarity {similarity_percent:.1f}%, likely mismatched files")
    if similarity_percent > 90:
      print(f"  WARNING: similarity {similarity_percent:.1f}%, likely undescribed media")
    # PAL/NTSC sits at 0.96/1.04, so [0.1, 10] only triggers on truly broken
    # L1 fits — preventing them from corrupting subtitle retiming downstream.
    if (median_slope < .1) or (median_slope > 10):
      print("  WARNING: median slope estimation failed, output subtitles may be misaligned")
      median_slope = 1.

    # Passthrough optimisation: when the alignment is a near-identity map
    # (slope ~1.0 across every segment) skip the stretch+re-encode chain
    # entirely and mux the AD bit-perfect with at most a constant
    # itsoffset. Saves the only audible quality step in the pipeline for
    # same-rate content.
    passthrough_offset = video_times[0] - audio_desc_times[0]
    # The map's shape first (cheap); only a recording that could pass through
    # has its stored timing read, and both are then judged on that copy.
    can_passthrough = _passthrough_decision(audio_desc_times, video_times, median_slope, stretch_audio,
                                            has_audio_extension, refinement)
    if can_passthrough:
      copied_span = _copied_stream_span(audio_desc_file)
      can_passthrough = _passthrough_decision(audio_desc_times, video_times, median_slope, stretch_audio,
                                              has_audio_extension, refinement,
                                              recording_seconds=recording_seconds,
                                              video_audio_seconds=video_audio_seconds,
                                              copied_span=copied_span)
      if not can_passthrough:
        if not _copy_matches_decode(copied_span, recording_seconds):
          print(f"  rendering, not passing the recording through: its stored timing "
                f"(lead, span, drift) {copied_span} does not match its {recording_seconds:.1f}s of sound")
        else:
          start_gap, end_gap = _passthrough_end_gaps(audio_desc_times, video_times, copied_span[0],
                                                     copied_span[1], video_audio_seconds)
          print(f"  rendering, not passing the recording through: it would start {start_gap:.1f}s "
                f"after and stop {end_gap:.1f}s before the video's own sound")
    # Use a sibling temp path so a crashed/interrupted ffmpeg run can't leave
    # a >100KB stub at output_filename that the skip-existing check upstream
    # would treat as success on the next run. Atomic-rename on success.
    out_dir_for_tmp = os.path.dirname(output_filename) or '.'
    tmp_output_filename = os.path.join(out_dir_for_tmp, f'.tmp.{os.path.basename(output_filename)}')

    def _atomic_finalize():
      # Move sibling .tmp into place; called only on successful ffmpeg exit.
      os.replace(tmp_output_filename, output_filename)

    def _cleanup_tmp():
      if os.path.exists(tmp_output_filename):
        try:
          os.remove(tmp_output_filename)
        except OSError:
          pass

    if can_passthrough:
      print(f"  passthrough mux (slope ~1.0, offset {passthrough_offset:+.3f}s)")
      if dry_run:
        print(f"  [dry run] would write: {output_filename}")
      else:
        try:
          write_passthrough_media_to_disk(tmp_output_filename, video_file, audio_desc_file,
                                           video_offset=passthrough_offset,
                                           ad_language=ad_language, audio_stream=audio_stream,
                                           keep_original_default=keep_original_default)
          _atomic_finalize()
        except Exception:
          _cleanup_tmp()
          raise
    elif stretch_audio:
      # The passes below (gain match, segment replacement, peak limit) mutate
      # audio in place. Mutating the read-only decode-cache mappings would
      # permanently corrupt cached audio, so the stretch path works on
      # disk-backed scratch copies beside the output temp file. Re-parsing
      # here is an instant cache hit; scratch files are removed on every
      # exit path.
      scratch_paths = []
      try:
        video_arr, scratch_path = _writable_scratch_copy(
            parse_audio_from_file(video_file, num_channels, audio_stream=audio_stream),
            out_dir_for_tmp, 'video')
        scratch_paths.append(scratch_path)
        # honor_pts must match the feature-pass decode above so this re-parse
        # is the intended cache hit (same key) and stretches the same samples.
        audio_desc_arr, scratch_path = _writable_scratch_copy(
            parse_audio_from_file(audio_desc_file, num_channels, honor_pts=False),
            out_dir_for_tmp, 'ad')
        scratch_paths.append(scratch_path)

        # Per-channel std using the variance-decomposition identity, without
        # allocating an (channels, samples) diff array. Float64 accumulation
        # prevents precision drift on long clips, and `maximum(..., 0.0)`
        # guards against negative-inside-sqrt for DC-offset / constant signals
        # which would otherwise produce NaN and silently poison every sample
        # of the muxed output.
        def low_ram_std(arr):
          n = arr.shape[1]
          sums = np.sum(arr, axis=1, dtype=np.float64)
          sumsq = np.einsum('ij,ij->i', arr, arr, dtype=np.float64)
          mean = sums / n
          var = np.maximum(sumsq / n - mean * mean, 0.0)
          return np.sqrt(var)

        # Rescale RMS intensity of AD to match video, applying ONE scalar gain
        # to all channels rather than per-channel ratios. Per-channel scaling
        # destroys the AD's stereo image whenever the video's L/R energy
        # balance differs from the AD's: e.g. a 5.1 video downmixed to stereo
        # often has surround content shifted toward one side, which would pan
        # the narrator's voice toward the other side after a per-channel
        # rescale.
        video_stds = low_ram_std(video_arr)
        ad_stds = low_ram_std(audio_desc_arr)
        ad_level = float(np.mean(ad_stds))
        if ad_level < 1.0:
          # AD audio is effectively silent (RMS < 1 int16 unit). Skipping gain
          # match prevents inf/NaN from corrupting the mux; the alignment that
          # produced these times will fail downstream anyway, but at least the
          # original video audio is left intact.
          print(f"  WARNING: AD audio near-silent (RMS {ad_level:.2f}), skipping gain match")
        else:
          gain = float(np.mean(video_stds)) / ad_level
          # Clamp pathological gains. Real-world AD vs broadcast video sits
          # within roughly 0.1x-10x; anything beyond that is a sign the AD or
          # the source is degenerate and we shouldn't blow out the output.
          gain = max(0.01, min(100.0, gain))
          total = audio_desc_arr.shape[1]
          for start in range(0, total, _BOUNDED_PASS_FRAMES):
            stop = min(start + _BOUNDED_PASS_FRAMES, total)
            audio_desc_arr[:, start:stop] *= gain
            audio_desc_arr.flush()

        replace_aligned_segments(video_arr, audio_desc_arr, audio_desc_times, video_times, no_pitch_correction,
                                 scratch_dir=out_dir_for_tmp)
        del audio_desc_arr

        # Sanitise non-finite samples BEFORE computing the peak: a single
        # NaN/inf would make `peak` non-finite, `peak > limit` would evaluate
        # to False or True with garbage `limit/peak`, and the int16 cast at
        # output write time would emit undefined samples (loud digital pops).
        # Zero the offending samples — they're either rare interpolation
        # residue (silent, OK) or evidence of a pathological alignment we
        # shouldn't be muxing anyway (preferable to a loud glitch).
        #
        # Both this and the peak limit run in bounded slices: the full-array
        # isfinite mask and np.abs copy were each the size of the movie's
        # audio. Per-slice maxima reduce to the identical global peak and the
        # scale is a single scalar, so output samples are unchanged.
        bad = 0
        peak = 0.0
        total = video_arr.shape[1]
        for start in range(0, total, _BOUNDED_PASS_FRAMES):
          stop = min(start + _BOUNDED_PASS_FRAMES, total)
          chunk = video_arr[:, start:stop]
          finite_mask = np.isfinite(chunk)
          if not finite_mask.all():
            bad += chunk.size - int(finite_mask.sum())
            chunk[~finite_mask] = 0.0
          peak = max(peak, float(np.max(np.abs(chunk))))
        if bad:
          print(f"  WARNING: zeroing {bad} non-finite sample(s) before peak limit")

        # Prevent peaking by attenuating to within ±32,766 if and only if the
        # signal already exceeds that range. Unconditionally scaling to peak
        # would raise the *whole episode's* gain whenever the loudest sample
        # is below full-scale, and lower it whenever a single seam crossfade
        # produced a transient overshoot — both perceived as inconsistent
        # loudness vs. the original.
        limit = 2**15 - 2.0
        if peak > limit:
          scale = limit / peak
          for start in range(0, total, _BOUNDED_PASS_FRAMES):
            stop = min(start + _BOUNDED_PASS_FRAMES, total)
            video_arr[:, start:stop] *= scale
            video_arr.flush()

        if dry_run:
          print(f"  [dry run] would write: {output_filename}")
          del video_arr
        else:
          print("  processing output file...                   \r", end='')
          try:
            write_replaced_media_to_disk(tmp_output_filename, video_arr, None if has_audio_extension else video_file,
                                         median_slope=median_slope, ad_language=ad_language,
                                         audio_stream=audio_stream,
                                         keep_original_default=keep_original_default)
            _atomic_finalize()
          except Exception:
            _cleanup_tmp()
            raise
          finally:
            del video_arr
      finally:
        for scratch_path in scratch_paths:
          try:
            os.remove(scratch_path)
          except OSError:
            pass
    else:
      video_offset = video_times[0] - audio_desc_times[0]
      # to make ffmpeg cut at the last keyframe before the audio starts, use a timestamp after it
      after_start_key_frame = get_closest_key_frame_time(video_file, video_offset)
      if dry_run:
        print(f"  [dry run] would write: {output_filename}")
      else:
        print("  processing output file...                   \r", end='')
        setts_cmd = encode_fit_as_ffmpeg_expr(audio_desc_times, video_times, video_offset)
        try:
          write_replaced_media_to_disk(tmp_output_filename, None, video_file, audio_desc_file,
                                       setts_cmd, video_offset, after_start_key_frame,
                                       median_slope=median_slope, ad_language=ad_language,
                                       audio_stream=audio_stream,
                                       keep_original_default=keep_original_default)
          _atomic_finalize()
        except Exception:
          _cleanup_tmp()
          raise
    
    if PLOT_ALIGNMENT_TO_FILE:
      plot_filename_no_ext = os.path.join(alignment_dir, os.path.splitext(os.path.split(video_file)[1])[0])
      plot_alignment(plot_filename_no_ext, path, audio_desc_times, video_times, similarity_percent,
                     median_slope, stretch_audio, no_pitch_correction, refinement=refinement,
                     passthrough=can_passthrough)
  print("All files processed.       ")

if wx is not None:
  def write_config_file(config_path, settings):
    config = configparser.ConfigParser()
    config.add_section('alignment')
    config['alignment'] = {}
    for key, value in settings.items():
      config['alignment'][key] = str(value)
    with open(config_path, 'w') as f:
      config.write(f)

  def read_config_file(config_path: Path):
    config = configparser.ConfigParser()
    config.read(config_path)
    settings = {'stretch_audio':       config.getboolean('alignment', 'stretch_audio', fallback=False),
                'prepend':             config.get('alignment', 'prepend', fallback='ad_'),
                'no_pitch_correction': config.getboolean('alignment', 'no_pitch_correction', fallback=False),
                'dry_run':             config.getboolean('alignment', 'dry_run', fallback=False),
                'output_dir':          config.get('alignment', 'output_dir', fallback=default_output_dir),
                'alignment_dir':       config.get('alignment', 'alignment_dir', fallback=default_alignment_dir)}
    if not config.has_section('alignment'):
      write_config_file(config_path, settings)
    return settings
  
  def set_tooltip(element, tip):
    element.SetToolTip(tip)
    # prevent tooltip from disappearing for 30 seconds
    tooltip_object = element.GetToolTip()
    if not tooltip_object is None:
      tooltip_object.SetAutoPop(30000)
  
  class DialogSettings(wx.Dialog):
    def __init__(self, parent, config_path, is_dark):
      wx.Dialog.__init__(self, parent, title="Settings - describealaign", size=wx.Size(450,370),
                         style=wx.DEFAULT_DIALOG_STYLE|wx.TAB_TRAVERSAL)
      # setting the GUI dialog's font causes all contained elements to inherit that font by default
      self.SetFont(wx.Font(*gui_font))
      self.SetBackgroundColour(gui_background_color_dark if is_dark else gui_background_color_light)
      
      self.text_header = wx.StaticText(self, label="Check tooltips (i.e. mouse-over text) for descriptions:")
      
      self.static_box_sizer_output = wx.StaticBoxSizer(wx.VERTICAL, self, "output_dir")
      self.dir_picker_output = wx.DirPickerCtrl(self, message="Select a folder", name="output_dir")
      set_tooltip(self.dir_picker_output, "Directory combined output media is saved to. " + \
                                          "Default is \"videos_with_ad\"")
      
      self.static_box_sizer_alignment = wx.StaticBoxSizer(wx.VERTICAL, self, "alignment_dir")
      self.dir_picker_alignment = wx.DirPickerCtrl(self, message="Select a folder", name="alignment_dir")
      set_tooltip(self.dir_picker_alignment, "Directory alignment data and plots are saved to. " + \
                                             "Default is \"alignment_plots\"")
      
      self.text_prepend = wx.StaticText(self, label="prepend:")
      self.text_ctrl_prepend = wx.TextCtrl(self, name="prepend")
      set_tooltip(self.text_ctrl_prepend, "Output file name prepend text. Default is \"ad_\"")
      
      panel_stretch_audio_no_pitch_correction = wx.Panel(self)
      
      self.checkbox_stretch_audio = wx.CheckBox(panel_stretch_audio_no_pitch_correction,
                                                label="stretch_audio", name="stretch_audio")
      set_tooltip(self.checkbox_stretch_audio, "Stretches the input audio to fit the input video. " + \
                                               "Default is to stretch the video to fit the audio. " + \
                                               "Keeps original video audio as secondary tracks. Slower " + \
                                               "and uses more RAM when enabled, long videos may cause " + \
                                               "paging or Out of Memory errors on low-RAM systems.")
      self.checkbox_stretch_audio.Bind(wx.EVT_CHECKBOX, self.update_stretch_audio_subsettings)
      
      self.checkbox_no_pitch_correction = wx.CheckBox(panel_stretch_audio_no_pitch_correction,
                                                      label="no_pitch_correction", name="no_pitch_correction")
      set_tooltip(self.checkbox_no_pitch_correction, "Skips pitch correction step when stretching audio. " + \
                                                     "Requires --stretch_audio to be set, otherwise " + \
                                                     "does nothing.")

      self.checkbox_dry_run = wx.CheckBox(panel_stretch_audio_no_pitch_correction,
                                          label="dry_run", name="dry_run")
      set_tooltip(self.checkbox_dry_run, "Run alignment and produce plots without writing output media files.")
      
      self.button_save = wx.Button(self, label="Save")
      self.button_save.Bind(wx.EVT_BUTTON, self.save_settings)
      self.button_cancel = wx.Button(self, label="Cancel")
      self.button_cancel.Bind(wx.EVT_BUTTON, lambda event: self.EndModal(0))
      
      sizer_dialog = wx.BoxSizer(wx.VERTICAL)
      sizer_output_dir = wx.BoxSizer(wx.HORIZONTAL)
      sizer_alignment_dir = wx.BoxSizer(wx.HORIZONTAL)
      sizer_prepend = wx.BoxSizer(wx.HORIZONTAL)
      sizer_stretch_audio_no_pitch_correction_outer = wx.BoxSizer(wx.HORIZONTAL)
      sizer_stretch_audio_no_pitch_correction_inner = wx.BoxSizer(wx.VERTICAL)
      sizer_save_cancel = wx.BoxSizer(wx.HORIZONTAL)
      
      # Configure layout with nested Box Sizers:
      #
      # Frame
      #   sizer_dialog
      #     text_header
      #     sizer_output_dir
      #       static_box_sizer_output
      #         dir_picker_output
      #     sizer_alignment_dir
      #       static_box_sizer_alignment
      #         dir_picker_alignment
      #     sizer_prepend
      #       text_prepend
      #       text_ctrl_prepend
      #     sizer_stretch_audio_no_pitch_correction_outer
      #       panel_stretch_audio_no_pitch_correction
      #         sizer_stretch_audio_no_pitch_correction_inner
      #           checkbox_stretch_audio
      #           checkbox_no_pitch_correction
      #           checkbox_dry_run
      #     sizer_save_cancel
      #       button_save
      #       button_cancel
      #
      self.SetSizer(sizer_dialog)
      sizer_dialog.Add(self.text_header, 0, wx.ALL, 5)
      sizer_dialog.Add(sizer_output_dir, 3, wx.LEFT|wx.RIGHT|wx.EXPAND, 2)
      sizer_dialog.Add(sizer_alignment_dir, 3, wx.LEFT|wx.RIGHT|wx.EXPAND, 2)
      sizer_dialog.Add(sizer_prepend, 3, wx.LEFT|wx.EXPAND, 5)
      sizer_dialog.Add(sizer_stretch_audio_no_pitch_correction_outer, 3, wx.LEFT|wx.EXPAND, 5)
      sizer_stretch_audio_no_pitch_correction_outer.Add(panel_stretch_audio_no_pitch_correction,
                                                        1, wx.LEFT|wx.EXPAND, 5)
      sizer_stretch_audio_no_pitch_correction_outer.Add((0, 0), 2, wx.EXPAND, 5)  # spacer
      sizer_dialog.Add(sizer_save_cancel, 5, wx.BOTTOM|wx.EXPAND, 5)
      sizer_prepend.Add(self.text_prepend, 0, wx.ALL|wx.ALIGN_CENTER_VERTICAL, 5)
      sizer_prepend.Add(self.text_ctrl_prepend, 0, wx.ALIGN_CENTER_VERTICAL, 5)
      sizer_output_dir.Add(self.static_box_sizer_output, 1, wx.LEFT|wx.RIGHT|wx.ALIGN_CENTER_VERTICAL, 5)
      self.static_box_sizer_output.Add(self.dir_picker_output, 1, wx.EXPAND)
      sizer_alignment_dir.Add(self.static_box_sizer_alignment, 1, wx.LEFT|wx.RIGHT|wx.ALIGN_CENTER_VERTICAL, 5)
      self.static_box_sizer_alignment.Add(self.dir_picker_alignment, 1, wx.EXPAND)
      panel_stretch_audio_no_pitch_correction.SetSizer(sizer_stretch_audio_no_pitch_correction_inner)
      sizer_stretch_audio_no_pitch_correction_inner.Add(self.checkbox_stretch_audio, 0, wx.ALL, 5)
      sizer_stretch_audio_no_pitch_correction_inner.Add(self.checkbox_no_pitch_correction, 0, wx.ALL, 5)
      sizer_stretch_audio_no_pitch_correction_inner.Add(self.checkbox_dry_run, 0, wx.ALL, 5)
      sizer_save_cancel.Add((0, 0), 3, wx.EXPAND, 5)  # spacer
      sizer_save_cancel.Add(self.button_save, 0, wx.ALL|wx.ALIGN_CENTER_VERTICAL, 5)
      sizer_save_cancel.Add((0, 0), 2, wx.EXPAND, 5)  # spacer
      sizer_save_cancel.Add(self.button_cancel, 0, wx.ALL|wx.ALIGN_CENTER_VERTICAL, 5)
      sizer_save_cancel.Add((0, 0), 3, wx.EXPAND, 5)  # spacer
      
      # centers GUI on the screen
      self.Centre(wx.BOTH)
      
      # cache dictionaries mapping setting names to widget setter and getter functions
      self.setting_getters = {}
      self.setting_setters = {}
      for child in itertools.chain(self.GetChildren(),
                                   panel_stretch_audio_no_pitch_correction.GetChildren()):
        child_class_name = child.GetClassName()
        child_name = child.GetName()
        if child_class_name == "wxDirPickerCtrl":
          self.setting_getters[child_name] = child.GetPath
          self.setting_setters[child_name] = child.SetPath
        if child_class_name in ["wxCheckBox"]:
          self.setting_getters[child_name] = child.GetValue
          self.setting_setters[child_name] = child.SetValue
        if child_class_name in ["wxTextCtrl"]:
          self.setting_getters[child_name] = child.GetValue
          self.setting_setters[child_name] = lambda value, child=child: child.SetValue(str(value))
      self.setting_names = self.setting_getters.keys()
      
      # initialize setting widgets to saved config values
      self.config_path = config_path
      config_file_settings = read_config_file(self.config_path)
      for setting_name in self.setting_names:
        self.setting_setters[setting_name](config_file_settings[setting_name])

      # initialize stretch_audio subsettings to be disabled/enabled
      self.update_stretch_audio_subsettings()
      
      set_background_color(self, is_dark)
      if sum(self.checkbox_stretch_audio.GetForegroundColour()[:3]) < 350:
        panel_stretch_audio_no_pitch_correction.SetBackgroundColour(gui_background_color_light)
    
    def update_stretch_audio_subsettings(self, event=None):
      subsettings = [self.checkbox_no_pitch_correction]
      if self.checkbox_stretch_audio.IsChecked():
        for subsetting in subsettings:
          subsetting.Enable()
      else:
        for subsetting in subsettings:
          subsetting.Disable()
    
    def save_settings(self, event):
      settings = {}
      for setting_name in self.setting_names:
        settings[setting_name] = self.setting_getters[setting_name]()
      write_config_file(self.config_path, settings)
      self.EndModal(0)

  class QueueWriter(io.TextIOWrapper):
    def __init__(self, queue) -> None:
      super().__init__(buffer=io.BytesIO())
      self._queue = queue
      
    def write(self, s: str) -> int:
      self._queue.put(s)
      return len(s)

  def combine_print_exceptions(print_queue, *args, **kwargs):
    writer = QueueWriter(print_queue)
    with redirect_stdout(writer), redirect_stderr(writer):
      try:
        combine(*args, **kwargs)
      except Exception:
        print("  ERROR: exception raised")
        traceback.print_exc()

  class FrameCombine(wx.Frame):
    def __init__(self, parent, config_path, video_files, audio_files, is_dark):
      wx.Frame.__init__(self, parent, title="Combining - describealaign", size=wx.Size(800,600))
      # setting the GUI frame's font causes all contained elements to inherit that font by default
      self.SetFont(wx.Font(*gui_font))
      self.SetBackgroundColour(gui_background_color_dark if is_dark else gui_background_color_light)
      # wrap all widgets within a panel to enable tab traversal (i.e. pressing tab to swap GUI focus)
      self.panel0 = wx.Panel(self, style=wx.TAB_TRAVERSAL)
      
      self.text_ctrl_output = wx.TextCtrl(self.panel0, style=wx.TE_MULTILINE|wx.TE_READONLY|wx.TE_RICH)
      
      self.button_close = wx.Button(self.panel0, label="Close")
      self.button_close.Bind(wx.EVT_BUTTON, self.attempt_close)
      # also capture other close events such as alt+f4 or clicking the X in the top corner of the frame
      self.Bind(wx.EVT_CLOSE, self.attempt_close)
      
      self.update_timer = wx.Timer(self)
      self.Bind(wx.EVT_TIMER, self.update_gui, self.update_timer)
      
      sizer_panel_outer = wx.BoxSizer(wx.VERTICAL)
      sizer_panel_inner = wx.BoxSizer(wx.VERTICAL)
      sizer_close_button = wx.BoxSizer(wx.HORIZONTAL)
      
      # Configure layout with nested Box Sizers:
      #
      # Frame
      #   sizer_panel_outer
      #     panel0
      #       sizer_panel_inner
      #         text_ctrl_output
      #         sizer_close_button
      #           button_close
      #
      self.SetSizer(sizer_panel_outer)
      sizer_panel_outer.Add(self.panel0, 1, wx.EXPAND|wx.ALL, 5)
      self.panel0.SetSizer(sizer_panel_inner)
      sizer_panel_inner.Add(self.text_ctrl_output, 1, wx.ALL|wx.EXPAND, 5)
      sizer_panel_inner.Add(sizer_close_button, 0, wx.EXPAND, 5)
      sizer_close_button.Add((0, 0), 1, wx.EXPAND, 5)  # spacer
      sizer_close_button.Add(self.button_close, 0, wx.ALL, 5)
      sizer_close_button.Add((0, 0), 1, wx.EXPAND, 5)  # spacer
      
      # centers GUI on the screen
      self.Centre(wx.BOTH)
      
      set_background_color(self, is_dark)
      
      self.config_path = config_path
      self.overwrite_last_line = False
      self.display_line('Combining media files:')
      self.text_ctrl_output.SetInsertionPoint(0)
      
      # launch combiner using settings from config file, redirecting its output to a queue
      self.print_queue = multiprocessing.Queue()
      settings = read_config_file(self.config_path)
      settings.update({'yes':True})
      self.combine_process = multiprocessing.Process(target=combine_print_exceptions,
                                                     args=(self.print_queue, video_files, audio_files),
                                                     kwargs=settings, daemon=True)
      self.combine_process.start()
      self.update_gui()
    
    def attempt_close(self, event):
      if self.combine_process.is_alive():
        dialog = wx.MessageDialog(self, "Warning: combiner is still running, stop it and close anyway?",
                                  "Warning", wx.YES_NO|wx.ICON_WARNING)
        response = dialog.ShowModal()
        if (response == wx.ID_YES):
          self.combine_process.terminate()
          self.Destroy()
        elif (response == wx.ID_NO):
          # If the EVT_CLOSE came from the OS, let the OS know it didn't succeed
          if event.GetEventType() == wx.EVT_CLOSE.evtType[0]:
            event.Veto(True)
      else:
        self.Destroy()
    
    def set_last_line_color(self, color, line_start):
      num_lines = self.text_ctrl_output.GetNumberOfLines()
      end = self.text_ctrl_output.GetLastPosition()
      self.text_ctrl_output.SetStyle(line_start, end, wx.TextAttr("black", color))
    
    def display_line(self, line):
      if self.overwrite_last_line:
        # skip the empty line following lines ending in "\r"
        if line == "":
          return
        num_lines = self.text_ctrl_output.GetNumberOfLines()
        start = self.text_ctrl_output.XYToPosition(0,num_lines-2)
        end = self.text_ctrl_output.GetLastPosition()
        self.text_ctrl_output.Remove(start, end)
        self.overwrite_last_line = False
      if line[-1:] == "\r":
        self.overwrite_last_line = True
        line = line[:-1].rstrip(' ') + "\r"
      line_start = self.text_ctrl_output.GetLastPosition()
      self.text_ctrl_output.AppendText(line)
      # highlight warnings by changing their background color to light orange
      if line[:10] == "  WARNING:":
        self.set_last_line_color(wx.Colour(255, 188, 64), line_start)
      # highlight errors by changing their background color to red
      if line[:8] == "  ERROR:":
        self.set_last_line_color(wx.Colour(255, 128, 128), line_start)
    
    def update_gui(self, event=None):
      lines = []
      while not self.print_queue.empty():
        lines.append(self.print_queue.get())
      if len(lines) > 0:
        cursor_position = self.text_ctrl_output.GetInsertionPoint()
        self.text_ctrl_output.Freeze()
        for line in lines:
          self.display_line(line)
        self.text_ctrl_output.SetInsertionPoint(cursor_position)
        self.text_ctrl_output.Thaw()
      self.update_timer.StartOnce(gui_update_interval_ms)

  def migrate_config(old_path: Optional[Path], new_path: Path) -> None:
    """
    Migrate configuration from old location.
    
    Only runs if the old_path exists but new_path does not
    """
    if new_path.exists() or not old_path or not old_path.exists():
      return
    
    old_data = old_path.read_text(encoding='utf-8')
    new_path.write_text(old_data, encoding='utf-8')
    print(f"Configuration migrated to {new_path}")
    try:
      old_path.unlink()
    except OSError as exc:
      print("Failed to remove old config:", *traceback.format_exception_only(exc))
    else:
      print("Successfully removed old config file.")

  class ListCtrlDropTarget(wx.FileDropTarget):
    def __init__(self, list_ctrl, parent_frame):
      super().__init__()
      self.list_ctrl = list_ctrl
      self.parent_frame = parent_frame
    
    def expand_folders(self, files):
      expanded_files = []
      for file in files:
        if os.path.isdir(file):
          for dir, subdirs, dir_files in os.walk(file):
            for dir_file in dir_files:
              expanded_files.append(os.path.join(dir, dir_file))
        else:
          expanded_files.append(file)
      return expanded_files
    
    def OnDropFiles(self, x, y, files):
      files = self.expand_folders(files)
      valid_file_types = self.parent_frame.list_ctrl_file_types_drop[self.list_ctrl]
      files = [file for file in files if os.path.splitext(file)[-1][1:] in valid_file_types]
      self.parent_frame.populate_list_ctrl(self.list_ctrl, natsort.os_sorted(files))
      return True

  def get_children(window):
    children = list(window.GetChildren())
    subchildren = [subchild for child in children for subchild in get_children(child)]
    return children + subchildren

  def set_background_color(window, is_dark):
    children = get_children(window)
    for window in children + [window]:
      # modifying a CheckBox converts it into a Button, which would mess with screen readers
      if isinstance(window, wx.CheckBox):
        continue
      if is_dark:
        if isinstance(window, (wx.ListCtrl, wx.TextCtrl)):
          window.SetBackgroundColour("Black")
        elif isinstance(window, wx.Button):
          window.SetBackgroundColour(tuple(x // 2 for x in gui_background_color_dark))          
        else:
          window.SetBackgroundColour(gui_background_color_dark)
      window.SetForegroundColour("White" if is_dark else "Black")

  class FrameMain(wx.Frame):
    def __init__(self, parent):
      wx.Frame.__init__(self, parent, title=f"describealaign v{__version__}", size=wx.Size(800, 500))
      # setting the GUI frame's font causes all contained elements to inherit that font by default
      self.SetFont(wx.Font(*gui_font))
      appearance = wx.SystemSettings.GetAppearance()
      self.is_dark = appearance.IsDark() or appearance.IsUsingDarkBackground()
      self.SetBackgroundColour(gui_background_color_dark if self.is_dark else gui_background_color_light)
      
      # wrap all widgets within a panel to enable tab traversal (i.e. pressing tab to swap GUI focus)
      self.panel0 = wx.Panel(self, style=wx.TAB_TRAVERSAL)
      
      self.text_header = wx.StaticText(self.panel0, label="Select media files to combine:")
      self.text_header.SetFont(self.text_header.GetFont().Scale(1.7))
      
      # Video Input selection and display row of GUI
      self.static_box_sizer_video = wx.StaticBoxSizer(wx.HORIZONTAL, self.panel0, "Video Input")
      self.list_ctrl_video = self.init_list_ctrl(self.static_box_sizer_video.GetStaticBox(),
                                                 "Drag and Drop Videos Here or Press Browse Video")
      set_tooltip(self.list_ctrl_video, "Video filenames are listed here in the sorted order they will " + \
                                        "be used as input. Drag and Drop or press Browse to overwrite.")
      self.button_browse_video = wx.Button(self.static_box_sizer_video.GetStaticBox(), label="Browse Video")
      set_tooltip(self.button_browse_video, "Select one or more video files as input.")
      self.button_browse_video.Bind(wx.EVT_BUTTON, lambda event: self.browse_files(self.list_ctrl_video))
      
      # Audio Input selection and display row of GUI
      self.static_box_sizer_audio = wx.StaticBoxSizer(wx.HORIZONTAL, self.panel0, "Audio Input")
      self.list_ctrl_audio = self.init_list_ctrl(self.static_box_sizer_audio.GetStaticBox(),
                                                 "Drag and Drop Audio Here or Press Browse Audio")
      set_tooltip(self.list_ctrl_audio, "Audio filenames are listed here in the sorted order they will " + \
                                        "be used as input. Drag and Drop or press Browse to overwrite.")
      self.button_browse_audio = wx.Button(self.static_box_sizer_audio.GetStaticBox(), label="Browse Audio")
      set_tooltip(self.button_browse_audio, "Select one or more audio files as input.")
      self.button_browse_audio.Bind(wx.EVT_BUTTON, lambda event: self.browse_files(self.list_ctrl_audio))
      
      self.button_combine = wx.Button(self.panel0, label="Combine")
      set_tooltip(self.button_combine, "Combine selected video and audio files.")
      self.button_combine.Bind(wx.EVT_BUTTON, self.open_combine)
      self.button_settings = wx.Button(self.panel0, label="Settings")
      set_tooltip(self.button_settings, "Edit settings for the GUI and algorithm.")
      self.button_settings.Bind(wx.EVT_BUTTON, self.open_settings)
      
      sizer_panel_outer = wx.BoxSizer(wx.VERTICAL)
      sizer_panel_inner = wx.BoxSizer(wx.VERTICAL)
      sizer_header = wx.BoxSizer(wx.HORIZONTAL)
      sizer_video = wx.BoxSizer(wx.HORIZONTAL)
      sizer_audio = wx.BoxSizer(wx.HORIZONTAL)
      sizer_combine_settings = wx.BoxSizer(wx.HORIZONTAL)
      
      # Configure layout with nested Box Sizers:
      #
      # Frame
      #   sizer_panel_outer
      #     panel0
      #       sizer_panel_inner
      #         sizer_header
      #           text_header
      #         sizer_video
      #           list_ctrl_video
      #           button_browse_video
      #         sizer_audio
      #           list_ctrl_audio
      #           button_browse_audio
      #         sizer_combine_settings
      #           button_combine
      #           button_settings
      #
      self.SetSizer(sizer_panel_outer)
      sizer_panel_outer.Add(self.panel0, 1, wx.EXPAND|wx.ALL, 5)
      self.panel0.SetSizer(sizer_panel_inner)
      sizer_panel_inner.Add(sizer_header, 3, wx.EXPAND, 5)
      sizer_panel_inner.Add(sizer_video, 9, wx.EXPAND, 5)
      sizer_panel_inner.Add(sizer_audio, 9, wx.TOP|wx.EXPAND, 3)
      sizer_panel_inner.Add(sizer_combine_settings, 3, wx.EXPAND, 5)
      sizer_header.Add(self.text_header, 0, wx.ALL|wx.ALIGN_CENTER_VERTICAL, 5)
      sizer_video.Add(self.static_box_sizer_video, 1, wx.LEFT|wx.RIGHT|wx.EXPAND, 3)
      self.static_box_sizer_video.Add(self.list_ctrl_video, 1, wx.BOTTOM|wx.EXPAND, 2)
      self.static_box_sizer_video.Add(self.button_browse_video, 0,
                                      wx.LEFT|wx.BOTTOM|wx.RIGHT|wx.ALIGN_CENTER_VERTICAL, 10)
      sizer_audio.Add(self.static_box_sizer_audio, 1, wx.LEFT|wx.RIGHT|wx.EXPAND, 3)
      self.static_box_sizer_audio.Add(self.list_ctrl_audio, 1, wx.BOTTOM|wx.EXPAND, 2)
      self.static_box_sizer_audio.Add(self.button_browse_audio, 0,
                                      wx.LEFT|wx.BOTTOM|wx.RIGHT|wx.ALIGN_CENTER_VERTICAL, 10)
      sizer_combine_settings.Add((0, 0), 7, wx.EXPAND, 5)  # spacer
      sizer_combine_settings.Add(self.button_combine, 0, wx.ALL|wx.ALIGN_CENTER_VERTICAL, 5)
      sizer_combine_settings.Add((0, 0), 2, wx.EXPAND, 5)  # spacer
      sizer_combine_settings.Add(self.button_settings, 0, wx.ALL|wx.ALIGN_CENTER_VERTICAL, 5)
      sizer_combine_settings.Add((0, 0), 7, wx.EXPAND, 5)  # spacer
      
      # centers GUI on the screen
      self.Centre(wx.BOTH)
      
      all_video_file_types = [('All Video File Types', '*.' + ';*.'.join(VIDEO_EXTENSIONS)),]
      all_audio_file_types = [('All Audio File Types', '*.' + ';*.'.join(AUDIO_EXTENSIONS)),]
      all_video_and_audio_file_types = [('All Video and Audio File Types',
                                         '*.' + ';*.'.join(VIDEO_EXTENSIONS | AUDIO_EXTENSIONS)),]
      self.video_file_types = [(ext, f"*.{ext}") for ext in VIDEO_EXTENSIONS]
      self.audio_file_types = [(ext, f"*.{ext}") for ext in AUDIO_EXTENSIONS]
      self.video_and_audio_file_types = self.video_file_types + self.audio_file_types
      self.video_file_types = all_video_file_types + self.video_file_types
      self.audio_file_types = all_audio_file_types + self.audio_file_types
      self.video_and_audio_file_types = all_video_file_types + all_video_and_audio_file_types + \
                                        self.video_and_audio_file_types
      self.video_file_types = '|'.join([f'{type[0]} ({type[1]})|{type[1]}' for type in self.video_file_types])
      self.audio_file_types = '|'.join([f'{type[0]} ({type[1]})|{type[1]}' for type in self.audio_file_types])
      self.video_and_audio_file_types = '|'.join([f'{type[0]} ({type[1]})|{type[1]}' for type \
                                                  in self.video_and_audio_file_types])
      
      # track the allowed file types and selected files' full paths for each List Ctrl
      self.list_ctrl_file_types_browse = {self.list_ctrl_video: self.video_and_audio_file_types,
                                          self.list_ctrl_audio: self.audio_file_types}
      self.list_ctrl_file_types_drop = {self.list_ctrl_video: VIDEO_EXTENSIONS,
                                        self.list_ctrl_audio: AUDIO_EXTENSIONS}
      self.list_ctrl_files_selected = {self.list_ctrl_video: [],
                                       self.list_ctrl_audio: []}
      
      self.config_path = self.get_config()
      
      set_background_color(self, self.is_dark)
    
    def init_list_ctrl(self, parent_panel, default_text):
      list_ctrl = wx.ListCtrl(parent_panel, style=wx.LC_NO_HEADER|wx.LC_REPORT|wx.BORDER_SUNKEN|wx.HSCROLL)
      list_ctrl.EnableSystemTheme(False)  # get rid of vertical grid lines on Windows
      list_ctrl.SetMinSize(wx.Size(-1,80))
      list_ctrl.SetDropTarget(ListCtrlDropTarget(list_ctrl, self))
      list_ctrl.InsertColumn(0, "")
      list_ctrl.InsertItem(0, default_text)
      list_ctrl.SetColumnWidth(0, wx.LIST_AUTOSIZE)
      list_ctrl.Bind(wx.EVT_CHAR, self.delete_from_list_ctrl)
      return list_ctrl
    
    def populate_list_ctrl(self, list_ctrl, files):
      self.list_ctrl_files_selected[list_ctrl] = files
      if len(files) == 0:
        files = ["No files with valid file types found"]
      list_ctrl.DeleteAllItems()
      list_ctrl.DeleteAllColumns()
      list_ctrl.InsertColumn(0, "")
      for i, file in enumerate(files):
        list_ctrl.InsertItem(i, os.path.basename(file))
      list_ctrl.SetColumnWidth(0, wx.LIST_AUTOSIZE)
    
    def browse_files(self, list_ctrl):
      dialog = wx.FileDialog(self, wildcard=self.list_ctrl_file_types_browse[list_ctrl], style=wx.FD_MULTIPLE)
      if dialog.ShowModal() == wx.ID_OK:
        files = dialog.GetPaths()
        self.populate_list_ctrl(list_ctrl, files)
    
    def delete_from_list_ctrl(self, event):
      if event.GetKeyCode() == wx.WXK_DELETE:
        list_ctrl = event.GetEventObject()
        item_index = list_ctrl.GetFirstSelected()
        if item_index == -1:
          item_index = list_ctrl.GetFocusedItem()
        items_to_delete = []
        while item_index != -1:
          items_to_delete.append(item_index)
          item_index = list_ctrl.GetNextSelected(item_index)
        for item_index in items_to_delete[::-1]:
          if len(self.list_ctrl_files_selected[list_ctrl]) != 0:
            list_ctrl.DeleteItem(item_index)
            del self.list_ctrl_files_selected[list_ctrl][item_index]
      else:
        event.Skip()
    
    def open_combine(self, event):
      video_files = self.list_ctrl_files_selected[self.list_ctrl_video]
      audio_files = self.list_ctrl_files_selected[self.list_ctrl_audio]
      if len(video_files) == 0:
        error_dialog = wx.MessageDialog(self, "Error: no video input selected.", "Error", wx.OK|wx.ICON_ERROR)
        error_dialog.ShowModal()
      elif len(audio_files) == 0:
        error_dialog = wx.MessageDialog(self, "Error: no audio input selected.", "Error", wx.OK|wx.ICON_ERROR)
        error_dialog.ShowModal()
      elif len(video_files) != len(audio_files):
        error_dialog = wx.MessageDialog(self, f"Error: different numbers of video ({len(video_files)}) " + \
                                              f"and audio ({len(audio_files)}) inputs.",
                                        "Error", wx.OK|wx.ICON_ERROR)
        error_dialog.ShowModal()
      else:
        frame_combine = FrameCombine(None, self.config_path, video_files, audio_files, self.is_dark)
        self.list_ctrl_video.SetFocus()
        frame_combine.Show()
    
    def open_settings(self, event):
      dialog_settings = DialogSettings(None, self.config_path, self.is_dark)
      dialog_settings.ShowModal()
      dialog_settings.Destroy()
    
    def get_config(self):
      config_path = platformdirs.user_config_path(appname='describealaign', appauthor=False,
                                                  ensure_exists=True) / 'config.ini'
      old_paths = [
        # Place in chronological order (oldest -> newest)
        Path(__file__).resolve().parent / 'config.ini',
        platformdirs.user_config_path(appname='describealaign', ensure_exists=True) / 'config.ini',
      ]
      # Get newest existent path
      old_config = next((file for file in reversed(old_paths) if file.exists()), None,)
      try:
        migrate_config(old_config, config_path)
      except OSError as exc:
        print(f"Error migrating old config:", *traceback.format_exception_only(exc))
        print(f"Old config left in place at {old_config}")
      return config_path

def get_version_hash(filename):
  try:
    with open(filename, 'rb') as f:
      data = f.read()
      sha_hash = hashlib.sha1(data).hexdigest()
    return sha_hash[:8]
  except Exception:
    return "None"

# Entry point for command line interaction, for example:
# > describealaign video.mp4 audio_desc.mp3
def command_line_interface():
  if len(sys.argv) < 2:
    if wx is not None:
      # No args, run gui
      print('No input arguments detected, starting GUI...')
      # the following line is necessary on MacOS X to fix the filectrlpicker
      # https://docs.wxpython.org/wx.FileDialog.html#wx-filedialog
      # https://github.com/wxWidgets/Phoenix/issues/2368
      if platform.system() == 'Darwin':
        wx.SystemOptions.SetOption('osx.openfiledialog.always-show-types', 1)
      app = wx.App()
      main_gui = FrameMain(None)
      main_gui.Show()
      app.MainLoop()
      sys.exit(0)
    else:
      print("Can't launch GUI and arguments missing.\nGUI dependencies missing.")
  
  parser = argparse.ArgumentParser(description="Replaces a video's sound with an audio description.",
                                   usage="describealaign video_file.mp4 audio_file.mp3")
  parser.add_argument("video", help='A video file or directory containing video files.',
                      nargs='?', default=None)
  parser.add_argument("audio", help='An audio file or directory containing audio files.',
                      nargs='?', default=None)
  parser.add_argument('--stretch_audio', action='store_true',
                      help='Stretches the input audio to fit the input video. ' + \
                           'Default is to stretch the video to fit the audio. ' + \
                           'Keeps original video audio as secondary tracks. Slower ' + \
                           'and uses more RAM when enabled, long videos may cause ' + \
                           'paging or Out of Memory errors on low-RAM systems.')
  parser.add_argument('--yes', action='store_true',
                      help='Auto-skips user prompts asking to verify information.')
  parser.add_argument("--prepend", default="ad_", help='Output file name prepend text. Default is "ad_"')
  parser.add_argument('--no_pitch_correction', action='store_true',
                      help='Skips pitch correction step when stretching audio. ' + \
                           'Requires --stretch_audio to be set, otherwise does nothing.')
  parser.add_argument("--output_dir", default=default_output_dir,
                      help='Directory combined output media is saved to. Default is "videos_with_ad"')
  parser.add_argument("--alignment_dir", default=default_alignment_dir,
                      help='Directory alignment data and plots are saved to. Default is "alignment_plots"')
  parser.add_argument('--dry-run', action='store_true',
                      help='Run alignment and produce plots without writing output media files.')
  parser.add_argument('--ad_language', type=ad_language_code, default=None, metavar='CODE',
                      help='ISO 639-2 language of the audio description track, e.g. eng. ' + \
                           'Default is the language of the audio track aligned against ' + \
                           '(the first, or the one --audio_stream names), when it has one.')
  parser.add_argument('--audio_stream', type=audio_stream_index, default=0, metavar='N',
                      help='Which of the video\'s audio streams to align against and fill ' + \
                           'the description\'s gaps from, counting from 0. Default 0, the ' + \
                           'first. A release whose first track is a dub needs the original\'s.')
  parser.add_argument('--keep_original_default', action='store_true',
                      help='Leave the video\'s own audio as the default track and add the ' + \
                           'description as an extra track flagged for the visually impaired. ' + \
                           'Default is to make the description the default track. The track ' + \
                           'kept as default is the one aligned against (see --audio_stream).')
  parser.add_argument('--no_refine', action='store_true',
                      help="Skips pass 3, which bends the alignment where the description's speed "
                           "changes inside one of pass 2's straight pieces (broadcast recordings "
                           "with time compression). Gives version 2.2.8's alignment.")
  parser.add_argument('--watch', action='store_true',
                      help='Watch input directories for new file pairs and process them automatically.')
  parser.add_argument('--watch-interval', type=int, default=30, metavar='SECONDS',
                      help='Seconds between directory scans in watch mode (default: 30).')
  parser.add_argument("--install-ffmpeg", action="store_true",
                      help="Install the required ffmpeg binaries and then exit. This is meant to be " + \
                           "run from a privileged installer process (e.g. OS X Installer)")
  parser.add_argument('--version', action='store_true',
                      help='Checks and prints the installed version of describealaign.')
  args = parser.parse_args()

  if args.version:
    print(f"version: {__version__}")
    if "__compiled__" in globals() or getattr(sys, 'frozen', False):
      print("running from compiled binary")
    else:
      import importlib.util
      cur_dir = os.getcwd()
      if sys.path[0] == cur_dir:
        # ignore describealaign.py in current directory
        del sys.path[0]
        installed_spec = importlib.util.find_spec('describealaign')
        sys.path = [cur_dir] + sys.path
      else:
        installed_spec = importlib.util.find_spec('describealaign')
      this_script_path = os.path.abspath(__file__)
      if installed_spec is None or (this_script_path != os.path.abspath(installed_spec.origin)):
        print("running from downloaded .py file")
      else:
        print("running from installed package")
      print(f"path: {this_script_path}")
      print(f"content hash: {get_version_hash(this_script_path)}")
  elif args.install_ffmpeg:
    # Make sure the file is world executable
    os.chmod(get_ffmpeg(), 0o755)
    os.chmod(get_ffprobe(), 0o755)
  elif args.video and args.audio:
    if args.watch:
      print(f"Watch mode active, scanning every {args.watch_interval}s. Press Ctrl+C to stop.")
      while True:
        try:
          combine(args.video, args.audio, args.stretch_audio, True, args.prepend,
                  args.no_pitch_correction, args.output_dir, args.alignment_dir, args.dry_run,
                  ad_language=args.ad_language, audio_stream=args.audio_stream,
                  no_refine=args.no_refine, keep_original_default=args.keep_original_default)
        except KeyboardInterrupt:
          print("\nWatch mode stopped.")
          break
        except Exception as e:
          print(f"  Watch: {e}")
        print(f"Watch: sleeping {args.watch_interval}s...")
        time.sleep(args.watch_interval)
    else:
      combine(args.video, args.audio, args.stretch_audio, args.yes, args.prepend,
              args.no_pitch_correction, args.output_dir, args.alignment_dir, args.dry_run,
              ad_language=args.ad_language, audio_stream=args.audio_stream,
              no_refine=args.no_refine, keep_original_default=args.keep_original_default)
  else:
    parser.print_usage()

# allows the script to be run on its own, rather than through the package, for example:
# python3 describealaign.py video.mp4 audio_desc.mp3
if __name__ == "__main__":
  multiprocessing.freeze_support()
  command_line_interface()




