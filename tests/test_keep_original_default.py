"""--keep_original_default leaves the programme's own sound as the default track (v2.3.3).

Until v2.3.3 every mux made the AD the default audio track and took the default
flag off every original track. A household that shares one library with
sighted viewers then starts every described film on the narration: Jellyfin
ignores the visual_impaired flag and breaks a tie between two tracks in the
same language with the default flag, and TV apps follow the default flag too
(describarr issue #37). With the option, the AD is still flagged
visual_impaired and titled AD, but the original track it was aligned against
stays the default.
"""
import subprocess
import sys

import numpy as np
import pytest

import describealaign as da

from test_ad_language import MUXES, _binaries, _capture, _option_values
from test_refine_pass3 import AUDIO, VIDEO

ONE_TRACK = {'audio_titles': [''], 'audio_languages': ['eng'], 'subtitle_codecs': [], 'n_attachment': 0}
TWO_TRACKS = {'audio_titles': ['', ''], 'audio_languages': ['fre', 'eng'], 'subtitle_codecs': [],
              'n_attachment': 0}
NO_AUDIO = {'audio_titles': [], 'audio_languages': [], 'subtitle_codecs': [], 'n_attachment': 0}


def _dispositions(args):
    """Every -disposition option of a compiled mux, as {stream specifier: value}."""
    found = {}
    for i, a in enumerate(args):
        if a.startswith('-disposition:'):
            found[a[len('-disposition:'):]] = args[i + 1]
    return found


@pytest.mark.parametrize('mux', MUXES)
def test_without_the_option_the_ad_is_the_default(monkeypatch, mux):
    args = _capture(monkeypatch, TWO_TRACKS, mux(ad_language='eng', audio_stream=1))
    assert _dispositions(args) == {'a:0': 'default+visual_impaired', 'a:1': '0', 'a:2': '0'}


@pytest.mark.parametrize('mux', MUXES)
def test_the_option_keeps_the_original_as_the_default(monkeypatch, mux):
    args = _capture(monkeypatch, ONE_TRACK, mux(ad_language='eng', keep_original_default=True))
    assert _dispositions(args) == {'a:0': 'visual_impaired', 'a:1': 'default'}
    # Still found as a description by a player that looks for one.
    assert _option_values(args, '-metadata:s:a:0') == ['title=AD']


@pytest.mark.parametrize('mux', MUXES)
def test_the_default_is_the_track_aligned_against(monkeypatch, mux):
    # A dub-first release: the AD was aligned against the second track, the
    # original in the AD's language, and that is the one a viewer who shares
    # the AD's language should start on.
    args = _capture(monkeypatch, TWO_TRACKS,
                    mux(ad_language='eng', audio_stream=1, keep_original_default=True))
    assert _dispositions(args) == {'a:0': 'visual_impaired', 'a:1': '0', 'a:2': 'default'}


@pytest.mark.parametrize('mux', MUXES)
def test_a_video_with_no_sound_of_its_own_keeps_the_ad_as_the_default(monkeypatch, mux):
    args = _capture(monkeypatch, NO_AUDIO, mux(ad_language='eng', keep_original_default=True))
    assert _dispositions(args) == {'a:0': 'default+visual_impaired'}


@pytest.mark.parametrize('stretch_audio, bent', [(True, 1), (True, 0), (False, 1)])
@pytest.mark.parametrize('keep', [True, False])
def test_combine_passes_the_option_to_whichever_mux_it_takes(tmp_path, monkeypatch,
                                                              stretch_audio, bent, keep):
    _binaries()
    length = 30.

    def fake_align(video_features, audio_desc_features, video_energy, audio_desc_energy,
                   refine=True, refinement=None):
        xs, ys = np.array([0., length]), np.array([0., length])
        refinement.update({"applied": True, "bent": bent, "stretches": bent, "chains": 1,
                           "refused": {}, "bent_seconds": 0., "max_correction_ms": 0.,
                           "passthrough_ok": True, "line_audio_times": xs, "line_video_times": ys,
                           "sync_check": None, "sync_check_line": None})
        return xs, ys, 70., np.zeros((4, 5)), 1.0

    seen = []

    def spy(output_filename, *args, **kwargs):
        seen.append(kwargs.get('keep_original_default'))
        with open(output_filename, 'wb') as file:
            file.write(b'x' * 200_000)

    monkeypatch.setattr(da, 'align', fake_align)
    monkeypatch.setattr(da, 'write_passthrough_media_to_disk', spy)
    monkeypatch.setattr(da, 'write_replaced_media_to_disk', spy)
    monkeypatch.setattr(da, 'replace_aligned_segments', lambda *a, **k: None)
    monkeypatch.setattr(da, 'get_closest_key_frame_time', lambda *a, **k: 0.)
    da.combine(VIDEO, AUDIO, stretch_audio=stretch_audio, yes=True,
               output_dir=str(tmp_path / 'out'), alignment_dir=str(tmp_path / 'align'),
               keep_original_default=keep)
    assert seen == [keep]


def test_the_command_line_passes_the_option(monkeypatch):
    calls = []
    monkeypatch.setattr(da, 'combine', lambda *a, **k: calls.append(k))
    monkeypatch.setattr(sys, 'argv', ['describealaign', 'video.mp4', 'audio.mp3',
                                      '--keep_original_default'])
    da.command_line_interface()
    monkeypatch.setattr(sys, 'argv', ['describealaign', 'video.mp4', 'audio.mp3'])
    da.command_line_interface()
    assert [call['keep_original_default'] for call in calls] == [True, False]


# --- the real muxer --------------------------------------------------------

def _two_track_inputs(tmp_path, extension):
    """A short video with a French dub first and the English original second."""
    ffmpeg_bin, _ = _binaries()
    video = tmp_path / f'in{extension}'
    subprocess.run([ffmpeg_bin, '-v', 'error', '-y',
                    '-f', 'lavfi', '-i', 'testsrc=size=64x48:rate=10:duration=2',
                    '-f', 'lavfi', '-i', 'sine=frequency=440:duration=2',
                    '-f', 'lavfi', '-i', 'sine=frequency=550:duration=2',
                    '-map', '0:v', '-map', '1:a', '-map', '2:a', '-c:v', 'mpeg4', '-c:a', 'aac',
                    '-metadata:s:a:0', 'language=fre', '-metadata:s:a:1', 'language=eng',
                    str(video)], check=True)
    ad = tmp_path / 'ad.m4a'
    subprocess.run([ffmpeg_bin, '-v', 'error', '-y',
                    '-f', 'lavfi', '-i', 'sine=frequency=660:duration=2',
                    '-c:a', 'aac', str(ad)], check=True)
    return video, ad


def _audio_dispositions(path):
    _, ffprobe_bin = _binaries()
    probe = da.ffmpeg.probe(str(path), cmd=ffprobe_bin)
    return [(s['disposition']['default'], s['disposition']['visual_impaired'])
            for s in probe['streams'] if s['codec_type'] == 'audio']


@pytest.mark.parametrize('extension', ['.mkv', '.mp4'])
def test_real_mux_keeps_the_original_as_the_default(tmp_path, extension):
    video, ad = _two_track_inputs(tmp_path, extension)
    out = tmp_path / f'out{extension}'
    da.write_passthrough_media_to_disk(str(out), str(video), str(ad), 0.0, ad_language='eng',
                                       audio_stream=1, keep_original_default=True)
    # (default, visual_impaired) for the AD, the dub and the original.
    assert _audio_dispositions(out) == [(0, 1), (0, 0), (1, 0)]


@pytest.mark.parametrize('extension', ['.mkv', '.mp4'])
def test_real_mux_without_the_option_is_unchanged(tmp_path, extension):
    video, ad = _two_track_inputs(tmp_path, extension)
    out = tmp_path / f'out{extension}'
    da.write_passthrough_media_to_disk(str(out), str(video), str(ad), 0.0, ad_language='eng',
                                       audio_stream=1)
    assert _audio_dispositions(out) == [(1, 1), (0, 0), (0, 0)]
