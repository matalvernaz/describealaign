"""
A container track whose decode runs longer than its file.

ffmpeg rebuilds its filter graph when a track changes format partway through:
a broadcast capture that goes from surround to stereo for a break, or an AC-3
stream whose downmix levels change. Each rebuild starts a new resampler, and
``first_pts=0`` makes it pad silence from zero up to the moment of the
change, so the decode comes out longer than the file with the sound after
each change pushed late.

The tracks here are built from generated tones. Tests that need the plain
decode to inflate skip themselves on an ffmpeg that does not do that.
"""
import hashlib
import os
import subprocess

import numpy as np
import pytest

import describealaign as da

PART_SECONDS = 3
FILE_SECONDS = 3 * PART_SECONDS

_SURROUND = ['-filter_complex',
             '[0:a]pan=5.1(side)|c0=c0|c1=c0|c2=c0|c3=0*c0|c4=c0|c5=c0[a]',
             '-map', '[a]', '-c:a', 'ac3', '-b:a', '384k']
_STEREO = ['-ac', '2', '-c:a', 'ac3', '-b:a', '192k']


def _ffmpeg(*args):
    subprocess.run([da.get_ffmpeg(), '-v', 'error', '-y', *args], check=True,
                   stdin=subprocess.DEVNULL, capture_output=True)


def _tone(path, hz, encode, seconds=PART_SECONDS):
    _ffmpeg('-f', 'lavfi', '-i', f'sine=frequency={hz}:duration={seconds}:sample_rate=48000',
            *encode, str(path))
    return path


def _joined(folder, name, parts):
    """The AC-3 *parts* end to end in one Matroska track."""
    raw = folder / f'{name}.ac3'
    with open(raw, 'wb') as out:
        for part in parts:
            out.write(part.read_bytes())
    track = folder / f'{name}.mka'
    _ffmpeg('-i', str(raw), '-c', 'copy', str(track))
    return raw, track


@pytest.fixture(scope='module')
def tracks(tmp_path_factory):
    try:
        da.get_ffmpeg()
    except Exception as error:  # no ffmpeg on this machine and no download
        pytest.skip(f'ffmpeg unavailable: {error}')
    folder = tmp_path_factory.mktemp('inflated')
    usual = _tone(folder / 'usual.ac3', 440, _SURROUND + ['-center_mixlev', '0.707'])
    other_mix = _tone(folder / 'other_mix.ac3', 440, _SURROUND + ['-center_mixlev', '0.595'])
    stereo = _tone(folder / 'stereo.ac3', 660, _STEREO)

    # Surround throughout, the middle part with other downmix levels.
    _, mixlev = _joined(folder, 'mixlev', [usual, other_mix, usual])
    # Surround, then stereo, then surround again.
    layout_raw, layout = _joined(folder, 'layout', [usual, stereo, usual])

    # Sound that starts half a second after the picture.
    lead = folder / 'lead.mkv'
    _ffmpeg('-f', 'lavfi', '-i', 'testsrc=duration=5:size=160x120:rate=25',
            '-itsoffset', '0.5', '-f', 'lavfi', '-i', 'sine=frequency=440:duration=4.5:sample_rate=48000',
            '-map', '0:v', '-map', '1:a', '-c:v', 'mpeg4', '-c:a', 'ac3', '-b:a', '192k', str(lead))
    # Sound with a one second hole in its timestamps.
    gap = folder / 'gap.mka'
    _ffmpeg('-f', 'lavfi', '-i', 'sine=frequency=440:duration=6:sample_rate=48000',
            '-af', 'aselect=not(between(t\\,2\\,3))', '-c:a', 'ac3', '-b:a', '192k', str(gap))
    # The surround-stereo-surround track, starting half a second after the picture.
    late_layout = folder / 'late_layout.mkv'
    _ffmpeg('-f', 'lavfi', '-i', f'testsrc=duration={FILE_SECONDS + 1}:size=160x120:rate=25',
            '-itsoffset', '0.5', '-i', str(layout_raw),
            '-map', '0:v', '-map', '1:a', '-c:v', 'mpeg4', '-c:a', 'copy', str(late_layout))
    # Surround, a one second hole in the timestamps, then stereo, then surround.
    listing = folder / 'hole_at_change.txt'
    listing.write_text("ffconcat version 1.0\n"
                       f"file '{usual.name}'\nduration {PART_SECONDS + 1}\n"
                       f"file '{stereo.name}'\nfile '{usual.name}'\n")
    hole_at_change = folder / 'hole_at_change.mka'
    _ffmpeg('-f', 'concat', '-safe', '0', '-i', str(listing), '-c', 'copy', str(hole_at_change))
    return {'mixlev': mixlev, 'layout': layout, 'lead': lead, 'gap': gap, 'late_layout': late_layout,
            'hole_at_change': hole_at_change}


def _seconds(arr):
    return arr.shape[1] / da.AUDIO_SAMPLE_RATE


def _plain_decode(media, tmp_path):
    """The decode as it was before the guard: one pass, start anchored."""
    target = str(tmp_path / 'plain.npy')
    da._stream_decode_to_npy(str(media), 2, target)
    return np.load(target, mmap_mode='r')


def _inflated_plain_decode(media, tmp_path):
    plain = _plain_decode(media, tmp_path)
    if _seconds(plain) < 1.5 * FILE_SECONDS:
        pytest.skip('this ffmpeg does not pad silence in where a track changes format')
    return plain


def _quietest_quarter_second(arr):
    step = da.AUDIO_SAMPLE_RATE // 4
    whole = arr.shape[1] // step * step
    blocks = np.asarray(arr[0, :whole], dtype=np.float64).reshape(-1, step)
    return float(np.sqrt((blocks ** 2).mean(axis=1)).min())


@pytest.mark.parametrize('name', ['mixlev', 'layout'])
def test_track_that_changes_format_partway_decodes_to_its_files_length(tracks, tmp_path, name):
    cache = tmp_path / 'cache'
    got = da.parse_audio_from_file(str(tracks[name]), 2, cache_dir=str(cache))
    assert isinstance(got, np.memmap) and not got.flags.writeable
    assert abs(_seconds(got) - FILE_SECONDS) < 0.2
    # The tone runs the whole way through: nowhere is a stretch of padding left in.
    assert _quietest_quarter_second(got) > 100
    # One cache entry, no leftover intermediates.
    names = os.listdir(cache)
    assert len(names) == 1 and names[0].endswith('.npy')


@pytest.mark.parametrize('name', ['mixlev', 'layout'])
def test_second_parse_hands_back_the_healed_decode(tracks, tmp_path, name):
    cache = str(tmp_path / 'cache')
    first = da.parse_audio_from_file(str(tracks[name]), 2, cache_dir=cache)
    second = da.parse_audio_from_file(str(tracks[name]), 2, cache_dir=cache)
    assert np.array_equal(first, second)
    assert abs(_seconds(second) - FILE_SECONDS) < 0.2


@pytest.mark.parametrize('name, at_least', [('lead', 4.95), ('gap', 5.95)])
def test_late_start_and_timestamp_hole_decode_as_before(tracks, tmp_path, name, at_least):
    # Padding that belongs there (up to a late start, across a hole) stays, sample for sample.
    plain = _plain_decode(tracks[name], tmp_path)
    got = da.parse_audio_from_file(str(tracks[name]), 2, cache_dir=str(tmp_path / 'cache'))
    assert _seconds(got) > at_least
    assert got.shape == plain.shape
    assert np.array_equal(got, plain)


def test_inflated_track_that_starts_late_keeps_its_first_decode(tracks, tmp_path, capsys):
    # The piecewise decode would drop the half second before the sound starts,
    # so it is not taken: the decode stays too long, for a later check to refuse.
    plain = _inflated_plain_decode(tracks['late_layout'], tmp_path)
    got = da.parse_audio_from_file(str(tracks['late_layout']), 2, cache_dir=str(tmp_path / 'cache'))
    assert np.array_equal(got, plain)
    assert 'does not start with the file' in capsys.readouterr().out


def test_hole_right_at_a_format_change_keeps_the_first_decode(tracks, tmp_path, capsys):
    # The second decode pads nothing where the format changes, so it would
    # close this hole up and leave the sound after it a second early. It
    # comes out a second short of the track's own packets and is not taken.
    plain = _inflated_plain_decode(tracks['hole_at_change'], tmp_path)
    got = da.parse_audio_from_file(str(tracks['hole_at_change']), 2, cache_dir=str(tmp_path / 'cache'))
    assert np.array_equal(got, plain)
    assert 'the first decode is kept' in capsys.readouterr().out


def test_unreadable_length_leaves_the_decode_alone(tracks, tmp_path, monkeypatch):
    plain = _inflated_plain_decode(tracks['layout'], tmp_path)
    monkeypatch.setattr(da, '_probe_file_seconds', lambda *args, **kwargs: None)
    got = da.parse_audio_from_file(str(tracks['layout']), 2, cache_dir=str(tmp_path / 'cache'))
    assert np.array_equal(got, plain)


def test_unreadable_packets_leave_the_decode_alone(tracks, tmp_path, monkeypatch):
    plain = _inflated_plain_decode(tracks['layout'], tmp_path)
    monkeypatch.setattr(da, '_copied_stream_span', lambda *args, **kwargs: None)
    got = da.parse_audio_from_file(str(tracks['layout']), 2, cache_dir=str(tmp_path / 'cache'))
    assert np.array_equal(got, plain)


def test_file_whose_stated_length_is_short_is_decoded_once(tracks, tmp_path, monkeypatch):
    # The decode runs past what the file says it is, but it is the length of
    # the track's own packets: the stated length is wrong, not the decode.
    plain = _plain_decode(tracks['gap'], tmp_path)
    monkeypatch.setattr(da, '_probe_file_seconds', lambda *args, **kwargs: 3.0)
    real = da._stream_decode_to_npy
    calls = []

    def decode(*args, **kwargs):
        calls.append(kwargs.get('anchor_start', True))
        return real(*args, **kwargs)

    monkeypatch.setattr(da, '_stream_decode_to_npy', decode)
    got = da.parse_audio_from_file(str(tracks['gap']), 2, cache_dir=str(tmp_path / 'cache'))
    assert calls == [True]
    assert np.array_equal(got, plain)


def test_failed_second_decode_keeps_the_first(tracks, tmp_path, monkeypatch):
    plain = _inflated_plain_decode(tracks['layout'], tmp_path)
    real = da._stream_decode_to_npy

    def decode(*args, **kwargs):
        if kwargs.get('anchor_start') is False:
            raise RuntimeError('ffmpeg exited 1 decoding it again')
        return real(*args, **kwargs)

    monkeypatch.setattr(da, '_stream_decode_to_npy', decode)
    cache = tmp_path / 'cache'
    got = da.parse_audio_from_file(str(tracks['layout']), 2, cache_dir=str(cache))
    assert np.array_equal(got, plain)
    names = os.listdir(cache)
    assert len(names) == 1 and names[0].endswith('.npy')


def test_second_decode_that_is_still_too_long_is_not_taken(tracks, tmp_path, monkeypatch):
    plain = _inflated_plain_decode(tracks['layout'], tmp_path)
    real = da._stream_decode_to_npy

    def decode(*args, **kwargs):
        kwargs.pop('anchor_start', None)  # the second decode comes out as long as the first
        return real(*args, **kwargs)

    monkeypatch.setattr(da, '_stream_decode_to_npy', decode)
    cache = tmp_path / 'cache'
    got = da.parse_audio_from_file(str(tracks['layout']), 2, cache_dir=str(cache))
    assert np.array_equal(got, plain)
    names = os.listdir(cache)
    assert len(names) == 1 and names[0].endswith('.npy')


def test_entry_cached_before_the_guard_is_not_handed_back(tracks, tmp_path):
    # A cache written by 2.3.1 or earlier can hold the inflated decode under
    # that version's key. It must not be served in place of a fresh decode.
    media = str(tracks['mixlev'])
    st = os.stat(media)
    old = f"{os.path.abspath(media)}|{st.st_size}|{st.st_mtime_ns}|{da.AUDIO_SAMPLE_RATE}|2"
    old_key = hashlib.sha256(old.encode('utf-8')).hexdigest()[:32]
    cache = tmp_path / 'cache'
    cache.mkdir()
    inflated = np.zeros((2, 2 * FILE_SECONDS * da.AUDIO_SAMPLE_RATE), dtype=np.float32)
    np.save(cache / f'{old_key}.npy', inflated)
    got = da.parse_audio_from_file(media, 2, cache_dir=str(cache))
    assert abs(_seconds(got) - FILE_SECONDS) < 0.2
    assert _quietest_quarter_second(got) > 100


def test_file_length_is_read_or_none(tracks, tmp_path):
    assert abs(da._probe_file_seconds(str(tracks['lead'])) - 5.0) < 0.1
    assert abs(da._probe_file_seconds(str(tracks['mixlev'])) - FILE_SECONDS) < 0.2
    bogus = tmp_path / 'not_media.mkv'
    bogus.write_bytes(b'this is not a video')
    assert da._probe_file_seconds(str(bogus)) is None
    assert da._probe_file_seconds(str(tmp_path / 'missing.mkv')) is None


def test_packet_span_of_a_videos_own_track(tracks):
    lead, span, drift = da._copied_stream_span(str(tracks['lead']), 0)
    assert abs(lead - 0.5) < 0.05 and abs(span - 4.5) < 0.1 and drift < 0.05
    lead, span, drift = da._copied_stream_span(str(tracks['hole_at_change']), 0)
    assert abs(lead) < 0.01 and abs(span - (FILE_SECONDS + 1)) < 0.1 and drift > 0.9
    # A track the file does not have.
    assert da._copied_stream_span(str(tracks['mixlev']), 3) is None
