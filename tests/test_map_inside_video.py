"""
The map stays inside the video: pass 3 never bends a node past either end of
it, and the renderer names a map that asks for video sound that isn't there.

Miraculous S04E19 "Ephemeral" (2026-12-27): the recording was made from the
same stream as the video and runs 39 ms ahead of it for the first 22 s. Pass 3
followed that from its first measurement, which moved the map's first node to
0.039 s before the video starts. The renderer then asked for video samples
-1721 to 992410, an empty slice, and died with "could not broadcast input
array from shape (2,100000) into shape (2,0)". Two more episodes of that
season failed the same way the same afternoon.
"""
import numpy as np
import pytest

import describealaign as da
from test_refine_pass3 import AUDIO, FPS, VIDEO, _binaries, _mapped, _recording, _video_features

LENGTH = 120.         # seconds of video, and of recording
OFFSET_SECONDS = 22.  # how long the recording stays off the line at one end
# and how long it takes to come back onto it: longer than REFINE_MIN_NODE_GAP_SECONDS,
# so pass 3 can put a node at each end of the change (Ephemeral's took 4.2 s)
EASE_SECONDS = 4.
OFF_BY_MS = 50.


def _whole_video_case(slip, seed):
    """A recording exactly as long as its video, mapped by pass 2 on one line
    from the video's first frame to its last. slip(seconds) -> seconds is how
    far the truth is off that line."""
    video = _video_features(LENGTH, seed)
    seconds = np.arange(len(video)) / FPS
    truth = seconds + slip(seconds)
    audio = _recording(video, truth * FPS, seed=seed + 1)
    xs = np.array([0., (len(video) - 1) / FPS])
    return xs, xs.copy(), audio, video, seconds, truth


def _ahead_at_the_start(seconds):
    return -OFF_BY_MS / 1000. * np.clip((OFFSET_SECONDS + EASE_SECONDS - seconds) / EASE_SECONDS, 0., 1.)


def _behind_at_the_end(seconds):
    return OFF_BY_MS / 1000. * np.clip((seconds - (LENGTH - OFFSET_SECONDS - EASE_SECONDS)) / EASE_SECONDS, 0., 1.)


def _worst_error_ms(xs, ys, seconds, truth, start, end):
    inside = (seconds > start) & (seconds < end)
    return (np.abs(_mapped(xs, ys, seconds[inside]) - truth[inside]) * 1000).max()


def test_a_recording_ahead_of_the_video_at_its_start_is_not_bent_before_it():
    xs, ys, audio, video, seconds, truth = _whole_video_case(_ahead_at_the_start, seed=31)
    new_xs, new_ys, report = da.refine_alignment(xs, ys, audio, video, 1.0)
    assert new_ys.min() >= 0., f'the map starts {-new_ys.min() * 1000:.0f} ms before the video'
    assert new_xs[0] == 0. and new_ys[0] == 0.
    # the lead is still followed, eased in from the first node
    assert report['bent'] >= 1
    assert _worst_error_ms(xs, ys, seconds, truth, 6., 20.) > 40
    assert _worst_error_ms(new_xs, new_ys, seconds, truth, 6., 20.) <= 20
    assert da._replaced_recording_samples(new_xs, new_ys) == da._replaced_recording_samples(xs, ys)


def test_a_recording_behind_the_video_at_its_end_is_not_bent_past_it():
    xs, ys, audio, video, seconds, truth = _whole_video_case(_behind_at_the_end, seed=33)
    video_end = (len(video) - 1) / FPS
    new_xs, new_ys, report = da.refine_alignment(xs, ys, audio, video, 1.0)
    assert new_ys.max() <= video_end, f'the map ends {(new_ys.max() - video_end) * 1000:.0f} ms after the video'
    assert new_xs[-1] == xs[-1] and new_ys[-1] == ys[-1]
    assert report['bent'] >= 1
    assert _worst_error_ms(xs, ys, seconds, truth, LENGTH - 20., LENGTH - 6.) > 40
    assert _worst_error_ms(new_xs, new_ys, seconds, truth, LENGTH - 20., LENGTH - 6.) <= 20
    assert da._replaced_recording_samples(new_xs, new_ys) == da._replaced_recording_samples(xs, ys)


def _watch_refusal_limits(monkeypatch):
    """The video_end each _refine_refusal call is given from here on, as a list that fills up."""
    limits = []
    refusal = da._refine_refusal

    def watched(*args, **kwargs):
        limits.append(kwargs.get('video_end'))
        return refusal(*args, **kwargs)

    monkeypatch.setattr(da, '_refine_refusal', watched)
    return limits


def test_pass_3_holds_every_bend_to_the_end_of_the_video_it_is_given(monkeypatch):
    xs, ys, audio, video, _, _ = _whole_video_case(_behind_at_the_end, seed=33)
    limits = _watch_refusal_limits(monkeypatch)
    given = len(video) / FPS   # a frame past the features' last, as pass 2's cap can be
    da.refine_alignment(xs, ys, audio, video, 1.0, video_end=given)
    assert limits and set(limits) == {given}


def test_given_no_end_pass_3_stops_at_the_last_feature_frame(monkeypatch):
    # A caller with no cap to give: the last frame the features have, not a
    # frame later, which the renderer's array may not reach.
    xs, ys, audio, video, _, _ = _whole_video_case(_behind_at_the_end, seed=33)
    limits = _watch_refusal_limits(monkeypatch)
    da.refine_alignment(xs, ys, audio, video, 1.0)
    assert limits and set(limits) == {(len(video) - 1) / FPS}


def _features(samples):
    return [da.get_energy(samples), da.get_zero_crossings(samples)] + da.get_freq_bands(samples)


def test_align_gives_pass_3_the_end_pass_2_caps_at(tmp_path, monkeypatch):
    # Pass 2 caps its last node on the energy array. Energy keeps a last half
    # frame that the other features drop, so with 210k + 105 samples of video
    # the features pass 3 is handed are one frame shorter than the energy
    # array (Ephemeral's were). Pass 3 must be held to pass 2's cap, not to a
    # frame before it, or it refuses a bend pass 2 itself could have made.
    _binaries()
    video = da.parse_audio_from_file(VIDEO, 2, cache_dir=str(tmp_path))
    video = video[:, :video.shape[1] - video.shape[1] % 210 - 105]
    video_features = _features(video)
    del video
    assert len(video_features[0]) == len(video_features[1]) + 1
    audio = da.parse_audio_from_file(AUDIO, 2, cache_dir=str(tmp_path), honor_pts=False)
    audio_features = _features(audio)
    del audio
    handed = []
    refine = da.refine_alignment

    def watched(*args, **kwargs):
        handed.append((len(args[3]), kwargs.get('video_end')))
        return refine(*args, **kwargs)

    monkeypatch.setattr(da, 'refine_alignment', watched)
    da.align(video_features, audio_features, video_features[0], audio_features[0])
    energy_frames = len(video_features[0])
    assert handed == [(energy_frames - 1, (energy_frames - 1) / FPS)]


def _refusal(ys, chain_ys, video_end=30.):
    xs = np.array([0., 10., 20., 30.])
    added = np.zeros(len(xs), dtype=bool)
    return da._refine_refusal(xs, np.asarray(ys, float), 0, len(xs) - 1, xs, np.asarray(chain_ys, float), added,
                              video_end=video_end)


def test_a_bend_that_leaves_the_video_is_refused():
    line = [0., 10., 20., 30.]
    assert _refusal(line, [-0.04, 10., 20., 30.]) == "outside the video"
    assert _refusal(line, [0., 10., 20., 30.04]) == "outside the video"
    assert _refusal(line, [0.04, 10., 20., 29.96]) is None
    assert _refusal(line, [0., 10.02, 20., 30.]) is None


def test_a_node_pass_2_left_outside_may_stay_but_go_no_further():
    outside = [-0.001, 10., 20., 30.001]
    assert _refusal(outside, [-0.001, 10.02, 20., 30.001]) is None
    assert _refusal(outside, [-0.002, 10., 20., 30.001]) == "outside the video"
    assert _refusal(outside, [-0.001, 10., 20., 30.002]) == "outside the video"


@pytest.mark.parametrize('video_times', [(-0.05, 3.), (0., 3.05)], ids=['before the start', 'past the end'])
def test_the_renderer_names_a_map_that_leaves_the_video(video_times):
    rate = da.AUDIO_SAMPLE_RATE
    video = np.zeros((2, 3 * rate), dtype=np.float32)
    recording = np.ones((2, 4 * rate), dtype=np.float32)
    with pytest.raises(RuntimeError, match="outside the video's sound"):
        da.replace_aligned_segments(video, recording, np.array([0., 3.]), np.array(video_times),
                                    no_pitch_correction=True)


def test_the_renderer_takes_a_map_that_reaches_both_ends_of_the_video():
    rate = da.AUDIO_SAMPLE_RATE
    video = np.zeros((2, 3 * rate), dtype=np.float32)
    recording = np.ones((2, 4 * rate), dtype=np.float32)
    da.replace_aligned_segments(video, recording, np.array([0., 3.]), np.array([0., 3.]),
                                no_pitch_correction=True)
    middle = video[:, rate:2 * rate]
    assert np.allclose(middle, 1., atol=1e-3)


def test_the_renderer_ignores_a_piece_it_does_not_place_wherever_it_lies():
    # The first piece squeezes 5 s of recording into 0.05 s of video, far past
    # the rate gate, so nothing of it is placed; only the second piece is.
    rate = da.AUDIO_SAMPLE_RATE
    audio_times = np.array([0., 5., 8.])
    video_times = np.array([-0.05, 0., 3.])
    assert list(da._replace_mask(audio_times, video_times)) == [False, True]
    video = np.zeros((2, 3 * rate), dtype=np.float32)
    recording = np.ones((2, 9 * rate), dtype=np.float32)
    da.replace_aligned_segments(video, recording, audio_times, video_times, no_pitch_correction=True)
    assert np.allclose(video[:, rate:2 * rate], 1., atol=1e-3)
