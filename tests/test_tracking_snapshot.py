"""The SIFT worker owns the detector's mutable state and publishes snapshots of it."""

import dataclasses
import queue
import threading

import numpy as np
import pytest

from src.core.mirror import MirrorState
from src.core.workers import SIFTWorker


class FakeDetector:
    """Stands in for SIFTModelDetectorMP: same attributes, no OpenCV."""

    def __init__(self):
        self.H = None
        self.requires_homography = True
        self.last_rect_pts = None
        self.frames_since_last_detection = 0
        self.homography_updated = False

    def get_tracking_status(self):
        if self.requires_homography:
            return "SEARCHING FOR MAP"
        return f"TRACKING (Age:{self.frames_since_last_detection})"

    def find_map(self, shift=0):
        """Simulate a successful detection, the way the real detector does."""
        self.H = np.eye(3)
        self.requires_homography = False
        self.last_rect_pts = np.full((4, 1, 2), float(shift))
        self.frames_since_last_detection = 0
        self.homography_updated = True


@pytest.fixture
def worker():
    return SIFTWorker(FakeDetector(), queue.Queue(maxsize=1), threading.Lock())


def test_default_snapshot_reports_no_map(worker):
    """Before the worker has run, consumers must still get a usable snapshot."""
    assert worker.snapshot.H is None
    assert worker.snapshot.tracking is False
    assert worker.snapshot.detect_generation == 0


def test_publish_copies_detector_state(worker):
    worker.sift_detector.find_map()
    worker._publish()

    snap = worker.snapshot
    assert snap.tracking is True
    assert snap.H is not None
    assert snap.rect_pts is not None
    assert snap.status_text.startswith("TRACKING")


def test_snapshot_is_frozen(worker):
    """A consumer cannot corrupt a snapshot it is holding."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        worker.snapshot.tracking = True


def test_publish_replaces_rather_than_mutates(worker):
    """A consumer holding an old snapshot keeps a consistent view of the old state."""
    worker._publish()
    first = worker.snapshot

    worker.sift_detector.find_map()
    worker._publish()

    assert worker.snapshot is not first
    assert first.tracking is False, "the snapshot handed out earlier was mutated"
    assert worker.snapshot.tracking is True


def test_generation_increments_once_per_detection(worker):
    """The flash notification survives without a flag the consumer has to clear."""
    worker._publish()
    assert worker.snapshot.detect_generation == 0

    worker.sift_detector.find_map()
    worker._publish()
    assert worker.snapshot.detect_generation == 1

    # No new detection: publishing again must not re-trigger a flash.
    worker._publish()
    assert worker.snapshot.detect_generation == 1

    worker.sift_detector.find_map(shift=100)
    worker._publish()
    assert worker.snapshot.detect_generation == 2


def test_generation_survives_two_detections_between_reads(worker):
    """The lost-notification race: two detections with no consumer read in between."""
    worker.sift_detector.find_map()
    worker._publish()
    worker.sift_detector.find_map(shift=100)
    worker._publish()

    assert worker.snapshot.detect_generation == 2


def test_a_failure_while_publishing_does_not_kill_the_worker():
    """
    _publish() used to sit outside run()'s try. One raise there - it reads five
    detector attributes and calls get_tracking_status() - ended the daemon
    thread with nothing in the log, while the main loop went on redrawing the
    last snapshot forever: tracking dead, process alive, journal silent.
    """

    class ExplodingDetector(FakeDetector):
        def __init__(self):
            super().__init__()
            self.worker = None
            self.status_calls = 0

        def get_tracking_status(self):
            self.status_calls += 1
            # One pass through the loop is enough to show what escapes.
            self.worker.stop()
            raise RuntimeError("status blew up")

    detector = ExplodingDetector()
    frames = queue.Queue(maxsize=1)
    worker = SIFTWorker(detector, frames, threading.Lock())
    detector.worker = worker
    frames.put_nowait(np.zeros((16, 16), dtype=np.uint8))

    # Runs on this thread on purpose: an escaping exception fails the test
    # instead of vanishing into a dead daemon thread.
    worker.run()

    assert detector.status_calls == 1
    assert worker.snapshot.detect_generation == 0


class RecheckDetector(FakeDetector):
    """The periodic check fails, then one re-detection runs."""

    def __init__(self, found, shift):
        super().__init__()
        self.found, self.shift, self.worker = found, shift, None

    def quick_validate_position(self, frame):
        self.requires_homography = True
        self.last_rect_pts = None
        return False

    def detect(self, frame, force_redetect=False):
        self.worker.stop()
        if self.found:
            self.find_map(self.shift)
            return True, self.H, None
        return False, None, None


@pytest.mark.parametrize('found, shift, tracking, generation', [
    (True, 5, True, 1),     # same place: the hand and its taps must survive
    (True, 60, True, 2),    # the map moved
    (False, 0, False, 1),   # the map is gone
])
def test_a_failed_check_publishes_only_the_result(found, shift, tracking, generation):
    """
    The check used to publish "no map" before it searched again. The main loop
    saw no map for those frames and dropped the hand, so the zone under the
    finger went silent every few seconds.
    """
    detector = RecheckDetector(found, shift)
    frames = queue.Queue(maxsize=1)
    worker = SIFTWorker(detector, frames, threading.Lock(), mirror=MirrorState('off'))
    detector.worker = worker
    detector.find_map()
    worker._publish()
    published = []
    publish = worker._publish
    worker._publish = lambda: (publish(), published.append(worker.snapshot))
    frames.put_nowait(np.zeros((16, 16), dtype=np.uint8))

    worker.run()

    assert [snap.tracking for snap in published] == [tracking]
    assert published[0].detect_generation == generation
