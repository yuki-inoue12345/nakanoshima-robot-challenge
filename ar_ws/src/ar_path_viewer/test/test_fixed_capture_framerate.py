"""Camera interval policy uses only one V4L2 control and restores it."""
import ctypes as C
import errno

from ar_path_viewer import v4l2_timestamp_source as cap


def fake_camera(monkeypatch, initial=1, reject_set=False):
    camera = cap.V4L2TimestampCameraSource.__new__(cap.V4L2TimestampCameraSource)
    camera._fd = 42
    camera._dynamic_framerate_original = None
    camera.dynamic_framerate_reason = 'not_requested'
    state = {'value': initial, 'writes': []}

    def ioctl(fd, request, ctrl, mutate):
        assert fd == 42 and mutate
        assert ctrl.id == 0x009a0903
        if request == cap._G_CTRL:
            ctrl.value = state['value']
        else:
            assert request == cap._S_CTRL
            if reject_set:
                raise OSError(errno.EINVAL, 'unsupported')
            state['writes'].append(int(ctrl.value))
            state['value'] = int(ctrl.value)

    monkeypatch.setattr(cap.fcntl, 'ioctl', ioctl)
    return camera, state


def test_fixed_rate_abi_and_restore(monkeypatch):
    assert C.sizeof(cap._Control) == 8
    assert cap._G_CTRL == 0xc008561b and cap._S_CTRL == 0xc008561c
    camera, state = fake_camera(monkeypatch)
    camera._configure_fixed_framerate()
    assert camera.dynamic_framerate_reason == 'disabled_verified'
    assert state['value'] == 0
    camera._restore_dynamic_framerate()
    assert state['value'] == 1 and state['writes'] == [0, 1]
    assert camera.dynamic_framerate_reason == 'restored_verified'


def test_already_disabled_no_write(monkeypatch):
    camera, state = fake_camera(monkeypatch, initial=0)
    camera._configure_fixed_framerate()
    camera._restore_dynamic_framerate()
    assert state['writes'] == [] and state['value'] == 0


def test_rejected_control_does_not_claim_success(monkeypatch):
    camera, state = fake_camera(monkeypatch, reject_set=True)
    camera._configure_fixed_framerate()
    assert camera.dynamic_framerate_reason == 'configure_failed_OSError'
    camera._verify_fixed_framerate()
    assert camera.dynamic_framerate_reason == 'still_enabled'
    camera._restore_dynamic_framerate()
    assert state['value'] == 1


def test_readback_after_stream_start(monkeypatch):
    camera, state = fake_camera(monkeypatch)
    camera._configure_fixed_framerate()
    state['value'] = 1
    camera._verify_fixed_framerate()
    assert camera.dynamic_framerate_reason == 'still_enabled'
    camera._restore_dynamic_framerate()
    assert state['value'] == 1
