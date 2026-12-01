"""The app names its calibrated listener for its own ear before the ear is imported (`ear_listener`)."""

import restore_audio_hybrid as app


def test_the_calibrated_user_is_named(monkeypatch):
    monkeypatch.setattr(app, "EAR_LISTENER", "user")
    environ = {}
    app.select_ear_listener(environ)
    assert environ == {"AI_RESTORE_LISTENER": "user"}


def test_a_name_already_set_wins_and_an_empty_key_names_nobody(monkeypatch):
    environ = {"AI_RESTORE_LISTENER": "someone"}
    app.select_ear_listener(environ)
    assert environ == {"AI_RESTORE_LISTENER": "someone"}
    monkeypatch.setattr(app, "EAR_LISTENER", "")
    environ = {}
    app.select_ear_listener(environ)
    assert not environ


def test_an_uncalibrated_listener_leaves_the_unmeasured_level(monkeypatch):
    monkeypatch.setattr(app, "EAR_LISTENER", "nobody_recorded")
    environ = {}
    app.select_ear_listener(environ)
    assert not environ
