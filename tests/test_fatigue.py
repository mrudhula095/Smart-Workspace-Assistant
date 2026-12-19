from swa.fatigue import FatigueMonitor


def feed(mon, t0, seconds, p, fps=10):
    """Feed constant p_open for `seconds`; return (last status, all reminders seen)."""
    rem, st = [], None
    for i in range(int(seconds * fps)):
        st = mon.update(t0 + i / fps, p)
        rem += st.reminders
    return st, rem


def test_normal_blinking_stays_alert():
    mon, fps, rem = FatigueMonitor(), 10, []
    st = None
    for i in range(60 * fps):
        t = i / fps
        closed = (t % 4.0) < 0.2           # a 0.2 s blink every 4 s = 15 blinks/min
        st = mon.update(t, 0.05 if closed else 0.95)
        rem += st.reminders
    assert st.level == "alert" and 12 <= st.blink_rate_per_min <= 17
    assert st.perclos < 0.08 and "take_break" not in rem


def test_hysteresis_ignores_noise_around_threshold():
    mon = FatigueMonitor()
    feed(mon, 0, 2, 0.9)
    for i in range(100):                    # classifier hovering around 0.5
        st = mon.update(2 + i / 10, 0.45 if i % 2 else 0.55)
    assert st.blinks_total == 0 and st.eyes_closed is False


def test_microsleep_alert_fires_once():
    mon = FatigueMonitor()
    feed(mon, 0, 5, 0.95)
    _, rem = feed(mon, 5, 3, 0.05)
    assert rem.count("microsleep") == 1


def test_perclos_matches_duty_cycle():
    mon, st = FatigueMonitor(), None
    for i in range(600):                    # 1 s closed, 1 s open, for 60 s
        st = mon.update(i / 10, 0.05 if (i // 10) % 2 == 0 else 0.95)
    assert abs(st.perclos - 0.5) < 0.06


def test_sustained_long_closures_trigger_take_break():
    mon, rem = FatigueMonitor(), []
    for i in range(900):                    # 1 s eyes shut every 5 s
        st = mon.update(i / 10, 0.05 if (i / 10) % 5 < 1.0 else 0.95)
        rem += st.reminders
    assert st.level == "drowsy" and "take_break" in rem


def test_20_20_20_reminder_then_away_resets_session():
    mon = FatigueMonitor(eye_break_interval_s=60)
    _, rem = feed(mon, 0, 61, 0.9)
    assert rem.count("look_away_20_20_20") == 1
    for i in range(250):                    # 25 s with no face
        st = mon.update(61 + i / 10, None)
    assert st.present is False
    st = mon.update(90, 0.9)
    assert st.session_minutes < 0.05 and st.blinks_total == 0
