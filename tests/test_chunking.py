from agent_grid.chunking import chunk_transcript


def test_passages_keep_their_start_time():
    lines = [f"[{m}:{s:02d}] " + " ".join(f"w{m}_{s}_{i}" for i in range(20))
             for m in range(3) for s in (0, 30)]
    passages = chunk_transcript("\n".join(lines), target_words=50, overlap_words=10)
    assert passages[0].start_seconds == 0
    assert passages[1].start_seconds == 60  # word 40 sits in the [1:00] line
    assert all(len(p.text.split()) <= 50 for p in passages)
    # the overlap repeats the tail of one passage at the head of the next
    assert passages[0].text.split()[-10:] == passages[1].text.split()[:10]


def test_hour_timestamps_and_odd_whitespace():
    text = "[1:02:03] ﻿hello there\n[1:02:09] general"
    (p,) = chunk_transcript(text)
    assert p.start_seconds == 3723 and p.text == "hello there general"


def test_text_without_timestamps_starts_at_zero():
    (p,) = chunk_transcript("just words here")
    assert p.start_seconds == 0


def test_empty_transcript_gives_no_passages():
    assert chunk_transcript("") == []
