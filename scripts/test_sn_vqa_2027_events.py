"""
Verification suite for processing/sn_vqa_2027_events.py (SN-VQA-2027 event detection scoring).
Synthetic fixtures only, so it runs in CPU-only CI.

Optional regression check of the research note's section 11 numbers:
    python scripts/test_sn_vqa_2027_events.py --official-dir <sn-vqa-2027 clone>/data
(uses the detector outputs committed in logs/sn_vqa_2027/events/)
"""

import sys
import json
import random
import argparse
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

from processing.sn_vqa_2027_events import (
    CLASS_SETS, LETTERS, EVENT_LAG, windows, truth_events, covers, match, merge_above, peaks, auc, worst_case_ranks, f1,
    causal_percentile_rows, window_messages, recall_event_kind, option_window,
    side_event_kind, side_window, side_messages, attacking_team,
    is_goal_time_question, scorebug_span, scorebug_answer, SCOREBUG_PROMPT,
)
from processing.sn_vqa_2027 import option_time, option_team


def test_windows_sampling_gaps_and_last_window():
    print("\n--- 1. Windows: sampling rate, gaps and the partial last window ---")
    # 25 fps from 0 to 10 s, a gap, then 40 to 44 s
    frames = [(i * 0.04, i) for i in range(250)] + [(40 + i * 0.04, i) for i in range(100)]
    got = [(s, e, [round(t, 2) for t, _ in kept]) for s, e, kept in windows(frames, window=6.0, fps=1.0)]
    assert got == [
        (0.0, 6.0, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
        (6.0, 12.0, [6.0, 7.0, 8.0, 9.0]),
        (36.0, 42.0, [40.0, 41.0]),  # empty windows in the gap are skipped, not misfiled
        (42.0, 43.0, [42.0, 43.0]),  # the last window ends at its last frame
    ], got
    converted = list(windows([(0.0, "a"), (0.5, "b")], window=6.0, fps=1.0, convert=str.upper))
    assert converted == [(0.0, 0.0, [(0.0, "A")])]
    print("  [PASS] 1 frame/s kept, gap skipped, last window clipped, frames converted")


def _q(qid, pos_sec, sub, text):
    return {"id": qid, "position_ms": int(pos_sec * 1000), "question": text, "metadata": {"subcategory": sub}}


def test_truth_events():
    print("\n--- 2. Truth: one event per moment, shifted back, goals as shots ---")
    gt = {"data": [
        {"metadata": {"match_key": "game1", "half": 1}, "streaming_vqa": [
            _q("q1", 100, "event_team", "Which team is taking the corner now?"),
            _q("q2", 100, "event_player", "Who is taking the corner now?"),
            _q("q3", 300, "event_team", "Which team is scoring the goal now?"),
            _q("q4", 400, "event_player", "Who is taking the free kick now?"),
            _q("q5", 500, "recall_event_time", "When did Willian last take a shot?"),
        ]},
        {"metadata": {"match_key": "game1", "half": 2}, "streaming_vqa": [
            _q("q6", 50, "event_team", "Which team is taking the shot now?"),
        ]},
    ]}
    assert truth_events(gt, "game1", 1) == [(100 - EVENT_LAG, "corner"), (300 - EVENT_LAG, "shot"), (400 - EVENT_LAG, "free_kick")]
    assert truth_events(gt, "game1", 2) == [(50 - EVENT_LAG, "shot")]
    assert truth_events(gt, "game2", 1) == []
    print("  [PASS] team + player merged, recall question ignored, halves kept apart")


def test_matching():
    print("\n--- 3. Matching is one-to-one, with an optional lead ---")
    assert covers((10, 16), 10) and covers((10, 16), 16) and not covers((10, 16), 9.9)
    assert covers((20, 26), 8, lead=15) and not covers((20, 26), 4, lead=15)
    # one detection, two events inside it: credits only one
    assert match([(0, 12)], [3, 9]) == (1, 1)
    # two detections on one event: only one is real
    assert match([(0, 6), (6, 12)], [6]) == (1, 1)
    # a cue window after the event counts only with a lead
    assert match([(20, 26)], [10]) == (0, 0) and match([(20, 26)], [10], lead=15) == (1, 1)
    print("  [PASS] no double credit either way; lead lets a later cue window find the event")


def _rows(ps, width=6.0, kind="shot"):
    return [{"start": i * width, "end": (i + 1) * width, "p": {kind: p}} for i, p in enumerate(ps)]


def test_merge_and_peaks():
    print("\n--- 4. Merging above a threshold, and peak picking ---")
    rows = _rows([0.1, 0.6, 0.7, 0.2, 0.9, 0.1])
    assert merge_above(rows, "shot", 0.5) == [(6.0, 18.0), (24.0, 30.0)]
    assert merge_above(rows, "corner", 0.5) == []  # absent class
    # peaks: highest first, nothing within 30 s of a taken window
    rows = _rows([0.9, 0.8, 0.1, 0.1, 0.1, 0.1, 0.7, 0.2])
    assert peaks(rows, "shot", thr=0.5) == [(0.0, 6.0), (36.0, 42.0)]
    assert peaks(rows, "shot", thr=0.95) == []
    # with no threshold, windows are taken in the given order up to n (the random baseline)
    assert peaks(list(reversed(rows)), "shot", n=1) == [(42.0, 48.0)]
    print("  [PASS] consecutive windows merge; peaks keep 30 s apart and stop at the cut-off or n")


def test_auc_and_ranks():
    print("\n--- 5. AUC counts ties half; ranks are worst-case among ties ---")
    rows = _rows([0.9, 0.5, 0.5, 0.1])
    assert auc(rows, "shot", [8.0]) == (0 + 0.5 + 1) / 3  # event window p=0.5 loses to 0.9, ties 0.5, beats 0.1
    assert worst_case_ranks(rows, "shot", [8.0, 1.0]) == [1, 3]  # the 0.5 window ties with another: rank 3, not 2
    assert auc(rows, "shot", []) is None
    assert f1(5, 10, 5, 10) == 0.5 and f1(0, 10, 0, 0) == 0.0
    print("  [PASS] tie handling for AUC and ranks; F1 edge cases")


def test_prompts():
    print("\n--- 6. Prompts fit the answer letters ---")
    for name, classes in CLASS_SETS.items():
        keys = [k for k, _ in classes]
        assert len(keys) == len(set(keys)) and len(keys) <= len(LETTERS), name
        assert "shot" in keys, name
    print(f"  [PASS] {len(CLASS_SETS)} prompts, unique classes, each scores shots")


def test_causal_percentile():
    print("\n--- 7. Per-half cut-off: causal percentile of p within the half ---")
    rows = _rows([0.5, 0.1, 0.9, 0.3])
    pct = [r["p"]["shot"] for r in causal_percentile_rows(rows, "shot")]
    assert pct == [1.0, 0.5, 1.0, 0.5], pct  # each window ranked only against itself and earlier windows
    # later video never changes an earlier value
    longer = [r["p"]["shot"] for r in causal_percentile_rows(_rows([0.5, 0.1, 0.9, 0.3, 0.95, 0.0]), "shot")]
    assert longer[:4] == pct, longer
    # the warm-up zeroes windows that start before it; they still count as history
    assert [r["p"]["shot"] for r in causal_percentile_rows(rows, "shot", warmup=12.0)] == [0.0, 0.0, 1.0, 0.5]
    # times and the input rows are untouched
    assert [(r["start"], r["end"]) for r in causal_percentile_rows(rows, "shot")] == [(r["start"], r["end"]) for r in rows]
    assert rows[0]["p"]["shot"] == 0.5
    print("  [PASS] percentile uses no later window; warm-up suppresses early windows only")


def test_recall_option_windows():
    print("\n--- 8. recall_event_time: kind, option times and causal option windows ---")
    kinds = {
        "Looking back, when did Willian last take a shot?": "shot",
        "Looking back, when did Diego Costa first score a goal?": "shot",
        "Looking back, when was Manchester United's first awarded corner taken?": "corner",
        "Looking back, when did Oscar first take a free kick?": "free_kick",
        "Looking back, when was Oscar last substituted off?": "substitution",
        "Looking back, when did Chelsea make their first substitution?": "substitution",
        "Looking back, when did Kurt Zouma first receive a card?": "card",
        "Looking back, when did Diego Costa first get called offside?": "offside",
        "Looking back, when did David Luiz first suffer an injury?": None,  # no v2 class
        "What happened next?": None,
    }
    for text, kind in kinds.items():
        assert recall_event_kind(text) == kind, (text, recall_event_kind(text))
    assert option_time("First half, 03:22") == (1, 202.0)
    assert option_time("Second half, 45:45") == (2, 2745.0)  # stoppage time from the start of the half
    assert option_time("Chelsea") is None
    assert option_window(1, 100.0, 1, 200.0, 4.0) == (98.0, 102.0)      # centred
    assert option_window(1, 199.0, 1, 200.0, 4.0) == (196.0, 200.0)     # moved earlier: never past the question
    assert option_window(1, 1.0, 1, 200.0, 4.0) == (0.0, 3.0)           # clipped at the start of the half
    assert option_window(1, 2699.0, 2, 10.0, 4.0) == (2697.0, 2701.0)   # earlier half: no clipping needed
    assert option_window(1, 201.0, 1, 200.0, 4.0) is None               # option after the question
    assert option_window(2, 5.0, 1, 2000.0, 4.0) is None
    msgs = window_messages(["img1", "img2"], 4.0)
    content = msgs[0]["content"]
    assert [c["image"] for c in content if c["type"] == "image"] == ["img1", "img2"]
    assert content[0]["text"].startswith("These are 2 consecutive frames, 4 seconds")
    assert "L. The referee showing a yellow or red card" in content[-1]["text"]
    print("  [PASS] kinds parsed, injuries left to the QA path, option windows never pass the question time")


def test_side_team():
    print("\n--- 9. --side-team: kinds, causal side windows, attacking team, option teams ---")
    q = lambda sub, text: {"question": text, "metadata": {"subcategory": sub}}
    assert side_event_kind(q("event_team", "Which team is taking the corner now?")) == "corner"
    assert side_event_kind(q("event_player", "Who took the free kick just now?")) == "free kick"
    assert side_event_kind(q("recall_event_player", "Who scored the goal at first half, 12:03?")) == "goal"
    assert side_event_kind(q("event_team", "Which team is making a substitution now?")) is None  # not side-based
    assert side_event_kind(q("recall_event_time", "Looking back, when did Willian last take a shot?")) is None
    # a "now" span (ends at the question, <= 16 s): its last 6 s
    assert side_window(1, 184.0, 200.0, 1, 200.0) == (1, 194.0, 200.0)
    # a named-time span: 6 s centred on it; moved earlier if it would pass the question time
    assert side_window(1, 90.0, 110.0, 1, 500.0) == (1, 97.0, 103.0)
    assert side_window(1, 190.0, 200.0, 1, 200.0) == (1, 194.0, 200.0)
    assert side_window(1, 90.0, 110.0, 1, 101.0) == (1, 95.0, 101.0)
    assert side_window(1, 2690.0, 2710.0, 2, 30.0) == (1, 2697.0, 2703.0)  # earlier half: no cap
    assert side_window(1, 0.0, 4.0, 1, 900.0) == (1, 0.0, 5.0)            # clipped at the start of the half
    pm = {"home": {"name": "Chelsea", "defends": {"1": "right", "2": "left"},
                   "players": [{"long_name": "Diego Costa", "name": "Costa D.", "short_name": "Costa", "shirt_number": "19"}]},
          "away": {"name": "Liverpool", "defends": {"1": "left", "2": "right"}, "players": []}}
    assert attacking_team(pm, 1, "left") == "home"   # Chelsea defends the right goal in half 1, so attacks the left
    assert attacking_team(pm, 1, "right") == "away"
    assert attacking_team(pm, 2, "left") == "away"
    assert attacking_team({"home": {"defends": {}}, "away": {"defends": {}}}, 1, "left") is None
    assert option_team("Chelsea", pm) == "home" and option_team("Liverpool", pm) == "away"
    assert option_team("diego costa", pm) == "home" and option_team("Costa", pm) == "home"
    assert option_team("Chelsea FC", pm) is None and option_team("Willian", pm) is None and option_team("Chelsea", None) is None
    content = side_messages(["a", "b"], "corner")[0]["content"]
    assert [c["image"] for c in content if c["type"] == "image"] == ["a", "b"]
    assert "A corner is happening" in content[-1]["text"] and "A. Left side\nB. Right side" in content[-1]["text"]
    print("  [PASS] side kinds, windows never pass the question time, team from goal side, options mapped to teams")


def test_scorebug_goals():
    print("\n--- 10. --scorebug-goals: goal-time questions, the scan span and the score rise ---")
    q = lambda sub, text: {"question": text, "metadata": {"subcategory": sub}}
    assert is_goal_time_question(q("recall_event_time", "Looking back, when did Diego Costa first score a goal?"))
    assert is_goal_time_question(q("recall_event_time", "Looking back, when did Chelsea last score a goal?"))
    assert not is_goal_time_question(q("recall_event_time", "Looking back, when did Willian last take a shot?"))
    assert not is_goal_time_question(q("recall_event_player", "Who would score a goal next?"))
    # 4 s before the first option to 12 s after the last, never past the question time
    assert scorebug_span([(2, 893.0), (2, 904.0), (2, 916.0), (2, 926.0)], 2, 2000.0) == (2, 889.0, 938.0)
    assert scorebug_span([(2, 893.0), (2, 904.0), (2, 916.0), (2, 926.0)], 2, 931.0) == (2, 889.0, 931.0)
    assert scorebug_span([(1, 2.0), (1, 10.0)], 2, 30.0) == (1, 0.0, 22.0)   # earlier half: no cap; clipped at 0
    assert scorebug_span([(1, 2690.0), (2, 5.0)], 2, 900.0) is None           # options in two halves
    assert scorebug_span([(2, 100.0)], 1, 900.0) is None                       # after the question
    assert "CHE 0-1 MU 60:06" in SCOREBUG_PROMPT and "NONE" in SCOREBUG_PROMPT
    opts = [("o1", 893.0), ("o2", 904.0), ("o3", 916.0), ("o4", 926.0)]
    reads = [(890.0 + i, "CHE 0-0 MU 59:4%d" % i) for i in range(5)] + [(895.0 + i, "CHE 0-0 MU") for i in range(12)]
    reads += [(907.0 + i, "CHE 0-1 MU 60:0%d" % i) for i in range(8)]
    assert scorebug_answer(opts, reads) == ("o2", 907.0)                       # rise 907 - 5 = 902: nearest 904
    assert scorebug_answer(opts, reads, delay=0.0) == ("o2", 907.0)
    assert scorebug_answer(opts, reads, delay=-10.0) == ("o3", 907.0)
    misread = reads[:8] + [(898.0, "CHE 0-1 MU")] + reads[9:]                  # one misread is not a rise
    assert scorebug_answer(opts, misread) == ("o2", 907.0)
    early_misread = [(890.0, "CHE 1-1 MU")] + reads[1:]                        # base: most common of the first three
    assert scorebug_answer(opts, early_misread) == ("o2", 907.0)
    assert scorebug_answer(opts, reads[:17]) == (None, None)                   # no rise
    assert scorebug_answer(opts, [(t, "NONE") for t, _ in reads]) == (None, None)  # no score graphic
    assert scorebug_answer(opts, reads[:4]) == (None, None)                    # too few reads
    assert scorebug_answer(opts, reads[:17] + [(940.0, "CHE 0-1 MU")]) == ("o4", 940.0)  # a last read needs no confirmation
    print("  [PASS] goal-time questions found, spans capped at the question time, rise found past one misread")


def check_official(official_dir: Path):
    """Checks recall_event_time parsing on both official splits, then reproduces section 11 from the committed detector outputs."""
    print(f"\n--- 11. recall_event_time kinds in test and challenge ---")
    for name in ("test_GT.json", "challenge_public.json"):
        osl = json.loads((official_dir / name).read_text(encoding="utf-8"))
        qs = [q for s in osl["data"] for q in s["streaming_vqa"] if q["metadata"]["subcategory"] == "recall_event_time"]
        unparsed = [q["question"] for q in qs if recall_event_kind(q["question"]) is None]
        assert all("injur" in t for t in unparsed), [t for t in unparsed if "injur" not in t][:3]
        assert all(option_time(o["text"]) for q in qs for o in q["options"]), name
        print(f"  [PASS] {name}: {len(qs) - len(unparsed)}/{len(qs)} get a v2 class (the rest are injuries); every option is a clock time")
    print(f"\n--- 12. Section 11 numbers from logs/sn_vqa_2027/events and {official_dir} ---")
    sys.path.insert(0, str(WORKSPACE_ROOT / "scripts"))
    from score_events_sn_vqa_2027 import load_halves, shot_counts, CUTS, PERCENTILES
    gt = json.loads((official_dir / "test_GT.json").read_text(encoding="utf-8"))
    folder = WORKSPACE_ROOT / "logs" / "sn_vqa_2027" / "events"
    # (cuts, warmup) -> source -> (cut, held-out found, held-out detections, F1, sum of |count error|)
    expected = {
        (tuple(CUTS), None): {"v2": (0.02, 18, 77, "0.32", 43), "shot_bin_896": (0.9, 8, 20, "0.30", 18)},
        (tuple(PERCENTILES), 120.0): {"v2": (0.93, 16, 61, "0.34", 27), "shot_bin_896": (0.97, 10, 27, "0.33", 7)},
    }
    mean_aucs = {"v2": 0.87, "shot_bin_896": 0.78}
    for source, mean_auc in mean_aucs.items():
        halves = load_halves(gt, folder, source)
        assert len(halves) == 4, f"{source}: {len(halves)} halves"
        aucs = [auc(rows, "shot", [t for t, k in ev if k == "shot"]) for rows, _, ev in halves.values()]
        assert f"{sum(aucs) / 4:.2f}" == f"{mean_auc:.2f}", (source, aucs)
        for (cuts, warmup), by_source in expected.items():
            cut_expected, found_expected, dets_expected, f1_expected, err_expected = by_source[source]
            rows, _, events = halves["game1_h1"]
            tuned = {c: f1(*shot_counts(rows, events, c, 30.0, 15.0, warmup=warmup)[:4]) for c in cuts}
            cut = max(cuts, key=lambda c: (tuned[c], c))
            assert cut == cut_expected, (source, warmup, cut)
            held, err = [0, 0, 0, 0], 0
            for tag, (rows, _, events) in halves.items():
                if tag != "game1_h1":
                    counts = shot_counts(rows, events, cut, 30.0, 15.0, warmup=warmup)[:4]
                    held = [a + b for a, b in zip(held, counts)]
                    err += abs(counts[3] - counts[1])
            assert (held[0], held[3], f"{f1(*held):.2f}", err) == (found_expected, dets_expected, f1_expected, err_expected), \
                (source, warmup, held, err)
            kind = "p(shot)" if warmup is None else "per-half percentile"
            print(f"  [PASS] {source}: mean shot AUC {mean_auc:.2f}; {kind} cut {cut}; held-out {held[0]}/{held[1]} found, "
                  f"{held[2]}/{held[3]} real, F1 {f1_expected}, |count error| {err}")


def run_all_tests(official_dir=None):
    test_windows_sampling_gaps_and_last_window()
    test_truth_events()
    test_matching()
    test_merge_and_peaks()
    test_auc_and_ranks()
    test_prompts()
    test_causal_percentile()
    test_recall_option_windows()
    test_side_team()
    test_scorebug_goals()
    if official_dir is not None:
        check_official(official_dir)
    print("\n" + "=" * 60)
    print(" ALL SN-VQA-2027 EVENT DETECTION TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-dir", type=Path, default=None,
                        help="Path to the data/ folder of a SoccerNet/sn-vqa-2027 clone")
    args = parser.parse_args()
    run_all_tests(args.official_dir)
