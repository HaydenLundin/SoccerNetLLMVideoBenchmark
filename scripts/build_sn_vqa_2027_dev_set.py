"""
scripts/build_sn_vqa_2027_dev_set.py
A challenge-shaped dev set for SN-VQA-2027, built from the SoccerNet-v2 labels of five
games that are in neither the test nor the challenge split.

Test's option layouts differ from the challenge's: every test counting question offers four
consecutive numbers (4 of 150 on the challenge), and test's time options sit about 10 s apart
(5-7 s on the challenge). So test scores say little about those challenge subcategories. This
set copies the challenge's layouts onto dev-game events:

- counting: the challenge's team counting phrasings ("In the past 20 minutes, how many shots has
  <team> had?"), asked at times drawn from the challenge's counting question times. The answer
  comes from processing/event_ledger.py, the rules that reproduce all 84 test counting answers
  from labels. The options copy a challenge option pattern (offsets such as 0, 1, 3, 5), with the
  answer at a random place in it. The labels have no player names, so player questions (about
  90 of the challenge's 150) aren't covered.
- recall_event_time, substitutions: "Looking back, when did <team> make their last
  substitution?", one question per challenge layout position (the answer as option 1, 2, 3 and 4
  in turn), each copying a random challenge substitution layout's option spacing and question
  delay. SoccerNet-v2 times a substitution mid-scene, which may not be SN-VQA's moment (research
  note, "Five parallel checks by research subagents").

Where the challenge puts the correct option is hidden, so the answer's place in each copied
pattern is random. Only the layouts' shape is taken from challenge.json, never an answer.
Labels place the questions and give the answers; they never enter a prompt.

The output runs through the unchanged runner:
    python scripts/evaluate_sn_vqa_2027_video.py --gt <out>/dev.json --videos <main checkout>/gate2_raw_video \
        --prematch <out>/prematch_dev.json ...

Usage:
    python scripts/build_sn_vqa_2027_dev_set.py --labels <main checkout>/test_eval_ground_truth \
        --challenge <sn-vqa-2027>/inputs/challenge.json --out <dir>
"""

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from processing.event_ledger import CountQuery, EventLedger, LedgerEvent, from_soccernet_label, parse_counting_question
from processing.sn_vqa_2027 import iter_questions, option_time, question_time_sec
from processing.sn_vqa_2027_events import recall_event_kind

# Five games outside both SN-VQA splits, with local video (gate2_raw_video).
DEV_GAMES = [
    "england_epl/2014-2015/2015-05-17 - 18-00 Manchester United 1 - 1 Arsenal",
    "england_epl/2015-2016/2015-08-29 - 17-00 Liverpool 0 - 3 West Ham",
    "england_epl/2015-2016/2015-09-20 - 18-00 Southampton 2 - 3 Manchester United",
    "england_epl/2015-2016/2015-10-03 - 19-30 Chelsea 1 - 3 Southampton",
    "england_epl/2016-2017/2016-08-27 - 14-30 Tottenham 1 - 1 Liverpool",
]
# Local games that are test or challenge matches: never used here.
SPLIT_GAMES = {"Manchester City 3 - 0 Chelsea", "West Brom 2 - 3 Chelsea", "Newcastle Utd 2 - 2 Chelsea",
               "West Ham 2 - 1 Chelsea", "Arsenal 1 - 1 Tottenham", "Chelsea 1 - 1 Manchester United",
               "Chelsea 1 - 2 Liverpool"}
COUNT_PER_HALF = 12
SUB_SAME_MOMENT_SEC = 5.0  # substitutions this close are one moment (a double substitution)


def clock_text(half: int, sec: float) -> str:
    s = int(round(sec))
    return f"{'First' if half == 1 else 'Second'} half, {s // 60:02d}:{s % 60:02d}"


def challenge_shapes(challenge: dict):
    """Team counting phrasings, counting question times by half, counting option patterns, and
    substitution time layouts (option offsets from the first option, and the question's delay)."""
    phrasings, times, patterns, layouts = [], defaultdict(list), [], []
    for r in iter_questions(challenge):
        q, sub = r["question"], r["question"]["metadata"]["subcategory"]
        if sub == "counting":
            times[r["half"]].append(question_time_sec(q))
            values = sorted(int(o["text"]) for o in q["options"])
            patterns.append([v - values[0] for v in values])
            query = parse_counting_question(q["question"])
            if query and re.search(r" (?:taken|had|made|scored)\?$", q["question"]):
                phrasings.append(q["question"].replace(query.subject, "{team}"))
        elif sub == "recall_event_time" and recall_event_kind(q["question"]) == "substitution":
            opts = [option_time(o["text"]) for o in q["options"]]
            if all(opts) and len({h for h, _ in opts}) == 1 and opts[0][0] == r["half"]:
                secs = [s for _, s in opts]
                layouts.append((secs, question_time_sec(q)))
    return phrasings, times, patterns, layouts


def game_events(labels_root: Path, game: str):
    info = json.loads((labels_root / game / "Labels-v2.json").read_text(encoding="utf-8"))
    teams = {"home": info["gameHomeTeam"], "away": info["gameAwayTeam"]}
    events = []
    for a in info["annotations"]:
        kind = from_soccernet_label(a["label"])
        if kind and a.get("team") in teams:
            events.append(LedgerEvent(int(a["gameTime"][0]), int(a["position"]) / 1000, kind, teams[a["team"]], source="v2"))
    return teams, sorted(events, key=lambda e: (e.half, e.sec))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True, help="Folder holding <game>/Labels-v2.json")
    parser.add_argument("--challenge", type=Path, required=True, help="The challenge questions file (shapes only)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    phrasings, count_times, patterns, layouts = challenge_shapes(json.loads(args.challenge.read_text(encoding="utf-8")))
    data, prematch, n = [], {}, defaultdict(int)
    for g_i, game in enumerate(DEV_GAMES, 1):
        assert not any(x in game for x in SPLIT_GAMES), game
        key = f"dev{g_i}"
        teams, events = game_events(args.labels, game)
        prematch[key] = {side: {"name": name, "players": []} for side, name in teams.items()}
        ledger = EventLedger()
        for e in events:
            ledger.add(e)
        last_sec = {h: max(e.sec for e in events if e.half == h) for h in (1, 2)}
        questions = defaultdict(list)

        for half in (1, 2):
            for _ in range(COUNT_PER_HALF):
                now = rng.choice([t for t in count_times[half] if t <= last_sec[half]])
                text = rng.choice(phrasings).format(team=rng.choice(list(teams.values())))
                query = parse_counting_question(text)
                truth = ledger.count(query, half, now)
                pattern = rng.choice(patterns)
                place = rng.choice([i for i, p in enumerate(pattern) if p <= truth])
                values = [truth - pattern[place] + p for p in pattern]
                rng.shuffle(values)
                questions[half].append(({"question": text, "position_ms": int(now * 1000),
                                         "options": [{"id": f"o{i + 1}", "text": str(v)} for i, v in enumerate(values)],
                                         "correct_option_id": f"o{values.index(truth) + 1}"}, "counting"))

        subs = defaultdict(list)
        for e in events:
            if e.kind == "substitution" and not any(e.half == h and abs(e.sec - s) <= SUB_SAME_MOMENT_SEC for h, s in subs[e.team]):
                subs[e.team].append((e.half, e.sec))
        for team, moments in subs.items():
            for half, sec in moments:
                if sec < 60:
                    continue
                for place in range(4):
                    for _ in range(50):  # a layout whose question time stays in the half and before the team's next substitution
                        secs, q_time = rng.choice(layouts)
                        shift = sec - secs[place]
                        now = q_time + shift
                        options = [s + shift for s in secs]
                        later = [s for h, s in moments if h == half and sec + SUB_SAME_MOMENT_SEC < s <= now]
                        if min(options) >= 0 and now <= last_sec[half] and not later:
                            break
                    else:
                        continue
                    questions[half].append(({"question": f"Looking back, when did {team} make their last substitution?",
                                             "position_ms": int(round(now) * 1000),
                                             "options": [{"id": f"o{i + 1}", "text": clock_text(half, s)} for i, s in enumerate(options)],
                                             "correct_option_id": f"o{place + 1}"}, "recall_event_time"))

        for half in (1, 2):
            qs = sorted(questions[half], key=lambda x: x[0]["position_ms"])
            stream = []
            for i, (q, sub) in enumerate(qs, 1):
                t = q["position_ms"] / 1000
                q.update({"id": f"q{i}", "metadata": {"category": "dev", "subcategory": sub, "num_of_options": 4,
                                                      "game_time": f"{half} - {int(t) // 60:02d}:{int(t) % 60:02d}"}})
                stream.append({k: q[k] for k in ("id", "position_ms", "question", "options", "correct_option_id", "metadata")})
                n[sub] += 1
            data.append({"id": f"{key}_half_{half}", "inputs": [{"type": "video", "path": f"{game}/{half}_720p.mkv"}],
                         "metadata": {"half": half, "match_key": key, "game": game}, "streaming_vqa": stream})

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "dev.json").write_text(json.dumps({"version": "dev", "task": "streaming_vqa", "seed": args.seed, "data": data}, indent=1), encoding="utf-8")
    (args.out / "prematch_dev.json").write_text(json.dumps(prematch, indent=1), encoding="utf-8")
    print(f"wrote {args.out / 'dev.json'}: {dict(n)}")


if __name__ == "__main__":
    main()
