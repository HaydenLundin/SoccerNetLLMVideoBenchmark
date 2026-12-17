"""
scripts/evaluate_sn_vqa_2027_video.py
Local video QA for the SoccerNet 2027 Streaming VQA challenge (Qwen3.5-4B, NF4, 8 GB GPU).

Per question: `question_window` picks a span of video that ends no later than the
question time (the last few seconds for "now" questions, the named time for recall
questions); frames are decoded from that span only and passed with the question,
its options (players annotated with team and shirt number from the pre-match
roster) and the pre-match facts. No other question, answer or label is an input,
so it stays within RULES.md's permitted inputs under either reading.

The answer is the argmax next-token logit over the option letters, as in the
text-only baseline, so every prediction is valid. Every forward pass starts with
an empty CUDA cache: scores used to depend on whether PyTorch's allocator held a
large freed block (left by an earlier full-logits pass), so the same question could
score differently in runs of different makeup. `fingerprint` in metrics.json hashes
the logits for a fixed synthetic input (f41ea2635a4f189d on this machine); it never
caught that drift, so compare answers against an earlier run as well.
Research note section 12, run-to-run drift.

With --recall-detector, recall_event_time questions ("Looking back, when did X
last take a shot?") are answered differently: each option time gets a short
window centred on it (never past the question time), the window is classified
with the event detector's v2 prompt, and the option with the highest p(kind)
wins. Questions about kinds v2 has no class for (injuries) use the normal path.
Research note section 12.

With --side-team, team and player questions about a corner, shot, goal, offside
or free kick first ask which side of the image the goal is on, from a short,
sharper window ending no later than the question time. If the model is confident,
the pre-match file's playing directions give the attacking team, and the answer is
the best-scoring option on that team. Research note section 12.

With --count-prior, counting questions skip the model: the expected count comes
from base rates (team events per minute, the question's time span, and for a
player a share by roster position), and the option with the highest Poisson
probability wins. processing/event_ledger.py; research note section 12.

With --option-rotations, player and team questions (event_player,
recall_event_player, event_team) are asked once per cyclic rotation of their
options, and each option's letter probability is averaged over the rotations
before the side restriction and the argmax. The model prefers early answer
letters; averaging cancels that. Research note section 12, option-order bias.

With --scorebug-goals, "when did X score a goal?" questions are answered from the
broadcast's score graphic: the top-left corner is read every second from 4 s
before the first option to 12 s after the last (never past the question time),
and the option nearest the moment the score rises, less 5 s, wins. Where no
score graphic or no rise is read, the question falls back to the other paths.
Research note, "Scorebug answers for goal-time questions".

With --causal-close, causal reasoning questions look at the last 20 s before the
question time, as 12 frames at 672 px, instead of 8 frames over the last 60 s:
the play they ask about usually ends 6-15 s before the question, and the wider
view tends to step over it. Questions that name a time keep that time's span.
Research note, "A fixed close view for causal questions".

With --sub-out-starters, "who was substituted out/off" questions whose options mix
starters and substitutes only allow the starters in the pre-match lineup: a
substitute can't go off before coming on, which the pre-match file can't show.
Research note, "Follow-ups to the five checks".

With --position-prior (needs --option-rotations), recall player questions about a
shot, goal or offside score each option as log p + 0.5 * log share, where p is the
rotation-mean probability and share is how often a player in that roster position
does the event (a substitute gets half a midfielder's share). The model alone
leans to defenders. Research note, "Eighteen parallel checks".

Usage (test split):
    python scripts/evaluate_sn_vqa_2027_video.py --gt <sn-vqa-2027>/data/test_GT.json \
        --videos <SN-VQA-2027 dataset root> --prematch <MatchLive-baseline>/data/prematch/test.json
"""

import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

from processing.sn_vqa_2027 import (
    iter_questions, build_submission, validate_submission, check_challenge_safe_model,
    causal_frame_window, question_window, annotate_option, option_time, question_time_sec, option_team,
    rotated_options, mean_over_rotations, sub_out_starters, position_prior,
)
from processing.sn_vqa_2027_events import CLASS_SETS, LETTERS as CLASS_LETTERS, window_messages, recall_event_kind, option_window
from processing.sn_vqa_2027_events import side_event_kind, side_window, side_messages, attacking_team
from processing.sn_vqa_2027_events import is_goal_time_question, scorebug_span, scorebug_answer, SCOREBUG_PROMPT
from processing.event_ledger import parse_counting_question, count_prior_lambda, choose_count_option_by_prior
from scripts.evaluate_sn_vqa_2027_text_only import LETTERS, format_clock, score_by_subcategory

DECODE_STEP_SEC = 0.2  # keep at most 5 decoded frames per second before subsampling
ROTATED = ("event_player", "recall_event_player", "event_team")  # subcategories --option-rotations covers


class HalfVideos:
    """Opens each half's video once and decodes short spans of it."""

    def __init__(self, root: Path, reference: Dict):
        import av
        self._av = av
        self._paths = {}
        for r in iter_questions(reference):
            self._paths[(r["match_key"], r["half"])] = root / r["video_path"]
        self._open = {}

    def frames(self, match_key: str, half: int, start: float, end: float, n: int, width: int) -> List[Tuple[float, "Image"]]:
        """Up to `n` frames in [start, end], oldest first, as (seconds, PIL image)."""
        path = self._paths[(match_key, half)]
        if path not in self._open:
            container = self._av.open(str(path))
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            offset = float(stream.start_time * stream.time_base) if stream.start_time else 0.0
            self._open[path] = (container, stream, offset)
        container, stream, offset = self._open[path]
        container.seek(int((start + offset) / stream.time_base), stream=stream, backward=True)

        height = int(round(width * 9 / 16 / 2)) * 2
        grid, next_t = [], start
        for f in container.decode(stream):
            t = f.time - offset
            if t > end:
                break
            if t >= next_t:
                grid.append((t, f.to_image(width=width, height=height)))
                next_t = t + DECODE_STEP_SEC
        return causal_frame_window(grid, end, end - start, n)


def prematch_lines(prematch: Dict, half: int) -> List[str]:
    if not prematch:
        return []
    lines = []
    for side in ("home", "away"):
        team = prematch[side]
        kit = team.get("kit_color", {}).get("name", "unknown")
        defends = team.get("defends", {}).get(str(half))
        where = f", defending the {defends} goal this half" if defends else ""
        lines.append(f"{team['name']} ({side}): {kit} kit{where}.")
    return lines


def build_messages(record: Dict, frames: List[Tuple[float, object]], half_shown: int, prematch: Dict) -> List[Dict]:
    q = record["question"]
    content = [{"type": "text", "text": (
        "You are watching a live professional soccer broadcast and answering a multiple-choice question.\n"
        + "\n".join(prematch_lines(prematch, half_shown))  # directions for the half the frames come from
        + "\nFrames from the broadcast follow, oldest first, each labelled with its match time. "
        "Nothing after the current time is shown. Replays may repeat earlier play."
    )}]
    for t, image in frames:
        content.append({"type": "text", "text": f"\n[{format_clock(int(t * 1000), half_shown)}]"})
        content.append({"type": "image", "image": image})
    options = "\n".join(
        f"{letter}. {annotate_option(o['text'], prematch)}" for letter, o in zip(LETTERS, q["options"])
    )
    content.append({"type": "text", "text": (
        f"\n\nCurrent time: {format_clock(q['position_ms'], record['half'])}\n"
        f"Question: {q['question']}\n{options}\n\nAnswer with a single letter."
    )})
    return [{"role": "user", "content": content}]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", type=Path, required=True, help="OSL questions file (test_GT.json, or challenge_public.json)")
    parser.add_argument("--videos", type=Path, required=True, help="Root that the OSL video paths are relative to")
    parser.add_argument("--prematch", type=Path, default=None, help="Organizers' pre-match file (rosters, kits)")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--frame-width", type=int, default=448)
    parser.add_argument("--recent-sec", type=float, default=16.0)
    parser.add_argument("--context-sec", type=float, default=60.0)
    parser.add_argument("--recall-detector", action="store_true",
                        help="Answer recall_event_time by classifying a window centred on each option time")
    parser.add_argument("--recall-window", type=float, default=4.0, help="Seconds per option window")
    parser.add_argument("--recall-frames", type=int, default=12, help="Frames per option window")
    parser.add_argument("--side-team", action="store_true",
                        help="Restrict team/player answers to the team attacking the goal side the model sees")
    parser.add_argument("--side-sec", type=float, default=6.0, help="Seconds of video for the side question")
    parser.add_argument("--side-frames", type=int, default=6)
    parser.add_argument("--side-width", type=int, default=896)
    parser.add_argument("--side-confidence", type=float, default=0.8,
                        help="Use the side only when p(left) or p(right) is at least this")
    parser.add_argument("--count-prior", action="store_true",
                        help="Answer counting questions from base rates, without the model")
    parser.add_argument("--option-rotations", action="store_true",
                        help="Average player and team answers over every cyclic order of the options")
    parser.add_argument("--position-prior", action="store_true",
                        help="recall_event_player (shot, goal, offside): add position-share prior to the rotation-mean log-probabilities")
    parser.add_argument("--position-prior-weight", type=float, default=0.5)
    parser.add_argument("--scorebug-goals", action="store_true",
                        help="Answer goal-time questions from when the broadcast's score graphic changes")
    parser.add_argument("--causal-close", action="store_true",
                        help="Show causal reasoning questions a short, denser, sharper view of the last seconds")
    parser.add_argument("--causal-sec", type=float, default=20.0, help="Seconds of video for causal questions")
    parser.add_argument("--causal-frames", type=int, default=12)
    parser.add_argument("--causal-width", type=int, default=672)
    parser.add_argument("--sub-out-starters", action="store_true",
                        help="For substituted-out questions, allow only options in the starting lineup")
    parser.add_argument("--subcategories", nargs="+", default=None, help="Score only these subcategories")
    parser.add_argument("--limit", type=int, default=None, help="Score only the first N questions (smoke test)")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "logs" / "sn_vqa_2027")
    parser.add_argument("--tag", default="video", help="Output folder name")
    args = parser.parse_args()
    if args.position_prior and not args.option_rotations:
        parser.error("--position-prior applies to the rotation-mean probabilities; add --option-rotations")
    check_challenge_safe_model(args.model)

    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
    import transformers.integrations.sdpa_attention as sdpa_attention

    # On the torch 2.6 Windows wheel there is no FlashAttention and the memory-efficient kernel
    # rejects enable_gqa, so transformers' GQA path falls back to the O(n^2) math kernel.
    # Expanding KV heads first (repeat_kv) lets SDPA use the memory-efficient kernel instead.
    sdpa_attention.use_gqa_in_sdpa = lambda *a, **k: False

    reference =json.loads(args.gt.read_text(encoding="utf-8"))
    prematch_all = json.loads(args.prematch.read_text(encoding="utf-8")) if args.prematch else {}
    records = list(iter_questions(reference))
    if args.subcategories:
        records = [r for r in records if r["question"]["metadata"]["subcategory"] in args.subcategories]
    if args.limit:
        records = records[: args.limit]
    has_labels = all("correct_option_id" in r["question"] for r in records)
    videos = HalfVideos(args.videos, reference)

    print(f"[VIDEO] Loading {args.model} (NF4 4-bit)...")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        ),
    ).eval()
    processor = AutoProcessor.from_pretrained(args.model)
    letter_ids = [processor.tokenizer.encode(l, add_special_tokens=False)[0] for l in LETTERS]
    class_keys = [k for k, _ in CLASS_SETS["v2"]]
    class_ids = [processor.tokenizer.encode(l, add_special_tokens=False)[0] for l in CLASS_LETTERS[: len(class_keys)]]

    def fingerprint():
        """Hash of the logits for a fixed synthetic input, to compare the machine and library setup between runs.
        It runs first, on an empty cache, so it never showed the allocator drift (research note section 12)."""
        import hashlib
        import numpy as np
        from PIL import Image
        y, x = np.mgrid[0:252, 0:448]
        images = [Image.fromarray(np.stack([(3 * x + 40 * i) % 256, (5 * y + 25 * i) % 256, (x + y + 60 * i) % 256],
                                           -1).astype(np.uint8)) for i in range(8)]
        torch.cuda.empty_cache()  # every forward starts on an empty cache; see the module docstring
        inputs = processor.apply_chat_template(
            window_messages(images, 4.0),
            add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False,
        ).to("cuda:0")
        with torch.inference_mode():
            logits = model(**inputs, logits_to_keep=1).logits[0, -1].float().cpu()
        return hashlib.sha256(logits.numpy().tobytes()).hexdigest()[:16]

    run_fingerprint = fingerprint()
    print(f"[VIDEO] Fingerprint {run_fingerprint}")

    def answer_by_option_windows(rec, kind, times):
        """Option whose centred window has the highest p(kind); (prediction, windows, n_frames, max prompt tokens)."""
        q, now = rec["question"], question_time_sec(rec["question"])
        best, spans, n_frames, n_tokens = (-1.0, None), [], 0, 0
        for option, (half, sec) in zip(q["options"], times):
            span = option_window(half, sec, rec["half"], now, args.recall_window)
            frames = videos.frames(rec["match_key"], half, span[0], span[1], args.recall_frames, args.frame_width) if span else []
            p = 0.0
            if frames:
                torch.cuda.empty_cache()
                inputs = processor.apply_chat_template(
                    window_messages([image for _, image in frames], args.recall_window),
                    add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                    enable_thinking=False,
                ).to("cuda:0")
                with torch.inference_mode():
                    logits = model(**inputs, logits_to_keep=1).logits[0, -1]
                p = float(torch.softmax(logits[class_ids].float(), 0)[class_keys.index(kind)])
                n_tokens = max(n_tokens, int(inputs["input_ids"].shape[1]))
                del inputs, logits
            spans.append([half, round(span[0], 1), round(span[1], 1)] if span else None)
            n_frames += len(frames)
            if p > best[0]:
                best = (p, option["id"])
        return best[1], spans, n_frames, n_tokens

    def side_restriction(rec, prematch, half_shown, start, end):
        """Option ids on the team attacking the goal side the model sees, or None to leave the options alone;
        and a record of the side question for the log."""
        kind = side_event_kind(rec["question"])
        if not (args.side_team and prematch and kind):
            return None, None
        half, s, e = side_window(half_shown, start, end, rec["half"], question_time_sec(rec["question"]),
                                 args.side_sec, args.recent_sec)
        key = (rec["match_key"], half, round(s, 2), round(e, 2), kind)  # paired team/player questions share a window
        if key not in side_cache:
            frames = videos.frames(rec["match_key"], half, s, e, args.side_frames, args.side_width)
            if not frames:
                return None, None
            torch.cuda.empty_cache()
            inputs = processor.apply_chat_template(
                side_messages([image for _, image in frames], kind),
                add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False,
            ).to("cuda:0")
            with torch.inference_mode():
                logits = model(**inputs, logits_to_keep=1).logits[0, -1]
            side_cache[key] = float(torch.softmax(logits[side_ids].float(), 0)[0])
            del inputs, logits
        p_left = side_cache[key]
        log = {"window": [half, round(s, 1), round(e, 1)], "p_left": round(p_left, 4), "team": None}
        if max(p_left, 1 - p_left) < args.side_confidence:
            return None, log
        log["team"] = attacking_team(prematch, half, "left" if p_left >= 0.5 else "right")
        allowed = [o["id"] for o in rec["question"]["options"] if option_team(o["text"], prematch) == log["team"]]
        return (allowed if 0 < len(allowed) < len(rec["question"]["options"]) else None), log

    def read_scorebug(image) -> str:
        """The 4B's greedy reading of the score graphic in the top-left corner of a 1280 px frame."""
        w, h = image.size
        crop = image.crop((0, 0, int(w * 0.4), int(h * 0.12)))
        crop = crop.resize((crop.width * 2, crop.height * 2))
        torch.cuda.empty_cache()
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": "A frame from a live soccer broadcast."},
                                          {"type": "image", "image": crop}, {"type": "text", "text": "\n" + SCOREBUG_PROMPT}]}],
            add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False,
        ).to("cuda:0")
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=24, do_sample=False)
        return processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def answer_by_scorebug(rec):
        """(prediction or None, log) for a goal-time question; reads are cached by frame, since questions share goals."""
        q = rec["question"]
        times = [option_time(o["text"]) for o in q["options"]]
        span = scorebug_span(times, rec["half"], question_time_sec(q)) if all(times) else None
        if not span:
            return None, None
        half, start, end = span
        reads = []
        for t, image in videos.frames(rec["match_key"], half, start, end, int(end - start) + 1, 1280):
            key = (rec["match_key"], half, round(t, 1))
            if key not in scorebug_cache:
                scorebug_cache[key] = read_scorebug(image)
            reads.append((t, scorebug_cache[key]))
        pred, rise = scorebug_answer([(o["id"], sec) for o, (_, sec) in zip(q["options"], times)], reads)
        return pred, {"window": [half, round(start, 1), round(end, 1)], "n_reads": len(reads),
                      "rise": None if rise is None else round(rise, 1)}

    scorebug_cache: Dict = {}
    side_ids = [processor.tokenizer.encode(l, add_special_tokens=False)[0] for l in "AB"]
    side_cache: Dict = {}
    predictions: Dict = {}
    rows = []
    t_run = time.perf_counter()
    for i, rec in enumerate(records, 1):
        q = rec["question"]
        prematch = prematch_all.get(rec["match_key"])
        kind = times = allowed = side = lam = scorebug = starters = None
        rotations = 1
        if args.scorebug_goals and is_goal_time_question(q):
            scorebug_pred, scorebug = answer_by_scorebug(rec)
        if args.recall_detector and q["metadata"]["subcategory"] == "recall_event_time":
            kind, times = recall_event_kind(q["question"]), [option_time(o["text"]) for o in q["options"]]
        count_query = parse_counting_question(q["question"]) if q["metadata"]["subcategory"] == "counting" else None
        if args.count_prior and count_query:
            lam = count_prior_lambda(count_query, rec["half"], question_time_sec(q), prematch)
            pred, window, n_frames, n_tokens = choose_count_option_by_prior(q["options"], lam), None, 0, 0
        elif scorebug and scorebug_pred:
            kind, pred, window, n_frames, n_tokens = None, scorebug_pred, scorebug["window"], scorebug["n_reads"], 0
        elif kind and all(times):
            pred, window, n_frames, n_tokens = answer_by_option_windows(rec, kind, times)
        else:
            kind = None
            if args.causal_close and q["metadata"]["subcategory"] == "causal reasoning":
                context_sec, n_view, width = args.causal_sec, args.causal_frames, args.causal_width
            else:
                context_sec, n_view, width = args.context_sec, args.frames, args.frame_width
            half_shown, start, end = question_window(rec, args.recent_sec, context_sec)
            frames = videos.frames(rec["match_key"], half_shown, start, end, n_view, width)
            torch.cuda.empty_cache()
            inputs = processor.apply_chat_template(
                build_messages(rec, frames, half_shown, prematch),
                add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                enable_thinking=False,
            ).to("cuda:0")
            with torch.inference_mode():
                logits = model(**inputs).logits[0, -1]
            option_logits = logits[letter_ids[: len(q["options"])]].float()
            window, n_frames = [half_shown, round(start, 1), round(end, 1)], len(frames)
            n_tokens = int(inputs["input_ids"].shape[1])
            del inputs, logits
            rotations = len(q["options"]) if args.option_rotations and q["metadata"]["subcategory"] in ROTATED else 1
            if rotations > 1:
                per_rotation = [torch.softmax(option_logits, 0).tolist()]
                for r in range(1, rotations):
                    shown = {**rec, "question": {**q, "options": rotated_options(q["options"], r)}}
                    torch.cuda.empty_cache()
                    inputs = processor.apply_chat_template(
                        build_messages(shown, frames, half_shown, prematch),
                        add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                        enable_thinking=False,
                    ).to("cuda:0")
                    with torch.inference_mode():
                        logits = model(**inputs, logits_to_keep=1).logits[0, -1]
                    per_rotation.append(torch.softmax(logits[letter_ids[: len(q["options"])]].float(), 0).tolist())
                    del inputs, logits
                mean = mean_over_rotations([o["id"] for o in q["options"]], per_rotation)
                option_logits = torch.tensor([mean[o["id"]] for o in q["options"]], device=option_logits.device)
                prior = position_prior(q, prematch) if args.position_prior and q["metadata"]["subcategory"] == "recall_event_player" else None
                if prior:  # log-score = log p_mean + w * log share; masks below fill with -inf as before
                    option_logits = option_logits.clamp_min(1e-9).log() + args.position_prior_weight * torch.tensor(prior, device=option_logits.device).log()
            allowed, side = side_restriction(rec, prematch, half_shown, start, end)
            if allowed:
                keep = torch.tensor([o["id"] in allowed for o in q["options"]], device=option_logits.device)
                option_logits = option_logits.masked_fill(~keep, float("-inf"))
            starters = sub_out_starters(q, prematch) if args.sub_out_starters else None
            if starters and any(o["id"] in starters and (not allowed or o["id"] in allowed) for o in q["options"]):
                keep = torch.tensor([o["id"] in starters for o in q["options"]], device=option_logits.device)
                option_logits = option_logits.masked_fill(~keep, float("-inf"))
            pred = q["options"][int(option_logits.argmax())]["id"]
        predictions[(rec["sample_id"], q["id"])] = pred
        rows.append({
            "sample_id": rec["sample_id"], "question_id": q["id"],
            "subcategory": q["metadata"]["subcategory"], "prediction": pred,
            "correct": pred == q.get("correct_option_id"),
            "window": window, "n_frames": n_frames, "prompt_tokens": n_tokens,
            "answered_by": ("count prior" if lam is not None else "scorebug" if scorebug and scorebug_pred
                            else f"option windows, p({kind})" if kind
                            else "question, side team" if allowed else "question"),
        })
        if lam is not None:
            rows[-1]["lambda"] = round(lam, 4)
        if side:
            rows[-1]["side"] = side
        if scorebug:
            rows[-1]["scorebug"] = scorebug
        if rotations > 1:
            rows[-1]["option_rotations"] = rotations
        if starters:
            rows[-1]["sub_out_starters"] = starters
        if i % 25 == 0 or i == len(records):
            acc = sum(r["correct"] for r in rows) / len(rows)
            print(f"  [{i}/{len(records)}] running accuracy {acc:.3f} | {time.perf_counter() - t_run:.0f}s")

    out_dir = args.out / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.limit and not args.subcategories:
        submission = build_submission(reference, predictions)
        errors = validate_submission(submission, reference)
        assert errors == [], errors[:5]
        (out_dir / "submission.json").write_text(json.dumps(submission), encoding="utf-8")

    metrics = {
        "model": args.model, "precision": "nf4", "input": "causal video frames + question + pre-match roster",
        "frames": args.frames, "frame_width": args.frame_width,
        "recent_sec": args.recent_sec, "context_sec": args.context_sec,
        "recall_detector": args.recall_detector, "recall_window": args.recall_window, "recall_frames": args.recall_frames,
        "side_team": args.side_team, "side_sec": args.side_sec, "side_frames": args.side_frames,
        "side_width": args.side_width, "side_confidence": args.side_confidence, "count_prior": args.count_prior,
        "option_rotations": args.option_rotations, "scorebug_goals": args.scorebug_goals,
        "causal_close": args.causal_close, "sub_out_starters": args.sub_out_starters,
        "position_prior": args.position_prior, "position_prior_weight": args.position_prior_weight, "causal_sec": args.causal_sec,
        "causal_frames": args.causal_frames, "causal_width": args.causal_width,
        "subcategories": args.subcategories, "limit": args.limit,
        "wall_sec": round(time.perf_counter() - t_run, 1),
        "sec_per_question": round((time.perf_counter() - t_run) / max(1, len(rows)), 2),
        "max_prompt_tokens": max(r["prompt_tokens"] for r in rows),
        "fingerprint": run_fingerprint,
    }
    if has_labels:
        totals = {}
        for r in rows:
            totals.setdefault(r["subcategory"], []).append(r["correct"])
        metrics["per_subcategory_pct"] = {k: round(100 * sum(v) / len(v), 2) for k, v in totals.items()}
        metrics["n_per_subcategory"] = {k: len(v) for k, v in totals.items()}
        if not args.limit and not args.subcategories:
            metrics.update(score_by_subcategory(records, predictions))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
