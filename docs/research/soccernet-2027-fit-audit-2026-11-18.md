# SoccerNet 2027 fit audit (2026-11-18)

An AI-generated plan claimed v5.0.6 maps onto the SoccerNet 2027 challenges. This note records
(1) which of its external claims hold up against official pages and (2) how the repo measures up
against each target. Repo audits were read-only; file:line references are at commit 6eaf2e9.

## 1. External claims vs official sources

| Claim in the plan | Status | Evidence |
|---|---|---|
| Four 2027 tasks: GAR, Streaming VQA, Long Form GSR, Novel View Synthesis | Confirmed | soccer-net.org/challenges/2027; huggingface.co/SoccerNet |
| Deadline 2027-04-25 23:59 AoE | Confirmed (one deadline for all tasks) | same pages; sn-vqa-2027 RULES.md |
| `SoccerNet/SN-VQA-2027` gated HF dataset | Confirmed (SoccerNet NDA, manual approval) | huggingface.co/datasets/SoccerNet/SN-VQA-2027 |
| `github.com/SoccerNet/sn-vqa-2027` | Confirmed | repo + RULES.md |
| `github.com/SoccerNet/sn-gsr-2027` | **Not live (404)**; site marks GSR "Coming Soon" | soccer-net.org/challenges/2027 |
| `OpenSportsLab/SoccerNet-GAR` | Confirmed (64 WC2022 matches, tracking + video, CC-BY-NC-4.0) | HF dataset; arXiv 2511.12606 |
| QLoRA fine-tune on the official SN-VQA-2027 **training split** | **Refuted: no train split.** Test = 4 halves / 700 Q (labels public); challenge = 10 halves / 1,158 Q (hidden) | sn-vqa-2027 README |
| Strict causal streaming | Confirmed, and stricter: the cutoff also covers memory, caches, retrieval, tool calls, state updates | RULES.md |
| Answers are free-form | Multiple choice; submit an option ID or null | RULES.md |
| 2–4 page technical report | Report **required**; **no length stated** | RULES.md |
| Co-authorship on a CVPR 2027 CVSports summary paper | **Not found** on any official page | — |
| Permanent CodaBench phases ("Ends: Never") for Action Spotting and BAA | **Unverified.** soccer-net.org doesn't mention them; CodaBench sits behind an Anubis bot check we didn't pass | soccer-net.org/tasks/action-spotting; /challenges/2026 |
| 8 GB GPU is "genuinely competitive" | Unsupported. Remote LLM/VLM APIs are allowed. MatchLive baseline: Gemini 84.5 avg, local Qwen 27B 67.2 on test. Organizer sample predictions: 41.76% | RULES.md; github.com/Becomebright/MatchLive-baseline |

Other SN-VQA-2027 rules: visual only (no audio, ASR or commentary); no web search or retrieval;
pre-match metadata (rosters, kits, lineups, directions) allowed; metric = unweighted mean of six
subcategory accuracies; submissions to CodaBench competition 18329 as OSL JSON.

## 2. Repo vs each target

| Target | Verdict | Main gaps |
|---|---|---|
| SN-VQA-2027 | Best fit; still needs work | Window runner looks up to 60 s ahead (`scripts/run_local_benchmark.py:916`); VQA clips include frames after the question (`scripts/evaluate_v3_vqa.py:70`); clock overlay is clip-relative while questions use match time; no OSL JSON writer; Track C is 12 self-authored Qs on the base model. Our Stage 2 audio pre-gate is **not allowed** under the visual-only rule. |
| SN-GSR-2027 | Large effort; devkit not released | HSV-threshold detector with Man Utd/Arsenal kits hardcoded (`processing/pitch_geometry.py:537-605`); no ball detector; Track H OCR is a simulated literal; custom single-frame GS-HOTA; 8–12 hand-labelled frames |
| SoccerNet-GAR | Not realistic | No fixed-label clip classifier; tracking is a 650-frame evaluation script |
| Action Spotting (permanent) | Format ready, coverage not | Official `results_spotting.json` + devkit already in use; never run on the official test split (~140–300 GPU-h per config estimated); tight mAP about 0.06 |
| Ball Action Anticipation | Not a fit | Markov code rescores spotting output and doesn't forecast; Track E is scripted |
| Technical report | Trim: hours. Numbers: days–weeks | No result in the paper uses an official split; known caveats (MES-5 in-sample tuning, unconfirmed 2.95 s offset, scripted Tracks D–H) carry over |

## 3. Side findings (not challenge-specific)
- `paper/main.tex:99` figure shows MV-Foul 100% / BAS 1.0000 without "scripted" (body text discloses it).
- `CITATION.cff` still says version 5.0.2.
- LOMO 0.1613 / 0.0261 (`README.md:58`) has no committed JSON source.
- QLoRA adapter README is an unfilled template; dataset card says MIT, but SoccerNet-derived data is NDA/"other".

## 4. Text-only baseline on the SN-VQA-2027 test split (2026-11-18)

Script: `scripts/evaluate_sn_vqa_2027_text_only.py` (Qwen3.5-4B, NF4, no video; the answer is
the argmax next-token logit over the option letters, so every prediction is valid and deterministic).
Logs: `logs/sn_vqa_2027/text_only_question/`, `logs/sn_vqa_2027/text_only_history_smoke/`.

Subcategory accuracy (%), score = unweighted mean of the six:

| System | counting | recall time | recall player | event team | event player | causal | **Mean** |
|---|---|---|---|---|---|---|---|
| n (test) | 84 | 200 | 129 | 118 | 130 | 39 | 700 |
| Chance (2- or 4-way) | 25.0 | 25.0 | 25.0 | 50.0 | 25.0 | 25.0 | **29.2** |
| Ours: Qwen3.5-4B text-only | 31.0 | 28.5 | 28.7 | 50.0 | 33.1 | 35.9 | **34.5** |
| GPT-5.5 text-only (MatchLive README, not run by us) | 36.9 | 26.0 | 45.0 | 48.3 | 43.1 | 51.3 | **41.8** |
| Organizer sample predictions | | | | | | | **41.8** |
| MatchLive, local Qwen3.8-27B (README) | 42.9 | 70.5 | 79.1 | 84.7 | 72.3 | 53.8 | **67.2** |
| MatchLive, gemini-3.8-flash (README) | 58.3 | 82.0 | 96.1 | 96.6 | 96.9 | 76.9 | **84.5** |

Findings:
- **Answer positions are perfectly balanced** in every subcategory, so a constant option scores chance.
- **The 4B text-only model is only slightly above chance:** 236/700 vs 204.5 expected, z = 2.7. No single
  subcategory is clearly above chance except event_player (z = 2.1). Team questions are exactly 50%.
- **Text-only does almost nothing for event timing.** recall_event_time (200 Qs, the largest group) is at
  chance for both us (28.5) and GPT-5.5 (26.0). That group needs video plus memory.
- **Counting is the weak spot even for the best published system** (58.3 for Gemini MatchLive, vs 82–97
  elsewhere). With equal subcategory weights it is the highest-headroom target.
- **Earlier questions don't measurably leak answers at 4B scale.** On the first 120 questions (one half),
  adding every earlier question as context: 49 vs 45 correct, 13 vs 9 discordant, exact McNemar p = 0.52.
  This needs a stronger model before it can be ruled out.
- **Speed:** question-only prompts (≤197 tokens) take 0.7 s each; history prompts (≤6k tokens) take ~45 s.
  (Corrected 2026-11-24: this was first blamed on the missing `flash-linear-attention` / `causal_conv1d` kernels. Profiling
  showed the main cost is the 8 full-attention layers. On this torch 2.6 Windows wheel, transformers' GQA path for SDPA falls
  back to the O(n²) math kernel; see section 11.)

## 5. Counting event ledger, and challenge-match overlap with our own data (2026-11-18)

**Ledger** (`processing/event_ledger.py`, tests in `scripts/test_event_ledger.py`):
- **Question parsing:** every counting question follows one template,
  "{As of now | Over the whole match so far | In/Over the past N minutes}, how many {events} has {subject}
  {verb}?". The parser covers 84/84 test and 150/150 challenge questions.
- **Subjects:** a team in 31/84 test questions and 67/150 challenge questions; otherwise a player.
- **Event kinds:** shots dominate. The challenge adds "been involved in" and cards, which test does not have.
- **Scopes:** 51 of 84 test questions are cumulative and 33 are 10- or 20-minute windows. 63 of 84 are asked
  in the second half, so the ledger is keyed by `match_key` and spans both halves.
- **Causality:** each event stores when perception *observed* it. A detector that looks ahead (e.g. our
  60 s windows) stays causal by timestamping its events at the window end.
- **Untested assumptions:**
  - shots = on + off target;
  - free kicks = direct + indirect;
  - "past N minutes" uses video time within a half, and match clock across the break with first-half stoppage
    clamped to 45:00 (changed 2026-11-24; before, stoppage was clamped within the first half too);
  - "as of now" = "whole match so far".
  These need event-level ground truth to check.

**Challenge matches overlap with data we already used.** The team options of each sample's `event_team`
questions identify the five hidden challenge matches as Chelsea v Man City, Chelsea v West Brom, Chelsea v
Newcastle, Chelsea v West Ham, and Arsenal v Tottenham. Our `eval_set.json` contains 2015-16 fixtures of
the first four:
- `2015-08-16 Man City 3-0 Chelsea` (game 1, MES-5)
- `2015-08-23 West Brom 2-3 Chelsea` (game 2, MES-5)
- `2015-09-26 Newcastle 2-2 Chelsea` (game 5)
- `2015-10-24 West Ham 2-1 Chelsea` (game 7)

For games 1 and 2 the identity is confirmed. Corner times in the challenge questions and options fall within
5 s of our SoccerNet-v2 corner labels 4/10 and 8/16 times, against about 0.2 and 0.9 expected by chance.
Games 5 and 7 are only matched by team and season so far.

Consequences under the "no external match information" rule:
- **QLoRA adapter:** trained on games 4 and 7 (`dataset_manifest.json`: 128 + 139 samples). If game 7 is the
  challenge West Ham match, the adapter must not be used for a challenge submission.
- **MES-5 routing and rescoring:** tuned on games 1 and 2. They can't be used either.
- **M15 prior:** excludes the MES-5 games but may include games 5 and 7. Check before use.
- **The ledger:** must never be filled from SoccerNet-v2 labels for these games.

Enforced in code (2026-11-19): `check_challenge_safe_model` in `processing/sn_vqa_2027.py` refuses the QLoRA adapter
and any local PEFT adapter, and `scripts/evaluate_sn_vqa_2027_text_only.py` calls it before loading a model.
`scripts/test_sn_vqa_2027.py` (CI) fails if any SN-VQA-2027 file imports QLoRA, MES-5, MECE-routing or Markov-prior
code, directly or through other repo modules.

Test-split matches are Chelsea v Manchester United and Chelsea v Liverpool. `eval_set.json` contains
`2015-12-28 Man Utd 0-0 Chelsea`; identity unconfirmed.

## 6. Oracle checks for the counting ledger (2026-11-19)

**Test matches identified.** I downloaded SoccerNet-v2 `Labels-v2.json` for five candidate fixtures and matched them
to the test answers to "Which team is taking the … now?". Diagnostic use only; these are labels, never submission inputs.
- `game1` = **2016-02-07 Chelsea 1-1 Manchester United**: 45/60 question times within 5 s of a label, 41 with the right team.
- `game2` = **2016-09-16 Chelsea 1-2 Liverpool**: 52/58 within 5 s, 51 with the right team.
- Other candidates matched 16–27 times and 3–8 teams. Neither test match is in `eval_set.json`, so the test split is clean.

**SoccerNet-v2 events as an oracle: 21/31 team counting questions.** I filled the ledger with SoccerNet-v2 events and
team labels and asked only the team-subject questions.
- The misses are coverage, not timing. VQA questions come about 2–3 s after the SoccerNet-v2 label, and looking up to
  60 s ahead changes nothing.
- The VQA set has its own event annotations. Game 1 has 19 corners against 17 in SoccerNet-v2.
- A perception model trained to SoccerNet-v2 definitions is therefore capped well below 100% on counting.
- Rule variants: counting goals as shots gives 22/31; on-target-only gives 18; direct free kicks only gives 18.

**The question stream defines the countable events: 84/84.** Each event question ("Which team / Who is taking the
<kind> now?") is asked at the moment an event happens. A ledger built only from earlier event questions plus their
correct answers reproduces 74/84 counting answers. With goals also counted as shots, it reproduces **84/84** (team
31/31, player 53/53). Counting is bookkeeping over one's own answers to the "now" questions.

Sensitivity: I replaced each "now" answer with a random wrong option with probability 1 − p (50 draws each):

| "now"-question accuracy p | 1.00 | 0.97 | 0.90 | 0.80 | 0.70 | 0.50 | 0.33 |
|---|---|---|---|---|---|---|---|
| counting accuracy (mean %) | 100 | 92.7 | 79.7 | 70.5 | 60.5 | 51.6 | 43.8 |

MatchLive's Gemini run scores 96.6/96.9 on event_team/event_player but 58.3 on counting. At p ≈ 0.97, bookkeeping
predicts about 93%.

**Caveats:**
1. **Rules:** this uses earlier questions as inputs, which the rules' list of permitted inputs does not include.
   See section 7. Don't rely on it for a submission without a written answer from the organizers.
2. **The challenge split differs:**
   - 83 of 150 counting questions use "been involved in" (shots, offsides, goals), whose meaning (main actor only,
     or assists too) is unknown.
   - Challenge substitution events come only as "Who is being substituted in/out now?" with no team question, so the
     4 substitution-count questions need the player's team, e.g. from the permitted rosters.
   - 100% on test does not transfer automatically.
3. **The error model is simple:** uniform random wrong answers. Real errors are correlated (e.g. confusing two
   teammates).

Code: `ledgers_from_now_questions` and the goal-as-shot rule in `processing/event_ledger.py`. `scripts/test_event_ledger.py
--official-dir` asserts the 84/84 oracle.

## 7. Permitted inputs: what the rules say (2026-11-19)

Sources: RULES.md and README of github.com/SoccerNet/sn-vqa-2027, and the code of github.com/Becomebright/MatchLive-baseline.
The HF dataset card (gated), CodaBench and Discord were not read.

**The list of permitted inputs is closed, and it does not include earlier questions.** RULES.md: at question time `t`
"a method may use only the match video observed up to and including `t`, the current question and answer options,
the question timestamp, and permitted match metadata". The cutoff covers "memory, cached features, retrieved frames,
tool calls, and state or model updates", and "Predictions must use only the permitted inputs listed above."
- Earlier questions, previous answers and question history are not mentioned anywhere in the repo.
- Read strictly, "the current question" excludes earlier ones. That rules out the counting ledger built from the
  question stream, and also our `--mode history` text-only run (a test-split diagnostic, never a submission).
- A lenient reading says earlier questions sit inside the cutoff. Nothing in the text supports that over the strict one.

**The official baseline uses no question history.** MatchLive's `scripts/run_qa.py` says the model sees "the pre-match
facts, the question and its options, and nothing else from the question file". It answers questions independently in a
thread pool. Its video memory is built from frames only. So the baseline neither uses nor tests the practice.

**Delivery.** The whole question file (`challenge_public.json`, 1,158 questions) is handed out up front and scored as
one JSON file. Nothing technical stops a method from reading other questions. Compliance is judged from the required
technical report: "rule compliance is assessed from the report and method review."

**Pre-match metadata** is limited to "team names, kit colors, rosters and jersey numbers, initial lineups and positions,
and playing directions once they have been established from the broadcast". Rosters cover the substitution-team gap
(section 6, caveat 2). The baseline's `data/prematch/` files key players by team.

**Where to ask:** the README points to the SoccerNet Discord (discord.gg/cPbqf2mAwF) for "rule clarifications". GitHub
issues are enabled on the repo; it has no issues or discussions yet.

**Consequence (see section 8):** treat the ledger as video-fed only. Perception (a spotting model or VLM watching frames up to `t`)
appends events, and counting reads them. That is permitted under either reading. Filling it from the question stream
stays a diagnostic until the organizers answer.

## 8. Where MatchLive loses counting points (2026-11-20)

**How MatchLive builds memory** (read from github.com/Becomebright/MatchLive-baseline; nothing run):
- Perception runs on every frame: RF-DETR detection, BoT-SORT tracking, a jersey-number classifier and kit colours.
- A VLM then reads 30 s windows (5 s overlap) at 2 fps, about 60 frames of 960x540 per call. It returns typed events: shot, goal, card, foul, substitution, penalty, free kick, offside, corner, injury.
- Rules merge repeat sightings. An LLM arbiter settles conflicts.
- Each event enters an append-only log at `t_known` = window end + API latency. Questions see only `known_by(now)`, so memory lags events by 30–90 s.
- The QA agent is generic: up to 4 rounds of tools (event list, state, frames up to `now`). It is the same for every subcategory, and counting is left to the LLM reading event counts.
- Per subcategory, Gemini scores counting 58.3, recall_event_time 82.0, recall_event_player 96.1, event_team 96.6, event_player 96.9, causal 76.9.

**Lag is not the main loss: 30–90 s of lag costs 11–14 points at most.** I rebuilt the ledger from the test "now" questions with correct answers (a diagnostic, test split only) and delayed every event's observation by L seconds:

| lag L (s) | 0 | 5 | 10 | 20–60 | 90 | 120 |
|---|---|---|---|---|---|---|
| counting accuracy | 100 | 92.9 | 91.7 | 89.3 | 85.7 | 82.1 |

- The first 5 s cost 6 questions. These are asked seconds after an event the answer already includes.
- The latest relevant event (any subject) falls within 10 s of the question for 15/84 counting questions, and within 90 s for 32/84. The median gap is 124 s.

**So the 58.3 comes mostly from event quality.** MatchLive answers "now" questions at about 97% when asked directly, but its window analyzer's ledger counts at 58.3. With the lag above and 97%-accurate events, bookkeeping would predict about 80–90% (section 6 table).

**Levers, in order:**
1. Event recall and precision under the VQA's own event definitions, with replays de-duplicated.
2. Deterministic counting over the ledger instead of LLM counting.
3. A short-lag path: check the last few seconds of video when a count question arrives, to catch the event that just happened.

**Inputs we now have:** the official pre-match rosters (`data/prematch/test.json` and `challenge.json` in the MatchLive repo) list each team's players with shirt numbers, starters and bench. That covers team attribution for substitutions.

**Blocked:** the SN-VQA-2027 videos (test: 4 halves, 3.4 GB; challenge: 10 halves, 9.8 GB) are in the gated `SoccerNet/SN-VQA-2027` dataset. This machine has no Hugging Face login with access (HTTP 401), and none of the local SoccerNet videos are test matches.

## 9. Local video runner, stage 1 (2026-11-20)

Decision: event detection and QA run on local Qwen3.5-4B only (NF4, 8 GB GPU); no paid API.

`scripts/evaluate_sn_vqa_2027_video.py` answers each question from the video alone, with no memory across questions:
- `question_window` (in `processing/sn_vqa_2027.py`) picks the span to show, always ending at or before the question time. "Now" questions get the last 16 s. Questions naming a time get that time ±10 s, including recall_event_player ("the corner at first half, 03:22"), match clock ("around 88:53") and "the 12th minute". recall_event_time gets the span of its option times. Other questions get the last 60 s.
- On the test split the window covers 129/129 recall_event_player, 200/200 recall_event_time and 32/39 causal questions with a named time. On the challenge split it covers 215/215, 493/493 and 1/50; challenge causal questions are asked right after the play, so they get the 60 s span.
- Frames: PyAV seeks to the span and keeps at most 5 frames/s, then `causal_frame_window` takes 8, at 448x252 and labelled with the match clock. On a local non-challenge video (Tottenham v Liverpool 2016-08-27), 8 frames decode in 0.4–1.4 s.
- Player options are labelled with team and shirt number from the official pre-match roster (`annotate_option`); this covers 100% of player options on both splits. Kits and playing directions go in the prompt.
- Answers are picked by the next-token logit over the option letters, as in the text-only run. Smoke run: 2.0 s per question at about 1,200 prompt tokens, so the test split takes about 25 min.

Not yet measured: no test videos (section 8, Blocked).

Next levers, after the first test run:
- **Goals from the scorebug.** The broadcast overlay shows the score and clock in every frame. Goal counts can be read from the latest frame.
- **A sharper last frame for player questions.** Jersey numbers are unreadable at 448 px.
- **Counting from a video-fed ledger.** Run event detection over windows up to `t` with the same model, then count with code (sections 6 and 8).

## 10. First video run on the test split (2026-11-23)

**Videos.** HF access to `SoccerNet/SN-VQA-2027` is still refused for our account, so this run uses SoccerNet's own 720p halves of the two test matches:

| Test match | SoccerNet game |
|---|---|
| game1 | `england_epl/2015-2016/2016-02-07 - 19-00 Chelsea 1 - 1 Manchester United` (train split) |
| game2 | `england_epl/2016-2017/2016-09-16 - 22-00 Chelsea 1 - 2 Liverpool` (train split) |

How we know they match the SN-VQA files:
- **Lineups and goals.** The pre-match lineups and the goal-count answers identify the games.
- **Same video, audio removed.** Our copies are not byte-identical to the SN-VQA files. In all four halves, our Vorbis audio track accounts for 96.8% of the size gap, and the rest is consistent with that track's container overhead.
- **Time alignment.** All five goal times named in the questions show the goal within about 2 s in our copies.
- **No leakage.** Neither game appears in `eval_set.json`, `data/` or `hf_dataset/`, so nothing we trained or tuned has seen them.

The halves are hard-linked into `data/sn_vqa_2027/video-test/` in the main checkout. A challenge submission must still use the official files.

**Result.** The defaults are 8 frames, 448 px width, 16 s/60 s windows, Qwen3.5-4B NF4. The run took 2.15 s per question, 25 min in total, with at most 1,250 prompt tokens. Logs are in `logs/sn_vqa_2027/video_v1/`.

| Subcategory | n | Text-only | Video | Paired (video-only right / text-only right), McNemar p |
|---|---|---|---|---|
| counting | 84 | 30.95 | 25.00 | 6 / 11, p = 0.33 |
| recall_event_time | 200 | 28.50 | 36.50 | 57 / 41, p = 0.13 |
| recall_event_player | 129 | 28.68 | 52.71 | 53 / 22, p < 0.001 |
| event_team | 118 | 50.00 | 67.80 | 22 / 1, p < 0.001 |
| event_player | 130 | 33.08 | 46.92 | 36 / 18, p = 0.02 |
| causal reasoning | 39 | 35.90 | 28.21 | 5 / 8, p = 0.58 |
| **Subcategory mean** | 700 | **34.52** | **42.86** | +8.3 points, bootstrap 95% CI +3.5 to +13.3 |

For reference, MatchLive reports 67.2 with Qwen3.8-27B and 84.5 with Gemini.

What this says:
- **Video helps where one look at the right moment answers the question.** The gains are in event_team and recall_event_player, which stay significant after a Holm correction for the six subcategories. event_player's gain (p = 0.02) does not survive the correction (its threshold is 0.0125), so treat it as likely rather than shown.
- **Counting and causal show no measurable change.** Counting needs the whole half, and an 8-frame window cannot count. The causal sample (39) is too small to read.
- **recall_event_time's gain is not significant (p = 0.13).** The option span is about 50 s (median 51 s, p10–p90 47–53 s), so 8 frames are about 7 s apart and can miss a short event.

The next levers in section 9 still apply. They now have measured targets:
- **Counting:** the scorebug for goals, then a video-fed ledger for everything else.
- **recall_event_time:** more frames or a denser scan of the option span.

## 11. Speed fix, review fixes, and event detection on all four test halves (2026-11-24)

### Speed: the attention fallback, not the linear-attention kernels

transformers warns that `flash-linear-attention` and `causal_conv1d` are missing, but those layers weren't the bottleneck. I timed one 12-frame, 896 px window (5,462 tokens):
- The 24 linear-attention layers took about 0.1 s each.
- The 8 full-attention layers took 1.3 s each and added 4.6 GiB. Peak memory reached 8.38 GiB on an 8 GiB card, so Windows spilled to shared memory.

**Cause:** transformers calls SDPA with `enable_gqa=True` (16 query heads, 4 KV heads). The torch 2.6 Windows wheel has no FlashAttention, and its memory-efficient kernel rejects mismatched head counts, so SDPA falls back to the O(n²) math kernel.

Reproduced standalone at the model's shapes:

| Call | Kernel | Time | Extra memory |
|---|---|---|---|
| `enable_gqa=True` | math | 0.15 s | 4.5 GiB |
| KV heads expanded first | memory-efficient | 0.012 s | 0.13 GiB |

**Fix:** the video runner and the detector set `transformers.integrations.sdpa_attention.use_gqa_in_sdpa` to return False, so KV heads are expanded first. I also installed `triton-windows` 3.2 and `flash-linear-attention` 0.6, which matches the reference to 4 decimals.

| Setup | Time per window | Peak memory |
|---|---|---|
| Stock | 13.7 s | 8.38 GiB |
| fla only | 9.2 s | 8.38 GiB |
| Patch only | 3.85 s | 4.97 GiB |
| Patch + fla | **2.9 s** | 4.39 GiB |

The test QA run dropped from 2.15 to 1.1 s per question.

### Review of sections 4–10

Two independent reviews (pipeline; ledger and detector scoring) found no causality leak:
- All 700 logged windows end at or before their question time, and none comes from a later half.
- Every metric in sections 4 and 10 reproduces from the raw predictions and `test_GT.json`.

Bugs found and fixed (commits `77ab9f2`, `316ed1e`):
- **Second-half stoppage times were shifted by 45 minutes.** "Second half, 45:45" is counted from the start of the half, not the match clock; in both splits every such time precedes its question. 17 test questions (13 recall_event_time, 4 recall_event_player) were shown the wrong span of video, for example 0:35–1:25 instead of 45:35–46:25.
- **The prompt stated the goal directions for the question's half** even when the frames came from the earlier half (8 test questions).
- **The ledger put both halves on one seconds axis.** First-half stoppage past 2700 s therefore sorted after early second-half play. No current question triggers this, but a video-fed ledger would. It now orders events by (half, sec).
- **Smaller fixes:** text-only scoring crashed on partial runs, and the model guard missed names like `MES-5` or `*-sft-merged`.

**Re-run** (`logs/sn_vqa_2027/video_v2/`, same settings as `video_v1`, with fixes and new kernels):

| Subcategory | v1 | v2 |
|---|---|---|
| counting | 25.00 | 25.00 |
| recall_event_time | 36.50 | 37.00 |
| recall_event_player | 52.71 | 54.26 |
| event_team | 67.80 | 68.64 |
| event_player | 46.92 | 49.23 |
| causal reasoning | 28.21 | 25.64 |
| **Mean** | **42.86** | **43.30** |

The change is noise:

| Questions | n | v1 correct | v2 correct | Answers changed |
|---|---|---|---|---|
| Window moved (stoppage fix) | 17 | 8 | 8 | 8 (+3/−3) |
| Frames from an earlier half (direction fix) | 8 | 0 | 0 | 0 |
| Unchanged window (kernel change only) | 675 | 306 | 312 | 28 (+12/−6, p = 0.24) |

- The right video didn't help the 17 stoppage questions. Most are recall_event_time, where 8 frames about 7 s apart can't separate options 10 s apart.
- **Kernel rounding alone changes about 4% of answers.** Differences under about 1 point between runs on different kernels are not evidence.

### Event detection on all four test halves

Code: `scripts/detect_events_sn_vqa_2027.py` (GPU), `scripts/score_events_sn_vqa_2027.py`, and `processing/sn_vqa_2027_events.py`. Window outputs are in `logs/sn_vqa_2027/events/`. `scripts/test_sn_vqa_2027_events.py --official-dir` reproduces the numbers below.

**Detectors.** Both run with Qwen3.5-4B, scoring each window by letter logits. They are scored against the moments of the test "now" questions, which is diagnostic only.
- **v2:** a 12-class prompt (with decoys such as cross, close-up and throw-in) on 6 s windows at 448 px and 2 fps, about 7–10 min per half.
- **shot_bin:** a yes/no shot question on 12 s windows at 896 px and 1 fps, about 15–20 min per half.

**Strict scoring** replaces the looser rule used on game1 H1 earlier:
- A window must contain the event moment, taken as the question time minus 2.5 s.
- Each detection is credited to at most one event.
- Ranks are worst-case among ties: the probabilities are coarse, so 218 of 225 windows in one run share their value with another window.

The earlier rule credited any window within a 19–25 s zone, which a random top-20 pick passes 17% of the time.

Ranking quality (AUC: windows containing an event vs all others):

| | g1h1 | g1h2 | g2h1 | g2h2 | Mean |
|---|---|---|---|---|---|
| shot, shot_bin 896 px | 0.85 | 0.78 | 0.80 | 0.69 | 0.78 |
| shot, v2 448 px | 0.85 | 0.88 | 0.78 | 0.96 | **0.87** |
| corner, v2 | 0.89 | 0.91 | 0.98 | 0.98 | **0.94** |

Free kicks, offsides, cards and substitutions rank between 0.43 and 1.00, but each half has only 1–7 of them.

**Shots as counts.** Detection is peak picking: windows are taken in order of p(shot), and any window within 30 s of one already taken is dropped, so the number of detections is the predicted count.
- Cut-offs were chosen on game1 H1 only.
- A detection may start up to 15 s after the shot, because the clearest cues (reactions, the replay wipe) follow it.
- The random baseline uses the same number of detections, placed under the same rule.

Held-out halves (34 shots):

| Detector (cut-off) | Found | Real | F1 | Random F1 | Count error per half |
|---|---|---|---|---|---|
| v2 448 px (p ≥ 0.02) | 18/34 | 18/77 | 0.32 | 0.11 | +22, +8, +13 |
| shot_bin 896 px (p ≥ 0.9) | 8/34 | 8/20 | 0.30 | 0.09 | +2, −12, −4 |

- **The 896 px advantage seen on game1 H1, the half the prompts were tuned on, was a selection effect.** On held-out halves both detectors reach about 3× random. The pipeline now uses v2 at 448 px for every class: it's one pass at about 2.2× lower cost.
- **Neither gives usable counts.** v2 overcounts by 8–22 shots per half. shot_bin's probability scale collapses on game2 (12 too few in one half). Counting options differ by one or two, so a ledger fed by either would stay near chance.
- **Corners rank well but a fixed threshold fails.** At p ≥ 0.5, 10/28 are found, with 10 of 31 detections real, despite AUC 0.89–0.98. The probability scale shifts between halves.

**Caveats:**
- The truth set is the events the test asks about. Real shots it skips count as false positives; in game1 H1 the VQA set and SoccerNet-v2 share only 5 of their 9 and 7 shots.
- Each cut-off was tuned on one half, and there are four halves in total.

### Per-half shot cut-off (2026-11-24)

The cut-off now applies to each window's **causal percentile**: the share of this half's windows so far, itself included, whose p(shot) is at or below its own. Later video never changes the value, so a streaming answerer may use it.
- Windows in a half's first 120 s get no detections, because a percentile over a handful of windows is noise. The 120 s was set before scoring.
- The percentile cut-off was chosen on game1 H1 only, from 0.80–0.995. Peak picking, the lead and the random baseline are unchanged.
- **Rate baseline for counts:** game1 H1's shots per second times each half's length. A fixed percentile fires at a roughly fixed rate, so it has to beat this to show that it tracks the match.

Held-out halves (34 shots):

| Detector (cut-off) | Found | Real | F1 | Random F1 | Count error per half | Sum of \|count error\| |
|---|---|---|---|---|---|---|
| v2 (p ≥ 0.02) | 18/34 | 18/77 | 0.32 | 0.11 | +22, +8, +13 | 43 |
| v2 (percentile ≥ 0.93) | 16/34 | 16/61 | 0.34 | 0.10 | +9, +3, +15 | 27 |
| shot_bin (p ≥ 0.9) | 8/34 | 8/20 | 0.30 | 0.09 | +2, −12, −4 | 18 |
| shot_bin (percentile ≥ 0.97) | 10/34 | 10/27 | 0.33 | 0.09 | −3, −4, 0 | 7 |
| Rate baseline | | | | | −3.9, −3.7, +2.2 | 9.8 |

- **It fixes shot_bin's calibration collapse.** Game2 goes from 1 and 3 detections to 9 and 7, and the sum of count errors falls from 18 to 7.
- **Counts barely beat a constant rate.** shot_bin's errors follow the rate baseline's half by half (−3, −4, 0 against −3.9, −3.7, +2.2). v2 is worse than the rate baseline. A percentile cut-off makes the detection rate the same in every half, which also removes the signal that one half had more shots than another.
- **F1 gains are within noise:** 0.32 → 0.34 and 0.30 → 0.33 on 34 shots.
- **The warm-up matters little.** Over 0, 60, 120 and 240 s the chosen cut-off stays the same and F1 stays at 0.33–0.36. Three held-out shots fall in the first 120 s.
- **Peak picking still looks up to 30 s ahead.** The cut-off is causal, but a window can be dropped for a higher one up to 30 s later. A ledger would therefore confirm a shot up to 30 s late, or pick forward in time order instead.

### Where the counting points are: detection vs attribution (2026-11-24)

Exploratory, run from scratch scripts on the committed window outputs; no repo code changed.

**What the counting questions ask.**

| Split | Counting questions | About shots | Shots, about a player |
|---|---|---|---|
| test | 84 | 37 | 28 |
| challenge | 150 | 74 | 55 |

Offsides come second on the challenge set (31, of which 21 are about a player). Corners have 10 questions in each split. On the challenge set, 83 of the 150 counting questions are about a player, not a team.

**Corners.** The per-half percentile cut-off overcounts by 13–19 per held-out half, because game1 H1 has too few corners to tune on. The absolute p ≥ 0.5 cut-off lands near the right counts (+2, −1, +1), but finds only 5 of 16 held-out corners, so those counts are close by coincidence.

**Better shot evidence from what we already have: none.** Each cue's causal percentile in its half, alone and averaged with v2's p(shot):

| Score | Mean AUC (4 halves) |
|---|---|
| v2 p(shot) | 0.87 |
| shot_bin p(shot) | 0.78 |
| v2 replay in the next 30 s | 0.54 |
| v2 goal kick in the next 24 s | 0.63 |
| v2 corner in the next 30 s | 0.62 |
| v2 + shot_bin over the next 12 s | 0.87 (held-out F1 0.36) |

Adding the after-shot cues to the average lowers AUC to 0.75–0.81.

**A bound on shot-count accuracy.** Ledgers were built from detections and scored on the 37 test shot-count questions with `choose_count_option`:
- A detection matched to a true shot (strict rule, 15 s lead) takes that shot's time and attribution.
- A false detection gets a random team and a random player from the match.
- Detections become visible 30 s after their window ends, because of the peak-picking look-ahead.
- Every result is a mean over 50 draws of the random choices.

"Measured" attribution is right with the video QA run's accuracy on the shot/goal "now" questions: 70% for team (chance 50%) and 49% for player (chance 25%). Those choices are among 2 teams or 4 listed players. A ledger has to pick from a whole squad, so "measured" is optimistic.

| Ledger fed by | Attribution | Team (9) | Player (28) | Total (37) |
|---|---|---|---|---|
| Video QA run (no ledger) | | 3 | 7 | 10 |
| Empty ledger (always 0) | | 2 | 8 | 10 |
| Chance (expected) | | | | 9.2 |
| Question-stream oracle (diagnostic) | oracle | 9 | 28 | 37 |
| Perfect detection, visible 30 s late | oracle | 6.0 | 28.0 | 34.0 |
| v2, percentile ≥ 0.93 | oracle | 5.3 | 12.6 | 17.9 |
| shot_bin, percentile ≥ 0.97 | oracle | 5.1 | 14.4 | 19.5 |
| Perfect detection, visible 30 s late | measured | 4.6 | 14.9 | 19.5 |
| v2, percentile ≥ 0.93 | measured | 5.3 | 11.2 | 16.5 |
| shot_bin, percentile ≥ 0.97 | measured | 4.3 | 12.1 | 16.4 |

- **Current detections looked worth wiring in, if attribution held up.** At measured attribution the ledger answers about 16.5 of 37, against 10 for the video QA run. The next subsection shows that attribution does not hold up, and that most of this gain is an artefact of how the test options are built.
- **Player attribution is the bigger bottleneck.** Perfect detection with measured attribution (19.5) is barely better than our detections with measured attribution (16.5). Perfect detection with oracle attribution reaches 34.
- **The 30 s visibility delay costs 3 of 9 team questions** even with perfect detection: questions asked soon after a shot don't see it yet.
- **Scale:** the score is the unweighted mean of six subcategories. 6.5 more of the 84 counting questions is 7.7 points of counting, or about 1.3 points of the score. (Corrected 2026-11-25: this said 0.9 points of pooled accuracy.)

### Player attribution from the full squad (2026-11-24)

Exploratory, run from a scratch script; no repo code changed.

**Setup.** For each of the 43 true shots on test, the model sees 8 frames from 6 s before to 10 s after the shot. Video after the shot is fair, because a ledger records a shot only after its window. Qwen3.5-4B (NF4) is asked two questions, scored by letter logits:
1. Which team takes the shot? The two options give each team's kit, and the prompt gives which goal each team defends.
2. Which player of that team's full 18-man pre-match squad takes it? Each option gives shirt number and position.

A no-frames control asks the same questions with the roster and kits only.

| Frames | Team right | Player right (of 36) | Player right when team right | True player in top 3 |
|---|---|---|---|---|
| 8 at 896 px | 24/43 (56%) | 5/43 (12%) | 21% | 21% |
| 8 at 448 px | 22/43 (51%) | 4/43 (9%) | 18% | 14% |
| None (control) | 22/43 (51%) | 5/43 (12%) | 23% | 19% |

- **The frames add nothing measurable.** Video at either resolution scores like the no-frames control.
- **The answers collapse onto fixed picks.** The model names Manchester United or Liverpool for 41–43 of the 43 shots. At 896 px it names one of two players, Nathaniel Clyne or Memphis Depay, for 28 of them.
- **The 70% / 49% "measured" attribution above was far too optimistic.** In the "now" questions the 4 listed players do most of the work. Against a full squad, Qwen3.5-4B cannot tell who shot.

**Ledgers with this attribution** (false detections get a random team, and a random player of that team's squad):

| Ledger fed by | Attribution | Total (37) |
|---|---|---|
| Video QA run (no ledger) | | 10 |
| Perfect detection | 896 px | 12.0 |
| Perfect detection | none (control) | 9.0 |
| v2, percentile ≥ 0.93 | 896 px | 17.7 |
| v2, percentile ≥ 0.93 | none (control) | 15.8 |

**Why v2 still scores well: an artefact of the test options.**
- Every test counting question offers 4 consecutive numbers, and the correct answer's position is balanced overall (21 at each rank of 84).
- Within groups it is skewed. When the smallest option is above 0, the correct answer is the largest in 12 of 14. For team counts since kick-off, the largest option is correct in 12 of 19.
- v2's false detections overcount, and `choose_count_option` snaps an overcount to the largest option. That earns team points without any video evidence; the no-frames control scores almost the same.
- The challenge split builds its options differently: only 4 of 150 option sets are consecutive (e.g. [1, 3, 4, 6], [2, 5, 8, 10]). So neither this artefact nor a question-only rule built on it carries over.

**Conclusion.** With Qwen3.5-4B, a video-fed ledger is not worth building for shot counting. Detection is weak (about 1 detection in 3 is real), and player identity, which 55 of the 74 challenge shot questions need, is not recoverable from frames at 448 or 896 px. Test-split counting gains should also be checked against the option artefact before being trusted.

**Next, if counting stays a target:**
- Player attribution needs a different signal than a squad-wide multiple choice from a 4B model: shirt-number reading on crops, or a larger model.
- Otherwise move effort to question types where frames help the most.

## 12. Where the headroom is, and recall_event_time from the window detector (2026-11-24)

Exploratory, run from scratch scripts on the committed logs; no repo code changed.

### Headroom by subcategory

*Corrected 2026-11-25.* The first version of this table weighted each subcategory by its share of the challenge split, which would matter for pooled accuracy. The score is the **unweighted mean of the six subcategories** (section 1), so each one counts 1/6 however many questions it has. "Points left" is (100 − video accuracy) / 6: the score one subcategory would add at 100%.

| Subcategory | Test n | Challenge n | Chance | Text | Video (`video_v2`) | Points left | With `--recall-detector` (`video_v3_recall`) | Points left |
|---|---|---|---|---|---|---|---|---|
| recall_event_time | 200 | 493 | 0.25 | 0.28 | 0.37 | 10.5 | **0.67** | 5.5 |
| counting | 84 | 150 | 0.25 | 0.31 | 0.25 | 12.5 | 0.25 | **12.5** |
| causal reasoning | 39 | 50 | 0.25 | 0.36 | 0.26 | 12.4 | 0.26 | **12.4** |
| event_player | 130 | 158 | 0.25 | 0.33 | 0.49 | 8.5 | 0.49 | 8.5 |
| recall_event_player | 129 | 215 | 0.25 | 0.29 | 0.54 | 7.6 | 0.54 | 7.6 |
| event_team | 118 | 92 | 0.50 | 0.50 | 0.69 | 5.2 | 0.69 | 5.2 |

- **Before the recall mode,** `recall_event_time` had the most headroom of the video-strong subcategories. It still had less than counting and causal reasoning, which are at chance with video.
- **Video scores below text-only on counting and causal reasoning** (0.25 vs 0.31, and 0.26 vs 0.36). Both splits are small (84 and 39), and counting on test is inflated by the option artefact in section 11, so picking text-only for them on this evidence would be selection on test.

### recall_event_time

**The questions.** For example, "Looking back, when did Cameron Borthwick-Jackson last take a corner?" with options First half 03:22, 03:11, 03:03 and 02:54.
- The four options sit close together: on test the median gap is 10 s (10th–90th percentile 8–12 s).
- The correct option is the event moment. Here the matching "now" question came at 03:24.
- The correct option is spread evenly by time order and by listed position (50 at each of the 4).
- Kinds on test: 70 shots, 46 substitutions, 24 free kicks, 21 corners, 17 offsides, 14 cards and 8 injuries.

**Method.** For each option, read the v2 detector's p(kind) from the 6 s window that contains the option time, and pick the highest. Only windows that end by the question time are used, and each window's probabilities come from its own frames only, so the method is causal.
- The v2 window outputs are the committed `logs/sn_vqa_2027/events/*_v2.json`.
- Goals use p(shot). Injuries have no v2 class, so they keep the video QA answer.
- Player and "first" vs "last" are ignored: the options already narrow the question to one episode.

| Window(s) read per option | Correct (200) |
|---|---|
| Video QA run (`video_v2`) | 74 (0.37) |
| Window containing t | **133 (0.665)** |
| Windows overlapping [t − 3, t + 3], max | 131 |
| Windows overlapping [t, t + 6], max | 127 |
| Windows overlapping [t − 6, t + 6], mean | 130 |
| Windows overlapping [t − 6, t + 6], max | 118 |
| Windows overlapping [t − 3, t + 9], max | 83 |

The single-window rule was the first one tried, not chosen from this table.
- **By kind:** shots 60/70, cards 11/14, corners 14/21, offsides 11/17, free kicks 11/24, substitutions 22/46. Substitutions do better with the 12 s mean (29/46): they unfold slowly.
- **Every half improves:** game1 H1 14 vs 10 (of 28), game1 H2 52 vs 27 (of 72), game2 H1 31 vs 13 (of 43), game2 H2 36 vs 24 (of 57).
- **Paired against the video QA run:** 78 questions only the detector gets right and 19 only the video run gets right; exact McNemar p = 1.2e-9.
- **No artefacts found:** the correct option's position is uniform, only 5 questions have tied scores, and no option's window ends after the question time.

**Why it works when the video QA run doesn't.** The QA run shows 8 frames spread over the span of all 4 options and asks for a clock time. The detector instead asks, separately for each option's moment, whether that kind of event is happening. Telling which of four nearby moments holds the event is a local comparison, and that suits a per-window classifier.

**Expected value.** +29.5 points on `recall_event_time` is about +4.9 points of the score (1/6 of it), if it transfers. (Corrected 2026-11-25: this said +12.6, using the challenge question share.)

**Caveats for the challenge split.**
- **The options are closer together:** median 7 s, 10th percentile 5 s, 90th percentile 16 s. A fixed 6 s grid can put two options in one window, so a runner should score a window centred on each option instead.
- **The challenge videos are not on disk:** only `video-test/` is.

### Centred windows at question time (GPU check)

This is the form a runner would use. For each option time t, the model sees one window centred on t, shifted earlier if it would end after the question time. The prompt is v2 at 448 px, scored exactly as the detector does. The 8 injury questions are skipped; the video QA run gets 4 of them.

| Window per option | Correct (192, no injuries) | With injuries (200) | Only this right / only video right | McNemar p |
|---|---|---|---|---|
| Video QA run | 70 | 74 | | |
| 6 s grid (above) | 129 | 133 | 78 / 19 | 1.2e-9 |
| 6 s centred, 2 fps | **129** | **133** | 76 / 17 | 4e-10 |
| 4 s centred, 3 fps | 127 | 131 | 78 / 21 | 7e-9 |

- **Centred windows reproduce the grid result:** 129 of 192 both ways.
- **4 s windows lose almost nothing:** 127, with the same 12 frames. They suit the challenge split's tighter gaps (10th percentile 5 s), where a 6 s window would overlap the next option.
- **By kind (6 s centred):** shots 61/70, corners 16/21, cards 11/14, free kicks 11/24, offsides 8/17, substitutions 22/46. Shots and corners carry the gain. Free kicks and substitutions are near the QA run's level.
- **Cost:** about 6 s per question (4 windows), so the 493 challenge questions take about 50 minutes on the 8 GB card.

### In the runner: `--recall-detector`

`scripts/evaluate_sn_vqa_2027_video.py --recall-detector` answers `recall_event_time` this way: 4 s windows with 12 frames, the v2 prompt from `window_messages`, and option windows from `option_window`. Questions whose kind has no v2 class (injuries) use the normal question path. The detector script now builds its prompt with the same `window_messages`, and its output on game1 H1's first 30 s is unchanged.

Test, `--subcategories recall_event_time` (scratch output, not committed):

| | Correct (200) |
|---|---|
| Video QA run (`video_v2`) | 74 |
| Runner, `--recall-detector` | **134 (67.0%)** |
| Detector-answered | 130/192 |
| Injuries, question path | 4/8, the same answers as `video_v2` |

- **Cost:** 5.0 s per question; the largest prompt is 1634 tokens.
- **Individual answers depend on frame choice:** the runner picks 12 of the window's frames decoded every 0.2 s, while the scratch run kept 3 fps. Only 140 of the 192 picks agree, yet accuracy is the same (134 vs 131 of 200).
- **CPU tests** (`scripts/test_sn_vqa_2027_events.py`, test 8) cover kind parsing and option windows: centred, moved earlier so they never pass the question time, clipped at 0, and None for an option after the question.
  - With `--official-dir`, every test and challenge recall question gets a v2 class except injuries (8 on test, 21 on challenge), and every option parses as a clock time.

### Full test run with `--recall-detector` (2026-11-25)

`logs/sn_vqa_2027/video_v3_recall/`, the same settings as `video_v2` plus `--recall-detector`:

| | `video_v2` | `video_v3_recall` |
|---|---|---|
| **Score (mean of six subcategories)** | 43.30 | **48.30** |
| Pooled accuracy | 320/700 (45.7%) | 380/700 (54.3%) |
| recall_event_time | 74/200 | 134/200 |
| Each of the other five subcategories | | identical answers, question by question |
| Time | 768 s (1.1 s per question) | 1426 s (2.0 s per question) |

- **The recall mode is the whole gain:** 74 questions gained and 14 lost, all in `recall_event_time`; exact McNemar p = 5.1e-11.
- **The other subcategories reproduce exactly:** same kernels and the same frames, so their answers are deterministic. This also confirms that the runner change did not touch the normal path.
- **Against the published numbers:** the organizers' test baseline scores 41.76, so 48.30 is 6.5 points above it.

**Next:**
- Download the challenge videos and run the challenge split with `--recall-detector` (5 matches, 10 halves; about 40 minutes for the 472 detector-answered questions).
- By the score's equal weighting, counting (12.5 points left) and causal reasoning (12.4) are now the largest headroom, and both sit at chance with video.

### Ideas checked after the recall mode: all null (2026-11-25)

Exploratory, from scratch scripts on the committed logs plus two GPU runs; no repo code changed.

**Causal reasoning: test does not stand in for the challenge split.**
- On test, many options combine two choices in a 2×2 grid, e.g. "Martial / Blind took the strike, and Martial / Blind delivered the corner". In 6 of the 39 questions, two options name the same player in both slots; the correct option never does. Both `video_v3_recall` and the text-only run already avoid those options in all 6.
- The challenge split has no such questions (0 of 50). Its causal questions ask for one outcome in free form, e.g. "What happened to Sergio Aguero's shot around the 15th minute?" with four outcomes.
- So a method tuned on the 39 test questions would be tuned on a different question style, at about 0.43 points of the score per question. No offline signal here.

**Player questions: the errors are within the right team.**

From the pre-match rosters:

| | event_player (130) | recall_event_player (129) |
|---|---|---|
| Correct (`video_v3_recall`) | 64 | 70 |
| Picked player on the correct team | 102 (78.5%) | 104 (80.6%) |
| Wrong player on the correct team | 38 | 34 |
| Wrong team | 28 | 25 |

- **Picking the team first would hurt.** The player pick lands on the right team more often than the model's answer to the paired "Which team … now?" question (91 of 130). This was a diagnostic only, since a runner may not read another question.
- **The options' team mix gives nothing away.** Options are 2+2 by team (60 and 56), 1+3 (62 and 63) or one team (8 and 10). In the 1+3 questions, the lone team's player is correct 20 of 62 and 16 of 63 times, close to the 1 in 4 of a random pick.

**A narrow window for the player questions (GPU check).**
- `recall_event_player` shows 8 frames over 20 s centred on the named time, and `event_player` the last 16 s. The 4 s window that fixed `recall_event_time` was the setting chosen before the run: 4 s centred on the named time, or the last 4 s for "now" questions, with 12 frames.
- A control kept the default windows with the same 12 frames, to separate the window from the frame count.
- Both runs are paired against `video_v3_recall` (8 frames, default windows):

| Run, 12 frames | event_player (130) | recall_event_player (129) |
|---|---|---|
| `video_v3_recall`, 8 frames | 64 | 70 |
| 4 s window | 67 (gained 19, lost 16; p = 0.74) | 67 (gained 16, lost 19; p = 0.74) |
| Default windows | 73 (gained 18, lost 9; p = 0.12) | 72 (gained 12, lost 10; p = 0.83) |

- **The narrow window does nothing:** the two subcategories move by 3 in opposite directions, and about 35 answers flip each way. `recall_event_time` asks which of four nearby moments holds an event, and a local window suits that. The player questions ask which person it is, and a closer look in time doesn't help.
- **12 frames on `event_player`** (+9, about +1.2 points of the score) is not significant. It is a setting chosen after seeing test results, so it is not adopted.
- **Cost:** about 1 s per question for either run.
- This fits section 11's full-squad check: Qwen3.5-4B can't tell players apart from frames much better than from the options alone.

**Where that leaves the next step:** the challenge run with `--recall-detector` is the only measured gain not yet in a submission.

### Challenge run with `--recall-detector` (2026-11-30)

`logs/sn_vqa_2027/challenge_v3_recall/`, the same settings as `video_v3_recall`, on the official challenge videos (10 halves, 5 matches) and the challenge pre-match rosters:

| | Test (`video_v3_recall`) | Challenge (`challenge_v3_recall`) |
|---|---|---|
| Questions | 700 | 1158 |
| `recall_event_time` | 200 (29%) | 493 (43%) |
| Answered by option windows | 192 | 472 |
| Answered from the question (injuries) | 8 | 21 |
| Time | 1426 s (2.0 s per question) | 5515 s (4.76 s per question) |

- **No score yet:** the challenge answers are hidden, so the score comes from CodaBench after upload.
- **The submission is valid:** `validate_submission` reports no problems against `challenge.json`. Every (half, question) pair appears once, and every prediction is one of its question's options. The picks spread o2 330, o3 308, o1 282, o4 238.
- **Option windows by event kind:** shot 195, substitution 137, card 57, offside 44, free kick 20, corner 19.
- **Slower than expected:** the estimate was about 55 minutes. A larger share of challenge questions go through option windows, but that doesn't explain all of it. Taking the other questions at about 1.1 s each, an option-window question cost about 10 s here against about 4.5 s on test. Not investigated.
- **Logs stay local:** `submission.json` repeats each question's text and options from the gated `challenge.json`, so the run's folder is not committed. The inputs are in `data/sn_vqa_2027/inputs/` of the main checkout, excluded from git there.
- **Leakage check:** the run uses the base model and the pre-match rosters only. No QLoRA adapter, MES-5 routing or SoccerNet-v2 labels (section 5).

### Substitutions in the recall mode, and a SoccerNet-v2 dev-set pilot: null (2026-12-01)

Exploratory, from scratch scripts; no repo code changed.

**Where the recall mode loses points.** `video_v3_recall` on test, by event kind, against the challenge mix:

| Kind | Test correct | Misses: later option / earlier | Distinct test events | Challenge questions |
|---|---|---|---|---|
| shot | 58/70 (83%) | 10 / 2 | 34 | 195 |
| substitution | 22/46 (48%) | 19 / 5 | 11 | 137 |
| card | 11/14 | 3 / 0 | 5 | 57 |
| offside | 14/17 | 3 / 0 | 7 | 44 |
| free kick | 12/24 (50%) | 2 / 10 | 14 | 20 |
| corner | 13/21 | 2 / 6 | 13 | 19 |
| injury (question path) | 4/8 | | | 21 |

- **Substitutions look like the lever:** 28% of challenge recall questions, and half wrong on test. Options are about 10 s apart, and every miss is one to three options off.
- **Test can't measure a fix:** its 46 substitution questions cover 11 substitutions, mostly asked as "first" and "last" of the same player.
- **Shifting the windows doesn't help, even in-sample.** The four test halves' 6 s sliding-window logs (section 11) reproduce the run when each option is scored from the window covering its time (22/46). Scoring from option time + k instead gives 19–24/46 for every k from −9 to +6 s.
- **The signal is weak and lands late.** p(substitution) peaks at 20–34% in a single 6 s window, 0 to 18 s after the answer time, and that lag varies between events. One cluster has three substitutions within 33 s.

**SoccerNet-v2 timestamps as a dev set.** Diagnostic, aggregate counts only, against the challenge's own matches (all five have local labels):

| Kind (challenge recall questions) | An option within ±1 s of a label of that kind | Within ±3 s |
|---|---|---|
| shot (195) | 172 | 189 |
| corner (19) | 16 | 18 |
| free kick (20) | 11 | 19 |
| substitution (137) | 55 | 88 |
| card (57) | 19 | 43 |
| offside (44) | 14 | 41 |

- **Shots, corners and free kicks use SoccerNet-v2 timestamps.** Substitutions and cards were re-timed. Their nearest option is mostly within ±6 s of the label (111 of 137 substitution questions), centred about 1–2 s before it, with a tail to ±24 s.
- **195 labelled games are local** once the challenge matches are removed, with about 1,050 second-half substitutions. The two test matches (Chelsea 1-1 Man Utd, 2016-02-07, and Chelsea 1-2 Liverpool, 2016-09-16, identified from the players in the test questions) have raw video in `gate2_raw_video` but no local labels.

**Pilot on four games already on disk:** Man Utd v Arsenal (2015-05-17), Liverpool v West Ham (2015-08-29), Southampton v Man Utd (2015-09-20) and Tottenham v Liverpool (2016-08-27); none is a test or challenge match.
- **Scoring:** for each labelled substitution, the runner's option windows (4 s, 12 frames, 448 px, v2 prompt) every 2 s from 40 s before to 40 s after the label. About 1.1 s per window.
- **Timing control:** four of five corners in the first game peak within 2 s of their labels, so the video and label clocks agree. The fifth comes 26 s after another corner and peaks on that one.
- **Simulation:** every one of the 46 test substitution option layouts is placed around each label, with the answer moved by the challenge histogram of SN-VQA time minus label time. A rule scores each option from the dense curve.
- 24 substitutions; 3 half-time changes labelled at "2 - 00:00" are dropped, leaving 21.

| Rule | Dev (21 events) |
|---|---|
| Window centred on the option (the runner) | 34.5% |
| Best of 14: max over the 20 s after the option | 49.5% |
| Others (shifts of ±4–12 s, means, max over other spans, nearest to the peak) | 23.9–44.7% |

- **The best rule is not reliable:** +14.9 points, 95% paired bootstrap CI −1.4 to +30.9. It helps 12 events and hurts 9. With each event's time axis reversed at random, the best of 11 of these rules (shifts, means and spans) gains as much in 21 of 300 draws.
- **On test, in-sample from the 6 s logs:** 22/46 → 24/46.
- **The dev set does not behave like test:** 34.5% at baseline against 48%. The agreed check was 40–60% before tuning on it.
- **Why no time rule works:** the dev peaks are as weak (0.04–0.30; near zero in Tottenham v Liverpool) and spread from 34 s before the label to 36 s after it. Within one match they lean before the label; across matches the direction changes.
- **Not scaled up:** about 100 substitutions would need about 16 GB of video and 2 hours of GPU time. If the true gain were about 10 points, that is about 14 challenge questions, or about 0.5 points of the score, and the runner would need about 25 windows per question instead of 4.
- **Still useful:** shots, corners and free kicks share SoccerNet-v2's timestamps exactly, so a dev set of those kinds would be clean if they become worth tuning.

### Which side the goal is on: `--side-team` (2026-12-01)

For team and player questions about a corner, shot, goal, offside or free kick, the runner asks the model one extra question: is the goal the play is near on the left or the right of the image? The pre-match file gives the goal each team defends in each half, so the side names the attacking team. When the model is confident (p ≥ 0.8), the options are restricted to that team's players or name, and the answer is the usual argmax among them. The labels only score the answers; the side prompt holds no team, kit or option.

**Side check on test (scratch, diagnostic), 296 eligible questions:**

| Variant | Frames | Side correct | Always the majority side | Confident and correct |
|---|---|---|---|---|
| A: "which end of the pitch is the action at" | the question window, 8 frames, 448 px | 170 (57%) | 55% | 68/86 |
| B: "is the goal on the left or right of the image" | the last 6 s (or 6 s around a named time), 6 frames, 896 px | 246 (83%) | 55% | 180/191 |

- **By kind, variant B:** shot 108/114 (95%), goal 15/15, free kick 49/62 (79%), corner 59/84 (70%), offside 15/21.
- **Selection caveat:** B was the second try, chosen on test. Its simulated event_team gain (19 gained, 3 lost against `video_v3_recall`) was seen before the runner was built. The player-question gains below were not.

**In the runner: `--side-team`** (with `--side-sec 6`, `--side-frames 6`, `--side-width 896`, `--side-confidence 0.8`). `side_event_kind`, `side_window`, `side_messages` and `attacking_team` are in `processing/sn_vqa_2027_events.py`, and `option_team` (exact name match to a team or roster player) is in `processing/sn_vqa_2027.py`. Every eligible option resolves to a team on both splits. A team question and a player question about the same moment share one cached side query. Each prediction logs its side window, p(left) and team.

**Full test run, `video_v4_side`** (`--recall-detector --side-team`), paired against `video_v3_recall`:

| Subcategory | n | v3_recall | v4_side | Gained | Lost | McNemar p |
|---|---|---|---|---|---|---|
| event_team | 118 | 81 | 97 | 19 | 3 | 0.0009 |
| event_player | 130 | 64 | 70 | 7 | 1 | 0.07 |
| recall_event_player | 129 | 70 | 77 | 10 | 3 | 0.09 |
| recall_event_time, counting, causal | 323 | 165 | 165 | 0 | 0 | 1 |
| All | 700 | 380 | 409 | 36 | 7 | 9e-6 |

- **Score: 48.30 → 52.23 (+3.93).** event_team 68.6% → 82.2%, event_player 49.2% → 53.8%, recall_event_player 54.3% → 59.7%.
- **event_team matches the scratch simulation exactly** (19 gained, 3 lost), so the runner reproduces the check.
- **296 side queries; 181 answers restricted** to one team.
- **Time:** 7588 s (10.8 s per question) against 1426 s for `video_v3_recall`. The side queries don't explain that much; the challenge run below was faster than its predecessor. Not investigated.

**Challenge run, `challenge_v4_side`** (same settings; 3247 s, 2.8 s per question):
- **The submission is valid:** `validate_submission` reports no problems against `challenge.json`.
- **324 side queries** (event_team 92, event_player 106, recall_event_player 126); **142 answers restricted** to one team. Against `challenge_v3_recall`, 53 answers changed in those three subcategories (15, 19 and 19).
- **Expect a smaller gain than on test:** challenge team questions are mostly corners and free kicks, where the side was right 70% and 79% of the time on test; challenge player questions are mostly shots (95%).
- **The two challenge runs aren't exactly repeatable.** 35 answers also changed in subcategories the side mode doesn't touch (recall_event_time 29, counting 5, causal 1). For each, the windows, prompt length and answer path are identical between the runs, and no code on those paths changed. 29 of the 35 are in second halves, 10 in game5's. On test the same comparison changed 0 of 323. The next subsection traces this to the `challenge_v4_side` process itself; a rerun, `challenge_v4_side_r2`, is the submission to upload.
- **Logs stay local,** like `challenge_v3_recall`: `submission.json` repeats question text from the gated `challenge.json`.
- **Leakage check:** base model, pre-match rosters and `defends` only. No QLoRA adapter, MES-5 routing or SoccerNet-v2 labels.

### Run-to-run drift (2026-12-02)

From scratch scripts, plus one runner change: the fingerprint below.

**Not the video.** For the 35 changed questions and 35 unchanged controls, every window (232 in all) decodes to the same frame times and pixels three ways: one shared decoder in run order, a fresh decoder per window, and the shared decoder after first decoding another span of the half.

**Not noise between processes, usually.** Scoring the same 70 questions the runner's way, each forward twice, in two separate processes:
- Every score is bit-identical within a process and across the two processes.
- Both processes give `challenge_v3_recall`'s answer on all 70, including the 35 that `challenge_v4_side` changed.

**Now and then a whole process computes differently.**
- The first 9 challenge questions with `--side-team`, in 16 separate processes: 14 give identical side scores. Two give different ones. q6's p(left) is 0.5622 in the 14, 0.5927 and 0.6225 in the two odd processes, and 0.6225 in `challenge_v4_side`; q8's is 0.0331 in the 14 and 0.0373 in both odd processes and in `challenge_v4_side`. The odd values repeat rather than scatter.
- The answers aren't near ties. In the option-window questions `challenge_v4_side` changed, the top two option scores differ by 11% (median).

**Not explained by the kernel choices logged so far.**
- Qwen3.5's linear-attention layers run fla's Triton kernels (fla 0.6.0, Triton 3.2). Their configuration is autotuned once per process, by timing, and the autotune keys don't include sequence length.
- In the 12 processes logged with `TRITON_PRINT_AUTOTUNING=1`, the l2norm and cumsum kernels' configurations varied from run to run; those only change how rows are split up, not the arithmetic. The kernels whose configuration can change the summation order kept the same one every time: kkt solve BK 32, `kernel_h` BV 64, `kernel_o` BK/BV 128. All 12 gave identical scores.
- The odd processes weren't logged, so whether they picked other configurations is unknown. cuBLAS choosing other algorithms under GPU memory pressure is the other candidate: the Codex desktop app also holds the GPU. Both are unconfirmed.

**Rerun: `challenge_v4_side_r2`** (`--recall-detector --side-team`, autotune logged; 3299 s, 2.85 s per question):
- **It matches `challenge_v3_recall` on all 693 answers the side mode doesn't touch,** as the two test runs did. So the first `challenge_v4_side` run was the odd process.
- Against the first run: only 141 of 324 side scores are bit-identical, 21 answers differ in the three side subcategories, and the chosen team agrees in 314 of the 324 side queries. 145 answers are restricted to one team (142 before).
- Against `challenge_v3_recall`: 34 answers changed, all in the three side subcategories.
- Its kernel configurations are the same as in the 12 logged runs. The submission is valid and kept local.
- **Upload `challenge_v4_side_r2/submission.json`,** not the first run's. Then any CodaBench difference from `challenge_v3_recall` comes only from the side mode.

**In the runner: a fingerprint.** Before the first question, the runner scores a fixed synthetic input (8 generated 448 px frames, the event-window prompt) and writes a hash of the logits to `metrics.json` as `fingerprint`.
- Three processes gave `f41ea2635a4f189d`.
- That first call doesn't change anything else: in all three, the autotuned configurations, the 9 answers and the 4 side scores match the 12 logged runs.
- **Untested against an odd process:** none has turned up since it was added, so it isn't yet known whether the hash would change in one.

### A SoccerNet-v2 dev set for the side query: no change (2026-12-02)

From scratch scripts; no repo code changed. The aim was to tune the side query for corners and free kicks (test: 70% and 79%) on games outside test and challenge, then confirm once on test. The agreed gate: dev must first reproduce test's accuracy by kind.

**Setup.**
- **Events:** every SoccerNet-v2 corner, shot, goal, free kick and offside in five games. Four were already on disk: Man Utd v Arsenal (2015-05-17), Liverpool v West Ham (2015-08-29), Southampton v Man Utd (2015-09-20) and Tottenham v Liverpool (2016-08-27). Chelsea v Southampton (2015-10-03) was downloaded for the stadium check below. None is a test or challenge match.
- **Timing, from the challenge's own questions** against their games' labels (aggregate only): "now" questions come 1–5 s after the label (median +2 s for corners and shots, +3 s for free kicks, +1 s for goals). Recall-style windows are centred on the label (shots: median 0 s). Corners and free kicks are only asked "now" on the challenge.
- **Each window is scored like the runner:** 6 s, 6 frames, 896 px, the goal-side prompt.
- **Direction without `defends`:** in each half, the side the home team attacks comes from a leave-one-out majority of the confident (p ≥ 0.8) shot and goal calls. Each event's true side is the side its labelled team attacks. The votes are unanimous in all 10 halves (4–11 to 0).

**Dev against test** (dev: visible events, "now" timing; test: distinct side windows from section 12's side check, variant B):

| Kind | Dev, all calls | Dev, confident | Test, all calls | Test, confident |
|---|---|---|---|---|
| Shot | 101/106 (95%) | 57/57 | 72/76 (95%) | 53/54 |
| Goal | 16/16 | 8/8 | 10/10 | 10/10 |
| Corner | **38/38** | 22/22 | **40/56 (71%)** | 30/33 |
| Free kick | **51/79 (65%)** | 18/20 | **33/41 (80%)** | 22/22 |
| Offside | 22/25 | 7/7 | 15/21 | 10/15 |
| All events, incl. not shown | 252/313 (81%) | 114/119 (96%) | | |

- **Shots and goals reproduce; corners and free kicks don't.** So by the gate nothing was tuned.
- Dev calls are less often confident: 38% of events against 65% on test, but they are as accurate when they are.

**Why corners differ on test.**
- Frames from the failing test corners show the camera panning toward the corner flag, so the goal can sit on the opposite side of the image from its end of the pitch.
- Both test matches are at Stamford Bridge, so the stadium's camera was one suspect. Chelsea v Southampton, also at Stamford Bridge, rules it out: corners 10/10 (9 confident), shots 23/24, both halves' votes unanimous. Caveat: 9 of the 10 corners were at the same end.
- **What the test misses are:** mostly a handful of Manchester United corners by one taker (Daley Blind) in one half, each asked two or three ways. Most have p(left) of 0.50–0.65, below the 0.8 threshold, so the runner never restricts on them. Confident test corners are 30/33.

**Free kicks differ in what is asked, probably.** Dev takes every labelled free kick (about 22 per game, many in midfield). The challenge asks "now" about roughly 9 per game, presumably the dangerous ones. On dev the side call is barely above always-the-majority-side (65% against 52%), but confident calls are 18/20.

**Threshold sweep.**

| Corners at p ≥ | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|
| Dev | 38/38 | 34/34 | 28/28 | 22/22 | 10/10 |
| Test | 40/56 | 34/44 | 33/40 | 30/33 | 17/18 |

Dev says a lower corner threshold would add only right calls. Test says that between 0.6 and 0.8 only 4 of 11 calls are right. Both samples are small and correlated, so the threshold stays at 0.8.

**What it does show:** across five games and five stadiums, confident side calls are 96% right (114/119), close to test's 94%. That supports `--side-team` as submitted. The dev set would be the place to tune corners if more varied evidence turns up; it is not a stand-in for test's corners or free kicks.

### Reading shirt numbers for event_player: a weak signal, not used (2026-12-03)

From scratch scripts; no repo code changed. A test-only diagnostic: `video_v4_side` gets 70 of 130 event_player questions right (53.85), and MatchLive's lead there comes from a jersey-number classifier. The question was whether the 4B can read shirt numbers well enough to pick the player without a detector.

**Setup.**
- Each event_player question's window comes from `question_window` (16 s recent, 60 s context), as in the runner.
- The model sees only the frames and is asked to list every shirt number it can read (greedy, up to 96 tokens). The question, options and player names are not in the prompt. Clock times are stripped from the reply, and the integers 1–99 are kept.
- Each option's shirt number comes from the prematch roster.
- Two variants: 8 frames at 896 px, and the last 4 of those frame times at 1280 px.
- The rule tested: if exactly one allowed option's number was read, answer that player; otherwise keep `video_v4_side`'s answer. Allowed options are the side team's when `--side-team` restricted the question, otherwise all four.

| Variant | Numbers read per question | Correct player's number read | A wrong option's read | Rule applied | Rule vs `video_v4_side` (70/130) |
|---|---|---|---|---|---|
| 8 frames, 896 px | 5.8 (none in 0) | 55/130 (42%) | 114/390 (29%) | 53 | 75/130: gained 9, lost 4, McNemar p 0.27 |
| 4 frames, 1280 px | 4.3 (none in 8) | 44/130 (34%) | 87/390 (22%) | 50 | 77/130: gained 13, lost 6, McNemar p 0.17 |

- **The correct player's number is read more often than a wrong option's, but not by much.** Many read numbers belong to players who aren't the answer: the window shows many players, and nothing ties a number to the event.
- **Neither variant beats `video_v4_side` significantly,** and the rule was chosen while looking at these test answers, so +5 to +7 questions is an upper estimate.
- **Not used.** A number becomes useful once it is tied to the player at the event (detection and tracking, as MatchLive does). Reading every number in the frame isn't enough.

### Qwen3.5-9B on this GPU: too slow to use (2026-12-03)

No repo code changed. The runner already accepts `--model Qwen/Qwen3.5-9B` (9.65B parameters, 19.3 GB download), loaded in nf4 like the 4B. Smoke test: `--recall-detector --side-team --limit 20` on test, on the 8 GB laptop GPU.

| | Qwen3.5-4B (`video_v4_side`, first 20) | Qwen3.5-9B |
|---|---|---|
| GPU memory | about 4.5 GB | 7.94 of 8.19 GB, plus about 2 GB of shared system memory |
| Time per question | 10.8 s | 185 s (3709 s for 20) |
| Correct | 15/20 | 13/20 |
| Answers restricted by `--side-team` | 7 | 11 |
| Fingerprint | `f41ea2635a4f189d` | `df05937bf227c15a` (a different model, so expected) |

- **Memory:** the 9B overflows the card. Windows moves the overflow into system memory, read over PCIe, so the run is about 17 times slower. At that rate the 700 test questions take about 36 hours, and the challenge (4B: 2.85 s per question) about 15.
- **Answers:** the two models agree on 14 of 20. Of the 6 that differ, the 9B loses 2 the 4B got right and gains none. Twenty questions say nothing reliable about accuracy.
- **Side query:** the 9B's goal-side calls are more confident (p(left) 0.84 where the 4B gave 0.53 on one clip). That pushes more answers past the 0.8 threshold, and on that clip the event_team answer goes wrong. The threshold was set on the 4B's calls, so the 9B would need its own.
- **Not used on this machine.** The 9B would need a GPU with more memory, or a checkpoint that fits in 8 GB, before an accuracy run is worth its time.

### Counting from base rates: `--count-prior` (2026-12-03)

Code: `count_prior_lambda` and `choose_count_option_by_prior` in `processing/event_ledger.py` (test 13 in `scripts/test_event_ledger.py`), and `--count-prior` in the video runner. Counting questions skip the model: the expected count is (team events per minute of that kind) × (minutes in the question's span) × (for a player, a share by roster position), and the option with the highest Poisson probability wins. Inputs are the question, its options, its timestamp and the pre-match roster.

**Why now.** Test's count options are always four consecutive numbers, but the challenge's are spread out, and many are implausible: "In the past 20 minutes, how many goals has Yaya Toure been involved in?" offers 6, 4, 3 and 1.

**Rates and shares.**
- Rates come from SoccerNet-v2 labels of 98 games: every other game of the 195 labelled games that are neither a test nor a challenge fixture (any season). Per team per 90 minutes: shots 10.8 (goals included), free kicks 12.5, corners 4.6, substitutions 2.8, cards 2.1, offsides 2.0, goals 1.7.
- Player shares were set from general football knowledge before any scoring and haven't changed, e.g. a starting forward takes 20% of their team's shots and 35% of its offsides. A substitute or an unmatched name gets half a midfielder's share.

**Test (real labels, held out):**

| | Counting (84) |
|---|---|
| `video_v4_side` | 21 (25.0%) |
| Always the smallest option | 21 (25.0%) |
| `--count-prior` | **33 (39.3%)**: gained 18, lost 6, McNemar p 0.023 |

- About +2.4 points of the test score. The runner reproduces the scratch script's 84 answers exactly.
- It isn't the smallest-option rule, and the test option artefact (section 11) favours the largest option in some groups, not the smallest. Before this check I looked at the distribution of test's correct counts but changed nothing.
- Weak spots: player corners 0/7 (the players asked about are the takers, who take far more than a 25% share) and team substitutions 1/8.

**Challenge: no labels, so a CodaBench upload is the check.**
- The prior changes 56 of 150 counting answers. It picks the smallest option in 119 of the 150 and "0" in 25.
- A simulation on the 97 other games, with option sets shaped like the challenge's, gives 73–78% on team questions. That is optimistic: in it, a true count of 0 forces the right answer to be the smallest option. The challenge's option sets include 0 far less often than the simulation's for rare events (offsides 2/10, goals 1/4, against 71–79%), which suggests it mostly asks about teams and players that did the thing.
- **Upload `challenge_v4_side_r2_count/submission.json`** (kept local): `challenge_v4_side_r2` with only the counting answers replaced, 56 differences. Its score against `r2`'s is the prior's effect alone.

**The fingerprint missed an odd process.** The full challenge run with `--count-prior` (`challenge_v5_count`, 2895 s) gave the normal fingerprint `f41ea2635a4f189d`, yet only 136 of its 324 side scores match `r2`. Three side scores crossed the 0.8 threshold (e.g. 0.7982 became 0.8176), changing 3 answers outside counting. So a normal fingerprint doesn't mean a normal run; comparing against an earlier run's answers is the check that works. That is why the upload is built from `r2` rather than taken from this run.

### Causal reasoning: a closer look at the shot helps, but finding the shot is the weak link (2026-12-04)

From scratch scripts; no repo code changed. Causal reasoning is still at chance with video (`video_v4_side`: 10 of 39 on test), so it has the most headroom left, about 12 points of the score.

**What the challenge asks.** Read from `challenge.json` (kept local), roughly 20 of its 50 causal questions ask how a shot or header ended (saved, wide, post, blocked) and roughly 15 how a goal was scored. The rest are about restarts, cards, injuries and disallowed goals.

**The play is inside the runner's window.** SoccerNet-v2 labels of the challenge's own games, aggregate timing only, in the 60 s before each causal question:

| Label | Questions with one | Median seconds before the question |
|---|---|---|
| Shots on target | 31 | 15 |
| Goal | 16 | 14 |
| Corner | 17 | 17 |
| Shots off target | 15 | 2 |

The runner shows these questions the last 60 s as 8 frames at 448 px, about one frame every 7.5 s, so the end of the shot usually falls between frames.

**Ruled out before the check:**
- **Commentary audio:** the challenge videos have no audio track; the test videos do (Vorbis, 48 kHz).
- **A counting prior that never answers 0:** test's correct count is 0 in 21 of 84 questions.
- **A dedicated dev split:** only test and challenge are released, and test's 39 causal questions are in a different style (section 12).

**Dev check.**
- **Shots:** every SoccerNet-v2 "Shots on target", "Shots off target" and "Goal" label in the five games of the side dev set (Man Utd v Arsenal, Liverpool v West Ham, Southampton v Man Utd, Chelsea v Southampton, Tottenham v Liverpool). A goal's own shot label (same team, within 10 s before it) is dropped. That leaves 107 shots: 48 missed the target, 43 were saved, 16 were goals.
- **Question:** "What happened to {team}'s last shot?" with three options (a goal; on target and saved; wide, over or blocked) in a fixed random order per shot. It is asked at the label + 3 s and + 14 s, and built and scored as the runner does: `build_messages`, then the argmax over option letters.
- **Three views:**
  - the runner's current view: the last 60 s, 8 frames, 448 px;
  - centred on the real shot: from the label − 3 s to the label + 7 s (or the question time if earlier), 12 frames, 672 px;
  - centred on the detector's shot: the same span, centred on the 4 s window with the highest v2 p(shot) among those ending by the question time. The windows lie on a fixed 4 s grid and use 12 frames at 448 px, as `--recall-detector` does.
- **The gate, set before the run:** the detector view must beat the current view significantly.

| View | Question at label + 3 s | Question at label + 14 s |
|---|---|---|
| The runner's current view | 46 (43.0%) | 47 (43.9%) |
| Centred on the real shot | 52 (48.6%), p 0.33 | **60 (56.1%): gained 16, lost 3, p 0.004** |
| Centred on the detector's shot | 53 (49.5%): gained 13, lost 6, p 0.17 | 55 (51.4%): gained 14, lost 6, p 0.12 |

- **The runner's current view is no better than always answering "missed"** (48/107, 44.9%).
- **A closer look at the right moment helps.** At + 14 s, goals go from 9/16 to 14/16 and saves from 9/43 to 17/43.
- **The detector view misses the gate.** Its peak is within 4 s of the label for 58 shots at + 3 s and 67 at + 14 s; the median peak p(shot) is only 0.03–0.05.
- **Where the detector finds the shot, its view nearly matches the real-shot view.** At + 14 s, on those 67 shots it scores 35, against 39 for the real-shot view and 27 for the current view. On the other 40 the three views score 20, 21 and 20.
- **The smoke test changed one setting:** the detector windows went from 8 frames to the runner's 12 after a three-shot smoke test, before the full run.

**What it means for the challenge.**
- These were three coarse outcomes. The challenge has four finer ones (saved against hit the post, deflected over against went over), and its "how was the goal scored" questions weren't tested.
- If the detector view's gain carried over in full, it would be worth about +1 point of the score. So no runner change.
- **If this is picked up again,** better shot-finding is the open part: for example overlapping windows, or the latest strong peak instead of the highest. Tune that on some of the five games and confirm once on the rest.

### A position prior for player questions: not significant (2026-12-04)

From scratch scripts; no repo code changed. The player questions are now the largest pool left: `event_player` 53.85 and `recall_event_player` 59.69 on test, about 14 points of the score, and 373 of the challenge's questions. Of those 373, 164 are about shots, 85 substitutions, 42 cards, 34 goals, 34 offsides and 14 injuries; none are about corners or free kicks.

**Why a prior.** On test, the model's player picks lean toward defenders more than the answers do:

| Test, `video_v4_side` | Forward | Midfielder | Defender | Substitute |
|---|---|---|---|---|
| Shots, correct player | 26 | 28 | 18 | 4 |
| Shots, picked player | 21 | 20 | 29 | 6 |
| Offsides, correct player | 6 | 8 | 0 | 0 |
| Offsides, picked player | 2 | 7 | 4 | 1 |

**Substitutions have little left.** The options are already all substitutes for "who came on" and all starters for "who went off", except in 19 challenge "substituted out" questions (4 on test). There the model already picks a starter in 16 of 19.

**The rule, fixed before scoring.**
- **Scope:** player questions about a shot, goal or offside, the challenge's player kinds that have a share. Questions naming a corner or free kick are left out.
- **Score per option:** the model's softmax probability over the option letters × the `--count-prior` player share for that kind. A substitute or an unmatched name gets half a midfielder's share, as in `count_prior_lambda`.
- **The side restriction still applies:** options outside the side team stay excluded when `--side-team` restricted the question.
- **Separately:** in "substituted out" questions whose options mix starters and substitutes, only starters are allowed.
- **The gate:** a significant gain over the model alone.

**The run.** `video_v4_side`'s current logs keep only the pick, so I reran the two player subcategories on test (`--recall-detector --side-team`, 988 s). This used a scratch copy of the runner whose only change is logging each question's option probabilities.

| Test, in scope | n | Model alone | With the rule | Gained / lost | McNemar p |
|---|---|---|---|---|---|
| Shot | 76 | 42 | 44 | 8 / 6 | 0.79 |
| Goal | 10 | 7 | 9 | 2 / 0 | 0.5 |
| Offside | 14 | 6 | 9 | 3 / 0 | 0.25 |
| "Substituted out", starters only | 4 | 2 | 2 | 0 / 0 | 1 |
| **All** | **104** | **57** | **64** | **13 / 6** | **0.17** |

- **It misses the gate.** On test, `event_player` would go from 53.08% to 55.38% and `recall_event_player` from 59.69% to 62.79%, about +0.9 points of the score, but the gain isn't significant.
- **Shots, 164 of the challenge's 232 in-scope questions, are flat.** So the expected challenge gain is smaller still.
- **Goals and offsides only gain (5 / 0),** but 24 questions can't tell that from chance. Narrowing the rule to them now would be a choice made after seeing test.
- **Not adopted.**

**The drift showed up on test.**
- The rerun had the normal fingerprint `f41ea2635a4f189d` and matched `video_v4_side` on 258 of 259 answers. But only 79 of 197 side scores were bit-identical (median difference 0.007, largest 0.062).
- One side score went from p(right) 0.818 to 0.798, below the 0.8 threshold, which changed one `event_player` answer from right to wrong.
- Until now, test reruns had matched exactly, and the drift had only been seen on the challenge.
- The prior comparison isn't affected: both columns use this rerun's own probabilities.

### Run-to-run drift: the cause, and a fix in the runner (2026-12-04)

Code: the video runner now empties PyTorch's CUDA cache (`torch.cuda.empty_cache()`) before every forward pass. Found with a scratch harness: one process loads the model as the runner does, computes the fingerprint, then scores a fixed list of real test inputs (the first 16 side windows of `video_v4_side`, 6 frames at 896 px, and 8 `event_player` question inputs, 8 frames at 448 px) and hashes each input's logits.

**Not kernel autotuning.**
- 12 separate processes gave bit-identical results on all 24 inputs, matching `video_v4_side`'s side scores. Their autotuned choices for the l2norm, cumsum and `recompute_w_u` kernels varied from process to process without changing a bit.
- fla can pin its kernel configurations (`FLA_CACHE_MODE=default` with a `FLA_CONFIG_DIR` of per-kernel JSON files). Pinning the usual choices reproduced the unpinned results exactly. Changing one kernel at a time, only `chunk_fwd_kernel_o` at BK/BV 64 changed the scores, and it also changed the fingerprint, which the odd runs never did. No pinned variant reproduced the odd values.

**The allocator's state.** Each line is one harness process, against the normal results:

| Before the 16 side windows | Side scores like the normal process |
|---|---|
| Nothing (12 processes) | 16/16 |
| The same windows again, in reverse order | 16/16 |
| 6 question inputs scoring only the last position | 16/16 |
| 2 GB of other GPU memory held (1.6 GB left free) | 16/16 |
| 6 question inputs scoring every position, as the runner's question path does | **0/16**: the odd rerun's values, e.g. 0.5622, 0.0534, 0.148 where the normal process gives 0.5312, 0.0373, 0.1645 |
| A 2 GB block allocated and freed, filled with 0, 1 or 7.5 | **0/16**, the same odd values for all three fills |
| The 6 all-position inputs, then `torch.cuda.empty_cache()` | 16/16 |

- A large freed block left in PyTorch's cache, such as the logits for every position of a question prompt, makes later forward passes compute differently. Clearing the cache restores the normal values.
- What the block held makes no difference, so it isn't a read of uninitialized memory. Which kernel behaves differently in a reused block wasn't traced.
- **This explains the earlier observations.** Whether a large block is free at a given moment depends on which questions ran before, so runs of different makeup drift, and the first-run fingerprint never sees it.

**The fix, checked in the real runner** (`--recall-detector --side-team`):

| Run | Questions | Time | Against `video_v4_side` |
|---|---|---|---|
| A: `event_player`, `recall_event_player` | 259 | 605 s | all 259 answers and 197 side scores identical |
| B: plus `event_team` | 377 | 695 s | all 377 answers and 296 side scores identical |
| Today's earlier rerun of A, without the fix | 259 | 988 s | 258 answers and 79 of 197 side scores identical |

- A and B agree with each other on every shared answer and side score, so the question mix no longer matters.
- `video_v4_side` and `challenge_v4_side_r2` were normal runs, so the submission files built from them stand. `challenge_v4_side` and `challenge_v5_count` were odd ones.
- **Challenge check:** with the fix, the runner reran the challenge's `event_team`, `event_player` and `recall_event_player` questions (465 questions, 1014 s). All 465 answers and all 324 side scores match `challenge_v4_side_r2` exactly. Against the odd runs, 444 answers (`challenge_v4_side`) and 462 answers (`challenge_v5_count`) match, and only 141 and 136 of the 324 side scores.
- **Faster too:** the same 259 questions took 605 s instead of 988 s. The earlier unexplained slow runs may have been this allocator state as well; not measured.
- The fingerprint stays in `metrics.json` as a check on the machine and libraries; it doesn't detect this drift.
- CPU tests pass (`test_sn_vqa_2027.py`, `test_sn_vqa_2027_events.py`, `test_event_ledger.py`).

### Averaging frame samplings for recall_event_time: no gain (2026-12-07)

Changing which frames the time detector sees flipped 52 of 192 test picks with no change in accuracy, so averaging p(kind) over several samplings looked like a cheap way to cut that noise.

**Dev set, fixed before the run:**
- **Events:** SoccerNet-v2 shots (on/off target and goals; a shot within 10 s before its team's goal dropped), corners and free kicks in the five side-dev games (none a test or challenge match). These kinds use v2's own timestamps in SN-VQA, so a label is a clean answer time.
- **Questions:** each event gets one test `recall_event_time` option layout of the same kind and half (seed 0), with the correct option at the label's second. Labels place the layout and score answers; they never enter a prompt.
- **Scoring:** the runner's `--recall-detector` exactly: `option_window` (4 s), 12 frames at 448 px, the v2 window prompt, p(kind), with the cache cleared before each forward.
- **Samplings:** the same window shifted earlier by 0, 1/9 and 2/9 s, so each keeps different frames of nearly the same span.
- **Gate:** the mean of the three beats phase 0 alone (the runner), exact two-sided McNemar p < 0.05.

**Result** (273 questions, 72 min):

| Rule | Correct | Corner | Free kick | Shot | vs phase 0 |
|---|---|---|---|---|---|
| Phase 0 (the runner) | 151 (55.3%) | 35/48 | 41/118 | 75/107 | |
| Phase 1 alone | 149 | 36 | 41 | 72 | +17 / -19, p 0.87 |
| Phase 2 alone | 155 | 35 | 49 | 71 | +18 / -14, p 0.60 |
| Mean of phases 0-1 | 152 | 36 | 43 | 73 | +9 / -8, p 1 |
| Mean of all three | 153 (56.0%) | 35 | 46 | 72 | +8 / -6, p 0.79 |

- **The gate fails.** One resampling changes 48 of 273 picks (phase 1 against phase 0), and the three-way mean changes 29, but the gains and losses cancel (+8 / -6), so accuracy barely moves. Not added to the runner.
- **Free kicks are the weak kind:** 41/118 (35%), near the 25% of a blind pick, against 73% for corners and 70% for shots.
- **Most errors are far, not next-door:** of the 77 free-kick errors, 74 pick an option more than 10 s from the answer and 53 pick an earlier one. Shots: 29 of 32 errors more than 10 s away. A plausible reading, not tested: a window on the foul and the stoppage before a free kick looks like a free kick to the model.

**Follow-up: do the wrong free-kick picks land on the foul?** (labels only, the same 273 questions)
- **Test, fixed before the run:** for each of the 77 wrong free-kick picks, near = a v2 `Foul` label within 5 s of the option. Compare the picked option against the two unpicked wrong options of the same question, with a two-sided sign test on the per-question difference.
- **Result: no.** 16 of 77 picks sit near a foul, against 14 of 154 unpicked wrong options. The pick is nearer in 16 questions and farther in 11 (p 0.44).
- **A lead, found after the test (exploratory, not confirmed):** the pick falls inside the stoppage, from 5 s before the answer's preceding foul up to the kick, in 49 of 77 questions, against 76 of 154 unpicked wrong options. Paired: inside more often in 30 questions, less in 15 (sign p 0.036). This wasn't the pre-set test, so it needs fresh data before it counts.
- **Why the stoppage matters:** the median gap from foul to kick is 33 s (quartiles 16 and 55 s), and half of all wrong options (179 of 354) fall inside it. The model seems to read the whole stoppage as "free kick", not the foul itself, and can't place the kick within it.

**Follow-up: prefer the later option for free kicks.** If the model can't place the kick inside the stoppage and leans early, taking the latest of the strong options should help.
- **Rule, fixed before scoring:** for free-kick questions only, every option with p >= α × the top p is a candidate, and the latest one wins. α runs from 0.9 to 0.1; the best dev accuracy picks it, ties going to the larger α. Gate on test: the rule beats argmax with an exact McNemar p < 0.05.
- **Dev (in-sample, 118 free kicks):** α = 0.3 gives 56 against argmax's 41 (+20 / -5); 0.5 to 0.3 form a plateau (55, 54, 56). The gain is uneven: 12 of the 15 come from two games (Liverpool-West Ham +7, Southampton-Man Utd +5), and the other three gain one each.
- **Test (24 free-kick `recall_event_time` questions, rescored as the runner; the argmax matches `video_v4_side`'s logged pick on all 24):** α = 0.3 gives 17 against 12, +5 / -0, **p 0.0625. The gate fails narrowly.** Other α values were looked at only after the gate was scored, and they don't count.
- **A confound:** the test layouts place the answer at the latest of the four options in 35% of dev questions and 7 of 24 test questions, so part of the gain may be the generator's layout, not the stoppage. "Always the latest" alone scores 41/118 on dev, the same as argmax.
- **What it would be worth:** +5 on `recall_event_time` (134 to 139 of 200), about +0.4 points on the six-subcategory mean.
- **More fresh data would need a download:** every other game with local video is a test or challenge match.
- **Decision:** kept out of the runner, since it missed the pre-set gate. Revisit only with fresh dev games.

### recall_event_time on challenge-shaped layouts: the runner holds, a 2 s window doesn't help (2026-12-07)

The challenge packs its options tighter than test for every event kind: median gap 6–7 s against 10 s, 10th percentile 5 s against 8 s (90th: 16 s against 12 s; no gap under 4 s on either). recall_event_time is 493 of the challenge's 1158 questions, so a test-shaped estimate could overstate it.

**Dev set, fixed before the run:**
- **Events:** the same 273 SoccerNet-v2 shots, corners and free kicks in the five side-dev games as above.
- **Layouts:** each event gets one option set drawn (seed 0) from the challenge's own `recall_event_time` questions of the same kind, all in one half. The challenge answers are hidden, so the correct option is placed at a random index (uniform, as on test), and the other options and the question time keep their offsets from it. No challenge labels are used.
- **Arms:** the runner's 4 s window against a 2 s window, both with 12 frames requested at 448 px and the matching window prompt. At the runner's 0.2 s decode step the 2 s window holds 9–10 frames, so it gets those.
- **Gate:** the 2 s window beats the 4 s, exact two-sided McNemar p < 0.05. Also reported: the 4 s runner here against the same events on test-shaped layouts.

**Result** (273 questions, 35 min):

| | Correct | Corner | Free kick | Shot |
|---|---|---|---|---|
| 4 s, test-shaped layouts (section above) | 151 (55.3%) | 35/48 | 41/118 | 75/107 |
| **4 s, challenge-shaped (the runner)** | **146 (53.5%)** | 39/48 | 42/118 | 65/107 |
| 2 s, challenge-shaped | 138 (50.5%) | 35/48 | 38/118 | 65/107 |

- **The 2 s window fails the gate:** it gains 29 and loses 37 (p 0.39). Not adopted.
- **The runner mostly holds on challenge-shaped layouts:** 146 against 151 on the same events, 27 / 32 paired (p 0.60). So the tighter challenge options don't cost much overall.
- **Shots may be the exception (exploratory, by kind after the fact):** 65 against 75, 8 / 18 paired (p 0.076). Shots are 195 of the challenge's recall questions, so if it is real it costs about 9 points on shot questions, roughly 0.6 of the score. Corners (7 / 3) and free kicks (12 / 11) don't move.
- Layouts whose smallest gap is 6 s or less: 120 right of 231; above 6 s: 26 of 42.

### Finding the shot for causal questions: no better rule (2026-12-07)

The causal check (2026-12-04) found that a close look at the real shot helps, but that the detector finds the shot (peak within 4 s of the label) for only 67 of 107 shots at + 14 s. This follow-up looks for a better rule on the same saved p(shot) curves (a 4 s grid from 46 s before the shot to 14 s after; offline, no GPU).

**Fixed before scoring:**
- **Found:** the chosen window's centre within 4 s of the label, using only windows that end by the question time. Lag + 14 s is primary (the challenge's median); + 3 s is reported.
- **Rules:** the highest p(shot) (current); the latest window with p >= α × the max, α from 0.9 to 0.1; the argmax of a 3-window moving mean (in place of overlapping windows).
- **Split by game:** tune on Man Utd-Arsenal, Liverpool-West Ham and Southampton-Man Utd (59 shots); hold out Chelsea-Southampton and Tottenham-Liverpool (48). The best tune count picks the rule, ties to the simpler one.
- **Gate 1:** on the held-out games, the chosen rule finds more shots than the highest, exact McNemar p < 0.05. Only if it passes, **gate 2:** the outcome question on that rule's view beats the runner's current view (GPU).

**Result:**

| + 14 s | Highest | Moving mean | Latest, α 0.9 / 0.8 / 0.7 / 0.6 / 0.5 / 0.4 / 0.3 |
|---|---|---|---|
| Tune games, found (59) | 38 | 30 | 39 / 41 / **42** / 40 / 40 / 38 / 32 |

- **Gate 1 fails:** on the held-out games, latest 0.7 finds 30 of 48 against 29 for the highest (+1 / -0). The GPU step didn't run.
- At + 3 s the latest rule does better (66 against 58 of all 107, +8 / -0), but that lag wasn't the primary one, and those numbers include the tune games. At + 3 s the shot's own window is among the last few, so "latest" favours it almost by construction.
- **The limit is the signal, not the rule:** p(shot) is weak (median peak 0.03–0.05), and at + 14 s, 23 of 107 shots are found by none of the rules tried (α down to 0.2). Causal questions stay on the runner's current view.

### Option-order bias: averaging over rotations of the options (2026-12-08)

From scratch scripts; no repo code changed.

**The bias.** On test, the gold answers are spread evenly over the letters (event_player 33/33/32/32, recall_event_player 33/32/32/32, causal 10/10/10/9). `video_v4_side`'s picks aren't: recall_event_player picks A in 61 of 129 questions and D in 9, and event_team picks B in 74 of 118. When it does pick D on recall_event_player it is right 8 of 9 times, against 29 of 61 for A. This is the known option-position bias of LLMs on multiple-choice questions.

**The fix, fixed before the run.** It has no parameter, so test serves as the evaluation set.
- **Per question:** the runner's frames and prompt (`question_window`, 8 frames at 448 px, `build_messages` with the pre-match file), asked once per cyclic rotation of the option list. Rotation 0 is the runner's order.
- **Score:** each option's softmax probability over the question's letters, averaged over the rotations (4 for player and causal questions, 2 for event_team). The side restriction `video_v4_side` logged is applied after averaging.
- **Gate:** the rotation mean beats rotation 0 on event_player plus recall_event_player (259), exact two-sided McNemar p < 0.05. Causal and event_team are reported, not gated.

**Result** (test, 416 questions, about 20 min):

| | n | Rotation 0 (= `video_v4_side`) | Rotation mean | Gained / lost | McNemar p |
|---|---|---|---|---|---|
| **Players (gate)** | 259 | 147 | **170** | 41 / 18 | **0.004** |
| event_player | 130 | 70 (53.8%) | 82 (63.1%) | 21 / 9 | 0.043 |
| recall_event_player | 129 | 77 (59.7%) | 88 (68.2%) | 20 / 9 | 0.061 |
| event_team (not gated) | 118 | 97 (82.2%) | 105 (89.0%) | 12 / 4 | 0.077 |
| causal reasoning (not gated) | 39 | 10 | 11 | 4 / 3 | 1 |

- **The gate passes.** Rotation 0 reproduces all 416 of `video_v4_side`'s picks.
- **The picks even out:** player questions go from A 97, B 67, C 68, D 27 to 69, 60, 71, 59; event_team from A 44, B 74 to 60, 58.
- **Worth about +3.0 points of the test score from the two player subcategories,** and +4.1 with event_team. Causal doesn't move.
- **Cost:** 4 forward passes per player question instead of 1 (about 1.2 s each), 2 per event_team question. On the challenge that is about 373 × 4 + 92 × 2 passes, roughly 35 minutes more.
- **Caveat:** the bias was spotted on test before the method was chosen, but the method has nothing to tune and the gate was set before scoring. The challenge's gold spread is unknown; a balanced spread like test's is likely but not checked.

**In the runner: `--option-rotations`** (event_player, recall_event_player and event_team). Helpers `rotated_options` and `mean_over_rotations` in `processing/sn_vqa_2027.py`, test 13 in `scripts/test_sn_vqa_2027.py`. Rotation 0 is the runner's existing pass; the other rotations reuse its frames, and the side restriction applies after averaging.

| Test | `video_v4_side` + `--count-prior` | `video_v5_rot` (`--recall-detector --side-team --count-prior --option-rotations`) |
|---|---|---|
| **Score (mean of six)** | 54.61 | **58.70** |
| event_player | 53.85 | 63.08 |
| recall_event_player | 59.69 | 68.22 |
| event_team | 82.20 | 88.98 |
| counting, recall_event_time, causal | 39.29, 67.00, 25.64 | identical answers |
| Time | | 2882 s |

- **The runner reproduces the scratch check:** all 377 rotated answers match it, and the 239 time and causal answers match `video_v4_side`. Fingerprint `f41ea2635a4f189d`.
- **Challenge run (`challenge_v6_rot`, kept local, 3625 s):** `validate_submission` reports no problems. Against `challenge_v4_side_r2_count` it changes 147 of 1158 answers, all in the rotated subcategories (event_player 57, recall_event_player 67, event_team 23); counting, recall_event_time and causal are identical. The picks even out there too: recall_event_player A 41, B 67, C 48, D 59, and event_team A 53, B 39.
- **Upload `challenge_v6_rot/submission.json`.** Its score against `challenge_v4_side_r2_count`'s is the rotations' effect alone.

### The side query's lean: swapping its letters doesn't help (2026-12-10)

From scratch scripts; no repo code changed.

**The lean.** In `video_v5_rot`, the side query's confident "left" calls (letter A) put the right team in 71 of 71 questions, but its confident "right" calls (letter B) are wrong in 11 of 120. A letter bias like the one `--option-rotations` cancels would look like this.

**The check, fixed before the run:** each of the 204 test side windows (296 questions) is asked with the runner's prompt (A = left) and with the letters swapped (A = right). p(left) is the mean of the two; the 0.8 threshold and the team restriction are unchanged. Answers are recomputed offline from the saved rotation-mean probabilities. Gate: beats `video_v5_rot` on the 296 questions, exact McNemar p < 0.05.

| Side calls (296 questions) | Left | Right | Unsure |
|---|---|---|---|
| Runner's prompt (A = left) | 72 | 120 | 104 |
| Swapped prompt alone (A = right) | 2 | 96 | 198 |
| Mean of the two | 40 | 108 | 148 |

- **The gate fails:** 209 right with the mean against 209 for `video_v5_rot` (+5 / -5). By subcategory: event_team 87 to 84, event_player 63 to 63, recall_event_player 59 to 62.
- **The lean is toward the word "right", not the letter B.** With the letters swapped the model still answers "right" and almost never "left", so averaging mostly turns confident calls into unsure ones.
- **Rerunning the side windows alone changes the scores a little** (median 0.007, largest 0.062; 9 of 296 decisions change; 208 right with them). The frames come from a fresh decode of the window rather than after the question's own decode, which may explain it; not traced.
- **Not adopted.**

### Rotations for causal questions: no (2026-12-10)

From scratch scripts; no repo code changed.

**Two checks first:**
- **The side restriction still helps on top of rotations.** On the test questions it restricts, rotation-mean answers with it against without it: event_team 59 against 49 of 63 (+13 / -3, p 0.021), event_player 36 against 29 of 55 (p 0.065), recall_event_player 40 against 34 of 63 (p 0.18). It stays.
- **Causal answers lean on the last letter.** On the challenge, 28 of 50 causal picks are option 3. On the dev shot-outcome set (challenge-style questions, three options shuffled per shot), the runner's view picks the last letter in 71 of 107 shots at + 14 s, while the gold answers sit at 36 / 30 / 41.

**The check, fixed before the run:** the 107 dev shots, each with its saved option order (rotation 0) and the other two cyclic rotations. The runner's causal view (the last 60 s, 8 frames, 448 px), the cache cleared before every forward. Gate: the rotation mean beats rotation 0 at + 14 s, exact McNemar p < 0.05.

| | Rotation 0 | Rotation mean | Gained / lost | p |
|---|---|---|---|---|
| + 14 s (gate) | 47 | 59 | 22 / 10 | 0.0501 |
| + 3 s | 46 | 49 | 17 / 14 | 0.72 |

- **The gate fails narrowly.** Rotation 0 matches the 2026-12-04 run's picks on all 107 shots.
- **The gain is mostly a lean toward "missed".** Without the letter lean, the rotation mean answers "missed" for 93 of 107 shots at + 14 s and 104 at + 3 s. "Always missed" alone scores 48. Saves drop from 9 of 43 to 1.
- **Not adopted.** On these three-outcome questions the 4B's causal view carries little outcome signal, as the 2026-12-04 check found; its picks were the letter lean, and without it they are a word lean.

### Broadcast graphics: the scorebug is exact, substitution banners are late (2026-12-11)

From scratch scripts; no repo code changed. Broadcast graphics shown before the question time are part of the video, so reading them is allowed.

**What was tried.** The 4B read two broadcast graphics, with the cache cleared before every forward:
- **Goals: the scorebug.** It read the top-left scorebug every 2 s from 20 s before to 90 s after each goal. The crop was the left 40 % and top 12 % of a 1280 px frame, upscaled 2x, and read greedily.
- **Substitutions: the banner.** It scanned 1 fps frames from 20 s before to 100 s after each substitution, asking "is there a substitution graphic?". Up to 4 hit frames were then read at 1280 px.

The events were 5 goals and 11 substitutions from the SN-VQA test answers, plus 16 goals and 30 substitutions from the SoccerNet-v2 labels of the five dev games. Answers and labels only placed the scans.

**Scorebug.**
- **The reads are exact.** On test, 279 of 280 reads parse as team codes, score and clock. Every one keeps the clock within 1.5 s of the half's offset, and the score steps once. The Tottenham-Liverpool 2016-17 broadcast has no top-left scorebug, so all 112 of its reads say NONE.
- **The score changes 4-6 s after the goal.** In 18 of the 19 readable goals, the score total rose between 3.7 s and 6.2 s after the goal time. For the 19th, the score had already risen when its scan started.
- **The clock is steady.** Within each half, the clock minus video time is constant within 0.2 s on most halves.
- **The options can be told apart.** The challenge's goal-time questions put their options as close as 5 s apart, all in one half. A rise placed to about +-1.3 s still separates them.
- **Team goal counts can be read directly.** The score at the question time, or its change over a window, answers four challenge counting questions: "how many goals has <team> scored".

**Substitution banners.**
- **The names are read well.** On test, 9 of the 11 substitutions had their own banner found, and each was read with both names and numbers right. The other two were part of a triple substitution, and the scan only found its first banner. On dev, the uppercase captions sometimes mangled accents or missed one name.
- **The timing scatters.** Measured from the substitution time, the banner first appears between -3 s and +38 s on test (median +12 s). On dev it appears between -20 s and +62 s (median -1 s). A triple substitution shows one banner for all three.
- **That spread is too wide for the time questions.** Substitution time options sit about 10 s apart, so a banner can't pick among them. It could still name who came on or off.

**Worth a gated test: answering goal-time questions from the scorebug.**
- **The ceiling is small:** about +0.5 challenge points. Test gets 12 of 16 goal-time questions right now, and the challenge has 49 of them, plus the four team-count questions.
- **The answer would be close to certain** wherever a top-left scorebug exists.
- **Causal goal questions gain nothing from it.** Their text already gives the match clock.

### Scorebug answers for goal-time questions: pass (2026-12-12)

From a scratch script; no repo code changed. The gate was fixed before the run.

**The question set.** 48 questions:
- **Test:** the 16 goal-time questions ("when did X score a goal?").
- **Dev:** 32 questions, 2 for each of the 16 SoccerNet-v2 goals in the five dev games. They copy the challenge layout:
  - Gap patterns are drawn from the challenge's goal-time questions, most often three options 5 s apart and one about 16 s away.
  - The correct option sits at a random position.
  - The question time comes a challenge-drawn lag after the last option.

**What was compared.**
- **Runner:** the current `--recall-detector` answer, reimplemented. It reproduces `video_v5_rot`'s 16 test answers exactly.
- **Hybrid:** the scorebug answer where one exists, otherwise the runner answer.

**How the scorebug answer works.**
1. Read the scorebug every 1 s from 4 s before the first option to 12 s after the last, stopping at the question time.
2. Take the rise as the first read whose score total beats the early total and is confirmed by the next read.
3. Estimate the goal time as the rise minus 5.0 s, a constant from the 2026-12-11 check.
4. Answer the nearest option.

**Gate:** the hybrid beats the runner on the pooled 48 with exact McNemar p < 0.05.

| Set | n | Runner | Hybrid | Gained/lost | p | Scorebug answered (all right) |
|---|---|---|---|---|---|---|
| Test | 16 | 12 | 16 | +4/-0 | 0.125 | 16 |
| Dev | 32 | 23 | 28 | +5/-0 | 0.0625 | 26 |
| Pooled | 48 | 35 | 44 | +9/-0 | 0.0039 | 42 |

**Pass. Every one of the 42 scorebug answers was right, and it never turned a right runner answer wrong.**
- **The six fallbacks:**
  - Four are the Tottenham-Liverpool goals, which have no scorebug.
  - Two are a Southampton-Manchester United goal whose score had already changed before the scan started; the label is probably late.
- **The rise lands 1.9-6.4 s after the goal.** On dev it is 2.8-6.4 s, so the 5.0 s constant leaves an error of -2.2 to +1.4 s. Two test questions rose 1.9 s after their option time, an error of -3.1 s. With options 5 s apart that error could pick the earlier option; their real options were 11 s apart. A 4.5 s constant would centre the errors, but it was not tuned after the run.
- **Expected challenge gain: about +0.3 points.** That assumes the dev difference holds on the challenge's 49 goal-time questions, out of 493 recall_event_time questions. It applies wherever a top-left scorebug exists; the challenge games are 2015-16 broadcasts and showed one in the frames sampled.
- **Caveats:**
  - Questions about the same goal are correlated: 48 questions cover 21 goals.
  - The 5.0 s constant came from the same goals.
- **Added to the runner (2026-12-14) as `--scorebug-goals`.**
  - The helpers are `is_goal_time_question`, `scorebug_span` and `scorebug_answer` in `processing/sn_vqa_2027_events.py`, with unit tests.
  - Where no score graphic or rise is read, the question falls back to the other paths.
  - **The check run:** the full test recall_event_time set, with the `video_v5_rot` flags plus `--scorebug-goals`.
    - The 184 other questions' answers are identical to `video_v5_rot`.
    - The 16 goal-time questions take the scorebug answer, matching the gate run.
    - recall_event_time goes from 134 to 138 of 200, 67.0 % to 69.0 %, which is +0.33 on the test mean.
    - The fingerprint is unchanged, and the run took 1405 s.
  - Every challenge goal-time question uses the "score a goal" phrasing the flag matches: 49 of 49.
- **Challenge submission (2026-12-14): `challenge_v7_scorebug`.**
  - It uses the `challenge_v6_rot` flags plus `--scorebug-goals`.
  - All 49 goal-time questions were answered from the scorebug, with no fallbacks. The answers come from all ten challenge halves.
  - 13 of the 49 answers differ from `challenge_v6_rot`.
  - The other 1109 answers are identical to `challenge_v6_rot`.
  - The fingerprint is unchanged, and the submission keys match.
  - The run took 5449 s, against 3625 s for `challenge_v6_rot`.
  - The run folder stays out of git, like the other challenge folders.
  - The challenge score is unknown until the user uploads `submission.json` to CodaBench.
- **Possible follow-up:** reading the score for the four team goal-count questions.

### A fixed close view for causal questions: pass (2026-12-14)

From scratch scripts and a runner run with existing options; no repo code changed.

**Why.** Causal reasoning was still at chance (`video_v5_rot`: 10 of 39 on test). Earlier checks tried to find the shot first, and the detector was the weak link (2026-12-04, 2026-12-07). But the play sits at a predictable distance before the question:
- **Challenge goal questions:** 17 of the 50 causal questions ask how a goal was scored. For 16 of them, a `challenge_v7_scorebug` rise puts the goal 6–15 s before the question time. No labels were used.
- **Challenge shots:** the SoccerNet-v2 timing in the 2026-12-04 table gives a median of 14–15 s (2 s for shots off target).
- **Test:** the causal questions name their event's clock about 13–15 s before the question time.

The runner's causal view spreads 8 frames over the last 60 s, one every 7.5 s, so the play usually falls between frames.

**Fixed before the run:**
- **View:** [t − 20, t], 12 frames, 672 px. The options stay in their saved order.
- **Dev:** the 107 shots of the shot-outcome set, against rotation 0 of the runner's view saved in the 2026-12-10 run. The gate is lag + 14 s with exact McNemar p < 0.05; + 3 s is reported.
- **Test:** the 39 causal questions, run through the runner with the `video_v5_rot` flags plus `--subcategories "causal reasoning" --frames 12 --frame-width 672 --context-sec 20`. Questions that name a time keep their own span, as the runner already does. Reported only, as 39 questions are too few for a gate.

**Result:**

| Dev, 107 shots | Runner's view | Last 20 s | Gained / lost | p |
|---|---|---|---|---|
| + 14 s (gate) | 47 | **63** | 16 / 0 | 3.1e-5 |
| + 3 s | 46 | 54 | 12 / 4 | 0.077 |

- **The gate passes.** At + 14 s, goals go from 9 to 15 of 16, saves from 9 to 15 of 43, and misses from 29 to 33 of 48.
- **It beats the view centred on the real shot** (60 of 107 on 2026-12-04), and it needs no detector.
- **The last-letter lean shrinks.** Option 3 is picked 59 times instead of 71.
- **At + 3 s the gain is smaller.** Part of the 20 s then comes before the build-up.
- **Test:** 12 of 39 against 10 (+3 / −1, p 0.63). Causal reasoning goes from 25.6 % to 30.8 %, about +0.9 on the test mean, but that isn't significant. 24 of the 39 test questions got a 20 s view; the rest kept their named-time spans of 25–80 s. The run took 200 s, with the usual fingerprint.

**What it means for the challenge.**
- The dev questions have three coarse outcomes. The challenge asks finer ones, like how a goal was finished, and nothing offline has labels for them.
- If a third of the dev gain carried over, causal reasoning would gain about 5 points, which is +0.8 on the challenge mean.
- **Added to the runner (2026-12-14) as `--causal-close`.**
  - `--causal-sec`, `--causal-frames` and `--causal-width` default to 20 s, 12 frames and 672 px. They apply to causal reasoning questions only. `--frames`, `--frame-width` and `--context-sec` couldn't be used, because they also set the view for other subcategories.
  - **The check run:** test causal questions with the `video_v5_rot` flags plus `--causal-close`. All 39 answers, windows and frame counts match the gated run, with the usual fingerprint.
- **Challenge submission (2026-12-14): `challenge_v8_causal`.**
  - **How it was built:** the challenge's 50 causal questions were run with the `challenge_v7_scorebug` flags plus `--causal-close` (117 s, the usual fingerprint). Their answers replaced the causal ones in the `challenge_v7_scorebug` submission. The other 1108 answers are unchanged, and the result passes `validate_submission`.
  - **Views:** 49 of the 50 questions got the 20 s view. The one that names "the 15th minute" kept its 80 s span.
  - **Only 10 of the 50 answers changed.**
  - **The pull toward option 3 stays.** It is picked 30 times, against 28 in v7. On dev it had shrunk.
  - So the challenge gain is probably smaller than the dev result suggests: at most 10 questions, which is +3.3 on the mean if every change were right.
  - The run folder stays out of git, like the other challenge folders.
  - The challenge score is unknown until the user uploads `submission.json` to CodaBench. Its score against `challenge_v7_scorebug`'s is the flag's effect alone.

### Booking banners: exact on Sky broadcasts, absent on others (2026-12-14)

From scratch scripts; no repo code changed.

**Where player points are lost** (`video_v5_rot`, test, by event kind):
- **Offside:** event_player gets 6 of 7 right, but recall_event_player gets 0 of 7 on the same offsides. Mostly the options cause this, not the view. The live questions usually list only one player from the offside team. The recall questions list two or three, and the 4B can't tell same-team players apart (section 11, player attribution). Not pursued.
- **Cards:** 2 of 5 (event_player) and 3 of 5 (recall_event_player). The challenge has 20 and 22 card questions.

**What was tried.** Each booking was scanned at 1 fps from 10 s before to 120 s after, at 896 px. Each frame was asked "is there a graphic naming a booked or sent-off player?". Up to 4 hit frames were then read at 1280 px. The events were the 5 test bookings (from the recall card questions' named times and answers) and the 26 card labels in the five dev games.

**Result:**

| Broadcast | Bookings | Banner found | Read |
|---|---|---|---|
| Test: both games (Sky) | 5 | 5, from +13 to +26 s | 5 of 5 with the right name and number ("21 Lucas" for Lucas Leiva) |
| Dev: Southampton v Man Utd, Chelsea v Southampton (Sky) | 9 | 9, from 0 to +26 s | 9 of 9 as a name and number with "Booked", including the two labelled "not shown" |
| Dev: Man Utd v Arsenal, Liverpool v West Ham, Tottenham v Liverpool | 17 | none | 4 weak hits (p 0.50–0.68): 1 substitution banner, 2 NONE, 1 lone surname |

- **On Sky broadcasts the banner is exact and fast:** "<number> <name> | Booked", 0–26 s after the card (median about 17 s).
- **The other broadcasters show no booking banner** that this prompt finds.
- **"Now" card questions can't use it.** They come about 2 s after the card.
- **Recall card questions usually can.** On the challenge, the question comes 20–60 s after the named time in 18 of 22 cases, 170 s and 210 s in two, and in the next half in two.
- **Worth checking next:** whether the challenge broadcasts show these banners. Scanning the windows between each recall card question's named time and its question time would answer that without labels. If they do, the ceiling is about 22 recall_event_player questions: at most about +0.7 on the mean if the model now gets 60 % of them, which matches test's 3 of 5.

**The challenge check (2026-12-15): too few banners to matter.**
- **The method:** each recall card question was scanned at 1 fps from 5 s before its named time to the question time, capped at 120 s after. If the named time is in an earlier half, the scan covers 120 s of that half. Hit frames were read as above, and a read answers the question when its name shares a word with exactly one option. Only video before the question time and the question's own text are used.
- **Test, as a check:** all 5 questions get a banner answer, and all 5 are right. `video_v5_rot` gets 3 of these 5 right.
- **Challenge:** 9 of the 22 questions get a banner answer. Some banners are in another style ("21. Matic | yellow", "2. IVANOVIC | yellow card"). The prompt finds those less often, and several scans hit frames that read NONE.
- **Only 2 of those 9 differ from `challenge_v7_scorebug`.** The other 7 match it already.
- **So the gain is at most 2 recall_event_player questions:** about +0.15 on the mean. Not added to the runner.
- **If picked up again:** the second banner style also appears on dev (Liverpool v West Ham's substitution banner reads "28. LANZINI | OFF"). The detection prompt could be tuned on the non-Sky dev games without touching the challenge. That would also need the banners' timing, and the ceiling stays small: the 13 uncovered challenge questions.

### Quick checks that found nothing to add (2026-12-15)

From the saved predictions and question files only; no GPU runs.
- **Goal counting from the scorebug.**
  - The challenge has 11 goal-counting questions: 4 about a team's goals, and 7 about goals a player was involved in.
  - For the team questions, the scorebug rises already read for `challenge_v7_scorebug` agree with the current count-prior answers wherever they cover the window: West Ham 0 in the last 10 minutes, and Arsenal 1 and Newcastle 2 over the match.
  - For the player questions, the prior already picks the smallest option. A team-goals cap could only remove larger options, which are already not picked.
  - At most one question could change.
- **Substitution times** (137 challenge questions, 22 of 46 right on test). The options sit 5–10 s apart around the true time on both splits. Banners arrive 0–40 s late, so they can't choose between options, and the 2026-12-01 checks already found p(substitution) too weak and too variable in timing.
- **Qwen3.5-9B on causal questions only:** at 185 s per question (2026-12-03), test plus challenge (89 questions) would take about 4.6 hours. That's without the close view's larger frames.

### Shot-time questions on challenge-shaped layouts, again: no replay effect, and no loss (2026-12-15)

From scratch scripts; no repo code changed. The Dec 7 check suggested the challenge's tighter options might cost shot-time questions about 10 points (65 against 75 of 107 on dev). Test's shot misses lean late (10 later, 2 earlier), so one guess was that replays a few seconds after the shot look like the shot itself.

**Setup.** The Dec 7 dev set was rebuilt the same way, since its scratch files were gone:
- **Events:** 107 SoccerNet-v2 shots and goals in the five side-dev games.
- **Layouts:** each shot got a challenge shot-question layout, with the correct option's position drawn at random (seed 0).
- **Scoring:** as `--recall-detector` does.
- **Dense curve:** p(shot) on 4 s windows every 2 s, from 10 s before to 30 s after each shot. 49 min.

**Result:**
- **The runner gets 77 of 107 (72 %).** Dec 7's challenge-shaped draw got 65 and its test-shaped draw 75. So the earlier gap looks like the luck of the layout draw, not a cost of tight options.
- **There's no replay pattern in the misses.** The 30 wrong picks fall 5–27 s from the shot: 17 later and 13 earlier. 19 of them have the correct option as the second-highest p.
- **The curve peaks at the shot.** Mean p(shot) is 0.036 at 0 s and 0.039 at +2 s, against 0.006–0.019 elsewhere. A low, broad second hump runs from +12 to +30 s. The dense argmax is within 2 s of the shot for 43 of 107.
- **No rule helps, even tuned on these same shots.** "The earliest option within 30 s before the top one with p ≥ α × the top" gains at most 1 (α 0.8–0.9, +1 / −0). Lower α loses more than it gains. "The latest strong option" loses at every α.
- **Shot-time questions stay as they are.** The challenge estimate for them is now about the test-shaped dev rate, not 10 points below it.

### Recall player questions: a sharper view doesn't help (2026-12-15)

From saved predictions, frame contact sheets and one runner run with existing options; no repo code changed.

**Where the player points go** (`video_v5_rot`, test):
- **The team is nearly always right.** Recall shot questions get the shooter's team in 38 of 38 but the player in 23 of 38; event_player shots get 33 and 23 of 38. The misses are teammates.
- **The wrong picks lean to defenders,** as on 2026-12-04: Azpilicueta 3 times, Ivanovic 2, and Terry, Cahill, Smalling and Matip once each, for 15 missed recall shots.
- **Substitutions:** the options are already all substitutes for "in" questions, and nearly all starters for "out" ones (2026-12-04). On the challenge, `challenge_v8_causal` picks a substitute for 3 of the 30 recall "out" questions. That's worth at most about +0.1, so it isn't pursued.

**Recall questions come late.** The median gap from the named time to the question time is 135 s for test recall shots and 124 s on the challenge; the lower quartile is 39–51 s. So the broadcast's replays and close-ups have aired by question time.

**Contact sheets of three missed recall shots** (every 2 s, from the named time to 30 s after):
- **Costa, 25:38:** close-ups of the back of his shirt, "DIEGO COSTA 19", from +1 s to +29 s. The runner picked Azpilicueta.
- **David Luiz, 33:26:** face close-ups from +1 s to +5 s. The runner picked Willian.
- **Oscar, 15:11:** the next 30 s show a Fabregas corner and Matic celebrating a goal, so the frames after a shot can also point at the wrong player.

The first two close-ups fall inside the runner's view of these questions: the named time ± 10 s, as 8 frames at 448 px. So the view's sharpness looks like the limit, not its span.

**Fixed before the run:**
- **Run:** test `recall_event_player` (129 questions) with the `video_v5_rot` flags plus `--subcategories recall_event_player --frames 12 --frame-width 672`. The span stays the named time ± 10 s.
- **The gate:** better than `video_v5_rot` on those 129 questions, with exact McNemar p < 0.05. Shots are reported separately.
- **If it passes,** the runner needs per-subcategory frame settings, as `--causal-close` has, since `--frames` and `--frame-width` also change other subcategories.

**Result: no significant gain.** 1604 s, the usual fingerprint. All 129 windows match `video_v5_rot`, now with 12 frames each.

| Test `recall_event_player` | n | `video_v5_rot` | 12 frames, 672 px | Gained / lost | p |
|---|---|---|---|---|---|
| **All (gate)** | **129** | **88** | **93** | **14 / 9** | **0.41** |
| Shot | 38 | 23 | 24 | 4 / 3 | 1 |
| Corner | 28 | 21 | 19 | 2 / 4 | 0.69 |
| Free kick | 20 | 10 | 14 | 5 / 1 | 0.22 |
| Offside | 7 | 0 | 2 | 2 / 0 | 0.5 |
| Substitution, card, goal, injury | 36 | 34 | 34 | 1 / 1 | 1 |

- **The gate fails.** The net +5 is within the noise of 23 changed answers.
- **Shots, 92 of the challenge's 215 recall player questions, are flat.** Seeing a close-up more sharply doesn't seem to be enough: the 4B also has to know which named player that face or shirt belongs to, and nothing ties the close-up to the shot.
- **Free kicks and offsides gain, but corners lose.** The challenge has no corner or free-kick player questions, and 7 offsides can't tell a gain from chance.
- **Not adopted.** The player questions' lead in MatchLive comes from tracking a numbered shirt to the event (2026-12-03), which this runner doesn't have.

### Five parallel checks by research subagents (2026-12-16)

From scratch scripts in five areas, one subagent each; no repo code changed. Every agent wrote its rule and gate before the run that tested it. The four GPU agents took turns on the card through a lock. I rechecked each agent's baseline against the saved runs.

**Counting: the prior holds.**
- **Test's option sets don't look like the challenge's.** All 84 test counting questions offer four consecutive numbers, against 4 of 150 on the challenge. For a true count of 1–3 the test options are always 0–3. So test says little about the challenge's counting score.
- **The prior's player rates are too low on test.** The players asked about take shots, free kicks and corners 1.7–18 times as often as their position share predicts. Team shots match the prior, and team free kicks come in at 0.3–0.5 of it.
- **The candidate fails.** Multipliers per group (player, team free kick, other team) fitted on one test game and applied to the other give 31 of 84 against 33 (+13 / −15, p 0.85). The groups were chosen after seeing the test answers.
- With λ below 1, which covers most player questions, no rescaling can move a Poisson pick off the smallest option. On the challenge the prior picks the smallest option in 119 of 150.

**Causal reasoning: the close view carries goals, not saves.** On the 107 dev shots at + 14 s, with the `--causal-close` view (63 of 107, matching the saved run). The bar was p < 0.025, then 0.017 once a third arm was added after the first two had run, plus no loss on either half of the games.

| Arm | Correct | Gained / lost | p |
|---|---|---|---|
| Mean over 3 rotations of the options | 64 | 15 / 14 | 1.0 |
| "Is this answer correct? Yes / No" per option | 60 | 12 / 15 | 0.70 |
| Describe how the play ended, then choose | 52 | 18 / 29 | 0.14 |

- The first two arms collapse to answering "missed" (80 of 107 picks, against 56).
- **The view separates goals almost perfectly** (AUC 0.99–1.0 from the rotation probabilities), but saved against missed only weakly (AUC 0.66). Rescoring can't add a signal the frames don't carry.
- Not run on test or the challenge, as no arm passed on dev.

**Substitution times: the scene is longer than the option spacing.**
- **The SN-VQA answer time sits at different moments of the substitution scene.** It's the first bench shot in test game 1 and the banner or hug in game 2. The scene lasts 15–36 s, so 2 to 4 options fall inside it.
- **On challenge-shaped layouts the runner gets less than on test.** 37 % on 25 dev substitutions and 33 % on test's 11 substitution events, against 22 of 46 (48 %) on test's own wider layouts. So test overstates the challenge's substitution-time score.
- **The rule chosen on dev fails the gate.** It was a new five-class scene prompt, p("substitution in progress"), averaged over five 4 s windows from 4 s before to 4 s after each option. Dev gave 61.7 % against 37.2 %, but test's 46 questions gave 23 against 22 (+4 / −3, p 1.0).
- The plain argmax of the scene prompt gives 28 of 46 (+10 / −4, p 0.18). A three-window mean, added after the dev results, gives 27. Neither was the gated rule.
- **If picked up again,** the scene prompt averaged over three windows is the candidate: about 25 GPU minutes on the challenge, and up to about +0.3 on the mean. It needs games that are neither dev nor test to confirm, and none are local. Cards and offsides weren't run (test 11 of 14 and 14 of 17).

**The challenge submission audit: clean, with small known defects.**
- `challenge_v8_causal` has all 1158 answers, each a valid option. Every `event_team` pair is the match's two teams, every player option is on a roster, and no time option is later than its question.
- **Causal letter lean:** option 3 is picked 30 of 50 times (4 / 4 / 30 / 12), against an even 10 / 10 / 10 / 9 in test's answers.
- **Substitutions:** 3 "substituted out" picks are bench players. In two of them the same player is also the "substituted in" pick at that time. A rule that drops bench options from "out" questions uses only allowed inputs and is worth about one question (under +0.1). It needs a rerun of those questions.
- **Votes across earlier runs** (text-only, v1, v2, v4, v5) never beat `video_v5_rot` in any subcategory, on either test game. Text-only gets 14 of 39 causal questions against v5's 10 (+7 / −3, p 0.34). Test's causal style isn't the challenge's.

**event_player "now" questions: neither variant helps.** The scope was the 81 test questions of the challenge's kinds (shot 38, substitution 24, offside 7, goal 5, card 5, injury 2). `video_v5_rot` gets 50 of them. The prompt already puts each option's team and shirt number next to the name.

| Variant (fixed before the run) | n | v5 | New | Gained / lost | p |
|---|---|---|---|---|---|
| Last 8 s as 12 frames at 672 px, instead of 16 s as 8 at 448 | 81 | 50 | 49 | 11 / 12 | 1.0 |
| … shots only | 38 | 23 | 19 | 2 / 6 | 0.29 |
| Read the fourth official's board (21 frames at 960 px over the last 10 s; an option needs 2 or more frames) | 24 | 16 | 16 | 0 / 0 | 1.0 |

- **The shorter view loses shots.** It gains substitutions (19 against 16), but that isn't significant. 74 of 81 side-query results matched v5.
- **The board is legible in one or two frames,** so the two-frame rule fired on 2 of 24 questions, both already right.
- The agent's launch script failed (`bash` resolved to WSL), so I ran it unchanged under Git Bash and scored it by its written gates: 704 s for the view run, with the usual fingerprint.

**Outcome: no runner change from the five checks.** The bench-option rule for "substituted out" questions is the only allowed fix found, worth about one challenge question.

### Follow-ups to the five checks (2026-12-16)

**Substituted-out questions only allow starters: `--sub-out-starters`.**
- **The rule.** A "who was substituted out/off" question whose options mix starters and substitutes only allows the starters in the pre-match lineup. A substitute can't go off before coming on, and the pre-match file can't show that. It's applied after the side restriction and uses only the question's own text, its options and the pre-match file. The code is `sub_out_starters` in `processing/sn_vqa_2027.py`, with CPU test 14.
- **The test check.** The 24 test "out" questions, run with the `challenge_v8_causal` flags plus `--sub-out-starters`, give answers identical to `video_v5_rot` (19 of 24). The rule applied to 4 of them, and v5 never picked a substitute there.
- **Challenge submission `challenge_v9_subout`.** The 42 challenge "out" questions were rerun the same way (114 s, the usual fingerprint), and their answers replaced v8's. The rule applied to 19 of them. Exactly 3 answers changed, all of them v8 picks that were substitutes. The other 1155 answers match v8, and the file passes `validate_submission`. The run folder stays out of git.

**The substitution scene prompt can't be confirmed on this machine.** Only 10 games have local video: the 5 dev games, which chose the rule, and 5 test or challenge games. `gate2_chunks` holds cut-up copies of the same games (every half length matches). The 190 other labelled games have no video. Confirming the prompt needs new SoccerNet games downloaded, which is the user's step. Until then it stays out of the runner.

**A sharper causal view: worse.** The two arms were fixed in a gate file before the run, with the same [t − 20, t] span, on the 107 dev shots at + 14 s. The bar was p < 0.025 each and no net loss on either group of games.

| View | Correct | Gained / lost | p | Games 1–3 / 4–5 (net) |
|---|---|---|---|---|
| `--causal-close` (12 frames, 672 px) | 63 | | | |
| 12 frames at 896 px | 58 | 3 / 8 | 0.23 | −4 / −1 |
| 20 frames at 672 px | 54 | 4 / 13 | 0.049 (worse) | −7 / −2 |

- Saves don't improve in either (15 to 13 and 14), and the denser view also loses goals (15 to 12). So `--causal-close` stays as it is.

**A challenge-shaped dev set: `scripts/build_sn_vqa_2027_dev_set.py`.**
- **What it builds.** From the five dev games' SoccerNet-v2 labels, it writes a question file and a minimal pre-match file (team names only) that the unchanged runner reads, with `--videos <main checkout>/gate2_raw_video`. Output is in the main checkout's `data/sn_vqa_2027/dev/`, outside git, with seed 0.
- **Counting: 120 team questions** in the challenge's team phrasings, asked at times drawn from the challenge's counting question times. The answers come from `event_ledger`, which reproduces all 84 test counting answers from labels. The options copy challenge option patterns (offsets such as 0, 1, 3, 5) and are shuffled. Player questions, about 90 of the challenge's 150, can't be built: the labels have no player names.
- **Substitution times: 92 questions.** That's 23 substitution moments (substitutions within 5 s count as one), each asked four times with the answer as option 1, 2, 3 and 4. Each copies a random challenge substitution layout's spacing (median 5 s) and question delay (median 30 s after the last option).
- **One assumption is untestable:** where the challenge puts the correct option within a pattern is hidden, so it's random here. The SoccerNet-v2 substitution time may also not be SN-VQA's moment (see the five checks).
- **The runner with the `challenge_v8_causal` flags** (352 s, the usual fingerprint):

| Dev set | n | Correct |
|---|---|---|
| Team counting (`--count-prior`) | 120 | 85 (70.8 %) |
| … shots | 33 | 14 |
| … cards / offsides / free kicks / corners | 31 / 18 / 16 / 16 | 27 / 15 / 12 / 11 |
| Substitution times (`--recall-detector`) | 92 | 33 (35.9 %) |

- The prior picks the smallest option for 92 of the 120, as on the challenge (119 of 150).
- **Substitution times score 36 % on challenge-shaped layouts,** against 48 % on test's own. This matches the five-check agent's 37 % on the same games.
- **Future runner changes for these subcategories should be scored here as well as on test.** The dev games have been used to choose the substitution prompt and the causal views, so this set can't confirm those.

### Eighteen parallel checks, three per subcategory (2026-12-17)

**Setup.** Three research subagents per subcategory, each taking a different angle:
- a statistician (priors, calibration, decision rules);
- a vision engineer (what the model sees);
- a contrarian detective (reading failures one by one).

Each agent wrote a gate file before scoring its held-out set: exact two-sided McNemar p < 0.05, divided by the number of variants it scored, and no net loss in either test match. The shared brief and all outputs are in the session scratchpad (`wave2/`), outside git. No agent ran on the challenge split or edited the repo.

**Outcome: 1 of 18 passed its gate, narrowly.** Across the wave about 40 variants were scored on held-out data, so one p ≈ 0.035 is about what chance alone would give. Treat it as a lead.

**recall_event_player: a damped position prior (statistician), PASS.**
- **Rule.** For questions about a shot, goal or offside, each option scores log p(option) + 0.5 · log(share). Here p is the rotation-mean probability, and the share comes from `COUNT_PRIOR_PLAYER_SHARE` by roster position (a substitute gets half a midfielder's share). The side and starter restrictions apply afterwards.
  - The weight 0.5 was fitted on event_player probabilities from an earlier agent, not on recall.
- **Test.** 97 of 129 against 88, gained 12 and lost 3, p = 0.035.
  - By match: +1 in match_001, +8 in match_002.
  - By kind: shots go from 23 to 29 of 38, offsides from 0 to 3 of 7. Nothing else changes.
  - Reproduced independently from the agent's logged probabilities.
- **Weaknesses.**
  - The gate file was appended after the run, so its timing can't be checked from the file.
  - Most of the gain is in one match.
  - The same idea missed on 2026-12-04 (p 0.17), before option rotations existed.
  - event_player's statistician found a position prior no longer helps there once rotation-mean probabilities are used (80 and 79 against 82).
- **Challenge reach.** 126 of the challenge's 215 recall_event_player questions are in scope.
- **Patch.** `wave2/rplayer-statistician/position_prior.patch` adds `--position-prior`. It is not applied.

**Near misses that point the same way.**

| Lead | Test result | Supporting evidence | Problem |
|---|---|---|---|
| Substitution times: all four option clips in one prompt, both orders averaged (rtime-engineer) | 32 against 22 of 46, +13/−3, p 0.021 | Dev 48 against 33 of 92 | Chosen after dev; 11 test events (3 better, 3 worse); other kinds −2 |
| Substitution times: add p(card) to p(substitution) (rtime-statistician) | 28 against 22 of 46, +9/−3, p 0.15 | Dev 54 against 33 (in-sample) | At substitution scenes the v2 detector prompt puts ~0.05 on "substitution" and ~0.75 on "card" |
| Side call down to 0.6 for shots and goals (eteam-statistician) | 109 against 105 of 118, +4/−0, p 0.125 | Dev shots at 0.6–0.8 right 38 of 42 | Threshold first seen in test logs |
| Side query on the last 3 s instead of 6 s (eteam-engineer) | 111 against 105 of 118, +7/−1, p 0.07 | Dev: about 8 more confident calls at the same precision | 4 variants, so bar 0.0125 |
| Counting from a tally of substitution banners (counting-engineer) | 6 against 1 of 8 team-substitution questions, +5/−0, p 0.0625 | Dev 86 against 73 of 93 | Sky broadcasts only; about 1–2 challenge questions |
| Player counting: a "doer" model (counting-detective) | 37 against 33 of 84, p 0.29 | No late cumulative player question has answer 0 (19 of 19; 7.3 expected) | Hypothesis formed after reading test |

**Findings that change how we measure.**
- **Test recall_event_time options leak the answer.** The four option times are the answer plus one of a few fixed offset ladders, so the sorted gaps fix the answer's rank. Gaps alone score 180 of 200 leave-one-event-out, with no video. The runner doesn't use option times, so its 69 % is honest.
  - Any rule with gap, rank or spacing features will look strong on test for the wrong reason.
  - Challenge layouts form only 14 gap patterns. Whether to look further is the user's call; not pursued.
- **Test recall_event_time covers only about 90 distinct events** (11 for the 46 substitution questions). Question-level McNemar overstates the evidence, so report event-level counts too.
- **SN-VQA times a substitution at the start of the scene.** Our detector fires 4–26 s later, and SoccerNet-v2 labels sit mid-scene. So dev substitution gains may not transfer to test or the challenge.
- **Causal yardsticks don't match the challenge.**
  - The challenge's 50 causal questions are mostly shot outcomes (19) and "how was the goal scored" (17), and we have no dev set for the second kind.
  - On dev, saved against missed is near chance (AUC about 0.61; always answering "missed" scores 48 of 91).
  - On test, the video adds no probability information over text alone.
- **Player errors are within-team.**
  - event_player: 37 of 48 errors are the right team, wrong player.
  - recall_event_player: 32 of 41 errors pick a teammate.
  - No view tried (crops, close-up selection, later windows, per-frame votes) fixed this.

**Nulls** (gate failed with no useful direction):
- counting: empirical label-based team prior.
- event_player: the position prior, crop and close-up views.
- event_team: role hint, tail view, kit colour.
- causal: letter-bias division, calibration, aftermath-cue hints.
- recall_event_player: later and denser views, per-frame name votes.

**Repo checks.**
- `question_window(..., pad_sec=0)` falls back to the last 60 s for a named time. The runner always uses the default pad of 10, so it is unaffected.
- `LETTERS` is "ABCD", so any question with more than 4 options would be truncated. No SN-VQA question has more than 4.

**Adopted: `--position-prior` (2026-12-17).** The statistician's rule is now in the runner. The helpers `recall_prior_kind` and `position_prior` are in `processing/sn_vqa_2027.py`, with unit test TEST 15. The flag needs `--option-rotations`.
- **Test.** Rerunning the 129 test recall_event_player questions through the runner itself gives 97, the same +12/−3 as the agent's scratch run. None of the 79 out-of-scope answers moved.
- **Challenge v10.** Only the 215 recall_event_player questions were rerun, and only the 126 in scope were taken. None of the other 89 differed from v9 (no drift).
  - 14 answers change: 10 shots, 3 goals, 1 offside.
  - Every change moves toward attack: 9 from defenders, 4 from substitutes, 1 from a midfielder to a forward.
  - Test changed 15 of 50 in-scope answers for a net +9. At that rate, 14 changes would be about +8 questions: roughly +4 points on recall_event_player and +0.6 on the six-way mean. That is less than the agent's +1.5 estimate, because the prior changes fewer answers on the challenge.
- The submission is in `logs/sn_vqa_2027/challenge_v10_position/` (outside git).
