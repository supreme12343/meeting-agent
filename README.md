# 10-meeting-agent

Meeting transcript analyser in std-only Rust. **Honest scope:** no audio,
transcription, or LLM — it analyses an existing text transcript with
deterministic rules, offline, no external crates.

## What it does
- Parses `Speaker: text` lines (optional `[00:12]` timestamps; unlabelled
  lines continue the previous speaker).
- **Speakers:** turns, word counts, most-talkative share.
- **Decisions:** sentences containing markers like "we decided", "agreed to",
  "approved", "let's go with".
- **Action items:** sentences with "will", "Action:", "TODO:", "assigned to",
  "needs to", "please …" — with **owner** extraction (`Asha will …`,
  `Action: Meera to …`, `@asha`, `assigned to …`, first-person `I will …` →
  the speaker) and **due date** extraction (`by Friday`, `by tomorrow`,
  `by 2027-01-10`, `by next week`).
- **Open questions:** sentences ending in `?`, with who asked.
- **Summary:** turn/speaker/word counts plus top keywords (stopwords removed).

## Run
```bash
cargo run                    # built-in sample meeting
cargo run -- transcript.txt  # your own "Speaker: text" file
cargo test
```

Demo output (abridged):
```
== Meeting summary ==
9 turns, 3 speakers, 93 words. Main topics: launch(5), budget(4), ...
== Decisions (2) ==
- We decided to launch the beta on Monday with the current prototype.
== Action items (4) ==
- [owner: Meera] [due: Friday] I will finish the payment tests by Friday. (raised by Meera)
- [owner: Ravi] [due: 2027-01-10] Ravi will prepare the budget report by 2027-01-10. (raised by Asha)
```

## License

AGPL-3.0-only. See [../LICENSE](../LICENSE).

## UI

Agent Console (Raylight design, same for all 20 tools): `cargo run --bin ui -- 7878`, then open http://127.0.0.1:7878 — see [UI.md](UI.md).
