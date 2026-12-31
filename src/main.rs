//! Meeting transcript analyser (deterministic, offline, no LLM).
//! Parses "Speaker: text" lines and extracts speakers, decisions,
//! action items (owner + due date), and a keyword-based summary.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::env;
use std::fs;
use std::io::{self, BufWriter, Write};

#[derive(Debug, Clone, PartialEq, Eq)]
struct Turn {
    speaker: String,
    text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ActionItem {
    task: String,
    owner: Option<String>,
    due: Option<String>,
    source_speaker: String,
}

#[derive(Debug, Default)]
struct Analysis {
    turns: Vec<Turn>,
    decisions: Vec<String>,
    actions: Vec<ActionItem>,
    open_questions: Vec<String>,
}

/// Sorted, so membership is a binary search instead of a linear scan.
const STOPWORDS: &[&str] = &[
    "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at", "be",
    "been", "before", "but", "by", "can", "could", "did", "do", "does", "for", "from",
    "had", "has", "have", "he", "her", "his", "how", "i", "if", "in", "into", "is", "it",
    "just", "me", "more", "my", "no", "not", "of", "ok", "okay", "on", "or", "our",
    "over", "she", "should", "so", "than", "that", "the", "their", "them", "then",
    "they", "this", "to", "us", "was", "we", "were", "what", "when", "who", "will",
    "with", "would", "yes", "you", "your",
];

const DAYS: &[&str] = &[
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
];

/// Parse transcript lines. Lines without "Speaker:" continue the previous turn.
fn parse_transcript(input: &str) -> Vec<Turn> {
    let mut turns: Vec<Turn> = Vec::new();
    for raw in input.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        // Optional timestamp prefix like "[00:12] Asha: ..."
        let line = if line.starts_with('[') {
            match line.find(']') {
                Some(end) => line[end + 1..].trim(),
                None => line,
            }
        } else {
            line
        };
        if let Some((speaker, text)) = line.split_once(':') {
            let speaker = speaker.trim();
            let plausible = !speaker.is_empty()
                && speaker.len() <= 40
                && speaker.split_whitespace().count() <= 4
                && speaker.chars().all(|c| c.is_alphabetic() || c == ' ' || c == '-' || c == '.');
            if plausible && !text.trim().is_empty() {
                turns.push(Turn { speaker: speaker.to_string(), text: text.trim().to_string() });
                continue;
            }
        }
        if let Some(last) = turns.last_mut() {
            last.text.push(' ');
            last.text.push_str(line);
        } else {
            turns.push(Turn { speaker: "Unknown".into(), text: line.to_string() });
        }
    }
    turns
}

/// Sentence slices (trimmed, punctuation kept), borrowing the turn text
/// instead of allocating a String per sentence.
fn split_sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, ch) in text.char_indices() {
        if matches!(ch, '.' | '!' | '?') {
            let s = text[start..i + ch.len_utf8()].trim();
            if !s.is_empty() {
                out.push(s);
            }
            start = i + ch.len_utf8();
        }
    }
    let s = text[start..].trim();
    if !s.is_empty() {
        out.push(s);
    }
    out
}

/// Lowercase into a reusable buffer. ASCII takes the in-place fast path;
/// non-ASCII keeps exact Unicode `to_lowercase()` semantics.
fn lower_into(buf: &mut String, s: &str) {
    if s.is_ascii() {
        buf.clear();
        buf.push_str(s);
        buf.make_ascii_lowercase();
    } else {
        *buf = s.to_lowercase();
    }
}

fn is_decision(sentence_lower: &str) -> bool {
    [
        "we decided",
        "decided to",
        "decision:",
        "we agreed",
        "agreed to",
        "we will go with",
        "final decision",
        "approved",
        "we'll go with",
        "let's go with",
        "lets go with",
    ]
    .iter()
    .any(|m| sentence_lower.contains(m))
}

/// Find a due date: "by Friday", "by tomorrow", "by 2027-01-10", "due Friday".
/// Takes the sentence already lowercased by the caller.
fn extract_due(lower: &str) -> Option<String> {
    for marker in ["by ", "due ", "before ", "on "] {
        let mut search_from = 0;
        while let Some(rel) = lower[search_from..].find(marker) {
            let start = search_from + rel + marker.len();
            let rest = &lower[start..];
            let first = rest.split_whitespace().next().unwrap_or("");
            let first_clean = first.trim_matches(|c: char| !c.is_alphanumeric() && c != '-');
            if DAYS.contains(&first_clean) || first_clean == "tomorrow" || first_clean == "today" {
                let mut c = first_clean.chars();
                return Some(c.next().unwrap().to_uppercase().collect::<String>() + c.as_str());
            }
            // ISO date
            let mut parts = first_clean.split('-');
            let is_iso = match (parts.next(), parts.next(), parts.next(), parts.next()) {
                (Some(a), Some(b), Some(c), None) => [a, b, c]
                    .iter()
                    .all(|p| !p.is_empty() && p.chars().all(|ch| ch.is_ascii_digit())),
                _ => false,
            };
            if is_iso {
                return Some(first_clean.to_string());
            }
            if first_clean == "next" {
                if let Some(second) = rest.split_whitespace().nth(1) {
                    let second = second.trim_matches(|c: char| !c.is_alphabetic());
                    if DAYS.contains(&second) || second == "week" {
                        return Some(format!("next {second}"));
                    }
                }
            }
            search_from = start;
        }
    }
    None
}

/// Owner-match patterns for one speaker, built once per transcript
/// instead of `format!`-ing them for every action sentence.
struct OwnerPatterns {
    name: String,
    will: String,
    patterns: Vec<String>,
}

fn owner_patterns(speakers: &[String]) -> Vec<OwnerPatterns> {
    speakers
        .iter()
        .map(|name| {
            let n = name.to_lowercase();
            let first = n.split_whitespace().next().unwrap_or("");
            OwnerPatterns {
                name: name.clone(),
                will: format!("{n} will"),
                patterns: vec![
                    format!("{n} will"),
                    format!("{first} will"),
                    format!("assigned to {n}"),
                    format!("assigned to {first}"),
                    format!("@{first}"),
                    format!("action: {first}"),
                    format!("action item: {first}"),
                    format!("todo: {first}"),
                ],
            }
        })
        .collect()
}

/// Owner from patterns: "Asha will ...", "Action: Asha to ...", "@asha ...",
/// "assigned to Asha", or first-person "I will ..." (owner = speaker).
/// `lower` is `sentence` already lowercased by the caller.
fn extract_owner(
    sentence: &str,
    lower: &str,
    speaker: &str,
    owners: &[OwnerPatterns],
) -> Option<String> {
    if lower.contains("i will") || lower.contains("i'll") || lower.starts_with("i ") {
        // Only claim first-person ownership if no named owner appears first.
        let named = owners.iter().any(|o| lower.contains(&o.will));
        if !named {
            return Some(speaker.to_string());
        }
    }
    for owner in owners {
        if owner.patterns.iter().any(|p| lower.contains(p.as_str())) {
            return Some(owner.name.clone());
        }
    }
    // "Action: Name to do X" for a name not in the speaker list.
    for marker in ["action: ", "action item: ", "todo: "] {
        if let Some(pos) = lower.find(marker) {
            let rest = &sentence[pos + marker.len()..];
            if let Some(first) = rest.split_whitespace().next() {
                let first = first.trim_matches(|c: char| !c.is_alphabetic());
                if !first.is_empty() && first.chars().next().unwrap().is_uppercase() {
                    return Some(first.to_string());
                }
            }
        }
    }
    None
}

fn is_action(sentence_lower: &str) -> bool {
    sentence_lower.contains("action:")
        || sentence_lower.contains("action item")
        || sentence_lower.contains("todo:")
        || sentence_lower.contains("to-do:")
        || sentence_lower.contains(" will ")
        || sentence_lower.contains("i'll ")
        || sentence_lower.contains("assigned to")
        || sentence_lower.contains("needs to ")
        || sentence_lower.contains("please ")
}

fn analyse(turns: Vec<Turn>) -> Analysis {
    let mut speakers: Vec<String> = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for t in &turns {
        if seen.insert(t.speaker.as_str()) {
            speakers.push(t.speaker.clone());
        }
    }
    let owners = owner_patterns(&speakers);
    let mut analysis = Analysis { turns, ..Default::default() };
    // Take the turns out instead of cloning the whole transcript, then put
    // them back; sentences borrow from them while results are collected.
    let turns = std::mem::take(&mut analysis.turns);
    let mut lower = String::new();
    for turn in &turns {
        for sentence in split_sentences(&turn.text) {
            lower_into(&mut lower, sentence);
            if is_decision(&lower) {
                analysis.decisions.push(sentence.to_string());
            }
            if sentence.trim_end().ends_with('?') {
                analysis.open_questions.push(format!("{} ({})", sentence, turn.speaker));
            }
            if is_action(&lower) {
                analysis.actions.push(ActionItem {
                    task: sentence.to_string(),
                    owner: extract_owner(sentence, &lower, &turn.speaker, &owners),
                    due: extract_due(&lower),
                    source_speaker: turn.speaker.clone(),
                });
            }
        }
    }
    analysis.turns = turns;
    analysis
}

/// `split_whitespace().count()`, with a byte-scan fast path for ASCII
/// (ASCII `char::is_whitespace` is exactly space, \t, \n, VT, FF, \r).
fn count_words(text: &str) -> usize {
    if !text.is_ascii() {
        return text.split_whitespace().count();
    }
    let mut count = 0;
    let mut in_word = false;
    for &b in text.as_bytes() {
        if matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
            in_word = false;
        } else if !in_word {
            in_word = true;
            count += 1;
        }
    }
    count
}

fn speaker_stats(turns: &[Turn]) -> Vec<(String, usize, usize)> {
    // Borrowed keys: clone each speaker name once, not once per turn.
    let mut map: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for t in turns {
        let e = map.entry(t.speaker.as_str()).or_default();
        e.0 += 1;
        e.1 += count_words(&t.text);
    }
    let mut stats: Vec<_> = map
        .into_iter()
        .map(|(s, (turns, words))| (s.to_string(), turns, words))
        .collect();
    stats.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
    stats
}

/// Small FxHash-style hasher: std's SipHash is needlessly slow for the
/// short keyword strings hashed here, and this is a local offline tool
/// (no hash-flooding adversary). Std-only, ~10 lines.
#[derive(Default)]
struct FxHasher {
    hash: u64,
}

impl Hasher for FxHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.hash = (self.hash.rotate_left(5) ^ b as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    fn finish(&self) -> u64 {
        self.hash
    }
}

fn top_keywords(turns: &[Turn], limit: usize) -> Vec<(String, usize)> {
    let mut counts: HashMap<String, usize, BuildHasherDefault<FxHasher>> = HashMap::default();
    let mut buf = String::new();
    for t in turns {
        if t.text.is_ascii() {
            // Byte tokenisation (ASCII alphanumeric == `is_alphanumeric`
            // here), tracking case/alpha flags while scanning. A token is
            // only allocated when first inserted, and the stopword check
            // only runs on first sight: anything already counted is by
            // construction not a stopword.
            let bytes = t.text.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                while i < bytes.len() && !bytes[i].is_ascii_alphanumeric() {
                    i += 1;
                }
                let start = i;
                let mut has_upper = false;
                let mut has_alpha = false;
                while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                    has_upper |= bytes[i].is_ascii_uppercase();
                    has_alpha |= bytes[i].is_ascii_alphabetic();
                    i += 1;
                }
                if i - start < 4 {
                    continue;
                }
                let raw = &t.text[start..i];
                let key: &str = if has_upper {
                    buf.clear();
                    buf.push_str(raw);
                    buf.make_ascii_lowercase();
                    &buf
                } else {
                    raw
                };
                match counts.get_mut(key) {
                    Some(n) => *n += 1,
                    None => {
                        if has_alpha && STOPWORDS.binary_search(&key).is_err() {
                            counts.insert(key.to_string(), 1);
                        }
                    }
                }
            }
        } else {
            for raw in t.text.split(|c: char| !c.is_alphanumeric()) {
                let w = raw.to_lowercase();
                if w.len() < 4 {
                    continue;
                }
                match counts.get_mut(&w) {
                    Some(n) => *n += 1,
                    None => {
                        if STOPWORDS.binary_search(&w.as_str()).is_err()
                            && w.chars().any(|c| c.is_alphabetic())
                        {
                            counts.insert(w, 1);
                        }
                    }
                }
            }
        }
    }
    // Total order (count desc, then word asc), so HashMap iteration order
    // cannot affect the result.
    let mut v: Vec<_> = counts.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v.truncate(limit);
    v
}

fn print_report(a: &Analysis) {
    let stats = speaker_stats(&a.turns);
    let total_words: usize = stats.iter().map(|s| s.2).sum();
    // Buffered: one lock + large buffer instead of a locked println! per line.
    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(64 * 1024, stdout.lock());
    writeln!(out, "== Meeting summary ==").unwrap();
    write!(
        out,
        "{} turns, {} speakers, {} words. Main topics: ",
        a.turns.len(),
        stats.len(),
        total_words
    )
    .unwrap();
    for (i, (w, n)) in top_keywords(&a.turns, 6).iter().enumerate() {
        if i > 0 {
            write!(out, ", ").unwrap();
        }
        write!(out, "{w}({n})").unwrap();
    }
    writeln!(out).unwrap();
    if let Some((name, _, words)) = stats.first() {
        let pct = if total_words > 0 { words * 100 / total_words } else { 0 };
        writeln!(out, "Most talkative: {name} ({pct}% of words).").unwrap();
    }

    writeln!(out, "\n== Speakers ==").unwrap();
    for (name, turns, words) in &stats {
        writeln!(out, "- {name}: {turns} turn(s), {words} words").unwrap();
    }

    writeln!(out, "\n== Decisions ({}) ==", a.decisions.len()).unwrap();
    if a.decisions.is_empty() {
        writeln!(out, "- none detected").unwrap();
    }
    for d in &a.decisions {
        writeln!(out, "- {d}").unwrap();
    }

    writeln!(out, "\n== Action items ({}) ==", a.actions.len()).unwrap();
    if a.actions.is_empty() {
        writeln!(out, "- none detected").unwrap();
    }
    for item in &a.actions {
        writeln!(
            out,
            "- [owner: {}] [due: {}] {} (raised by {})",
            item.owner.as_deref().unwrap_or("unassigned"),
            item.due.as_deref().unwrap_or("no date"),
            item.task,
            item.source_speaker
        )
        .unwrap();
    }

    writeln!(out, "\n== Open questions ({}) ==", a.open_questions.len()).unwrap();
    for q in &a.open_questions {
        writeln!(out, "- {q}").unwrap();
    }
    if a.open_questions.is_empty() {
        writeln!(out, "- none").unwrap();
    }
}

const SAMPLE: &str = "\
Asha: Welcome everyone. The launch date is the main topic today, and the budget for the launch.
Ravi: The prototype is ready, but the payment integration is not tested yet.
Asha: We decided to launch the beta on Monday with the current prototype.
Meera: I will finish the payment tests by Friday.
Ravi: Action: Meera to update the launch checklist by tomorrow.
Asha: Ravi will prepare the budget report by 2027-01-10.
Meera: What about the marketing budget for the launch?
Ravi: We agreed to keep the marketing budget unchanged this quarter.
Asha: I will send the summary to the team by tomorrow.
";

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    println!("meeting-agent — transcript analyser (deterministic, no LLM)\n");
    let input = if let Some(path) = args.first() {
        match fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("could not read {path}: {e}");
                std::process::exit(2);
            }
        }
    } else {
        SAMPLE.to_string()
    };
    let analysis = analyse(parse_transcript(&input));
    print_report(&analysis);
    if args.is_empty() {
        println!("\nTip: `cargo run -- transcript.txt` analyses your own 'Speaker: text' file.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_speakers_and_continuations() {
        let turns = parse_transcript("[00:01] Asha: Hello there.\ncontinued line\nRavi: Hi Asha.");
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].speaker, "Asha");
        assert!(turns[0].text.contains("continued line"));
        assert_eq!(turns[1].speaker, "Ravi");
    }

    #[test]
    fn extracts_decisions_actions_owners_and_dates() {
        let a = analyse(parse_transcript(SAMPLE));
        assert_eq!(a.decisions.len(), 2);
        assert!(a.actions.iter().any(|x| x.owner.as_deref() == Some("Meera")
            && x.due.as_deref() == Some("Friday")));
        assert!(a.actions.iter().any(|x| x.owner.as_deref() == Some("Ravi")
            && x.due.as_deref() == Some("2027-01-10")));
        assert_eq!(a.open_questions.len(), 1);
    }

    #[test]
    fn keywords_exclude_stopwords() {
        let turns = parse_transcript("Asha: budget budget budget launch launch the the the");
        let kw = top_keywords(&turns, 2);
        assert_eq!(kw[0], ("budget".to_string(), 3));
        assert_eq!(kw[1].0, "launch");
    }
}
