//! Deterministic verifier for self-generated samples (correction #3).
//!
//! Only templates whose answer can be computed offline are accepted for
//! training. Anything else is `Unverifiable` and is queued for human review
//! instead of being trained on.

use crate::prompts::{self, normalize};

/// Result of checking a candidate against its deterministic answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// The reply matches the offline-computed answer.
    Correct,
    /// The template is supported but the reply is wrong.
    Incorrect,
    /// The template is not covered by a deterministic checker.
    Unverifiable,
}

/// A verification result plus the expected text when one exists.
#[derive(Debug, Clone)]
pub struct Verification {
    pub verdict: Verdict,
    pub expected: Option<String>,
}

impl Verification {
    fn unverifiable() -> Self {
        Self {
            verdict: Verdict::Unverifiable,
            expected: None,
        }
    }
}

fn answer_from(template: &str, question: &str) -> Option<String> {
    let q = normalize(question);
    let q = q.trim_end_matches(['?', '.', '!']).trim();
    let tokens: Vec<&str> = q.split_whitespace().collect();
    match template {
        "first_letter" => {
            // what is the first letter of <word>
            let pos = tokens.iter().position(|t| *t == "of")?;
            let word = *tokens.get(pos + 1)?;
            let first = word.chars().next()?;
            Some(format!("The first letter of {word} is {first}."))
        }
        "reverse" => {
            // reverse the word: <word>
            let word = tokens.last()?;
            let rev: String = word.chars().rev().collect();
            Some(rev)
        }
        "length" => {
            // how many letters are in <word>
            let pos = tokens.iter().position(|t| *t == "in")?;
            let word = *tokens.get(pos + 1)?;
            Some(format!("{word} has {} letters.", word.chars().count()))
        }
        "parity" => {
            // is <n> even or odd
            let n = tokens.get(1)?.parse::<u32>().ok()?;
            Some(format!(
                "{n} is {}.",
                if n % 2 == 0 { "even" } else { "odd" }
            ))
        }
        "compare" => {
            // which is bigger, <a> or <b>
            let a = tokens.get(3)?.parse::<u32>().ok()?;
            let b = tokens.get(5)?.parse::<u32>().ok()?;
            let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
            Some(format!("{hi} is bigger than {lo}."))
        }
        _ => None,
    }
}

/// Compute the expected reply for a supported question, or `None`.
pub fn expected_reply(question: &str) -> Option<String> {
    if let Some(ans) = prompts::solve(question) {
        return Some(ans);
    }
    let q = normalize(question);
    let q = q.trim_end_matches('?').trim();
    if q.starts_with("what is the first letter of ") {
        return answer_from("first_letter", question);
    }
    if q.starts_with("reverse the word") {
        return answer_from("reverse", question);
    }
    if q.starts_with("how many letters are in ") {
        return answer_from("length", question);
    }
    if q.starts_with("is ") && q.ends_with(" even or odd") {
        return answer_from("parity", question);
    }
    if q.starts_with("which is bigger") {
        return answer_from("compare", question);
    }
    if q.starts_with("repeat this:") {
        let raw = question.trim();
        let value = raw.split_once(':')?.1.trim();
        return Some(value.to_string());
    }
    None
}

/// Verify the first reply line against the deterministic answer.
pub fn verify(question: &str, reply: &str) -> Verification {
    match expected_reply(question) {
        None => Verification::unverifiable(),
        Some(expected) => {
            let got = normalize(reply.lines().next().unwrap_or(reply));
            let want = normalize(&expected);
            let verdict = if got == want {
                Verdict::Correct
            } else {
                Verdict::Incorrect
            };
            Verification {
                verdict,
                expected: Some(expected),
            }
        }
    }
}

/// Verify a full `User: ...\nAI: ...` block.
pub fn verify_block(text: &str) -> Verification {
    let Some(question) = prompts::extract_question(text) else {
        return Verification::unverifiable();
    };
    let Some((_, after_ai)) = text.split_once("AI:") else {
        return Verification::unverifiable();
    };
    verify(question, after_ai.trim())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_correct_arithmetic() {
        let v = verify("What is 17 plus 25?", "17 plus 25 is 42.");
        assert_eq!(v.verdict, Verdict::Correct);
        assert_eq!(v.expected.as_deref(), Some("17 plus 25 is 42."));
    }

    #[test]
    fn flags_wrong_arithmetic() {
        let v = verify("What is 17 plus 25?", "17 plus 25 is 41.");
        assert_eq!(v.verdict, Verdict::Incorrect);
    }

    #[test]
    fn empathy_is_unverifiable() {
        assert_eq!(
            verify("I feel sad today.", "I'm sorry you feel sad.").verdict,
            Verdict::Unverifiable
        );
    }

    #[test]
    fn verifies_other_deterministic_templates() {
        assert_eq!(
            verify("What is the first letter of river?", "The first letter of river is r.")
                .verdict,
            Verdict::Correct
        );
        assert_eq!(
            verify("Reverse the word: river", "revir").verdict,
            Verdict::Correct
        );
        assert_eq!(
            verify("How many letters are in river?", "river has 5 letters.").verdict,
            Verdict::Correct
        );
        assert_eq!(verify("Is 12 even or odd?", "12 is even.").verdict, Verdict::Correct);
        assert_eq!(
            verify("Which is bigger, 9 or 3?", "9 is bigger than 3.").verdict,
            Verdict::Correct
        );
        assert_eq!(
            verify("Repeat this: apple tree river", "apple tree river").verdict,
            Verdict::Correct
        );
    }

    #[test]
    fn block_verification_uses_first_reply_line() {
        let v = verify_block("User: What is 6 times 7?\nAI: 6 times 7 is 42.\nmore text");
        assert_eq!(v.verdict, Verdict::Correct);
    }
}
