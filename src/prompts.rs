//! Deterministic arithmetic prompt templates (correction #4) and the solver
//! used by the evolve verifier (correction #3).
//!
//! Prompts and answers use exactly the same phrasing as
//! `data_feeds/gen_data.py`, so a generated problem can be solved offline and
//! compared to the model's reply without any LLM judge.

use crate::rng::Rng;

/// The four arithmetic families used for self-generated training data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArithKind {
    /// `a + b`
    Add,
    /// `a - b` with `a >= b`
    Sub,
    /// `a * b`
    Mul,
    /// `a / b` with an exact quotient
    Div,
}

impl ArithKind {
    /// All families, for round-robin generation.
    pub const ALL: [ArithKind; 4] = [
        ArithKind::Add,
        ArithKind::Sub,
        ArithKind::Mul,
        ArithKind::Div,
    ];
}

/// One arithmetic problem with its canonical user question and answer line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Problem {
    pub kind: ArithKind,
    pub a: u32,
    pub b: u32,
    /// Question text without the `User:` prefix, e.g. `What is 17 plus 25?`.
    pub question: String,
    /// Exact reply, e.g. `17 plus 25 is 42.`.
    pub answer: String,
}

impl Problem {
    /// The whole training block: `User: ...\nAI: ...`.
    pub fn sample_text(&self) -> String {
        format!("User: {}\nAI: {}", self.question, self.answer)
    }

    /// The prompt fed to the model, ending at the assistant marker.
    pub fn prompt(&self) -> String {
        format!("User: {}\nAI:", self.question)
    }
}

/// Build the canonical wording for a specific problem.
pub fn make(kind: ArithKind, a: u32, b: u32) -> Problem {
    let (question, answer) = match kind {
        ArithKind::Add => (
            format!("What is {a} plus {b}?"),
            format!("{a} plus {b} is {}.", a + b),
        ),
        ArithKind::Sub => {
            let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
            (
                format!("What is {hi} minus {lo}?"),
                format!("{hi} minus {lo} is {}.", hi - lo),
            )
        }
        ArithKind::Mul => (
            format!("What is {a} times {b}?"),
            format!("{a} times {b} is {}.", a * b),
        ),
        ArithKind::Div => {
            let b = b.max(1);
            let dividend = a * b;
            (
                format!("What is {dividend} divided by {b}?"),
                format!("{dividend} divided by {b} is {a}."),
            )
        }
    };
    Problem {
        kind,
        a,
        b,
        question,
        answer,
    }
}

/// Draw a random problem of `kind` using the training RNG.
pub fn generate(rng: &mut Rng, kind: ArithKind) -> Problem {
    match kind {
        ArithKind::Add => {
            let a = rng.gen_range(100) as u32;
            let b = rng.gen_range(100) as u32;
            make(kind, a, b)
        }
        ArithKind::Sub => {
            let x = rng.gen_range(100) as u32;
            let y = rng.gen_range(100) as u32;
            make(kind, x, y)
        }
        ArithKind::Mul => {
            let a = 1 + rng.gen_range(12) as u32;
            let b = 1 + rng.gen_range(12) as u32;
            make(kind, a, b)
        }
        ArithKind::Div => {
            let b = 1 + rng.gen_range(12) as u32;
            let q = 1 + rng.gen_range(12) as u32;
            make(kind, q, b)
        }
    }
}

/// Draw from a uniformly chosen arithmetic family.
pub fn generate_any(rng: &mut Rng) -> Problem {
    let kind = ArithKind::ALL[rng.gen_range(ArithKind::ALL.len())];
    generate(rng, kind)
}

/// Collapse whitespace and lowercase: the key used for dedupe/splitting
/// (correction #5) and for comparing replies.
pub fn normalize(text: &str) -> String {
    let mut out = String::new();
    let mut pending_space = false;
    for ch in text.trim().chars() {
        if ch.is_whitespace() {
            pending_space = true;
            continue;
        }
        if pending_space && !out.is_empty() {
            out.push(' ');
        }
        pending_space = false;
        for lower in ch.to_lowercase() {
            out.push(lower);
        }
    }
    out
}

/// Extract the user question from a training block or a bare question.
pub fn extract_question(text: &str) -> Option<&str> {
    let after_user = match text.find("User:") {
        Some(i) => &text[i + 5..],
        None => text,
    };
    let question = after_user.split("\nAI:").next().unwrap_or(after_user);
    let question = question.trim().trim_end_matches("AI:").trim();
    if question.is_empty() {
        None
    } else {
        Some(question)
    }
}

/// Solve a supported arithmetic question deterministically.
///
/// Returns the exact canonical answer line, or `None` when the question is not
/// one of the four supported arithmetic templates.
pub fn solve(question: &str) -> Option<String> {
    let q = normalize(question);
    let q = q.trim_end_matches('?').trim();
    let tokens: Vec<&str> = q.split_whitespace().collect();
    // Accepted shapes: "what is A plus B", "A plus B", etc.
    let body = if tokens.first() == Some(&"what") && tokens.get(1) == Some(&"is") {
        &tokens[2..]
    } else {
        &tokens[..]
    };
    if body.len() < 3 {
        return None;
    }
    let pair_around = |pos: usize, rhs_off: usize| -> Option<(u32, u32)> {
        let a = body.get(pos.checked_sub(1)?)?.parse::<u32>().ok()?;
        let b = body.get(pos + rhs_off)?.parse::<u32>().ok()?;
        Some((a, b))
    };
    if let Some(pos) = body.iter().position(|t| *t == "plus") {
        let (a, b) = pair_around(pos, 1)?;
        return Some(make(ArithKind::Add, a, b).answer);
    }
    if let Some(pos) = body.iter().position(|t| *t == "minus") {
        let (a, b) = pair_around(pos, 1)?;
        return Some(make(ArithKind::Sub, a, b).answer);
    }
    if let Some(pos) = body.iter().position(|t| *t == "times") {
        let (a, b) = pair_around(pos, 1)?;
        return Some(make(ArithKind::Mul, a, b).answer);
    }
    if let Some(pos) = body.iter().position(|t| *t == "divided") {
        if body.get(pos + 1) != Some(&"by") {
            return None;
        }
        let (a, b) = pair_around(pos, 2)?;
        // make() re-multiplies for the display form, so solve the quotient here
        // and keep the exact wording the model was trained on.
        if b == 0 || a % b != 0 {
            return None;
        }
        return Some(format!("{a} divided by {b} is {}.", a / b));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_problems_round_trip_through_solve() {
        let mut rng = Rng::new(99);
        for _ in 0..200 {
            let p = generate_any(&mut rng);
            let solved = solve(&p.question).expect("generated question must be solvable");
            assert_eq!(solved, p.answer, "question {:?}", p.question);
        }
    }

    #[test]
    fn solver_rejects_non_arithmetic() {
        assert!(solve("What is the first letter of river?").is_none());
        assert!(solve("Hello there").is_none());
        assert!(solve("What is 7 divided by 2?").is_none()); // not exact
    }

    #[test]
    fn division_answers_are_exact() {
        assert_eq!(
            solve("What is 144 divided by 12?").expect("solve"),
            "144 divided by 12 is 12."
        );
    }

    #[test]
    fn normalize_collapses_space_and_case() {
        assert_eq!(normalize("  What   IS\n17 plus 25? "), "what is 17 plus 25?");
    }
}
