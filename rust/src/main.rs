use std::io::{self, BufWriter, Write};

use ipomcp::num::{float_hex, fsum, pow, py_sum};
use ipomcp::rng::PyRandom;

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(command @ ("decide" | "reference")) = args.first().map(String::as_str) {
        if let Err(error) = ipomcp::run::main_command(command, &args[1..]) {
            eprintln!("{error}");
            std::process::exit(1);
        }
        return Ok(());
    }
    if args.first().map(String::as_str) == Some("episode") {
        if let Err(error) = ipomcp::episode::main(&args[1..]) {
            eprintln!("{error}");
            std::process::exit(1);
        }
        return Ok(());
    }
    if args.first().map(String::as_str) == Some("one-search") {
        if let Err(error) = ipomcp::planner::one_search::main(&args[1..]) {
            eprintln!("{error}");
            std::process::exit(1);
        }
        return Ok(());
    }
    if args.first().map(String::as_str) == Some("depth") {
        if let Err(error) = ipomcp::planner::depth::main(&args[1..]) {
            eprintln!("{error}");
            std::process::exit(1);
        }
        return Ok(());
    }
    if args.first().map(String::as_str) == Some("search") {
        if let Err(error) = ipomcp::planner::bb::main(&args[1..]) {
            eprintln!("{error}");
            std::process::exit(1);
        }
        return Ok(());
    }
    if args.first().map(String::as_str) == Some("batch") {
        if let Err(error) = ipomcp::batch::main(&args[1..]) {
            eprintln!("{error}");
            std::process::exit(1);
        }
        return Ok(());
    }
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let mut out = BufWriter::new(io::stdout().lock());
    match args[..] {
        ["dump", "primitives"] => dump_primitives(&mut out)?,
        ["dump", "domain", name] => ipomcp::dump::domain(&mut out, name, usize::MAX)?,
        ["dump", "beliefs", name, level, seed, steps] => {
            ipomcp::dump::beliefs(&mut out, name, level.parse().unwrap(), seed.parse().unwrap(), steps.parse().unwrap())?
        }
        ["dump", "domain", name, limit] => ipomcp::dump::domain(&mut out, name, limit.parse().unwrap())?,
        _ => {
            eprintln!("usage: ipomcp dump primitives");
            std::process::exit(2);
        }
    }
    out.flush()
}

/// The text of port/golden/primitives.py.
fn dump_primitives(out: &mut impl Write) -> io::Result<()> {
    let zeros = "0".repeat(64);
    let effs = "f".repeat(64);
    let texts = ["", "a", "episode/3/world", "reachable/script/17", &zeros, &effs, "é"];
    let numbers = [0, 1, 12345, 1 << 31, 1 << 32, (1 << 40) + 7, -5];
    let streams = texts.iter().map(|s| (format!("\"{s}\""), PyRandom::from_text(s)));
    let streams = streams.chain(numbers.iter().map(|&n| (n.to_string(), PyRandom::from_int(n))));
    for (name, mut rng) in streams {
        writeln!(out, "seed {name}")?;
        writeln!(out, "random {}", join((0..5).map(|_| float_hex(rng.random()))))?;
        writeln!(out, "bits {}", join((1..33).map(|k| rng.getrandbits(k))))?;
        writeln!(out, "choice {}", join((1..80).map(|n| rng.choice(n))))?;
        for n in [1, 2, 3, 5, 40] {
            let weights: Vec<f64> = (0..n).map(|_| rng.random()).collect();
            writeln!(out, "choices {n} {}", join(rng.choices(&weights, 12)))?;
            writeln!(out, "uniform {n} {}", join(rng.choices_uniform(n, 12)))?;
            let cumulative: Vec<f64> = (0..n).map(|k| (k + 1) as f64 / n as f64).collect();
            writeln!(out, "cumulative {n} {}", join(rng.choices_cumulative(&cumulative, 12)))?;
        }
        for _ in 0..700 {
            rng.random();
        }
        writeln!(out, "later {}", float_hex(rng.random()))?;
    }
    for case in 0..20000 {
        let mut rng = PyRandom::from_text(&format!("sum/{case}"));
        let n = rng.choice(40);
        let values: Vec<f64> = (0..n).map(|_| number(&mut rng)).collect();
        writeln!(out, "sum {case} {n} {} {}", float_hex(py_sum(&values)), float_hex(fsum(values.iter().copied())))?;
    }
    for case in 0..20000 {
        let mut rng = PyRandom::from_text(&format!("math/{case}"));
        let (x, y, n) = (rng.random(), rng.random(), rng.choice(100000) as f64);
        writeln!(
            out,
            "math {case} {} {} {} {} {} {} {:?} {}",
            float_hex(pow(0.95, n % 60.0)),
            float_hex(pow(n, y)),
            float_hex(pow(n, 0.5)),
            float_hex((20.0 * x - 10.0).exp()),
            float_hex((x + 1e-9).ln()),
            float_hex(n.sqrt()),
            (n * x / 7.0 * 2.0).round_ties_even() / 2.0,
            (n / 2.0).round_ties_even()
        )?;
    }
    Ok(())
}

fn number(rng: &mut PyRandom) -> f64 {
    let (kind, x) = (rng.choice(6), rng.random());
    match kind {
        0 => x,
        1 => x * 1e-17,
        2 => -x,
        3 => x * pow(2.0, rng.choice(1200) as f64 - 600.0),
        4 => 0.0,
        _ => 1.0 / (1.0 + rng.choice(50) as f64),
    }
}

fn join<T: ToString>(items: impl IntoIterator<Item = T>) -> String {
    items.into_iter().map(|item| item.to_string()).collect::<Vec<_>>().join(" ")
}
