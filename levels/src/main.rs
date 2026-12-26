use std::path::Path;

use levels::{examples, work};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args[..] {
        ["examples"] => {
            let report = examples::all();
            report.wrong.iter().for_each(|w| println!("WRONG {w}"));
            println!("{} tests, {} wrong", report.done, report.wrong.len());
            std::process::exit(!report.wrong.is_empty() as i32);
        }
        #[cfg(feature = "faults")]
        ["faults"] => std::process::exit((examples::faults() > 0) as i32),
        ["work", problems, id, horizon, folder] => work::work(Path::new(problems), id, horizon.parse().unwrap(), Path::new(folder), work::TERMS),
        ["work", problems, id, horizon, folder, terms] => work::work(Path::new(problems), id, horizon.parse().unwrap(), Path::new(folder), terms.parse().unwrap()),
        // how a stop is reported, tried with small limits on a made problem
        ["try-stop", problems, id, horizon, folder, memory, terms] => {
            let ended = work::run("made", Path::new(problems), id, horizon.parse().unwrap(), Path::new(folder), "try-stop", 1, (memory.parse().unwrap(), terms.parse().unwrap()));
            std::process::exit(!ended as i32);
        }
        ["run", kind, problems, id, horizon, folder, run, attempt] => {
            let ended = work::run(kind, Path::new(problems), id, horizon.parse().unwrap(), Path::new(folder), run, attempt.parse().unwrap(), (work::MEMORY, work::TERMS));
            std::process::exit(!ended as i32);
        }
        ["sizes", problems, id, horizon] => work::sizes(Path::new(problems), id, horizon.parse().unwrap(), work::TERMS),
        ["sizes", problems, id, horizon, limit] => work::sizes(Path::new(problems), id, horizon.parse().unwrap(), limit.parse().unwrap()),
        ["against-old", problems, id, horizon] => {
            let (worst, n, left) = levels::old::compare(&levels::block::problem(&work::find(Path::new(problems), id)), horizon.parse().unwrap());
            println!("{id} H {horizon} | {n} values, largest difference {worst:.1e} | {left} beliefs left out");
            std::process::exit((worst > 1e-9) as i32);
        }
        ["digits", problems, id, horizon, most] => {
            let (worst, n) = work::digits(Path::new(problems), id, horizon.parse().unwrap(), most.parse().unwrap());
            println!("{id} H {horizon} | {n} models, doubles against whole numbers off by at most {worst:.1e}");
        }
        _ => {
            eprintln!("usage: levels examples | work PROBLEMS ID HORIZON FOLDER | run KIND PROBLEMS ID HORIZON FOLDER RUN ATTEMPT | sizes PROBLEMS ID HORIZON [TERMS] | against-old PROBLEMS ID HORIZON | digits PROBLEMS ID HORIZON MODELS");
            std::process::exit(2);
        }
    }
}
