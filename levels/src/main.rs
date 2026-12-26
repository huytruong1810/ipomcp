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
        ["run", kind, problems, id, horizon, folder, run, attempt] => {
            let ended = work::run(kind, Path::new(problems), id, horizon.parse().unwrap(), Path::new(folder), run, attempt.parse().unwrap());
            std::process::exit(!ended as i32);
        }
        ["sizes", problems, id, horizon] => work::sizes(Path::new(problems), id, horizon.parse().unwrap(), work::TERMS),
        ["sizes", problems, id, horizon, limit] => work::sizes(Path::new(problems), id, horizon.parse().unwrap(), limit.parse().unwrap()),
        _ => {
            eprintln!("usage: levels examples | work PROBLEMS ID HORIZON FOLDER | run KIND PROBLEMS ID HORIZON FOLDER RUN ATTEMPT | sizes PROBLEMS ID HORIZON [TERMS]");
            std::process::exit(2);
        }
    }
}
