pub fn parse_tau_mode(s: &str) -> arrowspace::search::taumode::TauMode {
    use arrowspace::search::taumode::TauMode;
    match s.to_lowercase().as_str() {
        "median" => TauMode::Median,
        "mean" => TauMode::Mean,
        x if x.starts_with("fixed:") => {
            let v: f64 = x["fixed:".len()..].parse().unwrap_or(0.1);
            TauMode::Fixed(v)
        }
        x if x.starts_with("pct:") => {
            let p: f64 = x["pct:".len()..].parse().unwrap_or(0.5);
            TauMode::Percentile(p)
        }
        _ => TauMode::Median,
    }
}
