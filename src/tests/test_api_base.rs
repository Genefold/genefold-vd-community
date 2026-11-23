use crate::api::PipelineClap;

#[test]
fn test_pipeline_from_str_eigen() {
    assert_eq!(
        "Eigen".parse::<PipelineClap>().unwrap(),
        PipelineClap::Eigen
    );
    assert_eq!(
        "eigen".parse::<PipelineClap>().unwrap(),
        PipelineClap::Eigen
    );
}

#[test]
fn test_pipeline_from_str_rejects_removed_pipelines() {
    assert!("energy".parse::<PipelineClap>().is_err());
    assert!("Energy".parse::<PipelineClap>().is_err());
    assert!("default".parse::<PipelineClap>().is_err());
    assert!("Default".parse::<PipelineClap>().is_err());
}

#[test]
fn test_pipeline_from_str_invalid() {
    assert!("invalid".parse::<PipelineClap>().is_err());
    assert!("".parse::<PipelineClap>().is_err());
}

#[test]
fn test_pipeline_display() {
    assert_eq!(PipelineClap::Eigen.to_string(), "eigen");
}

#[test]
fn test_pipeline_roundtrip() {
    let pipeline = PipelineClap::Eigen;
    let parsed = pipeline.to_string().parse::<PipelineClap>().unwrap();
    assert_eq!(pipeline, parsed);
}
