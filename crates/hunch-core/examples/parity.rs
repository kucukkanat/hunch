use hunch_core::convert::*;
use hunch_core::*;
fn main() {
    let dir = std::env::args().nth(1).unwrap();
    let pooling = std::env::args().nth(2).unwrap();
    let quant: Quant = std::env::args()
        .nth(3)
        .unwrap_or("f32".into())
        .parse()
        .unwrap();
    let st = std::fs::read(format!("{dir}/model.safetensors")).unwrap();
    let cfg = std::fs::read_to_string(format!("{dir}/config.json")).unwrap();
    let vocab = std::fs::read_to_string(format!("{dir}/vocab.txt")).unwrap();
    let b = convert_hf_bert(
        &HfSource {
            safetensors: &st,
            config_json: &cfg,
            vocab: &vocab,
            pooling: &pooling,
            lowercase: true,
        },
        &ConvertOptions {
            name: "t".into(),
            tier: "t".into(),
            source: dir.clone(),
            source_license: "mit".into(),
            max_len: 512,
            zero_shot: Default::default(),
        },
    )
    .unwrap();
    let bytes = b.to_bytes(quant).unwrap();
    eprintln!("bundle {} bytes", bytes.len());
    let t = std::time::Instant::now();
    let m = Model::from_bytes(&bytes).unwrap();
    eprintln!("load {:?}", t.elapsed());
    let texts = vec![
        "Hello world, this is a test.".to_string(),
        "My card was declined at checkout!".to_string(),
    ];
    let t = std::time::Instant::now();
    let e = m.embed_texts(&texts);
    eprintln!("embed {:?}", t.elapsed());
    for v in e {
        println!("{:?}", &v[..6]);
    }
}
