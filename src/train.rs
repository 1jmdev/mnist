use crate::mnist::Dataset;
use crate::nn::Network;
use indicatif::{ProgressBar, ProgressStyle};
use std::time::Instant;
use rand::seq::SliceRandom;

pub fn train(
    net: &mut Network,
    dataset: &Dataset,
    val: &Dataset,
    epochs: usize,
    batch_size: usize,
    lr: f32,
) {
    let n = dataset.images.len();
    let input_dim = dataset.images[0].len();
    let mut step = 0u32;

    let style = ProgressStyle::with_template(
        "{spinner:.green} [{elapsed}] {bar:40.cyan/blue} {pos}/{len} {msg}",
    )
    .unwrap();

    for epoch in 0..epochs {
        let start = Instant::now();
        let mut indices: Vec<usize> = (0..n).collect();
        let mut rng = rand::rng();
        indices.shuffle(&mut rng);

        let bar = ProgressBar::new((n / batch_size) as u64);
        bar.set_style(style.clone());

        let mut epoch_loss = 0.0f32;
        let mut batches = 0usize;

        for chunk in indices.chunks(batch_size) {
            let b = chunk.len();
            let mut x = vec![0.0f32; b * input_dim];
            let labels: Vec<usize> = chunk.iter().map(|&i| dataset.labels[i]).collect();

            for (bi, &idx) in chunk.iter().enumerate() {
                x[bi * input_dim..(bi + 1) * input_dim]
                    .copy_from_slice(&dataset.images[idx]);
            }

            step += 1;
            let mut activations = Vec::new();
            let mut masks = Vec::new();
            net.forward_train(&x, b, &mut activations, &mut masks);
            let loss = net.backward(&activations, &masks, &labels, b);
            epoch_loss += loss;
            batches += 1;

            for layer in net.layers.iter_mut() {
                layer.adam_update(lr, step as f32, b);
            }

            bar.inc(1);
            bar.set_message(format!("loss {:.4}", loss));
        }

        bar.finish_and_clear();

        let acc = evaluate(net, val);
        let elapsed = start.elapsed().as_millis();
        println!(
            "epoch {:>3}/{} | loss {:.4} | val acc {:.2}% | {:.0}ms",
            epoch + 1,
            epochs,
            epoch_loss / batches as f32,
            acc * 100.0,
            elapsed
        );
    }
}

pub fn evaluate(net: &Network, dataset: &Dataset) -> f32 {
    let n = dataset.images.len();
    let input_dim = dataset.images[0].len();
    let batch_size = 512;
    let mut correct = 0usize;

    for chunk_idx in (0..n).step_by(batch_size) {
        let end = (chunk_idx + batch_size).min(n);
        let b = end - chunk_idx;
        let mut x = vec![0.0f32; b * input_dim];
        for (bi, idx) in (chunk_idx..end).enumerate() {
            x[bi * input_dim..(bi + 1) * input_dim]
                .copy_from_slice(&dataset.images[idx]);
        }
        let out = net.forward(&x);
        let classes = out.len() / b;
        for bi in 0..b {
            let pred = out[bi * classes..(bi + 1) * classes]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap();
            if pred == dataset.labels[chunk_idx + bi] {
                correct += 1;
            }
        }
    }
    correct as f32 / n as f32
}
