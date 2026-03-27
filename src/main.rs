mod mnist;
mod nn;
mod train;

use clap::{Parser, Subcommand};
use image::imageops;
use image::imageops::FilterType;
use nn::Network;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "fastlm", about = "Fast LM training in Rust")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    Train {
        #[arg(long, default_value = "data/train-images-idx3-ubyte")]
        images: String,
        #[arg(long, default_value = "data/train-labels-idx1-ubyte")]
        labels: String,
        #[arg(long, default_value = "data/t10k-images-idx3-ubyte")]
        val_images: String,
        #[arg(long, default_value = "data/t10k-labels-idx1-ubyte")]
        val_labels: String,
        #[arg(long, default_value_t = 15)]
        epochs: usize,
        #[arg(long, default_value_t = 256)]
        batch: usize,
        #[arg(long, default_value_t = 0.001)]
        lr: f32,
        #[arg(long, default_value = "model.json")]
        save: String,
    },
    Infer {
        #[arg(long, default_value = "model.json")]
        model: String,
        #[arg(long)]
        image: String,
    },
    Eval {
        #[arg(long, default_value = "model.json")]
        model: String,
        #[arg(long, default_value = "data/t10k-images-idx3-ubyte")]
        images: String,
        #[arg(long, default_value = "data/t10k-labels-idx1-ubyte")]
        labels: String,
    },
    Bench {
        #[arg(long, default_value = "model.json")]
        model: String,
        #[arg(long, default_value_t = 10000)]
        samples: usize,
    },
}

fn load_custom_image(path: &str) -> Vec<f32> {
    let img = image::open(path).expect("Cannot open image").to_luma8();
    let resized = imageops::resize(&img, 28, 28, FilterType::Lanczos3);
    resized
        .pixels()
        .map(|p| {
            let v = p[0] as f32 / 255.0;
            if img.width() > 28 || img.height() > 28 {
                1.0 - v
            } else {
                v
            }
        })
        .collect()
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Cmd::Train {
            images,
            labels,
            val_images,
            val_labels,
            epochs,
            batch,
            lr,
            save,
        } => {
            println!("Loading MNIST...");
            let train_data = mnist::load(&images, &labels);
            let val_data = mnist::load(&val_images, &val_labels);
            println!(
                "Train: {} | Val: {}",
                train_data.images.len(),
                val_data.images.len()
            );

            let mut net = Network::new(&[784, 512, 256, 128, 10]);

            let start = Instant::now();
            train::train(&mut net, &train_data, &val_data, epochs, batch, lr);
            println!("Total training time: {:.2}s", start.elapsed().as_secs_f32());

            net.save(&save).expect("Failed to save model");
            println!("Model saved to {save}");
        }

        Cmd::Infer { model, image } => {
            let net = Network::load(&model).expect("Failed to load model");
            let pixels = load_custom_image(&image);
            let out = net.forward(&pixels);
            let pred = out
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap();
            println!("Prediction: {pred}");
            println!("Confidence: {:.2}%", out[pred] * 100.0);
            println!();
            println!("All probabilities:");
            for (i, p) in out.iter().enumerate() {
                let bar: String = "#".repeat((p * 40.0) as usize);
                println!("  {i}: {bar} {:.2}%", p * 100.0);
            }
        }

        Cmd::Eval {
            model,
            images,
            labels,
        } => {
            let net = Network::load(&model).expect("Failed to load model");
            let dataset = mnist::load(&images, &labels);
            let start = Instant::now();
            let acc = train::evaluate(&net, &dataset);
            println!(
                "Accuracy: {:.2}% on {} samples in {:.1}ms",
                acc * 100.0,
                dataset.images.len(),
                start.elapsed().as_millis()
            );
        }

        Cmd::Bench { model, samples } => {
            let net = Network::load(&model).expect("Failed to load model");
            let input: Vec<f32> = (0..samples * 784)
                .map(|_| rand::random::<f32>())
                .collect();
            let start = Instant::now();
            let _ = net.forward(&input);
            let elapsed = start.elapsed();
            println!(
                "{samples} inferences in {:.2}ms → {:.0} samples/sec",
                elapsed.as_secs_f64() * 1000.0,
                samples as f64 / elapsed.as_secs_f64()
            );
        }
    }
}