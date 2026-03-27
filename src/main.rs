#![recursion_limit = "256"]

mod mnist;
mod nn;
mod train;

use clap::{Parser, Subcommand};
use image::imageops;
use image::imageops::FilterType;
use std::fmt;
use std::time::Instant;
use train::DeviceKind;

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
        #[arg(long, default_value = "model")]
        save: String,
        #[arg(long, default_value = "cuda")]
        device: String,
    },
    Infer {
        #[arg(long, default_value = "model")]
        model: String,
        #[arg(long)]
        image: String,
        #[arg(long, default_value = "cuda")]
        device: String,
    },
    Eval {
        #[arg(long, default_value = "model")]
        model: String,
        #[arg(long, default_value = "data/t10k-images-idx3-ubyte")]
        images: String,
        #[arg(long, default_value = "data/t10k-labels-idx1-ubyte")]
        labels: String,
        #[arg(long, default_value = "cuda")]
        device: String,
    },
    Bench {
        #[arg(long, default_value = "model")]
        model: String,
        #[arg(long, default_value_t = 10000)]
        samples: usize,
        #[arg(long, default_value = "cuda")]
        device: String,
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

fn parse_device(device: &str) -> anyhow::Result<DeviceKind> {
    match device {
        "cuda" => Ok(DeviceKind::Cuda),
        "cpu" => Ok(DeviceKind::Cpu),
        other => anyhow::bail!("unsupported device '{other}', use 'cuda' or 'cpu'"),
    }
}

impl fmt::Display for DeviceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeviceKind::Cuda => write!(f, "cuda"),
            DeviceKind::Cpu => write!(f, "cpu"),
        }
    }
}

fn main() -> anyhow::Result<()> {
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
            device,
        } => {
            let device = parse_device(&device)?;
            println!("Loading MNIST...");
            let train_data = mnist::load(&images, &labels);
            let val_data = mnist::load(&val_images, &val_labels);
            println!(
                "Train: {} | Val: {}",
                train_data.images.len(),
                val_data.images.len()
            );
            println!("Device: {device}");
            if matches!(device, DeviceKind::Cuda) {
                println!("CUDA warmup: the first batch can pause while kernels compile.");
            }

            let start = Instant::now();
            train::train(&train_data, &val_data, epochs, batch, lr, &save, device)?;
            println!("Total training time: {:.2}s", start.elapsed().as_secs_f32());
            println!("Model saved to {save}");
        }

        Cmd::Infer {
            model,
            image,
            device,
        } => {
            let device = parse_device(&device)?;
            let pixels = load_custom_image(&image);
            let out = train::infer(&model, &pixels, device)?;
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
            device,
        } => {
            let device = parse_device(&device)?;
            let dataset = mnist::load(&images, &labels);
            let start = Instant::now();
            let acc = train::evaluate(&model, &dataset, device)?;
            println!(
                "Accuracy: {:.2}% on {} samples in {:.1}ms",
                acc * 100.0,
                dataset.images.len(),
                start.elapsed().as_millis()
            );
        }

        Cmd::Bench {
            model,
            samples,
            device,
        } => {
            let device = parse_device(&device)?;
            let elapsed = train::bench(&model, samples, device)?;
            println!(
                "{samples} inferences in {:.2}ms → {:.0} samples/sec",
                elapsed * 1000.0,
                samples as f64 / elapsed
            );
        }
    }

    Ok(())
}
