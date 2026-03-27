use crate::mnist::Dataset;
use crate::nn::{Network, INPUT_DIM};
use anyhow::{bail, Result};
use burn::backend::{Autodiff, Cuda, NdArray};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::module::{AutodiffModule, Module};
use burn::optim::{AdamConfig, GradientsParams, Optimizer};
use burn::prelude::{Backend, Int, Tensor, TensorData};
use burn::tensor::ElementConversion;
use burn::record::DefaultRecorder;
use burn::tensor::activation::softmax;
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use rand::seq::SliceRandom;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub enum DeviceKind {
    Cuda,
    Cpu,
}

type CudaBackend = Cuda<f32, i32>;
type CudaAutodiffBackend = Autodiff<CudaBackend>;
type CpuBackend = NdArray<f32>;
type CpuAutodiffBackend = Autodiff<CpuBackend>;

pub fn train(
    dataset: &Dataset,
    val: &Dataset,
    epochs: usize,
    batch_size: usize,
    lr: f32,
    save: &str,
    device: DeviceKind,
) -> Result<()> {
    match device {
        DeviceKind::Cuda => train_impl::<CudaAutodiffBackend>(
            dataset,
            val,
            epochs,
            batch_size,
            lr,
            save,
            &Default::default(),
        ),
        DeviceKind::Cpu => train_impl::<CpuAutodiffBackend>(
            dataset,
            val,
            epochs,
            batch_size,
            lr,
            save,
            &Default::default(),
        ),
    }
}

pub fn evaluate(model_path: &str, dataset: &Dataset, device: DeviceKind) -> Result<f32> {
    match device {
        DeviceKind::Cuda => evaluate_impl::<CudaBackend>(model_path, dataset, &Default::default()),
        DeviceKind::Cpu => evaluate_impl::<CpuBackend>(model_path, dataset, &Default::default()),
    }
}

pub fn infer(model_path: &str, pixels: &[f32], device: DeviceKind) -> Result<Vec<f32>> {
    if pixels.len() != INPUT_DIM {
        bail!("expected {INPUT_DIM} pixels, got {}", pixels.len());
    }

    match device {
        DeviceKind::Cuda => infer_impl::<CudaBackend>(model_path, pixels, &Default::default()),
        DeviceKind::Cpu => infer_impl::<CpuBackend>(model_path, pixels, &Default::default()),
    }
}

pub fn bench(model_path: &str, samples: usize, device: DeviceKind) -> Result<f64> {
    match device {
        DeviceKind::Cuda => bench_impl::<CudaBackend>(model_path, samples, &Default::default()),
        DeviceKind::Cpu => bench_impl::<CpuBackend>(model_path, samples, &Default::default()),
    }
}

fn train_impl<B: burn::tensor::backend::AutodiffBackend>(
    dataset: &Dataset,
    val: &Dataset,
    epochs: usize,
    batch_size: usize,
    lr: f32,
    save: &str,
    device: &B::Device,
) -> Result<()> {
    let n = dataset.images.len();
    let train_data = dataset_to_device::<B>(dataset, device);
    let val_data = dataset_to_device::<B::InnerBackend>(val, device);
    let mut model = Network::<B>::new(device);
    let mut optim = AdamConfig::new().init();

    let style = ProgressStyle::with_template(
        "{spinner:.green} [{elapsed}] {bar:40.cyan/blue} {pos}/{len} {msg}",
    )
    .unwrap();

    let warmup_start = Instant::now();
    let warmup_size = n.min(batch_size.max(32));
    let warmup_indices: Vec<i32> = (0..warmup_size as i32).collect();
    let warmup_idx = Tensor::<B, 1, Int>::from_data(TensorData::new(warmup_indices, [warmup_size]), device);
    let warmup_images = train_data.images.clone().select(0, warmup_idx.clone());
    let warmup_labels = train_data.labels.clone().select(0, warmup_idx);
    let warmup_loss = CrossEntropyLossConfig::new()
        .init(device)
        .forward(model.forward(warmup_images), warmup_labels);
    let warmup_grads = warmup_loss.backward();
    let warmup_grads = GradientsParams::from_grads(warmup_grads, &model);
    model = optim.step(lr as f64, model, warmup_grads);
    println!(
        "Warmup complete in {:.2}s",
        warmup_start.elapsed().as_secs_f32()
    );

    for epoch in 0..epochs {
        let start = Instant::now();
        let mut indices: Vec<usize> = (0..n).collect();
        let mut rng = rand::rng();
        indices.shuffle(&mut rng);

        let bar = ProgressBar::new(indices.chunks(batch_size).len() as u64);
        bar.set_draw_target(ProgressDrawTarget::stderr_with_hz(20));
        bar.set_style(style.clone());
        bar.enable_steady_tick(Duration::from_millis(120));
        bar.set_message("preparing first batch");

        let mut epoch_loss = 0.0f32;
        let mut batches = 0usize;

        for chunk in indices.chunks(batch_size) {
            if batches == 0 {
                bar.set_message("running first batch");
            }

            let batch_indices: Vec<i32> = chunk.iter().map(|&idx| idx as i32).collect();
            let batch_idx = Tensor::<B, 1, Int>::from_data(
                TensorData::new(batch_indices, [chunk.len()]),
                device,
            );
            let images = train_data.images.clone().select(0, batch_idx.clone());
            let labels = train_data.labels.clone().select(0, batch_idx);
            let logits = model.forward(images);
            let loss = CrossEntropyLossConfig::new()
                .init(device)
                .forward(logits, labels.clone());
            let loss_value = loss.clone().into_scalar().elem::<f32>();
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);

            model = optim.step(lr as f64, model, grads);
            epoch_loss += loss_value;
            batches += 1;

            bar.inc(1);
            bar.set_message(format!("loss {:.4}", loss_value));
        }

        bar.finish_and_clear();
        println!("epoch {:>3}/{} | running validation...", epoch + 1, epochs);

        let acc = evaluate_model::<B::InnerBackend>(&model.valid(), &val_data);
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

    model
        .valid()
        .save_file(save, &DefaultRecorder::new())
        .map_err(anyhow::Error::from)?;
    Ok(())
}

fn evaluate_impl<B: Backend>(model_path: &str, dataset: &Dataset, device: &B::Device) -> Result<f32> {
    let model = load_model::<B>(model_path, device)?;
    let dataset = dataset_to_device::<B>(dataset, device);
    Ok(evaluate_model::<B>(&model, &dataset))
}

fn infer_impl<B: Backend>(model_path: &str, pixels: &[f32], device: &B::Device) -> Result<Vec<f32>> {
    let model = load_model::<B>(model_path, device)?;
    let input = Tensor::<B, 2>::from_data(TensorData::new(pixels.to_vec(), [1, INPUT_DIM]), device);
    let probs = softmax(model.forward(input), 1);
    Ok(probs.into_data().to_vec::<f32>().unwrap())
}

fn bench_impl<B: Backend>(model_path: &str, samples: usize, device: &B::Device) -> Result<f64> {
    let model = load_model::<B>(model_path, device)?;
    let input: Vec<f32> = (0..samples * INPUT_DIM).map(|_| rand::random::<f32>()).collect();
    let tensor = Tensor::<B, 2>::from_data(TensorData::new(input, [samples, INPUT_DIM]), device);
    let start = Instant::now();
    let output = model.forward(tensor).argmax(1);
    let _ = output.into_data();
    Ok(start.elapsed().as_secs_f64())
}

fn evaluate_model<B: Backend>(model: &Network<B>, dataset: &DeviceDataset<B>) -> f32 {
    let n = dataset.len;
    let batch_size = 512;
    let mut correct = 0usize;

    for start in (0..n).step_by(batch_size) {
        let end = (start + batch_size).min(n);
        let images = dataset.images.clone().slice([start..end]);
        let labels = dataset.labels.clone().slice([start..end]);
        let preds = model.forward(images).argmax(1);
        let pred_values = preds.into_data().to_vec::<i32>().unwrap();
        let label_values = labels.into_data().to_vec::<i32>().unwrap();

        correct += pred_values
            .iter()
            .zip(label_values.iter())
            .filter(|(pred, label)| pred == label)
            .count();
    }

    correct as f32 / n as f32
}

fn load_model<B: Backend>(model_path: &str, device: &B::Device) -> Result<Network<B>> {
    Network::<B>::new(device)
        .load_file(
            model_path,
            &DefaultRecorder::new(),
            device,
        )
        .map_err(anyhow::Error::from)
}

struct DeviceDataset<B: Backend> {
    images: Tensor<B, 2>,
    labels: Tensor<B, 1, Int>,
    len: usize,
}

fn dataset_to_device<B: Backend>(
    dataset: &Dataset,
    device: &B::Device,
) -> DeviceDataset<B> {
    let images: Vec<f32> = dataset
        .images
        .iter()
        .flat_map(|image| image.iter().copied())
        .collect();
    let labels: Vec<i32> = dataset.labels.iter().map(|&label| label as i32).collect();

    DeviceDataset {
        images: Tensor::<B, 2>::from_data(
            TensorData::new(images, [dataset.images.len(), INPUT_DIM]),
            device,
        ),
        labels: Tensor::<B, 1, Int>::from_data(
            TensorData::new(labels, [dataset.labels.len()]),
            device,
        ),
        len: dataset.images.len(),
    }
}
