use std::fs;
use rand::SeedableRng;
use rand::rngs::SmallRng;
use rand_distr::{Distribution, Normal};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone)]
pub struct Layer {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub dw: Vec<f32>,
    pub db: Vec<f32>,
    pub mw: Vec<f32>,
    pub mb: Vec<f32>,
    pub vw: Vec<f32>,
    pub vb: Vec<f32>,
    pub in_dim: usize,
    pub out_dim: usize,
}

impl Layer {
    pub fn new(in_dim: usize, out_dim: usize, seed: u64) -> Self {
        let mut rng = SmallRng::seed_from_u64(seed);
        let std = (2.0 / in_dim as f32).sqrt();
        let dist = Normal::new(0.0f32, std).unwrap();
        let n = in_dim * out_dim;
        Self {
            w: (0..n).map(|_| dist.sample(&mut rng)).collect(),
            b: vec![0.0; out_dim],
            dw: vec![0.0; n],
            db: vec![0.0; out_dim],
            mw: vec![0.0; n],
            mb: vec![0.0; out_dim],
            vw: vec![0.0; n],
            vb: vec![0.0; out_dim],
            in_dim,
            out_dim,
        }
    }

    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        let batch = x.len() / self.in_dim;
        for b in 0..batch {
            for j in 0..self.out_dim {
                let mut sum = self.b[j];
                let row_x = &x[b * self.in_dim..b * self.in_dim + self.in_dim];
                for i in 0..self.in_dim {
                    sum += row_x[i] * self.w[i * self.out_dim + j];
                }
                out[b * self.out_dim + j] = sum;
            }
        }
    }

    pub fn adam_update(&mut self, lr: f32, t: f32, batch: usize) {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let scale = 1.0 / batch as f32;
        let bc1 = 1.0 - b1.powf(t);
        let bc2 = 1.0 - b2.powf(t);

        for i in 0..self.w.len() {
            let g = self.dw[i] * scale;
            self.mw[i] = b1 * self.mw[i] + (1.0 - b1) * g;
            self.vw[i] = b2 * self.vw[i] + (1.0 - b2) * g * g;
            let mh = self.mw[i] / bc1;
            let vh = self.vw[i] / bc2;
            self.w[i] -= lr * mh / (vh.sqrt() + eps);
            self.dw[i] = 0.0;
        }
        for j in 0..self.b.len() {
            let g = self.db[j] * scale;
            self.mb[j] = b1 * self.mb[j] + (1.0 - b1) * g;
            self.vb[j] = b2 * self.vb[j] + (1.0 - b2) * g * g;
            let mh = self.mb[j] / bc1;
            let vh = self.vb[j] / bc2;
            self.b[j] -= lr * mh / (vh.sqrt() + eps);
            self.db[j] = 0.0;
        }
    }
}

#[derive(Serialize, Deserialize)]
pub struct Network {
    pub layers: Vec<Layer>,
}

fn relu(x: &mut [f32]) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

fn softmax_inplace(x: &mut [f32], batch: usize, classes: usize) {
    for b in 0..batch {
        let row = &mut x[b * classes..(b + 1) * classes];
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for v in row.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        for v in row.iter_mut() {
            *v /= sum;
        }
    }
}

impl Network {
    pub fn new(dims: &[usize]) -> Self {
        let layers = dims
            .windows(2)
            .enumerate()
            .map(|(i, w)| Layer::new(w[0], w[1], i as u64 * 42 + 7))
            .collect();
        Self { layers }
    }

    pub fn forward_train(
        &self,
        x: &[f32],
        batch: usize,
        activations: &mut Vec<Vec<f32>>,
        masks: &mut Vec<Vec<bool>>,
    ) -> Vec<f32> {
        activations.clear();
        masks.clear();
        activations.push(x.to_vec());

        let mut current = x.to_vec();
        for (idx, layer) in self.layers.iter().enumerate() {
            let mut out = vec![0.0f32; batch * layer.out_dim];
            layer.forward(&current, &mut out);
            let is_last = idx == self.layers.len() - 1;
            if !is_last {
                let mut mask = vec![false; out.len()];
                for (i, v) in out.iter_mut().enumerate() {
                    if *v > 0.0 {
                        mask[i] = true;
                    } else {
                        *v = 0.0;
                    }
                }
                masks.push(mask);
            } else {
                softmax_inplace(&mut out, batch, layer.out_dim);
                masks.push(vec![]);
            }
            activations.push(out.clone());
            current = out;
        }
        current
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut current = x.to_vec();
        for (idx, layer) in self.layers.iter().enumerate() {
            let n = current.len() / layer.in_dim;
            let mut out = vec![0.0f32; n * layer.out_dim];
            layer.forward(&current, &mut out);
            let is_last = idx == self.layers.len() - 1;
            if !is_last {
                relu(&mut out);
            } else {
                softmax_inplace(&mut out, n, layer.out_dim);
            }
            current = out;
        }
        current
    }

    pub fn backward(
        &mut self,
        activations: &[Vec<f32>],
        masks: &[Vec<bool>],
        labels: &[usize],
        batch: usize,
    ) -> f32 {
        let n_layers = self.layers.len();
        let out = activations.last().unwrap();
        let classes = self.layers.last().unwrap().out_dim;

        let mut loss = 0.0f32;
        let mut delta: Vec<f32> = out.clone();
        for b in 0..batch {
            delta[b * classes + labels[b]] -= 1.0;
            loss -= (out[b * classes + labels[b]] + 1e-9).ln();
        }

        for l in (0..n_layers).rev() {
            let in_act = &activations[l];
            let layer = &mut self.layers[l];
            let in_d = layer.in_dim;
            let out_d = layer.out_dim;

            for b in 0..batch {
                for j in 0..out_d {
                    let d = delta[b * out_d + j];
                    layer.db[j] += d;
                    for i in 0..in_d {
                        layer.dw[i * out_d + j] += in_act[b * in_d + i] * d;
                    }
                }
            }

            if l > 0 {
                let prev_out_d = self.layers[l - 1].out_dim;
                let mut new_delta = vec![0.0f32; batch * in_d];
                for b in 0..batch {
                    for i in 0..in_d {
                        let mut sum = 0.0f32;
                        for j in 0..out_d {
                            sum += self.layers[l].w[i * out_d + j] * delta[b * out_d + j];
                        }
                        let mask_val = masks[l - 1][b * prev_out_d + i];
                        new_delta[b * in_d + i] = if mask_val { sum } else { 0.0 };
                    }
                }
                delta = new_delta;
            }
        }
        loss / batch as f32
    }

    pub fn save(&self, path: &str) -> anyhow::Result<()> {
        let json = serde_json::to_string(self)?;
        fs::write(path, json)?;
        Ok(())
    }

    pub fn load(path: &str) -> anyhow::Result<Self> {
        let json = fs::read_to_string(path)?;
        Ok(serde_json::from_str(&json)?)
    }
}