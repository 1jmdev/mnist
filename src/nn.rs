use burn::module::Module;
use burn::nn::{Linear, LinearConfig, Relu};
use burn::prelude::{Backend, Tensor};

pub const INPUT_DIM: usize = 784;
pub const HIDDEN_1: usize = 512;
pub const HIDDEN_2: usize = 256;
pub const HIDDEN_3: usize = 128;
pub const OUTPUT_DIM: usize = 10;

#[derive(Module, Debug)]
pub struct Network<B: Backend> {
    l1: Linear<B>,
    a1: Relu,
    l2: Linear<B>,
    a2: Relu,
    l3: Linear<B>,
    a3: Relu,
    l4: Linear<B>,
}

impl<B: Backend> Network<B> {
    pub fn new(device: &B::Device) -> Self {
        Self {
            l1: LinearConfig::new(INPUT_DIM, HIDDEN_1).init(device),
            a1: Relu::new(),
            l2: LinearConfig::new(HIDDEN_1, HIDDEN_2).init(device),
            a2: Relu::new(),
            l3: LinearConfig::new(HIDDEN_2, HIDDEN_3).init(device),
            a3: Relu::new(),
            l4: LinearConfig::new(HIDDEN_3, OUTPUT_DIM).init(device),
        }
    }

    pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let x = self.l1.forward(x);
        let x = self.a1.forward(x);
        let x = self.l2.forward(x);
        let x = self.a2.forward(x);
        let x = self.l3.forward(x);
        let x = self.a3.forward(x);
        self.l4.forward(x)
    }
}
