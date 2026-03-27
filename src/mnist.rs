use byteorder::{BigEndian, ReadBytesExt};
use std::fs::File;
use std::io::{BufReader, Read};

pub struct Dataset {
    pub images: Vec<Vec<f32>>,
    pub labels: Vec<usize>,
}

fn read_u32(r: &mut impl Read) -> u32 {
    r.read_u32::<BigEndian>().unwrap()
}

pub fn load_images(path: &str) -> Vec<Vec<f32>> {
    let f = File::open(path).expect("Cannot open images file");
    let mut r = BufReader::new(f);
    assert_eq!(read_u32(&mut r), 2051);
    let n = read_u32(&mut r) as usize;
    let rows = read_u32(&mut r) as usize;
    let cols = read_u32(&mut r) as usize;
    let size = rows * cols;
    let mut images = Vec::with_capacity(n);
    for _ in 0..n {
        let mut buf = vec![0u8; size];
        r.read_exact(&mut buf).unwrap();
        images.push(buf.iter().map(|&v| v as f32 / 255.0).collect());
    }
    images
}

pub fn load_labels(path: &str) -> Vec<usize> {
    let f = File::open(path).expect("Cannot open labels file");
    let mut r = BufReader::new(f);
    assert_eq!(read_u32(&mut r), 2049);
    let n = read_u32(&mut r) as usize;
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf).unwrap();
    buf.iter().map(|&v| v as usize).collect()
}

pub fn load(images_path: &str, labels_path: &str) -> Dataset {
    Dataset {
        images: load_images(images_path),
        labels: load_labels(labels_path),
    }
}