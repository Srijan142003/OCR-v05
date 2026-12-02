use crate::weights::{ConvLayerWeights, CrnnWeights, GruDirectionWeights};

pub struct Tensor3D {
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

impl Tensor3D {
    pub fn zeros(c: usize, h: usize, w: usize) -> Self {
        Self { c, h, w, data: vec![0.0; c * h * w] }
    }

    #[inline(always)]
    pub fn get(&self, ch: usize, y: usize, x: usize) -> f32 {
        self.data[(ch * self.h + y) * self.w + x]
    }

    #[inline(always)]
    pub fn set(&mut self, ch: usize, y: usize, x: usize, val: f32) {
        self.data[(ch * self.h + y) * self.w + x] = val;
    }
}

pub fn conv2d_relu(input: &Tensor3D, layer: &ConvLayerWeights, pad_h: usize, pad_w: usize) -> Tensor3D {
    let out_h = input.h + 2 * pad_h - layer.kh + 1;
    let out_w = input.w + 2 * pad_w - layer.kw + 1;
    let mut out = Tensor3D::zeros(layer.out_c, out_h, out_w);

    for oc in 0..layer.out_c {
        let bias = layer.bias[oc];
        let out_oc_offset = oc * out_h * out_w;
        out.data[out_oc_offset..out_oc_offset + out_h * out_w].fill(bias);

        let w_oc_base = oc * layer.in_c * layer.kh * layer.kw;

        for ic in 0..layer.in_c {
            let in_ic_offset = ic * input.h * input.w;
            let w_ic_base = w_oc_base + ic * layer.kh * layer.kw;

            for ky in 0..layer.kh {
                for kx in 0..layer.kw {
                    let w_val = layer.weight[w_ic_base + ky * layer.kw + kx];
                    if w_val == 0.0 {
                        continue;
                    }

                    let ow_start = pad_w.saturating_sub(kx);
                    let ow_end = out_w.min(input.w + pad_w - kx);
                    if ow_start >= ow_end {
                        continue;
                    }

                    for oh in 0..out_h {
                        let iy = (oh + ky) as isize - pad_h as isize;
                        if iy < 0 || iy >= input.h as isize {
                            continue;
                        }
                        let in_row = &input.data[in_ic_offset + (iy as usize) * input.w..];
                        let out_row = &mut out.data[out_oc_offset + oh * out_w..];
                        let ix_base = ow_start + kx - pad_w;

                        for ow in ow_start..ow_end {
                            out_row[ow] += in_row[ix_base + ow - ow_start] * w_val;
                        }
                    }
                }
            }
        }

        for v in &mut out.data[out_oc_offset..out_oc_offset + out_h * out_w] {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
    }
    out
}

pub fn maxpool2d(input: &Tensor3D, kh: usize, kw: usize) -> Tensor3D {
    let out_h = input.h / kh;
    let out_w = input.w / kw;
    let mut out = Tensor3D::zeros(input.c, out_h, out_w);

    for ch in 0..input.c {
        for oh in 0..out_h {
            for ow in 0..out_w {
                let mut max_val = f32::NEG_INFINITY;
                for dy in 0..kh {
                    for dx in 0..kw {
                        let v = input.get(ch, oh * kh + dy, ow * kw + dx);
                        if v > max_val {
                            max_val = v;
                        }
                    }
                }
                out.set(ch, oh, ow, max_val);
            }
        }
    }
    out
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-60.0, 60.0)).exp())
}

fn gru_pass(seq: &[Vec<f32>], w: &GruDirectionWeights, reverse: bool) -> Vec<Vec<f32>> {
    let t_len = seq.len();
    let h_dim = w.hidden_size;
    let in_dim = w.input_size;
    let gates = 3 * h_dim;

    let mut h = vec![0.0f32; h_dim];
    let mut outputs = vec![vec![0.0f32; h_dim]; t_len];
    let mut gi = vec![0.0f32; gates];
    let mut gh = vec![0.0f32; gates];

    for step in 0..t_len {
        let t = if reverse { t_len - 1 - step } else { step };
        let x_t = &seq[t];

        for g in 0..gates {
            let mut sum_i = w.bias_ih[g];
            let row_ih = &w.weight_ih[g * in_dim..(g + 1) * in_dim];
            for j in 0..in_dim {
                sum_i += row_ih[j] * x_t[j];
            }
            gi[g] = sum_i;

            let mut sum_h = w.bias_hh[g];
            let row_hh = &w.weight_hh[g * h_dim..(g + 1) * h_dim];
            for j in 0..h_dim {
                sum_h += row_hh[j] * h[j];
            }
            gh[g] = sum_h;
        }

        for j in 0..h_dim {
            let r = sigmoid(gi[j] + gh[j]);
            let z = sigmoid(gi[h_dim + j] + gh[h_dim + j]);
            let n = (gi[2 * h_dim + j] + r * gh[2 * h_dim + j]).tanh();
            h[j] = (1.0 - z) * n + z * h[j];
        }

        outputs[t].copy_from_slice(&h);
    }

    outputs
}

fn bigru_layer(seq: &[Vec<f32>], fwd_w: &GruDirectionWeights, bwd_w: &GruDirectionWeights) -> Vec<Vec<f32>> {
    let fwd = gru_pass(seq, fwd_w, false);
    let bwd = gru_pass(seq, bwd_w, true);
    let t_len = seq.len();
    let mut merged = Vec::with_capacity(t_len);
    for t in 0..t_len {
        let mut row = Vec::with_capacity(fwd_w.hidden_size + bwd_w.hidden_size);
        row.extend_from_slice(&fwd[t]);
        row.extend_from_slice(&bwd[t]);
        merged.push(row);
    }
    merged
}

pub const VOCAB_CHARS: &str = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ +-*/=^_()[]{}.,:;!?<>%√πθΣ∫";

pub fn decode_ctc_greedy(logits: &[Vec<f32>]) -> String {
    let chars: Vec<char> = VOCAB_CHARS.chars().collect();
    let mut out = String::new();
    let mut prev_idx = 0usize;

    for frame in logits {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &val) in frame.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_idx = idx;
            }
        }
        if best_idx != 0 && best_idx != prev_idx {
            if let Some(&ch) = chars.get(best_idx - 1) {
                out.push(ch);
            }
        }
        prev_idx = best_idx;
    }
    out
}

pub fn forward_crnn(img: &Tensor3D, weights: &CrnnWeights) -> String {
    let x = conv2d_relu(img, &weights.convs[0], 1, 1);
    let x = maxpool2d(&x, 2, 2);

    let x = conv2d_relu(&x, &weights.convs[1], 1, 1);
    let x = maxpool2d(&x, 2, 2);

    let x = conv2d_relu(&x, &weights.convs[2], 1, 1);
    let x = maxpool2d(&x, 2, 1);

    let x = conv2d_relu(&x, &weights.convs[3], 1, 1);
    let x = maxpool2d(&x, 2, 1);

    let x = conv2d_relu(&x, &weights.convs[4], 1, 1);
    let x = maxpool2d(&x, 2, 1);

    let x = conv2d_relu(&x, &weights.convs[5], 0, 0);

    let t_len = x.w;
    let mut seq = Vec::with_capacity(t_len);
    for t in 0..t_len {
        let mut frame = Vec::with_capacity(256);
        for ch in 0..256 {
            frame.push(x.get(ch, 0, t));
        }
        seq.push(frame);
    }

    let seq = bigru_layer(&seq, &weights.gru_l0_fwd, &weights.gru_l0_bwd);
    let seq = bigru_layer(&seq, &weights.gru_l1_fwd, &weights.gru_l1_bwd);

    let vocab_size = weights.fc_bias.len();
    let mut logits = Vec::with_capacity(t_len);
    for frame in &seq {
        let mut row = Vec::with_capacity(vocab_size);
        for v in 0..vocab_size {
            let mut acc = weights.fc_bias[v];
            let w_row = &weights.fc_weight[v * 256..(v + 1) * 256];
            for j in 0..256 {
                acc += w_row[j] * frame[j];
            }
            row.push(acc);
        }
        logits.push(row);
    }

    decode_ctc_greedy(&logits)
}
