use std::fs;
use std::io;
use std::path::Path;

pub struct ConvLayerWeights {
    pub out_c: usize,
    pub in_c: usize,
    pub kh: usize,
    pub kw: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

pub struct GruDirectionWeights {
    pub input_size: usize,
    pub hidden_size: usize,
    pub weight_ih: Vec<f32>,
    pub weight_hh: Vec<f32>,
    pub bias_ih: Vec<f32>,
    pub bias_hh: Vec<f32>,
}

pub struct CrnnWeights {
    pub convs: Vec<ConvLayerWeights>,
    pub gru_l0_fwd: GruDirectionWeights,
    pub gru_l0_bwd: GruDirectionWeights,
    pub gru_l1_fwd: GruDirectionWeights,
    pub gru_l1_bwd: GruDirectionWeights,
    pub fc_weight: Vec<f32>,
    pub fc_bias: Vec<f32>,
}

struct ByteCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn take_f32(&mut self, count: usize) -> io::Result<Vec<f32>> {
        let byte_len = count * 4;
        if self.offset + byte_len > self.bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "Needed {} bytes at offset {}, but file length is {}",
                    byte_len,
                    self.offset,
                    self.bytes.len()
                ),
            ));
        }
        let slice = &self.bytes[self.offset..self.offset + byte_len];
        self.offset += byte_len;

        let mut out = Vec::with_capacity(count);
        for chunk in slice.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn take_conv(&mut self, out_c: usize, in_c: usize, kh: usize, kw: usize) -> io::Result<ConvLayerWeights> {
        let weight = self.take_f32(out_c * in_c * kh * kw)?;
        let bias = self.take_f32(out_c)?;
        Ok(ConvLayerWeights { out_c, in_c, kh, kw, weight, bias })
    }

    fn take_gru(&mut self, input_size: usize, hidden_size: usize) -> io::Result<GruDirectionWeights> {
        let gates = 3 * hidden_size;
        let weight_ih = self.take_f32(gates * input_size)?;
        let weight_hh = self.take_f32(gates * hidden_size)?;
        let bias_ih = self.take_f32(gates)?;
        let bias_hh = self.take_f32(gates)?;
        Ok(GruDirectionWeights {
            input_size,
            hidden_size,
            weight_ih,
            weight_hh,
            bias_ih,
            bias_hh,
        })
    }
}

impl CrnnWeights {
    pub fn load<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let mut cur = ByteCursor::new(&bytes);

        let convs = vec![
            cur.take_conv(32, 1, 3, 3)?,
            cur.take_conv(64, 32, 3, 3)?,
            cur.take_conv(128, 64, 3, 3)?,
            cur.take_conv(256, 128, 3, 3)?,
            cur.take_conv(256, 256, 3, 3)?,
            cur.take_conv(256, 256, 2, 1)?,
        ];

        let gru_l0_fwd = cur.take_gru(256, 128)?;
        let gru_l0_bwd = cur.take_gru(256, 128)?;
        let gru_l1_fwd = cur.take_gru(256, 128)?;
        let gru_l1_bwd = cur.take_gru(256, 128)?;

        let vocab_size = 91;
        let fc_weight = cur.take_f32(vocab_size * 256)?;
        let fc_bias = cur.take_f32(vocab_size)?;

        if cur.offset != bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Trailing unread bytes: {} of {}", cur.offset, bytes.len()),
            ));
        }

        Ok(Self {
            convs,
            gru_l0_fwd,
            gru_l0_bwd,
            gru_l1_fwd,
            gru_l1_bwd,
            fc_weight,
            fc_bias,
        })
    }
}
