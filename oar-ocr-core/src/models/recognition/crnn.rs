//! CRNN (Convolutional Recurrent Neural Network) Model
//!
//! This module provides a pure implementation of the CRNN text recognition model.
//! The model handles preprocessing, inference, and postprocessing independently of tasks.

use crate::core::OCRError;
use crate::core::inference::{OrtInfer, TensorInput};
use crate::processors::{CTCLabelDecode, OCRResize};
use image::RgbImage;
use rayon::prelude::*;

/// 每帧只保留空白和十个非空候选，避免持有完整的大词表输出。
#[derive(Debug, Clone, PartialEq)]
pub struct CtcFrame {
    pub blank: f32,
    pub symbols: [char; 10],
    pub probabilities: [f32; 10],
}

#[inline]
fn insert_top10_candidate(frame: &mut CtcFrame, id: usize, p: f32, vocabulary: &[char]) {
    if p <= 0.0 || p < frame.probabilities[9] || !p.is_finite() {
        return;
    }
    let Some(&symbol) = vocabulary.get(id) else {
        return;
    };
    let mut place = 9;
    while place > 0 && p >= frame.probabilities[place - 1] {
        frame.probabilities[place] = frame.probabilities[place - 1];
        frame.symbols[place] = frame.symbols[place - 1];
        place -= 1;
    }
    frame.probabilities[place] = p;
    frame.symbols[place] = symbol;
}

#[inline]
fn extract_row_candidates_slice(slice: &[f32], vocabulary: &[char]) -> CtcFrame {
    let mut frame = CtcFrame {
        blank: slice[0],
        symbols: ['\0'; 10],
        probabilities: [0.; 10],
    };
    let rest = &slice[1..];
    let mut chunks = rest.chunks_exact(16);
    let mut base_id = 1usize;
    for chunk in chunks.by_ref() {
        let thresh = frame.probabilities[9];
        let any_hit = if thresh > 0.0 {
            chunk.iter().fold(false, |acc, &x| acc | (x >= thresh))
        } else {
            chunk.iter().fold(false, |acc, &x| acc | (x > 0.0))
        };
        if any_hit {
            for (offset, &p) in chunk.iter().enumerate() {
                insert_top10_candidate(&mut frame, base_id + offset, p, vocabulary);
            }
        }
        base_id += 16;
    }
    for (offset, &p) in chunks.remainder().iter().enumerate() {
        insert_top10_candidate(&mut frame, base_id + offset, p, vocabulary);
    }
    frame
}

/// Single-pass scan producing both exact `argmax` (matching `Iterator::max_by` with
/// `partial_cmp().unwrap_or(Equal)`, last-max wins) and exact Top-10 `CtcFrame`.
#[inline]
fn scan_row_argmax_and_candidates(
    row: ndarray::ArrayView1<f32>,
    vocabulary: &[char],
    blank_index: usize,
) -> ((usize, f32), CtcFrame) {
    let Some(slice) = row.as_slice() else {
        let mut best_idx = blank_index;
        let mut best_val = 0.0f32;
        let mut has_best = false;
        let mut frame = CtcFrame {
            blank: if row.is_empty() { 0.0 } else { row[0] },
            symbols: ['\0'; 10],
            probabilities: [0.; 10],
        };
        for (id, &p) in row.iter().enumerate() {
            if !has_best
                || best_val
                    .partial_cmp(&p)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    != std::cmp::Ordering::Greater
            {
                best_idx = id;
                best_val = p;
                has_best = true;
            }
            if id > 0 {
                insert_top10_candidate(&mut frame, id, p, vocabulary);
            }
        }
        return ((best_idx, best_val), frame);
    };

    if slice.is_empty() {
        return (
            (blank_index, 0.0),
            CtcFrame {
                blank: 0.0,
                symbols: ['\0'; 10],
                probabilities: [0.; 10],
            },
        );
    }

    let mut best_idx = 0usize;
    let mut best_val = slice[0];
    let mut frame = CtcFrame {
        blank: slice[0],
        symbols: ['\0'; 10],
        probabilities: [0.; 10],
    };

    let rest = &slice[1..];
    let mut chunks = rest.chunks_exact(16);
    let mut base_id = 1usize;
    for chunk in chunks.by_ref() {
        // Fast skip is strictly bit-equivalent whenever `best_val > 0.0 && best_val.is_finite()`:
        // Using `thresh = frame.probabilities[9].min(best_val)` guarantees `thresh` is finite
        // and `thresh <= min(best_val, frame.probabilities[9])` even if an earlier chunk saw a
        // NaN followed by a small positive value that reset `best_val` below `probabilities[9]`.
        // - If `thresh > 0.0`: `!(x < thresh)` is false ONLY for finite `x < thresh`
        //   (which can neither enter Top-10 nor beat `best_val`; NaN and +Inf take the exact path).
        // - If `thresh == 0.0`: `!(x <= 0.0)` is false ONLY for finite `x <= 0.0`
        //   (which can neither enter `p > 0.0` Top-10 nor beat `best_val > 0.0`).
        let need_scan = if best_val > 0.0 && best_val.is_finite() {
            let thresh = frame.probabilities[9].min(best_val);
            if thresh > 0.0 {
                chunk.iter().fold(false, |acc, &x| acc | !(x < thresh))
            } else {
                chunk.iter().fold(false, |acc, &x| acc | !(x <= 0.0))
            }
        } else {
            true
        };
        if need_scan {
            for (offset, &p) in chunk.iter().enumerate() {
                let id = base_id + offset;
                if best_val
                    .partial_cmp(&p)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    != std::cmp::Ordering::Greater
                {
                    best_idx = id;
                    best_val = p;
                }
                insert_top10_candidate(&mut frame, id, p, vocabulary);
            }
        }
        base_id += 16;
    }
    for (offset, &p) in chunks.remainder().iter().enumerate() {
        let id = base_id + offset;
        if best_val
            .partial_cmp(&p)
            .unwrap_or(std::cmp::Ordering::Equal)
            != std::cmp::Ordering::Greater
        {
            best_idx = id;
            best_val = p;
        }
        insert_top10_candidate(&mut frame, id, p, vocabulary);
    }

    ((best_idx, best_val), frame)
}

pub fn extract_ctc_candidates<S>(
    predictions: &ndarray::ArrayBase<S, ndarray::Ix3>,
    vocabulary: &[char],
) -> Vec<Vec<CtcFrame>>
where
    S: ndarray::Data<Elem = f32> + Sync,
{
    (0..predictions.shape()[0])
        .into_par_iter()
        .map(|index| {
            let image = predictions.index_axis(ndarray::Axis(0), index);
            image
                .axis_iter(ndarray::Axis(0))
                .map(|row| {
                    if let Some(slice) = row.as_slice() {
                        if slice.is_empty() {
                            CtcFrame {
                                blank: 0.0,
                                symbols: ['\0'; 10],
                                probabilities: [0.; 10],
                            }
                        } else {
                            extract_row_candidates_slice(slice, vocabulary)
                        }
                    } else {
                        let mut frame = CtcFrame {
                            blank: row.first().copied().unwrap_or(0.0),
                            symbols: ['\0'; 10],
                            probabilities: [0.; 10],
                        };
                        for (id, &p) in row.iter().enumerate().skip(1) {
                            insert_top10_candidate(&mut frame, id, p, vocabulary);
                        }
                        frame
                    }
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod candidate_tests {
    use super::*;

    #[test]
    fn top_ten_preserves_blank_and_the_greedy_tie_winner() {
        let vocabulary: Vec<_> = "\0甲乙丙丁戊己庚辛壬癸子丑寅".chars().collect();
        let tensor =
            ndarray::Array3::from_shape_vec((1, 1, vocabulary.len()), vec![0.05; vocabulary.len()])
                .unwrap();
        let before = tensor.clone();
        let rows = extract_ctc_candidates(&tensor, &vocabulary);
        let frame = &rows[0][0];
        assert_eq!(frame.blank, 0.05);
        assert!(frame.symbols.contains(vocabulary.last().unwrap()));
        assert_eq!(tensor, before);
    }

    fn reference_top10_row(row: &[f32], vocabulary: &[char]) -> CtcFrame {
        let mut frame = CtcFrame {
            blank: row[0],
            symbols: ['\0'; 10],
            probabilities: [0.; 10],
        };
        for (id, &p) in row.iter().enumerate().skip(1) {
            if p <= 0.0 || p < frame.probabilities[9] || !p.is_finite() {
                continue;
            }
            let Some(&symbol) = vocabulary.get(id) else {
                continue;
            };
            let mut place = 9;
            while place > 0 && p >= frame.probabilities[place - 1] {
                frame.probabilities[place] = frame.probabilities[place - 1];
                frame.symbols[place] = frame.symbols[place - 1];
                place -= 1;
            }
            frame.probabilities[place] = p;
            frame.symbols[place] = symbol;
        }
        frame
    }

    fn reference_argmax(row: &[f32]) -> (usize, f32) {
        row.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, &v)| (i, v))
            .unwrap()
    }

    #[test]
    fn single_pass_scan_matches_reference_bit_for_bit() {
        let vocab_len = 2000usize;
        let vocabulary: Vec<char> = std::iter::once('\0')
            .chain((1..vocab_len).map(|i| char::from_u32(0x4E00 + i as u32).unwrap()))
            .collect();

        // Build diverse tricky rows: sharp softmax, uniform ties, all zeros, negatives,
        // NaN, +Inf, and longer-than-vocabulary rows.
        let mut rows: Vec<Vec<f32>> = Vec::new();
        // 1. Realistic sharp softmax with sparse peaks
        let mut r1 = vec![1e-6f32; vocab_len];
        r1[0] = 0.92;
        for (k, idx) in [3, 17, 18, 63, 64, 512, 999, 1500, 1998, 1999].iter().enumerate() {
            r1[*idx] = 0.001 * (k as f32 + 1.0);
        }
        r1[777] = 0.95;
        rows.push(r1);
        // 2. Ties across chunk boundaries
        let mut r2 = vec![0.0001f32; vocab_len];
        for idx in (0..vocab_len).step_by(31) {
            r2[idx] = 0.25;
        }
        rows.push(r2);
        // 3. All zeros
        rows.push(vec![0.0; vocab_len]);
        // 4. All negatives
        rows.push(vec![-0.5; vocab_len]);
        // 5. Blank zero, late positive peaks
        let mut r5 = vec![0.0; vocab_len];
        r5[1800] = 0.3;
        r5[1900] = 0.3;
        rows.push(r5);
        // 6. Contains NaN and +Inf
        let mut r6 = vec![1e-5f32; vocab_len];
        r6[0] = 0.5;
        r6[33] = f32::INFINITY;
        r6[100] = 0.8;
        r6[500] = f32::NAN;
        r6[700] = 0.9;
        rows.push(r6);
        // 7. Pseudo-random dense rows
        let mut seed = 0x1234_5678_9abc_def0u64;
        for _ in 0..20 {
            let mut row = Vec::with_capacity(vocab_len);
            for _ in 0..vocab_len {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
                row.push(if v > 0.98 { v } else { v * 1e-4 });
            }
            rows.push(row);
        }
        // 8. Row wider than vocabulary
        let mut r_wide = vec![1e-5f32; vocab_len + 32];
        r_wide[0] = 0.1;
        r_wide[vocab_len + 5] = 0.99;
        r_wide[100] = 0.5;
        rows.push(r_wide);
        // 9. Top-10 filled >= 0.4, then NaN followed by small positive (0.1) resetting best_val
        // below probabilities[9], followed in a later chunk by an intermediate value (0.2) that
        // must still update argmax.
        let mut r_nan_reset = vec![0.0f32; vocab_len];
        for i in 1..=10 {
            r_nan_reset[i] = 0.4 + 0.01 * i as f32;
        }
        r_nan_reset[33] = f32::NAN;
        r_nan_reset[34] = 0.1;
        r_nan_reset[97] = 0.2;
        rows.push(r_nan_reset);

        for (case_idx, row) in rows.iter().enumerate() {
            let view = ndarray::ArrayView1::from(row.as_slice());
            let ((got_idx, got_val), got_frame) =
                scan_row_argmax_and_candidates(view, &vocabulary, 0);
            let (exp_idx, exp_val) = reference_argmax(row);
            let exp_frame = reference_top10_row(row, &vocabulary);
            let fast_frame = extract_row_candidates_slice(row, &vocabulary);

            assert_eq!(got_idx, exp_idx, "argmax idx mismatch on case {case_idx}");
            assert_eq!(
                got_val.to_bits(),
                exp_val.to_bits(),
                "argmax val mismatch on case {case_idx}"
            );
            assert_eq!(got_frame, exp_frame, "single-pass frame mismatch on case {case_idx}");
            assert_eq!(fast_frame, exp_frame, "fast extract frame mismatch on case {case_idx}");
        }
    }
}

/// CRNN model output containing recognized text and confidence scores.
#[derive(Debug, Clone)]
pub struct CRNNModelOutput {
    pub ctc_candidates: Vec<Vec<CtcFrame>>,
    /// Recognized text strings for each image in the batch
    pub texts: Vec<String>,
    /// Confidence scores for each recognized text
    pub scores: Vec<f32>,
    /// Character positions (normalized 0.0-1.0) for each text line
    /// Only populated when return_word_box is enabled
    pub char_positions: Vec<Vec<f32>>,
    /// Column indices for each character in the CTC output
    /// Used for accurate word box generation. Each value is the timestep index.
    pub char_col_indices: Vec<Vec<usize>>,
    /// Total number of columns (sequence length) in the CTC output for each text line
    pub sequence_lengths: Vec<usize>,
}

/// Pure CRNN model implementation.
///
/// This model implements the CRNN architecture for text recognition.
#[derive(Debug)]
pub struct CRNNModel {
    /// ONNX Runtime inference engine
    inference: OrtInfer,
    /// Image resizer for preprocessing
    resizer: OCRResize,
    /// CTC decoder for postprocessing
    decoder: CTCLabelDecode,
    retain_ctc_candidates: bool,
}

impl CRNNModel {
    /// Creates a new CRNN model.
    pub fn new(inference: OrtInfer, resizer: OCRResize, decoder: CTCLabelDecode) -> Self {
        Self {
            inference,
            resizer,
            decoder,
            retain_ctc_candidates: false,
        }
    }

    /// Preprocesses images for recognition.
    ///
    /// # Arguments
    ///
    /// * `images` - Input RGB images
    ///
    /// # Returns
    ///
    /// A 4D tensor ready for inference
    pub fn preprocess(&self, images: Vec<RgbImage>) -> Result<ndarray::Array4<f32>, OCRError> {
        let image_refs: Vec<&RgbImage> = images.iter().collect();
        self.preprocess_refs(&image_refs)
    }

    /// Preprocesses borrowed images for recognition without cloning their pixel buffers.
    ///
    /// This is used by task adapters whose inputs are shared through `Arc<RgbImage>`.
    /// The resized tensor owns all data needed by inference, so retaining ownership of
    /// the source images during preprocessing is unnecessary.
    pub fn preprocess_refs(&self, images: &[&RgbImage]) -> Result<ndarray::Array4<f32>, OCRError> {
        if images.is_empty() {
            return Ok(ndarray::Array4::zeros((0, 0, 0, 0)));
        }

        // Match standard behavior:
        // 1. Calculate max_wh_ratio to determine final tensor width
        // 2. For each image: resize maintaining aspect ratio, normalize, pad with zeros
        let [_img_c, img_h, img_w] = self.resizer.rec_image_shape;
        let base_ratio = img_w as f32 / img_h.max(1) as f32;
        let max_wh_ratio = images
            .iter()
            .map(|img| img.width() as f32 / img.height().max(1) as f32)
            .fold(base_ratio, |acc, r| acc.max(r));

        // Calculate final tensor width
        let tensor_width = ((img_h as f32 * max_wh_ratio) as usize).min(self.resizer.max_img_w);

        let batch_size = images.len();
        let plane = img_h * tensor_width;
        let image_len = 3 * plane;
        if image_len == 0 {
            return Ok(ndarray::Array4::zeros((batch_size, 3, img_h, tensor_width)));
        }

        // Allocate the final contiguous tensor once and let each worker write
        // directly into its non-overlapping batch slice. The previous
        // `Vec<Vec<f32>>` staging allocated once per crop and then copied every
        // normalized float into a second buffer before inference.
        let mut data = vec![0.0f32; batch_size * image_len];
        data.par_chunks_mut(image_len)
            .zip(images.par_iter())
            .for_each(|(tensor, img)| {
                let (orig_w, orig_h) = (img.width() as f32, img.height() as f32);
                let ratio = orig_w / orig_h;
                let resized_w = ((img_h as f32 * ratio).ceil() as usize).min(tensor_width);
                let resized = image::imageops::resize(
                    *img,
                    resized_w as u32,
                    img_h as u32,
                    image::imageops::FilterType::Triangle,
                );

                // Normalize `(v / 255 - 0.5) / 0.5` in BGR order into the padded
                // CHW tensor via the SIMD kernel, reading the resized crop's raw
                // interleaved bytes (no per-pixel `get_pixel`).
                crate::processors::simd::normalize_crnn_chw_into(
                    resized.as_raw(),
                    resized_w,
                    img_h,
                    tensor_width,
                    tensor,
                );
            });

        ndarray::Array4::from_shape_vec((batch_size, 3, img_h, tensor_width), data)
            .map_err(|e| OCRError::tensor_operation("Failed to create CRNN input tensor", e))
    }

    /// Runs inference on the preprocessed tensor.
    ///
    /// # Arguments
    ///
    /// * `batch_tensor` - Preprocessed 4D tensor
    ///
    /// # Returns
    ///
    /// A 3D tensor containing CTC predictions
    pub fn infer(
        &self,
        batch_tensor: &ndarray::Array4<f32>,
    ) -> Result<ndarray::Array3<f32>, OCRError> {
        let input_name = self.inference.input_name();
        let inputs = vec![(input_name, TensorInput::Array4(batch_tensor))];

        let outputs = self
            .inference
            .infer(&inputs)
            .map_err(|e| OCRError::Inference {
                model_name: "CRNN".to_string(),
                context: format!(
                    "failed to run inference on batch with shape {:?}",
                    batch_tensor.shape()
                ),
                source: Box::new(e),
            })?;

        let output = outputs
            .into_iter()
            .next()
            .ok_or_else(|| OCRError::InvalidInput {
                message: "CRNN: no output returned from inference".to_string(),
            })?;

        output
            .1
            .try_into_array3_f32()
            .map_err(|e| OCRError::Inference {
                model_name: "CRNN".to_string(),
                context: "failed to convert output to 3D array".to_string(),
                source: Box::new(e),
            })
    }

    /// Postprocesses model predictions to text strings.
    ///
    /// # Arguments
    ///
    /// * `predictions` - 3D tensor from model inference
    /// * `return_positions` - Whether to return character positions for word boxes
    ///
    /// # Returns
    ///
    /// Model output containing recognized texts, scores, and optionally character positions
    pub fn postprocess<S>(
        &self,
        predictions: &ndarray::ArrayBase<S, ndarray::Ix3>,
        return_positions: bool,
    ) -> CRNNModelOutput
    where
        S: ndarray::Data<Elem = f32> + Sync,
    {
        if self.retain_ctc_candidates {
            return self.postprocess_with_candidates(predictions, return_positions);
        }
        if return_positions {
            // Decode CTC predictions with character positions and column indices
            let (texts, scores, char_positions, char_col_indices, sequence_lengths) =
                self.decoder.apply_with_positions(predictions);
            CRNNModelOutput {
                ctc_candidates: Vec::new(),
                texts,
                scores,
                char_positions,
                char_col_indices,
                sequence_lengths,
            }
        } else {
            // Decode CTC predictions without positions
            let (texts, scores) = self.decoder.apply(predictions);
            CRNNModelOutput {
                ctc_candidates: Vec::new(),
                texts,
                scores,
                char_positions: Vec::new(),
                char_col_indices: Vec::new(),
                // 帧数来自模型输出，与是否返回字框无关，候选帧轴也依赖此信息。
                sequence_lengths: vec![predictions.shape()[1]; predictions.shape()[0]],
            }
        }
    }

    fn postprocess_with_candidates<S>(
        &self,
        predictions: &ndarray::ArrayBase<S, ndarray::Ix3>,
        return_positions: bool,
    ) -> CRNNModelOutput
    where
        S: ndarray::Data<Elem = f32> + Sync,
    {
        let batch_size = predictions.shape()[0];
        if predictions.is_empty() {
            return CRNNModelOutput {
                ctc_candidates: (0..batch_size).map(|_| Vec::new()).collect(),
                texts: Vec::new(),
                scores: Vec::new(),
                char_positions: Vec::new(),
                char_col_indices: Vec::new(),
                sequence_lengths: if return_positions {
                    Vec::new()
                } else {
                    vec![predictions.shape()[1]; batch_size]
                },
            };
        }

        let vocabulary = self.decoder.get_character_list();
        let blank_index = self.decoder.get_blank_index();
        let per: Vec<_> = (0..batch_size)
            .into_par_iter()
            .map(|batch_idx| {
                let image = predictions.index_axis(ndarray::Axis(0), batch_idx);
                let seq_len = image.shape()[0];
                let mut sequence_idx = Vec::with_capacity(seq_len);
                let mut sequence_prob = Vec::with_capacity(seq_len);
                let mut frames = Vec::with_capacity(seq_len);
                for row in image.outer_iter() {
                    let ((idx, prob), frame) =
                        scan_row_argmax_and_candidates(row, vocabulary, blank_index);
                    sequence_idx.push(idx);
                    sequence_prob.push(prob);
                    frames.push(frame);
                }
                if return_positions {
                    let (text, score, pos, cols, len) = self
                        .decoder
                        .collapse_sequence_with_positions(&sequence_idx, &sequence_prob);
                    (frames, text, score, pos, cols, len)
                } else {
                    let (text, score) = self.decoder.collapse_sequence(&sequence_idx, &sequence_prob);
                    (frames, text, score, Vec::new(), Vec::new(), seq_len)
                }
            })
            .collect();

        let mut ctc_candidates = Vec::with_capacity(batch_size);
        let mut texts = Vec::with_capacity(batch_size);
        let mut scores = Vec::with_capacity(batch_size);
        let mut char_positions = if return_positions {
            Vec::with_capacity(batch_size)
        } else {
            Vec::new()
        };
        let mut char_col_indices = if return_positions {
            Vec::with_capacity(batch_size)
        } else {
            Vec::new()
        };
        let mut sequence_lengths = Vec::with_capacity(batch_size);

        for (frames, text, score, pos, cols, len) in per {
            ctc_candidates.push(frames);
            texts.push(text);
            scores.push(score);
            if return_positions {
                char_positions.push(pos);
                char_col_indices.push(cols);
            }
            sequence_lengths.push(len);
        }

        CRNNModelOutput {
            ctc_candidates,
            texts,
            scores,
            char_positions,
            char_col_indices,
            sequence_lengths,
        }
    }

    /// Runs the complete forward pass: preprocess -> infer -> postprocess.
    ///
    /// # Arguments
    ///
    /// * `images` - Input RGB images
    /// * `return_positions` - Whether to return character positions for word boxes
    ///
    /// # Returns
    ///
    /// Model output containing recognized texts, scores, and optionally character positions
    pub fn forward(
        &self,
        images: Vec<RgbImage>,
        return_positions: bool,
    ) -> Result<CRNNModelOutput, OCRError> {
        let image_refs: Vec<&RgbImage> = images.iter().collect();
        self.forward_refs(&image_refs, return_positions)
    }

    /// Runs recognition from borrowed images without copying their pixel buffers.
    pub fn forward_refs(
        &self,
        images: &[&RgbImage],
        return_positions: bool,
    ) -> Result<CRNNModelOutput, OCRError> {
        tracing::debug!("CRNN forward: {} images", images.len());
        if !images.is_empty() {
            tracing::debug!(
                "First image size: {}x{}",
                images[0].width(),
                images[0].height()
            );
        }
        let batch_tensor = self.preprocess_refs(images)?;
        tracing::debug!("CRNN preprocess output shape: {:?}", batch_tensor.shape());

        // Decode straight from ONNX Runtime's output buffer. Building an owned
        // `Array3` here would force a multi-hundred-MB (often multi-GB) copy of
        // the `(batch, time, vocab)` logits per call. The callback retains the
        // ORT buffer without holding the session lock, and we wrap the borrowed
        // slice in a zero-copy `ArrayView3` to run CTC decode on it.
        let input_name = self.inference.input_name();
        let inputs = vec![(input_name, TensorInput::Array4(&batch_tensor))];
        let output = self
            .inference
            .infer_first_output_f32(&inputs, |shape, data| {
                if shape.len() != 3 {
                    return Err(OCRError::InvalidInput {
                        message: format!(
                            "CRNN: expected 3D output (batch, time, vocab), got shape {shape:?}"
                        ),
                    });
                }
                let view = ndarray::ArrayView3::from_shape((shape[0], shape[1], shape[2]), data)
                    .map_err(|e| OCRError::InvalidInput {
                        message: format!("CRNN: failed to view output as 3D array: {e}"),
                    })?;
                Ok(self.postprocess(&view, return_positions))
            })?;
        tracing::debug!(
            "CRNN postprocess: {} texts, first 3: {:?}",
            output.texts.len(),
            &output.texts[..3.min(output.texts.len())]
        );
        Ok(output)
    }
}

/// Configuration for CRNN model preprocessing.
#[derive(Debug, Clone)]
pub struct CRNNPreprocessConfig {
    /// Model input shape [channels, height, width]
    pub model_input_shape: [usize; 3],
    /// Maximum image width (None for dynamic width)
    pub max_img_w: Option<usize>,
}

impl Default for CRNNPreprocessConfig {
    fn default() -> Self {
        Self {
            model_input_shape: [3, 48, 320],
            max_img_w: None,
        }
    }
}

/// Builder for CRNN model.
pub struct CRNNModelBuilder {
    /// Preprocessing configuration
    preprocess_config: CRNNPreprocessConfig,
    /// Character dictionary
    character_dict: Option<Vec<String>>,
    retain_ctc_candidates: bool,
    /// ONNX Runtime session configuration
    ort_config: Option<crate::core::config::OrtSessionConfig>,
}

impl CRNNModelBuilder {
    /// Creates a new CRNN model builder with default settings.
    pub fn new() -> Self {
        Self {
            preprocess_config: CRNNPreprocessConfig::default(),
            character_dict: None,
            retain_ctc_candidates: false,
            ort_config: None,
        }
    }

    /// Sets the preprocessing configuration.
    pub fn preprocess_config(mut self, config: CRNNPreprocessConfig) -> Self {
        self.preprocess_config = config;
        self
    }

    /// Sets the model input shape.
    pub fn model_input_shape(mut self, shape: [usize; 3]) -> Self {
        self.preprocess_config.model_input_shape = shape;
        self
    }

    /// Sets the character dictionary.
    pub fn character_dict(mut self, character_dict: Vec<String>) -> Self {
        self.character_dict = Some(character_dict);
        self
    }

    /// 从本次推理输出保留稀疏候选，不重新运行识别模型。
    pub fn retain_ctc_candidates(mut self, enable: bool) -> Self {
        self.retain_ctc_candidates = enable;
        self
    }

    /// Sets the maximum image width.
    pub fn max_img_w(mut self, max_img_w: usize) -> Self {
        self.preprocess_config.max_img_w = Some(max_img_w);
        self
    }

    /// Sets the ONNX Runtime session configuration.
    pub fn with_ort_config(mut self, config: crate::core::config::OrtSessionConfig) -> Self {
        self.ort_config = Some(config);
        self
    }

    /// Builds the CRNN model.
    pub fn build(
        self,
        model_source: impl Into<crate::core::ModelSource>,
    ) -> Result<CRNNModel, OCRError> {
        // Create ONNX inference engine
        let inference = if self.ort_config.is_some() {
            let common = crate::core::config::ModelInferenceConfig {
                ort_session: self.ort_config,
                ..Default::default()
            };
            OrtInfer::from_config(&common, model_source, None)?
        } else {
            OrtInfer::new(model_source, None)?
        };

        // Create resizer
        let resizer = OCRResize::new(Some(self.preprocess_config.model_input_shape), None);

        // Create CTC decoder
        let decoder = if let Some(character_dict) = self.character_dict {
            CTCLabelDecode::from_string_list(Some(&character_dict), true, false)
        } else {
            // Use default character dictionary
            CTCLabelDecode::new(None, true)
        };

        let mut model = CRNNModel::new(inference, resizer, decoder);
        model.retain_ctc_candidates = self.retain_ctc_candidates;
        Ok(model)
    }
}

impl Default for CRNNModelBuilder {
    fn default() -> Self {
        Self::new()
    }
}
