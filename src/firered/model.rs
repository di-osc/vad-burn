use std::collections::HashMap;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use burn::tensor::module::conv1d;
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Device, Tensor, TensorData};
use burn_store::pytorch::PytorchReader;
use burn_store::pytorch_reader::DType;

use crate::fbank::{FbankExtractor, FbankOptions, FbankStream, WindowType, to_kaldi_scale};
use crate::{
    Audio, AudioChannel, AudioChunk, AudioStream, FIRERED_VAD_SOURCE, TimeSpan, VadOptions,
    Waveform, annotate_audio, prepare_stream_16k, speech_span,
};

const SAMPLE_RATE: u32 = 16_000;
const FRAME_SHIFT_MS: u64 = 10;
const FRAME_LENGTH_MS: u64 = 25;
const INPUT_DIM: usize = 80;
const PROJ_DIM: usize = 128;
const BLOCKS: usize = 8;
const FSMN_ORDER: usize = 20;
const DEFAULT_THRESHOLD: f32 = 0.4;
const DEFAULT_MAX_SPEECH_FRAME: usize = 2000;
const STREAM_DEFAULT_SMOOTH_WINDOW_SIZE: usize = 5;
const STREAM_DEFAULT_PAD_START_FRAME: usize = 5;

pub const DEFAULT_FIRERED_MODELSCOPE_REPO_ID: &str = "xukaituo/FireRedVAD";
pub const DEFAULT_FIRERED_MODELSCOPE_REVISION: &str = "master";

#[derive(Debug, Clone, Copy, Default)]
pub struct FireRedVadTiming {
    pub frontend_seconds: f64,
    pub forward_seconds: f64,
    pub postprocess_seconds: f64,
    pub frames: usize,
}

#[derive(Debug, Clone)]
pub struct FireRedVadDetection {
    pub segments: Vec<TimeSpan>,
    pub frame_scores: Vec<f32>,
    pub timing: FireRedVadTiming,
}

/// Newly produced Stream-VAD probabilities and completed segments.
#[derive(Debug, Clone, Default)]
pub struct FireRedVadBatch {
    /// Zero-based frame index since the most recent reset. A frame starts
    /// at `first_frame_index * 160` samples in the mono 16 kHz input.
    pub first_frame_index: usize,
    pub frame_scores: Vec<f32>,
    pub segments: Vec<TimeSpan>,
}

pub struct FireRedVadModel {
    offline_weights: Arc<FireRedVadWeights>,
    stream_weights: Arc<FireRedVadWeights>,
    model_dir: PathBuf,
    offline_model_dir: PathBuf,
    stream_model_dir: PathBuf,
}

/// 有状态的流式 FireRedVAD 会话，持有特征缓存和 FSMN cache。
pub struct FireRedVadSession {
    weights: Arc<FireRedVadWeights>,
    options: VadOptions,
    channels: HashMap<AudioChannel, FireRedVadChannel>,
    resamplers: HashMap<AudioChannel, asr_data::StreamingResampler>,
}

/// 单个声道的流式推理状态。
struct FireRedVadChannel {
    feature_stream: FireRedFeatureStream,
    caches: Vec<Vec<f32>>,
    postprocessor: FireRedStreamVadPostprocessor,
    frame_scores: Vec<f32>,
}

impl FireRedVadModel {
    pub fn from_pretrained(model_dir: impl AsRef<Path>) -> Result<Self> {
        let model_dir = model_dir.as_ref().to_path_buf();
        let model_dirs = FireRedModelDirs::from_path(&model_dir)?;
        let offline_weights = Arc::new(FireRedVadWeights::load(&model_dirs.offline)?);
        let stream_weights = if model_dirs.stream == model_dirs.offline {
            Arc::clone(&offline_weights)
        } else {
            Arc::new(FireRedVadWeights::load(&model_dirs.stream)?)
        };
        Ok(Self {
            offline_weights,
            stream_weights,
            model_dir,
            offline_model_dir: model_dirs.offline,
            stream_model_dir: model_dirs.stream,
        })
    }

    pub fn from_modelscope() -> Result<Self> {
        Self::from_modelscope_revision(
            DEFAULT_FIRERED_MODELSCOPE_REPO_ID,
            DEFAULT_FIRERED_MODELSCOPE_REVISION,
        )
    }

    pub fn from_modelscope_revision(repo_id: &str, revision: &str) -> Result<Self> {
        let runtime = tokio::runtime::Runtime::new()?;
        runtime.block_on(Self::from_modelscope_revision_async(repo_id, revision))
    }

    pub async fn from_modelscope_async() -> Result<Self> {
        Self::from_modelscope_revision_async(
            DEFAULT_FIRERED_MODELSCOPE_REPO_ID,
            DEFAULT_FIRERED_MODELSCOPE_REVISION,
        )
        .await
    }

    pub async fn from_modelscope_revision_async(repo_id: &str, revision: &str) -> Result<Self> {
        let cache_dir = modelhub::modelscope::cache_dir();
        modelhub::modelscope::download_model_revision(repo_id, revision, &cache_dir).await?;
        Self::from_pretrained(modelscope_snapshot_dir(&cache_dir, repo_id, revision))
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn offline_model_dir(&self) -> &Path {
        &self.offline_model_dir
    }

    pub fn stream_model_dir(&self) -> &Path {
        &self.stream_model_dir
    }

    /// 创建有状态的流式推理会话，使用 Stream-VAD 权重。
    ///
    /// 每个音频流对应一个会话；不要在同一会话上并发调用 `push` / `finish`。
    pub fn new_session(&self, options: VadOptions) -> FireRedVadSession {
        FireRedVadSession {
            weights: Arc::clone(&self.stream_weights),
            options,
            channels: HashMap::new(),
            resamplers: HashMap::new(),
        }
    }

    pub fn detect(&self, waveform: &Waveform, options: &VadOptions) -> Result<Vec<TimeSpan>> {
        validate_waveform(waveform)?;

        let feats = self.offline_weights.frontend.extract(&waveform.samples)?;
        let [frames, feat_dim] = feats.dims();
        if feat_dim != INPUT_DIM {
            bail!("FireRedVAD expects feature dim {INPUT_DIM}, got {feat_dim}");
        }
        if frames == 0 {
            return Ok(Vec::new());
        }

        let probs = self.offline_weights.forward_probs(feats)?;
        Ok(FireRedVadPostprocessor::from_options(options).process_to_segments(&probs, waveform))
    }

    /// 按声道检测并把 `speech` 活动写进 [`Audio`] 的 prediction timeline。
    ///
    /// # Errors
    ///
    /// 解码、重采样、推理或写入标注失败时返回错误。
    pub fn annotate(&self, audio: &mut Audio, options: &VadOptions) -> Result<()> {
        annotate_audio(audio, |waveform| self.detect(waveform, options))
    }

    pub fn detect_with_timing(
        &self,
        waveform: &Waveform,
        options: &VadOptions,
    ) -> Result<FireRedVadDetection> {
        validate_waveform(waveform)?;

        let mut timing = FireRedVadTiming::default();
        let frontend_start = Instant::now();
        let feats = self.offline_weights.frontend.extract(&waveform.samples)?;
        timing.frontend_seconds = frontend_start.elapsed().as_secs_f64();
        let [frames, feat_dim] = feats.dims();
        timing.frames = frames;
        if feat_dim != INPUT_DIM {
            bail!("FireRedVAD expects feature dim {INPUT_DIM}, got {feat_dim}");
        }
        if frames == 0 {
            return Ok(FireRedVadDetection {
                segments: Vec::new(),
                frame_scores: Vec::new(),
                timing,
            });
        }

        let forward_start = Instant::now();
        let probs = self.offline_weights.forward_probs(feats)?;
        timing.forward_seconds = forward_start.elapsed().as_secs_f64();

        let post_start = Instant::now();
        let segments =
            FireRedVadPostprocessor::from_options(options).process_to_segments(&probs, waveform);
        timing.postprocess_seconds = post_start.elapsed().as_secs_f64();

        Ok(FireRedVadDetection {
            segments,
            frame_scores: probs,
            timing,
        })
    }
}

impl FireRedVadSession {
    /// 标注已经从 `stream` 拉下来的一块音频，并把新产生的 activity 写进 timeline。
    ///
    /// 每个声道使用独立推理状态。源采样率不是 16 kHz 时在内部做有状态重采样。
    /// 最后一块会 flush 该声道。返回本块新写出的 span，便于立刻使用中间结果。
    ///
    /// # Errors
    ///
    /// 重采样、推理或写入标注失败时返回错误。
    pub fn annotate(
        &mut self,
        stream: &mut AudioStream,
        chunk: &AudioChunk,
    ) -> Result<Vec<TimeSpan>> {
        stream.annotate_activity_chunk(chunk, |channel, waveform, is_final| {
            self.annotate_waveform(channel, waveform, is_final)
        })
    }

    /// 处理一块指定声道的流式波形，不写入 timeline。
    ///
    /// `is_final` 时冲刷该声道会话。采样率由模型在内部重采样到 16 kHz。
    ///
    /// # Errors
    ///
    /// 采样率为 0、重采样或推理失败时返回错误。
    pub fn annotate_waveform(
        &mut self,
        channel: AudioChannel,
        waveform: &Waveform,
        is_final: bool,
    ) -> Result<Vec<TimeSpan>> {
        let prepared = prepare_stream_16k(waveform, is_final, &mut self.resamplers, channel)?;
        let input = match prepared.as_ref() {
            Some(wave) if wave.samples.is_empty() && !is_final => return Ok(Vec::new()),
            Some(wave) => wave,
            None => waveform,
        };
        let mut spans = self.push_channel(channel, &input.samples, input.sample_rate)?;
        if is_final {
            spans.extend(self.finish_channel(channel)?);
        }
        Ok(spans)
    }

    pub fn push(&mut self, samples: &[f32], sample_rate: u32) -> Result<Vec<TimeSpan>> {
        self.push_channel(AudioChannel::Mono, samples, sample_rate)
    }

    /// Process a chunk and return only the scores and segments produced by it.
    /// Scores from this method are not retained in the legacy `frame_scores()` buffer.
    pub fn push_with_scores(
        &mut self,
        samples: &[f32],
        sample_rate: u32,
    ) -> Result<FireRedVadBatch> {
        self.push_channel_with_scores(AudioChannel::Mono, samples, sample_rate)
    }

    /// Flush the last scores and segments, then reset the stream for reuse.
    pub fn finish_with_scores(&mut self) -> Result<FireRedVadBatch> {
        let batch = self.finish_channel_with_scores(AudioChannel::Mono)?;
        self.reset();
        Ok(batch)
    }

    pub fn finish(&mut self) -> Result<Vec<TimeSpan>> {
        Ok(self.finish_with_scores()?.segments)
    }

    pub fn reset(&mut self) {
        self.channels.clear();
        self.resamplers.clear();
    }

    pub fn frame_scores(&self) -> &[f32] {
        self.channels
            .get(&AudioChannel::Mono)
            .map(|channel| channel.frame_scores.as_slice())
            .unwrap_or(&[])
    }

    pub fn options(&self) -> &VadOptions {
        &self.options
    }

    fn channel_mut(&mut self, channel: AudioChannel) -> &mut FireRedVadChannel {
        if !self.channels.contains_key(&channel) {
            let inner = FireRedVadChannel::new(&self.weights, &self.options);
            self.channels.insert(channel, inner);
        }
        self.channels
            .get_mut(&channel)
            .expect("channel session inserted")
    }

    fn push_channel(
        &mut self,
        channel: AudioChannel,
        samples: &[f32],
        sample_rate: u32,
    ) -> Result<Vec<TimeSpan>> {
        let batch = self.push_channel_with_scores(channel, samples, sample_rate)?;
        self.channel_mut(channel)
            .frame_scores
            .extend(batch.frame_scores);
        Ok(batch.segments)
    }

    fn push_channel_with_scores(
        &mut self,
        channel: AudioChannel,
        samples: &[f32],
        sample_rate: u32,
    ) -> Result<FireRedVadBatch> {
        if sample_rate != SAMPLE_RATE {
            bail!("FireRedVAD expects 16kHz mono audio, got sample_rate={sample_rate}");
        }
        let weights = Arc::clone(&self.weights);
        self.channel_mut(channel).push(&weights, samples)
    }

    fn finish_channel(&mut self, channel: AudioChannel) -> Result<Vec<TimeSpan>> {
        Ok(self.finish_channel_with_scores(channel)?.segments)
    }

    fn finish_channel_with_scores(&mut self, channel: AudioChannel) -> Result<FireRedVadBatch> {
        let weights = Arc::clone(&self.weights);
        Ok(self
            .channels
            .remove(&channel)
            .map(|mut inner| inner.finish(&weights))
            .transpose()?
            .unwrap_or_default())
    }
}

impl FireRedVadChannel {
    fn new(weights: &FireRedVadWeights, options: &VadOptions) -> Self {
        Self {
            feature_stream: weights.frontend.new_stream(),
            caches: weights.zero_caches(),
            postprocessor: FireRedStreamVadPostprocessor::from_options(options),
            frame_scores: Vec::new(),
        }
    }

    fn push(&mut self, weights: &FireRedVadWeights, samples: &[f32]) -> Result<FireRedVadBatch> {
        let feats = self.feature_stream.push(samples)?;
        self.predict(weights, feats)
    }

    fn finish(&mut self, weights: &FireRedVadWeights) -> Result<FireRedVadBatch> {
        let feats = self.feature_stream.finish()?;
        let mut batch = self.predict(weights, feats)?;
        batch.segments.extend(self.postprocessor.finish());
        Ok(batch)
    }

    fn predict(
        &mut self,
        weights: &FireRedVadWeights,
        feats: Tensor<2>,
    ) -> Result<FireRedVadBatch> {
        let [frames, feat_dim] = feats.dims();
        if feat_dim != INPUT_DIM {
            bail!("FireRedVAD expects feature dim {INPUT_DIM}, got {feat_dim}");
        }
        let first_frame_index = self.postprocessor.frame_cnt;
        let frame_scores = if frames == 0 {
            Vec::new()
        } else {
            weights.forward_probs_streaming(feats, &mut self.caches)?
        };
        Ok(FireRedVadBatch {
            first_frame_index,
            segments: self.postprocessor.process_probs(&frame_scores),
            frame_scores,
        })
    }
}

struct FireRedVadWeights {
    frontend: FireRedFrontend,
    fc1: BurnLinear,
    fc2: BurnLinear,
    fsmn1: FireRedFsmn,
    blocks: Vec<FireRedDfsmnBlock>,
    dnn: BurnLinear,
    out: BurnLinear,
}

struct FireRedModelDirs {
    offline: PathBuf,
    stream: PathBuf,
}

impl FireRedModelDirs {
    fn from_path(model_dir: &Path) -> Result<Self> {
        if model_dir.join("VAD").is_dir() || model_dir.join("Stream-VAD").is_dir() {
            let offline = model_dir.join("VAD");
            let stream = model_dir.join("Stream-VAD");
            validate_model_dir(&offline)?;
            validate_model_dir(&stream)?;
            return Ok(Self { offline, stream });
        }

        validate_model_dir(model_dir)?;
        Ok(Self {
            offline: model_dir.to_path_buf(),
            stream: model_dir.to_path_buf(),
        })
    }
}

struct FireRedDfsmnBlock {
    fc1: BurnLinear,
    fc2: BurnLinear,
    fsmn: FireRedFsmn,
}

struct FireRedFsmn {
    lookback_tensor: Tensor<3>,
    memory_tensor: Option<Tensor<3>>,
    lookback_weight: Vec<f32>,
}

struct BurnLinear {
    weight_t: Tensor<2>,
    bias: Option<Tensor<1>>,
    in_dim: usize,
    out_dim: usize,
}

impl FireRedVadWeights {
    fn load(model_dir: &Path) -> Result<Self> {
        let device = Device::flex();
        let frontend = FireRedFrontend::new(&model_dir.join("cmvn.ark"))?;
        let reader =
            PytorchReader::with_top_level_key(model_dir.join("model.pth.tar"), "model_state_dict")
                .with_context(|| {
                    format!(
                        "failed to load FireRedVAD model from {}",
                        model_dir.display()
                    )
                })?;
        let prefix = "dfsmn";
        let fc1 = BurnLinear::load(&reader, &device, &format!("{prefix}.fc1.0"), true)?;
        let fc2 = BurnLinear::load(&reader, &device, &format!("{prefix}.fc2.0"), true)?;
        let fsmn1 = FireRedFsmn::load(&reader, &device, &format!("{prefix}.fsmn1"))?;
        let mut blocks = Vec::with_capacity(BLOCKS - 1);
        for idx in 0..BLOCKS - 1 {
            blocks.push(FireRedDfsmnBlock {
                fc1: BurnLinear::load(
                    &reader,
                    &device,
                    &format!("{prefix}.fsmns.{idx}.fc1.0"),
                    true,
                )?,
                fc2: BurnLinear::load(
                    &reader,
                    &device,
                    &format!("{prefix}.fsmns.{idx}.fc2"),
                    false,
                )?,
                fsmn: FireRedFsmn::load(&reader, &device, &format!("{prefix}.fsmns.{idx}.fsmn"))?,
            });
        }
        Ok(Self {
            frontend,
            fc1,
            fc2,
            fsmn1,
            blocks,
            dnn: BurnLinear::load(&reader, &device, &format!("{prefix}.dnns.0"), true)?,
            out: BurnLinear::load(&reader, &device, "out", true)?,
        })
    }

    fn forward_probs(&self, feats: Tensor<2>) -> Result<Vec<f32>> {
        let [frames, dim] = feats.dims();
        if dim != INPUT_DIM {
            bail!("FireRedVAD expects feature dim {INPUT_DIM}, got {dim}");
        }
        let mut x = self.fc1.forward(feats, true)?;
        x = self.fc2.forward(x, true)?;
        x = self.fsmn1.forward(x)?;
        for block in &self.blocks {
            x = block.forward(x)?;
        }
        x = self.dnn.forward(x, true)?;
        x = self.out.forward(x, false)?;
        let probs = burn::tensor::activation::sigmoid(x);
        let data = probs
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("FireRedVAD output tensor data");
        if data.len() != frames {
            bail!(
                "FireRedVAD expected {frames} probabilities, got {}",
                data.len()
            );
        }
        Ok(data)
    }

    fn forward_probs_streaming(
        &self,
        feats: Tensor<2>,
        caches: &mut [Vec<f32>],
    ) -> Result<Vec<f32>> {
        if caches.len() != self.fsmn_count() {
            bail!(
                "FireRedVAD expected {} FSMN caches, got {}",
                self.fsmn_count(),
                caches.len()
            );
        }
        let [frames, dim] = feats.dims();
        if dim != INPUT_DIM {
            bail!("FireRedVAD expects feature dim {INPUT_DIM}, got {dim}");
        }
        if frames == 0 {
            return Ok(Vec::new());
        }
        let mut x = self.fc1.forward(feats, true)?;
        x = self.fc2.forward(x, true)?;
        x = self.fsmn1.forward_streaming(x, &mut caches[0])?;
        for (idx, block) in self.blocks.iter().enumerate() {
            x = block.forward_streaming(x, &mut caches[idx + 1])?;
        }
        x = self.dnn.forward(x, true)?;
        x = self.out.forward(x, false)?;
        let probs = burn::tensor::activation::sigmoid(x);
        let data = probs
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("FireRedVAD streaming output tensor data");
        if data.len() != frames {
            bail!(
                "FireRedVAD expected {frames} streaming probabilities, got {}",
                data.len()
            );
        }
        Ok(data)
    }

    fn zero_caches(&self) -> Vec<Vec<f32>> {
        (0..self.fsmn_count())
            .map(|_| vec![0.0; PROJ_DIM * (FSMN_ORDER - 1)])
            .collect()
    }

    fn fsmn_count(&self) -> usize {
        1 + self.blocks.len()
    }
}

impl FireRedDfsmnBlock {
    fn forward(&self, input: Tensor<2>) -> Result<Tensor<2>> {
        let residual = input.clone();
        let mut x = self.fc1.forward(input, true)?;
        x = self.fc2.forward(x, false)?;
        Ok(self.fsmn.forward(x)? + residual)
    }

    fn forward_streaming(&self, input: Tensor<2>, cache: &mut Vec<f32>) -> Result<Tensor<2>> {
        let residual = input.clone();
        let mut x = self.fc1.forward(input, true)?;
        x = self.fc2.forward(x, false)?;
        Ok(self.fsmn.forward_streaming(x, cache)? + residual)
    }
}

impl FireRedFsmn {
    fn load(reader: &PytorchReader, device: &Device, prefix: &str) -> Result<Self> {
        let lookback_key = format!("{prefix}.lookback_filter.weight");
        let lookahead_key = format!("{prefix}.lookahead_filter.weight");
        let lookback_raw = load_fsmn_raw(reader, &lookback_key)?;
        let lookback_tensor = fsmn_tensor(lookback_raw.clone(), device);
        let lookback_weight = transpose_fsmn_weight(&lookback_raw);
        let memory_tensor = if reader.get(&lookahead_key).is_some() {
            let lookahead_raw = load_fsmn_raw(reader, &lookahead_key)?;
            Some(combined_fsmn_tensor(&lookback_raw, &lookahead_raw, device))
        } else {
            None
        };
        Ok(Self {
            lookback_tensor,
            memory_tensor,
            lookback_weight,
        })
    }

    fn forward(&self, input: Tensor<2>) -> Result<Tensor<2>> {
        let [frames, proj_dim] = input.dims();
        if proj_dim != PROJ_DIM {
            bail!("unexpected FireRed FSMN input shape: {:?}", input.dims());
        }
        if frames > 1
            && let Some(memory_tensor) = &self.memory_tensor
        {
            let x = input.swap_dims(0, 1).reshape([1, PROJ_DIM, frames]);
            let memory = conv1d(
                x,
                memory_tensor.clone(),
                None,
                ConvOptions::new([1], [FSMN_ORDER * 2 - 1], [1], PROJ_DIM),
            )
            .slice([0..1, 0..PROJ_DIM, FSMN_ORDER..FSMN_ORDER + frames])
            .reshape([PROJ_DIM, frames])
            .swap_dims(0, 1);
            return Ok(memory);
        }
        let x = input.clone().swap_dims(0, 1).reshape([1, PROJ_DIM, frames]);
        let lookback = conv1d(
            x.clone(),
            self.lookback_tensor.clone(),
            None,
            ConvOptions::new([1], [FSMN_ORDER - 1], [1], PROJ_DIM),
        );
        let lookback = lookback
            .slice([0..1, 0..PROJ_DIM, 0..frames])
            .reshape([PROJ_DIM, frames])
            .swap_dims(0, 1);
        Ok(input + lookback)
    }

    fn forward_streaming(&self, input: Tensor<2>, cache: &mut Vec<f32>) -> Result<Tensor<2>> {
        let [frames, proj_dim] = input.dims();
        if proj_dim != PROJ_DIM {
            bail!(
                "unexpected FireRed streaming FSMN input shape: {:?}",
                input.dims()
            );
        }
        let cache_frames = FSMN_ORDER - 1;
        if cache.len() != cache_frames * PROJ_DIM {
            bail!(
                "unexpected FireRed streaming cache length: {}, expected {}",
                cache.len(),
                cache_frames * PROJ_DIM
            );
        }
        let device = input.device();
        let input_data = input.into_data().convert::<f32>().try_into_vec::<f32>()?;
        let mut output = input_data.clone();
        apply_fsmn_streaming_lookback(
            &input_data,
            &mut output,
            frames,
            cache,
            &self.lookback_weight,
        );
        update_fsmn_cache(&input_data, frames, cache);
        Ok(Tensor::<2>::from_data(
            TensorData::new(output, [frames, PROJ_DIM]),
            &device,
        ))
    }
}

fn apply_fsmn_streaming_lookback(
    input: &[f32],
    output: &mut [f32],
    frames: usize,
    cache: &[f32],
    weight: &[f32],
) {
    let cache_frames = FSMN_ORDER - 1;
    for frame in 0..frames {
        let extended_frame = cache_frames + frame;
        let output_base = frame * PROJ_DIM;
        for kernel in 0..FSMN_ORDER {
            let source_frame = extended_frame + kernel - (FSMN_ORDER - 1);
            let weight_base = kernel * PROJ_DIM;
            if source_frame < cache_frames {
                let cache_base = source_frame * PROJ_DIM;
                for channel in 0..PROJ_DIM {
                    output[output_base + channel] +=
                        weight[weight_base + channel] * cache[cache_base + channel];
                }
            } else {
                let input_base = (source_frame - cache_frames) * PROJ_DIM;
                for channel in 0..PROJ_DIM {
                    output[output_base + channel] +=
                        weight[weight_base + channel] * input[input_base + channel];
                }
            }
        }
    }
}

fn update_fsmn_cache(input: &[f32], frames: usize, cache: &mut Vec<f32>) {
    let cache_frames = FSMN_ORDER - 1;
    if frames >= cache_frames {
        let start = (frames - cache_frames) * PROJ_DIM;
        cache.copy_from_slice(&input[start..start + cache_frames * PROJ_DIM]);
        return;
    }

    let keep_old_frames = cache_frames - frames;
    let mut next = Vec::with_capacity(cache_frames * PROJ_DIM);
    next.extend_from_slice(&cache[frames * PROJ_DIM..]);
    next.extend_from_slice(input);
    debug_assert_eq!(next.len(), keep_old_frames * PROJ_DIM + input.len());
    *cache = next;
}

impl BurnLinear {
    fn load(reader: &PytorchReader, device: &Device, prefix: &str, has_bias: bool) -> Result<Self> {
        let weight_key = format!("{prefix}.weight");
        let weight_shape = tensor_shape(reader, &weight_key)?;
        if weight_shape.len() != 2 {
            bail!("{weight_key} must be 2D, got {weight_shape:?}");
        }
        let out_dim = weight_shape[0];
        let in_dim = weight_shape[1];
        let weight = load_vec(reader, &weight_key)?;
        let mut weight_t = vec![0.0; weight.len()];
        for out_idx in 0..out_dim {
            for in_idx in 0..in_dim {
                weight_t[in_idx * out_dim + out_idx] = weight[out_idx * in_dim + in_idx];
            }
        }
        let bias = if has_bias {
            let bias = load_vec(reader, &format!("{prefix}.bias"))?;
            Some(Tensor::<1>::from_data(
                TensorData::new(bias, [out_dim]),
                device,
            ))
        } else {
            None
        };
        Ok(Self {
            weight_t: Tensor::<2>::from_data(TensorData::new(weight_t, [in_dim, out_dim]), device),
            bias,
            in_dim,
            out_dim,
        })
    }

    fn forward(&self, input: Tensor<2>, relu: bool) -> Result<Tensor<2>> {
        let [rows, in_dim] = input.dims();
        if in_dim != self.in_dim {
            bail!(
                "FireRedVAD linear expects input dim {}, got {in_dim}",
                self.in_dim
            );
        }
        let mut out = input.matmul(self.weight_t.clone());
        if let Some(bias) = &self.bias {
            out = out + bias.clone().unsqueeze_dim::<2>(0);
        }
        let [actual_rows, out_dim] = out.dims();
        if actual_rows != rows || out_dim != self.out_dim {
            bail!(
                "unexpected FireRedVAD linear output shape: {:?}",
                out.dims()
            );
        }
        if relu {
            Ok(burn::tensor::activation::relu(out))
        } else {
            Ok(out)
        }
    }
}

#[derive(Clone)]
struct FireRedFrontend {
    /// CMVN 均值，形状 `[1, INPUT_DIM]`。
    means: Tensor<2>,
    /// CMVN 逆标准差，形状 `[1, INPUT_DIM]`。
    inverse_std: Tensor<2>,
    device: Device,
    fbank: FbankExtractor,
}

struct FireRedFeatureStream {
    frontend: FireRedFrontend,
    fbank: FbankStream,
}

impl FireRedFrontend {
    fn new(cmvn_path: &Path) -> Result<Self> {
        let (means, inverse_std) = read_kaldi_binary_cmvn(cmvn_path)?;
        if means.len() != INPUT_DIM || inverse_std.len() != INPUT_DIM {
            bail!(
                "FireRedVAD CMVN expects {INPUT_DIM} dims, got means={} vars={}",
                means.len(),
                inverse_std.len()
            );
        }
        let device = Device::flex();
        // FireRedVAD 使用 Kaldi 默认的 povey 窗，而不是 FSMN 的 hamming 窗。
        let fbank = FbankExtractor::new(
            FbankOptions {
                sample_rate: SAMPLE_RATE,
                frame_length_ms: FRAME_LENGTH_MS as f32,
                frame_shift_ms: FRAME_SHIFT_MS as f32,
                num_mel_bins: INPUT_DIM,
                low_freq: 20.0,
                high_freq: 0.0,
                preemph_coeff: 0.97,
                remove_dc_offset: true,
                window_type: WindowType::Povey,
                round_to_power_of_two: true,
            },
            device.clone(),
        )?;
        Ok(Self {
            means: Tensor::<2>::from_data(TensorData::new(means, [1, INPUT_DIM]), &device),
            inverse_std: Tensor::<2>::from_data(
                TensorData::new(inverse_std, [1, INPUT_DIM]),
                &device,
            ),
            device,
            fbank,
        })
    }

    fn extract(&self, samples: &[f32]) -> Result<Tensor<2>> {
        let waveform = to_kaldi_scale(samples);
        Ok(self.apply_cmvn(self.fbank.compute(&waveform)))
    }

    fn new_stream(&self) -> FireRedFeatureStream {
        FireRedFeatureStream {
            frontend: self.clone(),
            fbank: FbankStream::new(&self.fbank),
        }
    }

    /// 对 fbank 特征做 `(feats - means) * inverse_std` 归一化。
    fn apply_cmvn(&self, feats: Tensor<2>) -> Tensor<2> {
        if feats.dims()[0] == 0 {
            return Tensor::<2>::zeros([0, INPUT_DIM], &self.device);
        }
        (feats - self.means.clone()) * self.inverse_std.clone()
    }
}

impl FireRedFeatureStream {
    fn push(&mut self, samples: &[f32]) -> Result<Tensor<2>> {
        let waveform = to_kaldi_scale(samples);
        let frames = self.fbank.push(&waveform);
        Ok(self.frontend.apply_cmvn(frames))
    }

    fn finish(&mut self) -> Result<Tensor<2>> {
        let frames = self.fbank.finish();
        Ok(self.frontend.apply_cmvn(frames))
    }
}

#[derive(Debug, Clone)]
struct FireRedVadPostprocessor {
    smooth_window_size: usize,
    prob_threshold: f32,
    min_speech_ms: u64,
    min_speech_frame: usize,
    max_speech_frame: usize,
    min_silence_frame: usize,
    merge_silence_frame: usize,
    extend_speech_frame: usize,
}

impl FireRedVadPostprocessor {
    fn from_options(options: &VadOptions) -> Self {
        Self {
            smooth_window_size: 5,
            prob_threshold: if options.threshold > 0.0 {
                options.threshold
            } else {
                DEFAULT_THRESHOLD
            },
            min_speech_ms: options.min_speech_ms,
            min_speech_frame: ms_to_frame_count(options.min_speech_ms),
            max_speech_frame: if options.max_segment_ms > 0 {
                ms_to_frame_count(options.max_segment_ms)
            } else {
                DEFAULT_MAX_SPEECH_FRAME
            },
            min_silence_frame: ms_to_frame_count(options.min_silence_ms),
            merge_silence_frame: 0,
            extend_speech_frame: 0,
        }
    }

    fn process_to_segments(&self, probs: &[f32], waveform: &Waveform) -> Vec<TimeSpan> {
        if probs.is_empty() {
            return Vec::new();
        }
        let smoothed = self.smooth_prob(probs);
        let binary = smoothed
            .iter()
            .map(|prob| usize::from(*prob >= self.prob_threshold))
            .collect::<Vec<_>>();
        let decisions = self.smooth_preds_with_state_machine(&binary);
        let decisions = self.fix_smooth_window_start(&decisions);
        let decisions = self.merge_short_silence_segments(&decisions);
        let decisions = self.extend_speech_segments(&decisions);
        let decisions = self.split_long_speech_segments(&decisions, probs);
        self.decision_to_segments(&decisions, waveform.duration_seconds())
    }

    fn smooth_prob(&self, probs: &[f32]) -> Vec<f32> {
        if self.smooth_window_size <= 1 {
            return probs.to_vec();
        }
        let mut out = vec![0.0; probs.len()];
        let mut sum = 0.0;
        for idx in 0..probs.len() {
            sum += probs[idx];
            if idx >= self.smooth_window_size {
                sum -= probs[idx - self.smooth_window_size];
            }
            out[idx] = sum / (idx + 1).min(self.smooth_window_size) as f32;
        }
        out
    }

    fn smooth_preds_with_state_machine(&self, binary: &[usize]) -> Vec<usize> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum State {
            Silence,
            PossibleSpeech,
            Speech,
            PossibleSilence,
        }

        let mut decisions = vec![0; binary.len()];
        let mut state = State::Silence;
        let mut speech_start = None;
        let mut silence_start = None;
        for (frame, is_speech) in binary.iter().copied().enumerate() {
            match state {
                State::Silence if is_speech == 1 => {
                    state = State::PossibleSpeech;
                    speech_start = Some(frame);
                }
                State::PossibleSpeech if is_speech == 1 => {
                    if frame - speech_start.unwrap_or(frame) >= self.min_speech_frame {
                        let start = speech_start.unwrap_or(frame);
                        state = State::Speech;
                        decisions[start..frame].fill(1);
                    }
                }
                State::PossibleSpeech => {
                    state = State::Silence;
                    speech_start = None;
                }
                State::Speech if is_speech == 0 => {
                    state = State::PossibleSilence;
                    silence_start = Some(frame);
                }
                State::PossibleSilence if is_speech == 0 => {
                    if frame - silence_start.unwrap_or(frame) >= self.min_silence_frame {
                        state = State::Silence;
                        speech_start = None;
                    }
                }
                State::PossibleSilence => {
                    state = State::Speech;
                    silence_start = None;
                }
                _ => {}
            }
            decisions[frame] = usize::from(matches!(state, State::Speech | State::PossibleSilence));
        }
        decisions
    }

    fn fix_smooth_window_start(&self, decisions: &[usize]) -> Vec<usize> {
        let mut out = decisions.to_vec();
        for frame in 1..decisions.len() {
            if decisions[frame - 1] == 0 && decisions[frame] == 1 {
                out[frame.saturating_sub(self.smooth_window_size)..frame].fill(1);
            }
        }
        out
    }

    fn merge_short_silence_segments(&self, decisions: &[usize]) -> Vec<usize> {
        if self.merge_silence_frame == 0 {
            return decisions.to_vec();
        }
        let mut out = decisions.to_vec();
        let mut silence_start = None;
        for frame in 1..decisions.len() {
            if decisions[frame - 1] == 1 && decisions[frame] == 0 && silence_start.is_none() {
                silence_start = Some(frame);
            } else if decisions[frame - 1] == 0
                && decisions[frame] == 1
                && let Some(start) = silence_start.take()
            {
                let silence_frames = frame - start;
                if silence_frames < self.merge_silence_frame {
                    out[start..frame].fill(1);
                }
            }
        }
        out
    }

    fn extend_speech_segments(&self, decisions: &[usize]) -> Vec<usize> {
        if self.extend_speech_frame == 0 {
            return decisions.to_vec();
        }
        let mut out = decisions.to_vec();
        for (frame, decision) in decisions.iter().copied().enumerate() {
            if decision == 1 {
                let start = frame.saturating_sub(self.extend_speech_frame);
                let end = (frame + self.extend_speech_frame + 1).min(decisions.len());
                out[start..end].fill(1);
            }
        }
        out
    }

    fn split_long_speech_segments(&self, decisions: &[usize], probs: &[f32]) -> Vec<usize> {
        let mut out = decisions.to_vec();
        let mut speech_start = None;
        for (frame, decision) in decisions.iter().copied().enumerate() {
            if decision == 1 && speech_start.is_none() {
                speech_start = Some(frame);
            } else if decision == 0
                && let Some(start) = speech_start.take()
            {
                self.split_long_speech_segment(&mut out, probs, start, frame);
            }
        }
        if let Some(start) = speech_start {
            self.split_long_speech_segment(&mut out, probs, start, decisions.len());
        }
        out
    }

    fn split_long_speech_segment(
        &self,
        decisions: &mut [usize],
        probs: &[f32],
        start: usize,
        end: usize,
    ) {
        let end = end.min(probs.len()).min(decisions.len());
        if start < end && end.saturating_sub(start) > self.max_speech_frame {
            for split in self.find_split_points(&probs[start..end]) {
                decisions[start + split] = 0;
            }
        }
    }

    fn find_split_points(&self, probs: &[f32]) -> Vec<usize> {
        let mut splits = Vec::new();
        let mut start = 0usize;
        while probs.len().saturating_sub(start) > self.max_speech_frame {
            let window_start = start + self.max_speech_frame / 2;
            let window_end = start + self.max_speech_frame;
            let min_idx = probs[window_start..window_end]
                .iter()
                .enumerate()
                .min_by(|(_, lhs), (_, rhs)| lhs.total_cmp(rhs))
                .map(|(idx, _)| window_start + idx)
                .unwrap_or(window_start);
            splits.push(min_idx);
            start = min_idx + 1;
        }
        splits
    }

    fn decision_to_segments(&self, decisions: &[usize], wav_dur_seconds: f64) -> Vec<TimeSpan> {
        self.decision_to_seconds(decisions, wav_dur_seconds)
            .into_iter()
            .map(|(start, end)| {
                speech_span(
                    (start * 1000.0).round() as usize,
                    (end * 1000.0).round() as usize,
                    self.prob_threshold,
                    FIRERED_VAD_SOURCE,
                )
            })
            .filter(|segment| segment.range.duration() as u64 >= self.min_speech_ms)
            .collect()
    }

    fn decision_to_seconds(&self, decisions: &[usize], wav_dur_seconds: f64) -> Vec<(f64, f64)> {
        let mut segments = Vec::new();
        let mut speech_start = None;
        for (frame, decision) in decisions.iter().copied().enumerate() {
            if decision == 1 && speech_start.is_none() {
                speech_start = Some(frame);
            } else if decision == 0 && speech_start.is_some() {
                let start = speech_start.take().expect("speech start");
                segments.push((start as f64 * 0.010, frame as f64 * 0.010));
            }
        }
        if let Some(start) = speech_start {
            let end = (decisions.len() as f64 * 0.010 + 0.025).min(wav_dur_seconds);
            segments.push((start as f64 * 0.010, end));
        }
        segments
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FireRedStreamVadState {
    Silence,
    PossibleSpeech,
    Speech,
    PossibleSilence,
}

#[derive(Debug, Clone)]
struct FireRedStreamVadPostprocessor {
    smooth_window_size: usize,
    speech_threshold: f32,
    pad_start_frame: usize,
    min_speech_frame: usize,
    max_speech_frame: usize,
    min_silence_frame: usize,
    frame_cnt: usize,
    smooth_window: VecDeque<f32>,
    smooth_window_sum: f32,
    state: FireRedStreamVadState,
    speech_cnt: usize,
    silence_cnt: usize,
    hit_max_speech: bool,
    last_speech_start_frame: Option<usize>,
    last_speech_end_frame: Option<usize>,
}

impl FireRedStreamVadPostprocessor {
    fn from_options(options: &VadOptions) -> Self {
        let smooth_window_size = STREAM_DEFAULT_SMOOTH_WINDOW_SIZE;
        Self {
            smooth_window_size,
            speech_threshold: if options.threshold > 0.0 {
                options.threshold
            } else {
                0.5
            },
            pad_start_frame: STREAM_DEFAULT_PAD_START_FRAME,
            min_speech_frame: ms_to_frame_count(options.min_speech_ms),
            max_speech_frame: if options.max_segment_ms > 0 {
                ms_to_frame_count(options.max_segment_ms)
            } else {
                DEFAULT_MAX_SPEECH_FRAME
            },
            min_silence_frame: ms_to_frame_count(options.min_silence_ms),
            frame_cnt: 0,
            smooth_window: VecDeque::new(),
            smooth_window_sum: 0.0,
            state: FireRedStreamVadState::Silence,
            speech_cnt: 0,
            silence_cnt: 0,
            hit_max_speech: false,
            last_speech_start_frame: None,
            last_speech_end_frame: None,
        }
    }

    fn process_probs(&mut self, probs: &[f32]) -> Vec<TimeSpan> {
        probs
            .iter()
            .filter_map(|prob| self.process_one_frame(*prob))
            .collect()
    }

    fn process_one_frame(&mut self, raw_prob: f32) -> Option<TimeSpan> {
        self.frame_cnt += 1;
        let smoothed_prob = self.smooth_prob(raw_prob.clamp(0.0, 1.0));
        let is_speech = smoothed_prob >= self.speech_threshold;
        self.state_transition(is_speech)
    }

    fn finish(&mut self) -> Vec<TimeSpan> {
        self.last_speech_start_frame
            .take()
            .and_then(|start| self.segment_from_frames(start, self.frame_cnt))
            .into_iter()
            .collect()
    }

    fn smooth_prob(&mut self, prob: f32) -> f32 {
        if self.smooth_window_size <= 1 {
            return prob;
        }
        self.smooth_window.push_back(prob);
        self.smooth_window_sum += prob;
        if self.smooth_window.len() > self.smooth_window_size
            && let Some(left) = self.smooth_window.pop_front()
        {
            self.smooth_window_sum -= left;
        }
        self.smooth_window_sum / self.smooth_window.len() as f32
    }

    fn state_transition(&mut self, is_speech: bool) -> Option<TimeSpan> {
        if self.hit_max_speech {
            self.last_speech_start_frame = Some(self.frame_cnt);
            self.hit_max_speech = false;
        }

        match self.state {
            FireRedStreamVadState::Silence => {
                if is_speech {
                    self.state = FireRedStreamVadState::PossibleSpeech;
                    self.speech_cnt += 1;
                } else {
                    self.silence_cnt += 1;
                    self.speech_cnt = 0;
                }
            }
            FireRedStreamVadState::PossibleSpeech => {
                if is_speech {
                    self.speech_cnt += 1;
                    if self.speech_cnt >= self.min_speech_frame {
                        self.state = FireRedStreamVadState::Speech;
                        let previous_end = self.last_speech_end_frame.unwrap_or(0);
                        let start = self
                            .frame_cnt
                            .saturating_sub(self.speech_cnt)
                            .saturating_add(1)
                            .saturating_sub(self.pad_start_frame)
                            .max(1)
                            .max(previous_end.saturating_add(1));
                        self.last_speech_start_frame = Some(start);
                        self.silence_cnt = 0;
                    }
                } else {
                    self.state = FireRedStreamVadState::Silence;
                    self.silence_cnt = 1;
                    self.speech_cnt = 0;
                }
            }
            FireRedStreamVadState::Speech => {
                self.speech_cnt += 1;
                if is_speech {
                    self.silence_cnt = 0;
                    if self.speech_cnt >= self.max_speech_frame {
                        return self.close_current_segment(true);
                    }
                } else {
                    self.state = FireRedStreamVadState::PossibleSilence;
                    self.silence_cnt += 1;
                }
            }
            FireRedStreamVadState::PossibleSilence => {
                self.speech_cnt += 1;
                if is_speech {
                    self.state = FireRedStreamVadState::Speech;
                    self.silence_cnt = 0;
                    if self.speech_cnt >= self.max_speech_frame {
                        return self.close_current_segment(true);
                    }
                } else {
                    self.silence_cnt += 1;
                    if self.silence_cnt >= self.min_silence_frame {
                        self.state = FireRedStreamVadState::Silence;
                        let segment = self.close_current_segment(false);
                        self.speech_cnt = 0;
                        return segment;
                    }
                }
            }
        }
        None
    }

    fn close_current_segment(&mut self, hit_max_speech: bool) -> Option<TimeSpan> {
        self.hit_max_speech = hit_max_speech;
        self.speech_cnt = 0;
        let start = self.last_speech_start_frame.take()?;
        let end = self.frame_cnt;
        self.last_speech_end_frame = Some(end);
        self.segment_from_frames(start, end)
    }

    fn segment_from_frames(&self, start_frame: usize, end_frame: usize) -> Option<TimeSpan> {
        let start_ms = start_frame.saturating_sub(1) as u64 * FRAME_SHIFT_MS;
        let end_ms = end_frame.saturating_sub(1) as u64 * FRAME_SHIFT_MS;
        if end_ms.saturating_sub(start_ms) < self.min_speech_frame as u64 * FRAME_SHIFT_MS {
            return None;
        }
        Some(speech_span(
            start_ms as usize,
            end_ms as usize,
            self.speech_threshold,
            FIRERED_VAD_SOURCE,
        ))
    }
}

fn ms_to_frame_count(ms: u64) -> usize {
    ms.div_ceil(FRAME_SHIFT_MS).max(1) as usize
}

fn validate_waveform(waveform: &Waveform) -> Result<()> {
    if waveform.sample_rate != SAMPLE_RATE {
        bail!(
            "FireRedVAD expects 16kHz mono audio, got sample_rate={}",
            waveform.sample_rate
        );
    }
    if waveform.channels != 1 {
        bail!(
            "FireRedVAD expects mono audio, got channels={}",
            waveform.channels
        );
    }
    Ok(())
}

fn validate_model_dir(model_dir: &Path) -> Result<()> {
    if !model_dir.is_dir() {
        bail!(
            "FireRedVAD model path is not a directory: {}",
            model_dir.display()
        );
    }
    for name in ["cmvn.ark", "model.pth.tar"] {
        let path = model_dir.join(name);
        let meta = std::fs::metadata(&path)
            .with_context(|| format!("failed to stat {}", path.display()))?;
        if !meta.is_file() || meta.len() == 0 {
            bail!("FireRedVAD model file missing or empty: {}", path.display());
        }
    }
    Ok(())
}

fn modelscope_snapshot_dir(cache_dir: &Path, repo_id: &str, revision: &str) -> PathBuf {
    cache_dir
        .join("models")
        .join(repo_id.replace('/', "--"))
        .join("snapshots")
        .join(revision)
}

fn tensor_shape(reader: &PytorchReader, key: &str) -> Result<Vec<usize>> {
    Ok(reader
        .get(key)
        .ok_or_else(|| anyhow::anyhow!("missing tensor {key}"))?
        .shape()
        .to_vec())
}

fn load_vec(reader: &PytorchReader, key: &str) -> Result<Vec<f32>> {
    let snapshot = reader
        .get(key)
        .ok_or_else(|| anyhow::anyhow!("missing tensor {key}"))?;
    if snapshot.dtype() != DType::F32 {
        bail!("{key} must be F32, got {:?}", snapshot.dtype());
    }
    // pytorch-reader 返回 native-endian 的连续 f32 字节。
    let bytes = snapshot
        .read()
        .with_context(|| format!("failed to read tensor {key}"))?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_ne_bytes(*chunk))
        .collect())
}

fn load_fsmn_raw(reader: &PytorchReader, key: &str) -> Result<Vec<f32>> {
    let shape = tensor_shape(reader, key)?;
    if shape != [PROJ_DIM, 1, FSMN_ORDER] {
        bail!("{key} must have shape [{PROJ_DIM}, 1, {FSMN_ORDER}], got {shape:?}");
    }
    load_vec(reader, key)
}

fn fsmn_tensor(raw: Vec<f32>, device: &Device) -> Tensor<3> {
    Tensor::<3>::from_data(TensorData::new(raw, [PROJ_DIM, 1, FSMN_ORDER]), device)
}

fn combined_fsmn_tensor(lookback: &[f32], lookahead: &[f32], device: &Device) -> Tensor<3> {
    let mut combined = vec![0.0; PROJ_DIM * FSMN_ORDER * 2];
    for channel in 0..PROJ_DIM {
        let lookback_base = channel * FSMN_ORDER;
        let combined_base = channel * FSMN_ORDER * 2;
        combined[combined_base..combined_base + FSMN_ORDER]
            .copy_from_slice(&lookback[lookback_base..lookback_base + FSMN_ORDER]);
        combined[combined_base + FSMN_ORDER - 1] += 1.0;
        combined[combined_base + FSMN_ORDER..combined_base + FSMN_ORDER * 2]
            .copy_from_slice(&lookahead[lookback_base..lookback_base + FSMN_ORDER]);
    }
    Tensor::<3>::from_data(
        TensorData::new(combined, [PROJ_DIM, 1, FSMN_ORDER * 2]),
        device,
    )
}

fn transpose_fsmn_weight(raw: &[f32]) -> Vec<f32> {
    let mut transposed = vec![0.0; raw.len()];
    for channel in 0..PROJ_DIM {
        for kernel in 0..FSMN_ORDER {
            transposed[kernel * PROJ_DIM + channel] = raw[channel * FSMN_ORDER + kernel];
        }
    }
    transposed
}

fn read_kaldi_binary_cmvn(path: &Path) -> Result<(Vec<f32>, Vec<f32>)> {
    let bytes =
        std::fs::read(path).with_context(|| format!("failed to read CMVN {}", path.display()))?;
    if bytes.len() < 16 || bytes[0] != 0 || &bytes[1..4] != b"BDM" {
        bail!("unsupported FireRedVAD CMVN format: {}", path.display());
    }
    let mut offset = 4usize;
    if bytes.get(offset) == Some(&b' ') {
        offset += 1;
    }
    let rows = read_kaldi_i32(&bytes, &mut offset)? as usize;
    let cols = read_kaldi_i32(&bytes, &mut offset)? as usize;
    if rows != 2 || cols != INPUT_DIM + 1 {
        bail!("unexpected FireRedVAD CMVN shape {rows}x{cols}");
    }
    let need = rows * cols * 8;
    if bytes.len() < offset + need {
        bail!("truncated FireRedVAD CMVN matrix: {}", path.display());
    }
    let mut values = Vec::with_capacity(rows * cols);
    for chunk in bytes[offset..offset + need].chunks_exact(8) {
        values.push(f64::from_le_bytes(chunk.try_into().expect("8 bytes")));
    }
    let count = values[INPUT_DIM].max(1.0);
    let mut means = Vec::with_capacity(INPUT_DIM);
    let mut inverse_std = Vec::with_capacity(INPUT_DIM);
    for dim in 0..INPUT_DIM {
        let mean = values[dim] / count;
        let variance = (values[cols + dim] / count - mean * mean).max(1e-20);
        means.push(mean as f32);
        inverse_std.push((1.0 / variance.sqrt()) as f32);
    }
    Ok((means, inverse_std))
}

fn read_kaldi_i32(bytes: &[u8], offset: &mut usize) -> Result<i32> {
    if bytes.get(*offset) != Some(&4) || *offset + 5 > bytes.len() {
        bail!("invalid Kaldi binary int marker");
    }
    *offset += 1;
    let value = i32::from_le_bytes(bytes[*offset..*offset + 4].try_into().expect("4 bytes"));
    *offset += 4;
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::golden;

    /// 定位本地已缓存的 FireRedVAD 模型；未下载时返回 `None`，测试跳过。
    fn default_model_path() -> Option<PathBuf> {
        let snapshot = modelscope_snapshot_dir(
            &modelhub::modelscope::cache_dir(),
            DEFAULT_FIRERED_MODELSCOPE_REPO_ID,
            DEFAULT_FIRERED_MODELSCOPE_REVISION,
        );
        [
            std::env::var_os("VAD_BURN_FIRERED_MODEL_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| snapshot.clone()),
            snapshot,
            PathBuf::from("/workspace/data/models/asr/xukaituo/FireRedVAD"),
        ]
        .into_iter()
        .find(|path| path.join("VAD").is_dir() && path.join("Stream-VAD").is_dir())
    }

    fn workspace_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
    }

    /// 固定阈值与静音门限，保证快照可复现（与 `examples/firered_vad.rs` 一致）。
    fn golden_options() -> VadOptions {
        VadOptions {
            threshold: 0.8,
            min_silence_ms: 800,
            ..VadOptions::default()
        }
    }

    /// 按固定 chunk 长度做流式检测，与 benchmark 的切块方式一致。
    fn detect_streaming(
        model: &FireRedVadModel,
        waveform: &Waveform,
        options: &VadOptions,
        chunk_ms: u64,
    ) -> Result<Vec<TimeSpan>> {
        let mut session = model.new_session(options.clone());
        let chunk_samples = ((waveform.sample_rate as u64 * chunk_ms) / 1000).max(1) as usize;
        let mut segments = Vec::new();
        let mut offset = 0usize;
        while offset < waveform.samples.len() {
            let end = (offset + chunk_samples).min(waveform.samples.len());
            segments.extend(session.push(&waveform.samples[offset..end], waveform.sample_rate)?);
            offset = end;
        }
        segments.extend(session.finish()?);
        Ok(segments)
    }

    #[test]
    fn incremental_scores_precede_segment_close() -> Result<()> {
        let Some(model_dir) = default_model_path() else {
            eprintln!("skipping: FireRedVAD model not found");
            return Ok(());
        };
        let model = FireRedVadModel::from_pretrained(model_dir)?;
        let waveform = Waveform::from_path(&workspace_root().join("assets/vad_example.wav"))?;
        let options = golden_options();
        let mut session = model.new_session(options.clone());
        let mut legacy = model.new_session(options);
        let mut frame_count = 0;
        let mut scores_before_first_segment = false;

        for samples in waveform.samples[..3 * SAMPLE_RATE as usize].chunks(320) {
            let batch = session.push_with_scores(samples, SAMPLE_RATE)?;
            assert_eq!(batch.first_frame_index, frame_count);
            let legacy_segments = legacy.push(samples, SAMPLE_RATE)?;
            assert_eq!(
                golden::span_lines(&batch.segments),
                golden::span_lines(&legacy_segments)
            );
            frame_count += batch.frame_scores.len();
            assert_eq!(
                &legacy.frame_scores()[batch.first_frame_index..],
                batch.frame_scores
            );
            assert!(session.frame_scores().is_empty());
            if batch.segments.is_empty() && batch.frame_scores.iter().any(|&p| p >= 0.8) {
                scores_before_first_segment = true;
            }
        }

        assert!(scores_before_first_segment);
        let final_batch = session.finish_with_scores()?;
        assert_eq!(final_batch.first_frame_index, frame_count);
        assert_eq!(
            golden::span_lines(&final_batch.segments),
            golden::span_lines(&legacy.finish()?)
        );
        let next = session.push_with_scores(&waveform.samples[..640], SAMPLE_RATE)?;
        assert_eq!(next.first_frame_index, 0);
        assert!(!next.frame_scores.is_empty());
        Ok(())
    }

    /// 用示例音频锁定 FireRedVAD 的检测边界，防止特征层改动悄悄改变切分结果。
    ///
    /// 刷新基线（必须人工 review diff）：
    ///
    /// ```bash
    /// UPDATE_GOLDEN=1 cargo test --lib firered
    /// ```
    #[test]
    fn matches_golden_spans() -> Result<()> {
        let Some(model_dir) = default_model_path() else {
            eprintln!("skipping: FireRedVAD model not found");
            return Ok(());
        };
        let audio = workspace_root().join("assets/vad_example.wav");
        if !audio.exists() {
            eprintln!("skipping: {} not found", audio.display());
            return Ok(());
        }

        let waveform = Waveform::from_path(&audio)?;
        let options = golden_options();
        let model = FireRedVadModel::from_pretrained(model_dir)?;

        let offline = golden::span_lines(&model.detect(&waveform, &options)?);
        let streaming = golden::span_lines(&detect_streaming(&model, &waveform, &options, 600)?);

        let path = golden::fixture_path(&workspace_root(), "firered_vad_example_spans.txt");
        let contents = golden::render(
            &[
                "FireRedVAD 检测边界 golden 快照，勿手工编辑。".to_owned(),
                "音频: assets/vad_example.wav (16 kHz mono, 70.47 s)".to_owned(),
                "模型: xukaituo/FireRedVAD@master（离线 VAD / 流式 Stream-VAD）".to_owned(),
                "参数: threshold=0.8, min_silence_ms=800, chunk=600ms".to_owned(),
                "刷新: UPDATE_GOLDEN=1 cargo test --lib firered".to_owned(),
                "格式: <start_ms>-<end_ms>，每行一个 span".to_owned(),
            ],
            &[
                ("offline".to_owned(), offline.clone()),
                ("streaming".to_owned(), streaming.clone()),
            ],
        );
        if golden::write_if_requested(&path, contents)? {
            return Ok(());
        }

        let expected = golden::parse(&golden::read(&path)?)?;
        golden::assert_lines_eq("离线", &offline, golden::section(&expected, "offline")?);
        golden::assert_lines_eq("流式", &streaming, golden::section(&expected, "streaming")?);
        Ok(())
    }
}
