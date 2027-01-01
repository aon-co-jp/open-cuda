//! # open-cuda-llm
//!
//! 自己回帰デコーダ(GPT系アーキテクチャ)のforward pass実装。
//! `open-raid-z`の2026-07-21マーケティング調査ロードマップで言う
//! 「Python製AIライブラリのRust移植 1〜6位」のうち、**1位のvLLM相当**の
//! MVP(最小実用実装)にあたる。`open-cuda-bert`(2位Transformers相当、
//! エンコーダ専用)・`opencuda-blas`(3位NumPy相当、GEMM/Attention)が
//! 既に存在していたので、本クレートはそれらの上に「トークンを1つずつ
//! 生成していく」自己回帰パス(KVキャッシュ付き貪欲デコード)を追加する。
//!
//! ## 正直な開示(スコープの限界)
//!
//! - **これは本家vLLMの核心的な最適化(PagedAttention、連続バッチング
//!   〈continuous batching〉、複数リクエストの同時処理)を一切実装して
//!   いない**。単一シーケンスを1件ずつ、KVキャッシュを使って逐次デコード
//!   するだけの素朴な実装(いわば「vLLMが最適化する前のベースライン」)。
//! - **2026-07-25追記: 実在の学習済み重み(GPT-2 124M、`openai-community/gpt2`)
//!   を読み込む`GptModel::load`を追加した**(`open-cuda-bert::BertModel::load`
//!   と同じ設計、safetensorsを直接パース)。デフォルトのコンストラクタは
//!   引き続き決定的な疑似乱数(`SplitMix64`)による`load_random`(既存の
//!   最小構成テスト・KVキャッシュ数値一致テストはこちらを使い続ける、
//!   後方互換)。実重みを使うにはGPT-2自身のBPE語彙に対応した
//!   `GptTokenizer`(下記)が必要——`ByteTokenizer`(バイト値=トークンID)を
//!   実重みと組み合わせても、GPT-2のBPE語彙とは無関係なIDを渡すことに
//!   なるため意味のある出力は得られない。
//! - **トークナイザ**: 従来通り既定は`ByteTokenizer`(UTF-8バイト単位、
//!   外部ファイル不要)。実重みでの検証用に`tokenizers`クレートによる
//!   本格的なBPE/SentencePiece対応`GptTokenizer`(GPT-2の`tokenizer.json`を
//!   読み込む)も追加した。
//! - Attentionは`open-cuda-bert`と同じく`opencuda-blas::scaled_dot_product_attention`
//!   (非タイル化の素朴な実装)をそのまま使う。KVキャッシュ付きの1トークン
//!   ずつの生成では、クエリ行を`n`回複製して`n x n`のattentionを計算し
//!   先頭行だけを使うという簡易的な方法で「新規トークンのクエリ×
//!   過去全体のキー/バリュー」を計算している(数学的には正しいが、
//!   本来必要な計算量よりO(n)倍無駄が多い——専用のcausal-attention
//!   カーネルを`opencuda-blas`に追加するのが次の最適化)。

use std::path::Path;

use anyhow::{Context, Result};
use opencuda_core::GpuDevice;
use serde::Deserialize;

/// Qwen2/Qwen2.5系(RoPE・GQA・RMSNorm・SwiGLU)アーキテクチャの新しい
/// forward pass経路(2026-09-11新設、`qwen_arch.rs`のモジュールdoc参照)。
/// 既存の`GptModel`(GPT-2系)経路とは独立・並行。
mod fast;
mod qwen_arch;
pub use qwen_arch::{QwenConfig, QwenModel};
// Precision / PrecisionTable は下で定義(同一クレート直下)。

/// DeepSeek-V2/V3系Multi-head Latent Attention(MLA)アーキテクチャの
/// 新しいforward pass経路(2026-09-13新設、`deepseek_arch.rs`のモジュール
/// doc参照)。`qwen_arch`同様、既存の`GptModel`経路とは独立・並行。
mod deepseek_arch;
pub use deepseek_arch::{DeepseekConfig, DeepseekModel};

/// デコーダの設定(GPT系アーキテクチャの最小構成)。
#[derive(Debug, Clone)]
pub struct GptConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub max_seq_len: usize,
    pub layer_norm_eps: f32,
}

impl GptConfig {
    /// テスト・デモ用の極小構成(実運用サイズではない)。
    pub fn tiny(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            intermediate_size: 64,
            max_seq_len: 256,
            layer_norm_eps: 1e-5,
        }
    }
}

/// `config.json`(Hugging Face GPT-2形式)の生パース用構造体。
/// `GptConfig`と1対1ではない(フィールド名が異なる、`n_ctx`と
/// `n_positions`のどちらか一方しか無いモデルもある)ため、変換関数
/// `GPT2Config::into_gpt_config`を介する。
#[derive(Debug, Deserialize)]
struct GPT2Config {
    vocab_size: usize,
    n_embd: usize,
    n_layer: usize,
    n_head: usize,
    #[serde(default)]
    n_ctx: Option<usize>,
    #[serde(default)]
    n_positions: Option<usize>,
    #[serde(default = "default_gpt2_eps")]
    layer_norm_epsilon: f32,
    /// GPTQ 等の整数量子化モデルの `config.json` に含まれる
    /// `quantization_config` ブロック(無ければ `None` = 非量子化 f32/f16 等)。
    #[serde(default)]
    quantization_config: Option<QuantizationConfig>,
}

/// `config.json` の `quantization_config`(AutoGPTQ / GPTQ-for-LLaMa 形式)。
/// AWQ(パック順が interleave で異なる)は今回未対応——`quant_method` が
/// `"awq"` の場合はロード時に正直なエラーを返す。
#[derive(Debug, Clone, Deserialize)]
struct QuantizationConfig {
    /// 量子化ビット数(4 または 8)。
    bits: u32,
    /// グループ単位スケールのグループサイズ(-1 = チャネル全体で1グループ)。
    #[serde(default = "default_gptq_group_size")]
    group_size: i64,
    /// 量子化方式。既定 `"gptq"`。
    #[serde(default = "default_quant_method")]
    quant_method: String,
    /// activation-order(desc_act)。true なら `g_idx` テンソルで
    /// 各入力チャネルの所属グループが決まる。
    #[serde(default)]
    desc_act: bool,
    /// GPTQ の zero-point に +1 するかどうか(AutoGPTQ v1 は true)。
    #[serde(default = "default_true")]
    sym_zero_plus_one: bool,
}

fn default_gpt2_eps() -> f32 {
    1e-5
}
fn default_gptq_group_size() -> i64 {
    128
}
fn default_quant_method() -> String {
    "gptq".to_string()
}
fn default_true() -> bool {
    true
}

impl GPT2Config {
    fn into_gpt_config(self) -> Result<GptConfig> {
        let max_seq_len = self
            .n_positions
            .or(self.n_ctx)
            .context("open-cuda-llm: config.json must have n_positions or n_ctx")?;
        anyhow::ensure!(self.n_embd % self.n_head == 0, "open-cuda-llm: n_embd {} not divisible by n_head {}", self.n_embd, self.n_head);
        Ok(GptConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.n_embd,
            num_layers: self.n_layer,
            num_heads: self.n_head,
            intermediate_size: 4 * self.n_embd,
            max_seq_len,
            layer_norm_eps: self.layer_norm_epsilon,
        })
    }
}

/// OCP 8ビット浮動小数点 **E4M3**(1-4-3、指数バイアス7、無限大なし、
/// `S.1111.111`のみNaN、最大正規値448)を`f32`へデコードする。
/// DeepSeek-V3等のFP8配布重みを`GptModel::load`が読めるようにするため
/// (2026-09-01、ユーザー指示)。ロード時に1回だけ実行されるため
/// テーブル化はしていない(推論経路はF32のまま)。
fn f8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0f;
    let mant = b & 0x07;
    let val = if exp == 0 {
        // 非正規化数(0を含む): mant/8 * 2^(1-7)
        (mant as f32) * 2f32.powi(-9)
    } else if exp == 0x0f && mant == 0x07 {
        f32::NAN
    } else {
        (1.0 + (mant as f32) / 8.0) * 2f32.powi(exp as i32 - 7)
    };
    sign * val
}

/// OCP 8ビット浮動小数点 **E5M2**(1-5-2、指数バイアス15、IEEE類似で
/// `exp=11111`のとき`mant==0`→±∞・それ以外→NaN)を`f32`へデコードする。
fn f8_e5m2_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 2) & 0x1f;
    let mant = b & 0x03;
    let val = if exp == 0 {
        (mant as f32) * 2f32.powi(-16) // mant/4 * 2^(1-15)
    } else if exp == 0x1f {
        if mant == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        (1.0 + (mant as f32) / 4.0) * 2f32.powi(exp as i32 - 15)
    };
    sign * val
}

/// safetensorsのテンソルを`Vec<f32>`として読み出す。
///
/// **2026-09-01拡張**: 従来はF32のみ受理していたが、対話ファイン
/// チューニング済みのGPT-2互換モデル(`microsoft/DialoGPT-small`等)は
/// **F16(半精度)**、近年のモデルは**BF16**、DeepSeek-V3等は**FP8**
/// (E4M3/E5M2)でsafetensorsを配布することが多く、`aruaru-llm`の
/// モデルカタログへ追加できなかった(`aruaru-llm/CLAUDE.md`
/// 2026-08-26エントリ参照)。この関数でロード時にF32へ変換する
/// (推論経路自体は引き続きF32のみ——半精度/FP8の演算カーネルを持つ
/// わけではなく、「対応する配布フォーマットの拡張」)。F16/BF16の変換は
/// `half`クレート(既存の依存)のIEEE準拠実装、FP8は上記の自前デコーダ。
fn tensor_f32(tensors: &safetensors::SafeTensors, name: &str) -> Result<Vec<f32>> {
    let view = tensors.tensor(name).with_context(|| format!("open-cuda-llm: missing tensor '{name}'"))?;
    let bytes = view.data();
    match view.dtype() {
        safetensors::Dtype::F32 => {
            anyhow::ensure!(bytes.len() % 4 == 0, "open-cuda-llm: tensor '{name}' byte length {} not a multiple of 4 (F32)", bytes.len());
            let mut out = vec![0.0f32; bytes.len() / 4];
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            Ok(out)
        }
        safetensors::Dtype::F16 => {
            anyhow::ensure!(bytes.len() % 2 == 0, "open-cuda-llm: tensor '{name}' byte length {} not a multiple of 2 (F16)", bytes.len());
            let mut out = vec![0.0f32; bytes.len() / 2];
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *dst = half::f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
            }
            Ok(out)
        }
        safetensors::Dtype::BF16 => {
            anyhow::ensure!(bytes.len() % 2 == 0, "open-cuda-llm: tensor '{name}' byte length {} not a multiple of 2 (BF16)", bytes.len());
            let mut out = vec![0.0f32; bytes.len() / 2];
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *dst = half::bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
            }
            Ok(out)
        }
        safetensors::Dtype::F8_E4M3 => {
            let mut out = vec![0.0f32; bytes.len()];
            for (dst, &b) in out.iter_mut().zip(bytes.iter()) {
                *dst = f8_e4m3_to_f32(b);
            }
            Ok(out)
        }
        safetensors::Dtype::F8_E5M2 => {
            let mut out = vec![0.0f32; bytes.len()];
            for (dst, &b) in out.iter_mut().zip(bytes.iter()) {
                *dst = f8_e5m2_to_f32(b);
            }
            Ok(out)
        }
        safetensors::Dtype::F64 => {
            anyhow::ensure!(bytes.len() % 8 == 0, "open-cuda-llm: tensor '{name}' byte length {} not a multiple of 8 (F64)", bytes.len());
            let mut out = vec![0.0f32; bytes.len() / 8];
            for (dst, c) in out.iter_mut().zip(bytes.chunks_exact(8)) {
                *dst = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32;
            }
            Ok(out)
        }
        // ---- 整数・真偽値 dtype ----
        // 「そのままの数値を f32 へキャスト」する(スケール/ゼロ点を伴う
        // GPTQ/AWQ 形式の *パック済み* 量子化——別テンソルの scales/zeros を
        // 必要とし、単一テンソルの dtype だけでは復元できない——とは別物。
        // 生の整数テンソル(埋め込みインデックス、スケール1想定の int8 重み等)
        // はこれで読める。パック済み量子化への自動対応は範囲外(呼び出し側で
        // scales/zeros を渡して逆量子化する必要があり、その配線は別の増分)。
        safetensors::Dtype::BOOL | safetensors::Dtype::U8 => {
            Ok(bytes.iter().map(|&b| b as f32).collect())
        }
        safetensors::Dtype::I8 => {
            Ok(bytes.iter().map(|&b| b as i8 as f32).collect())
        }
        safetensors::Dtype::I16 => {
            anyhow::ensure!(bytes.len() % 2 == 0, "open-cuda-llm: tensor '{name}' byte length {} not a multiple of 2 (I16)", bytes.len());
            Ok(bytes.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32).collect())
        }
        safetensors::Dtype::U16 => {
            anyhow::ensure!(bytes.len() % 2 == 0, "open-cuda-llm: tensor '{name}' byte length {} not a multiple of 2 (U16)", bytes.len());
            Ok(bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as f32).collect())
        }
        safetensors::Dtype::I32 => {
            anyhow::ensure!(bytes.len() % 4 == 0, "open-cuda-llm: tensor '{name}' byte length {} not a multiple of 4 (I32)", bytes.len());
            Ok(bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32).collect())
        }
        safetensors::Dtype::U32 => {
            anyhow::ensure!(bytes.len() % 4 == 0, "open-cuda-llm: tensor '{name}' byte length {} not a multiple of 4 (U32)", bytes.len());
            Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32).collect())
        }
        safetensors::Dtype::I64 => {
            anyhow::ensure!(bytes.len() % 8 == 0, "open-cuda-llm: tensor '{name}' byte length {} not a multiple of 8 (I64)", bytes.len());
            Ok(bytes.chunks_exact(8).map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32).collect())
        }
        safetensors::Dtype::U64 => {
            anyhow::ensure!(bytes.len() % 8 == 0, "open-cuda-llm: tensor '{name}' byte length {} not a multiple of 8 (U64)", bytes.len());
            Ok(bytes.chunks_exact(8).map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32).collect())
        }
        other => anyhow::bail!(
            "open-cuda-llm: tensor '{name}' has unrecognised safetensors dtype {other:?} \
             (this loader converts every standard numeric dtype — F64/F32/F16/BF16/\
             F8_E4M3/F8_E5M2 and BOOL/U8..U64/I8..I64 — to f32; a genuinely new \
             dtype was encountered)"
        ),
    }
}

/// `[out_dim, in_dim]`(行優先)を`[in_dim, out_dim]`へ転置する
/// (`open-cuda-bert`の同名ヘルパーと同じ用途。GPT-2のトークン埋め込み
/// `wte.weight`は`[vocab_size, hidden]`で保存されており、重み共有
/// 〈weight tying〉される`lm_head`としては`[hidden, vocab_size]`
/// レイアウトが必要なため転置する)。
fn transpose(src: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    for o in 0..out_dim {
        for i in 0..in_dim {
            out[i * out_dim + o] = src[o * in_dim + i];
        }
    }
    out
}

/// GPT-2の`Conv1D`層(`nn.Linear`と違い`[in_dim, out_dim]`のまま保存、
/// 転置不要)から`Linear`を組み立てる。
fn load_conv1d(tensors: &safetensors::SafeTensors, prefix: &str, in_dim: usize, out_dim: usize) -> Result<Linear> {
    let weight = tensor_f32(tensors, &format!("{prefix}.weight"))?;
    anyhow::ensure!(
        weight.len() == in_dim * out_dim,
        "open-cuda-llm: '{prefix}.weight' has {} elements, expected {}x{}",
        weight.len(),
        in_dim,
        out_dim
    );
    let bias = tensor_f32(tensors, &format!("{prefix}.bias"))?;
    Ok(Linear { weight_t: weight, bias, in_dim, out_dim, spirv_matmul: None, dxil_offload: None, fp8_weight: None, qint_weight: None })
}

/// ビットパック済み整数テンソル(GPTQ の `qweight`/`qzeros`、I32/U32)を
/// 生の `u32` 列として読む。`tensor_f32` は f32 へキャストするため 2²⁴ を
/// 超える値のビットが化ける——量子化のパック展開には生ビットが要る。
fn tensor_u32_raw(tensors: &safetensors::SafeTensors, name: &str) -> Result<Vec<u32>> {
    let view = tensors.tensor(name).with_context(|| format!("open-cuda-llm: missing tensor '{name}'"))?;
    let bytes = view.data();
    match view.dtype() {
        safetensors::Dtype::I32 | safetensors::Dtype::U32 => {
            anyhow::ensure!(bytes.len() % 4 == 0, "open-cuda-llm: '{name}' byte length {} not a multiple of 4", bytes.len());
            Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        }
        other => anyhow::bail!("open-cuda-llm: packed quant tensor '{name}' must be I32/U32, got {other:?}"),
    }
}

/// GPTQ(AutoGPTQ / GPTQ-for-LLaMa 形式)の量子化済み `Conv1D` 重みを
/// 逆量子化して `Linear` を組み立てる。
///
/// レイアウト(GPT-2 の `Conv1D` は `[in_dim, out_dim]`、転置不要):
/// - `{prefix}.qweight`: `I32 [in_dim / pack, out_dim]`。dim0 方向に
///   `pack = 32/bits` 個の量子化値を1つの `i32` へ詰める。
/// - `{prefix}.scales` : `F16/F32 [in_dim / group_size, out_dim]`。
/// - `{prefix}.qzeros` : `I32 [in_dim / group_size, out_dim / pack]`。
///   out 方向に `pack` 個の zero-point を詰める。
/// - `{prefix}.g_idx`  : `I32 [in_dim]`(`desc_act` 時のみ意味を持つ。
///   各入力チャネルの所属グループ)。無ければ `i / group_size`。
/// - `{prefix}.bias`   : `F16/F32 [out_dim]`(省略可、無ければ 0)。
///
/// 逆量子化: `w[i,o] = (q[i,o] - zero[grp(i),o]) * scale[grp(i),o]`
/// (AutoGPTQ v1 は zero に +1 する ⇒ `sym_zero_plus_one`)。
fn load_conv1d_gptq(
    tensors: &safetensors::SafeTensors,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    qc: &QuantizationConfig,
) -> Result<Linear> {
    anyhow::ensure!(
        qc.quant_method.eq_ignore_ascii_case("gptq"),
        "open-cuda-llm: quantization_config.quant_method={:?} is not supported (only 'gptq'; AWQ uses a different pack order)",
        qc.quant_method
    );
    anyhow::ensure!(qc.bits == 4 || qc.bits == 8, "open-cuda-llm: GPTQ bits must be 4 or 8, got {}", qc.bits);
    let bits = qc.bits as usize;
    let pack = 32 / bits; // 8 (4bit) or 4 (8bit)
    let mask: u32 = if bits == 32 { u32::MAX } else { (1u32 << bits) - 1 };
    let group_size: usize = if qc.group_size <= 0 { in_dim } else { qc.group_size as usize };
    let num_groups = in_dim.div_ceil(group_size);

    let qweight = tensor_u32_raw(tensors, &format!("{prefix}.qweight"))?;
    let qzeros = tensor_u32_raw(tensors, &format!("{prefix}.qzeros"))?;
    let scales = tensor_f32(tensors, &format!("{prefix}.scales"))?;
    anyhow::ensure!(
        qweight.len() == (in_dim / pack) * out_dim,
        "open-cuda-llm: '{prefix}.qweight' has {} elements, expected {}x{}",
        qweight.len(), in_dim / pack, out_dim
    );
    anyhow::ensure!(
        scales.len() == num_groups * out_dim,
        "open-cuda-llm: '{prefix}.scales' has {} elements, expected {}x{}",
        scales.len(), num_groups, out_dim
    );
    anyhow::ensure!(
        qzeros.len() == num_groups * (out_dim / pack),
        "open-cuda-llm: '{prefix}.qzeros' has {} elements, expected {}x{}",
        qzeros.len(), num_groups, out_dim / pack
    );

    // desc_act 時の g_idx。無ければ均等グループ分け。
    let g_idx: Option<Vec<u32>> = if qc.desc_act {
        tensor_u32_raw(tensors, &format!("{prefix}.g_idx")).ok()
    } else {
        None
    };
    let group_of = |i: usize| -> usize {
        match &g_idx {
            Some(gi) if i < gi.len() => gi[i] as usize,
            _ => (i / group_size).min(num_groups - 1),
        }
    };

    let zero_bump: u32 = if qc.sym_zero_plus_one { 1 } else { 0 };
    let qz_cols = out_dim / pack;
    let mut weight_t = vec![0.0f32; in_dim * out_dim];
    for i in 0..in_dim {
        let qw_row = i / pack;
        let qw_shift = (i % pack) * bits;
        let grp = group_of(i);
        for o in 0..out_dim {
            let q = (qweight[qw_row * out_dim + o] >> qw_shift) & mask;
            let qz_word = qzeros[grp * qz_cols + (o / pack)];
            let qz = ((qz_word >> ((o % pack) * bits)) & mask).wrapping_add(zero_bump);
            let scale = scales[grp * out_dim + o];
            weight_t[i * out_dim + o] = (q as f32 - qz as f32) * scale;
        }
    }

    let bias = tensor_f32(tensors, &format!("{prefix}.bias")).unwrap_or_else(|_| vec![0.0f32; out_dim]);
    anyhow::ensure!(
        bias.len() == out_dim,
        "open-cuda-llm: '{prefix}.bias' has {} elements, expected {out_dim}",
        bias.len()
    );
    Ok(Linear { weight_t, bias, in_dim, out_dim, spirv_matmul: None, dxil_offload: None, fp8_weight: None, qint_weight: None })
}

/// AWQ(Activation-aware Weight Quantization、AutoAWQ / vLLM 形式)の
/// INT4 パック済み `Conv1D` 重みを逆量子化してロードする。
///
/// GPTQ との違い:
/// - `{prefix}.qweight` : `I32 [in_dim, out_dim / pack]`(GPTQ は
///   `[in_dim / pack, out_dim]`。**out 方向にパックし、行は in そのまま**)。
/// - `{prefix}.qzeros`  : `I32 [in_dim / group_size, out_dim / pack]`。
/// - `{prefix}.scales`  : `F16/F32 [in_dim / group_size, out_dim]`。
/// - **ニブルの並びが interleave**: pack 内の論理列 `c`(0..pack)は、
///   ビット位置 `AWQ_ORDER[c] * bits` に格納される
///   (4bit の `AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]`)。
/// - zero-point は実値をそのまま格納(GPTQ の `+1` バンプは無い)。
///
/// 逆量子化: `w[i,o] = (q[i,o] - z[grp(i),o]) * scale[grp(i),o]`
fn load_conv1d_awq(
    tensors: &safetensors::SafeTensors,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    qc: &QuantizationConfig,
) -> Result<Linear> {
    anyhow::ensure!(qc.bits == 4, "open-cuda-llm: AWQ support is INT4 only, got {} bits", qc.bits);
    anyhow::ensure!(
        !qc.desc_act,
        "open-cuda-llm: AWQ with desc_act/g_idx is not supported"
    );
    let bits = qc.bits as usize;
    let pack = 32 / bits; // 8
    // 4bit AWQ の interleave 並び。論理列 c は AWQ_PACK_ORDER[c] 番目のニブルへ。
    let awq_order = AWQ_PACK_ORDER;
    let mask: u32 = (1u32 << bits) - 1;
    let group_size: usize = if qc.group_size <= 0 { in_dim } else { qc.group_size as usize };
    let num_groups = in_dim.div_ceil(group_size);
    let packed_out = out_dim / pack;

    let qweight = tensor_u32_raw(tensors, &format!("{prefix}.qweight"))?;
    let qzeros = tensor_u32_raw(tensors, &format!("{prefix}.qzeros"))?;
    let scales = tensor_f32(tensors, &format!("{prefix}.scales"))?;
    anyhow::ensure!(
        qweight.len() == in_dim * packed_out,
        "open-cuda-llm: '{prefix}.qweight' has {} elements, expected {}x{} (AWQ layout)",
        qweight.len(), in_dim, packed_out
    );
    anyhow::ensure!(
        scales.len() == num_groups * out_dim,
        "open-cuda-llm: '{prefix}.scales' has {} elements, expected {}x{}",
        scales.len(), num_groups, out_dim
    );
    anyhow::ensure!(
        qzeros.len() == num_groups * packed_out,
        "open-cuda-llm: '{prefix}.qzeros' has {} elements, expected {}x{}",
        qzeros.len(), num_groups, packed_out
    );

    let mut weight_t = vec![0.0f32; in_dim * out_dim];
    for i in 0..in_dim {
        let grp = (i / group_size).min(num_groups - 1);
        for o in 0..out_dim {
            let pcol = o / pack;
            let shift = awq_order[o % pack] * bits;
            let q = (qweight[i * packed_out + pcol] >> shift) & mask;
            let z = (qzeros[grp * packed_out + pcol] >> shift) & mask;
            let scale = scales[grp * out_dim + o];
            weight_t[i * out_dim + o] = (q as f32 - z as f32) * scale;
        }
    }

    let bias = tensor_f32(tensors, &format!("{prefix}.bias")).unwrap_or_else(|_| vec![0.0f32; out_dim]);
    anyhow::ensure!(
        bias.len() == out_dim,
        "open-cuda-llm: '{prefix}.bias' has {} elements, expected {out_dim}",
        bias.len()
    );
    Ok(Linear { weight_t, bias, in_dim, out_dim, spirv_matmul: None, dxil_offload: None, fp8_weight: None, qint_weight: None })
}

/// AWQ の interleave 並び(4bit、pack=8)。`load_conv1d_awq` と共有。
/// 論理列 `c` は 32bit ワード内のニブル位置 `AWQ_ORDER[c]` に格納される。
pub const AWQ_PACK_ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];

/// AWQ INT4 形式の 3 テンソル `(qweight, qzeros, scales)` を、f32 の
/// `Conv1D` 重み(`[in_dim, out_dim]` 行優先、`load_conv1d` が返す `weight_t`
/// と同じレイアウト)から生成する。**`load_conv1d_awq` の厳密な逆**であり、
/// パック順(`AWQ_PACK_ORDER`)・グループ非対称量子化(`w ≈ (q - z) * scale`)・
/// テンソル形状(`qweight [in_dim, out_dim/8]`、`qzeros [in/group, out/8]`、
/// `scales [in/group, out]`)まで一致させる。
///
/// これにより「合成テンソルの厳密一致テスト」だけでなく、**実 GPT-2 の
/// 実重みを AWQ 量子化 → `load_conv1d_awq` で読み戻し → 逆量子化誤差が
/// AWQ の想定範囲内**、というラウンドトリップ検証ができる。
/// **正直な開示**: これは本実装のパック規約に対する自己整合性 + 実重みでの
/// 誤差評価を保証するが、実際の AutoAWQ が書き出したワイヤ形式との
/// 互換性そのものは、実 AutoAWQ 出力が無いため引き続き検証できていない。
pub fn quantize_conv1d_awq(
    weight_t: &[f32],
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let bits = 4usize;
    let pack = 8usize;
    let qmax = (1u32 << bits) - 1; // 15
    let group_size = if group_size == 0 { in_dim } else { group_size };
    let num_groups = in_dim.div_ceil(group_size);
    let packed_out = out_dim / pack;

    let mut qweight = vec![0u32; in_dim * packed_out];
    let mut qzeros = vec![0u32; num_groups * packed_out];
    let mut scales = vec![0.0f32; num_groups * out_dim];

    for g in 0..num_groups {
        let row_lo = g * group_size;
        let row_hi = ((g + 1) * group_size).min(in_dim);
        for o in 0..out_dim {
            // グループ g・列 o の値域から非対称スケール/ゼロ点を決める。
            let mut wmin = f32::INFINITY;
            let mut wmax = f32::NEG_INFINITY;
            for i in row_lo..row_hi {
                let w = weight_t[i * out_dim + o];
                wmin = wmin.min(w);
                wmax = wmax.max(w);
            }
            let scale = if wmax > wmin { (wmax - wmin) / qmax as f32 } else { 1.0 };
            let z = (((-wmin) / scale).round() as i64).clamp(0, qmax as i64) as u32;
            scales[g * out_dim + o] = scale;

            let shift = AWQ_PACK_ORDER[o % pack] * bits;
            let pcol = o / pack;
            qzeros[g * packed_out + pcol] |= (z & qmax) << shift;
            for i in row_lo..row_hi {
                let w = weight_t[i * out_dim + o];
                let q = ((w / scale).round() as i64 + z as i64).clamp(0, qmax as i64) as u32;
                qweight[i * packed_out + pcol] |= (q & qmax) << shift;
            }
        }
    }
    (qweight, qzeros, scales)
}

/// `quantization_config` の有無・方式で GPTQ / AWQ 逆量子化ロードか
/// 通常ロードかを選ぶ。
fn load_conv1d_maybe_quant(
    tensors: &safetensors::SafeTensors,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    qc: Option<&QuantizationConfig>,
) -> Result<Linear> {
    match qc {
        Some(qc) if qc.quant_method.eq_ignore_ascii_case("awq") => {
            load_conv1d_awq(tensors, prefix, in_dim, out_dim, qc)
        }
        Some(qc) => load_conv1d_gptq(tensors, prefix, in_dim, out_dim, qc),
        None => load_conv1d(tensors, prefix, in_dim, out_dim),
    }
}

// **2026-08-04変更**: GPT-2はQ/K/Vを1本の`c_attn`(`[hidden, 3*hidden]`)へ
// 融合して保存している。以前はこれを列方向に3分割し、Q/K/Vそれぞれ独立
// した`Linear`(3回のGEMM呼び出し)として扱っていたが、safetensors側の
// レイアウトが既に`Linear::forward`が要求する`[in_dim, out_dim]`
// (`in_dim=hidden, out_dim=3*hidden`)そのものであるため、分割は不要
// ——単に`load_conv1d`で1本の融合`Linear`として読み込めばよい。これに
// より推論側のディスパッチ回数がQ/K/Vぶん1/3になる(`load_conv1d`を
// そのまま再利用、専用関数〈旧`load_fused_qkv`〉は廃止)。分割後に3つの
// 独立したGEMMで計算していた場合と、1回のGEMMで計算してから列方向に
// 出力を切り出す場合とで数値結果は完全に一致する(同じ内積・同じ累積
// 順序、下記HANDOFF 2026-08-04参照)。

fn load_layer_norm(tensors: &safetensors::SafeTensors, prefix: &str, eps: f32) -> Result<LayerNorm> {
    let weight = tensor_f32(tensors, &format!("{prefix}.weight"))?;
    let bias = tensor_f32(tensors, &format!("{prefix}.bias"))?;
    Ok(LayerNorm { weight, bias, eps })
}

/// 決定的な疑似乱数生成器(SplitMix64)。学習済み重みが無い現段階で、
/// 「毎回同じ初期化になる」ことを保証するためだけに使う(暗号用途ではない)。
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    /// `[-scale, scale]`の範囲の一様乱数(小さめの初期化スケール、
    /// Xavier初期化の簡易近似)。
    fn next_f32(&mut self, scale: f32) -> f32 {
        let bits = (self.next_u64() >> 40) as u32; // 上位24bit程度を使う
        let unit = (bits as f32) / (1u32 << 24) as f32; // [0, 1)
        (unit * 2.0 - 1.0) * scale
    }
}

fn random_vec(rng: &mut SplitMix64, len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|_| rng.next_f32(scale)).collect()
}

struct Linear {
    weight_t: Vec<f32>, // in_dim x out_dim (行優先)
    bias: Vec<f32>,
    in_dim: usize,
    out_dim: usize,
    /// コンパイル済み`matmul.spv`(`opencuda_blas::sgemm`が
    /// `GemmPath::VulkanGeneric`を選んだ際に必要、2026-08-05配線)。
    /// `GptModel::set_matmul_spirv`経由で全`Linear`インスタンスに同じ
    /// `Arc`を共有させる。未設定(`None`)ならCPU実行(`GemmPath::
    /// CpuNaive`)のまま——既存の挙動を一切変えない後方互換なデフォルト。
    spirv_matmul: Option<std::sync::Arc<Vec<u8>>>,
    /// **2026-08-23新設**: D3D12 Compute(DXIL)への密GEMMオフロード。
    ///
    /// `spirv_matmul`とは設計が異なり、**呼び出し側が`forward`へ渡す
    /// `device`とは別のデバイス**(`opencuda-directx::real::DirectXDevice`)
    /// をこの`Linear`自身が保持する。理由: `DirectXDevice`は
    /// `KernelSource::Dxil`しか実行できず、`launch_naive_gemm`の
    /// Rustクロージャカーネル(Attention・LayerNorm等が使う)を実行
    /// できない。したがってモデル全体をDirectXデバイス上で走らせる
    /// ことはできず、「密GEMMだけGPUへ、それ以外はCPU(open-cpu SIMD)で」
    /// というハイブリッド構成にしてある。
    dxil_offload: Option<DxilMatmulOffload>,
    /// **2026-09-02新設**: この`Linear`の重みを FP8(E4M3/E5M2)量子化して
    /// 保持し、`forward`で `opencuda_blas::sgemm_fp8_weight`(dequant-on-the-fly
    /// GEMM)を通す。`GptModel::enable_fp8_weights`経由で全`Linear`へ
    /// 一括設定する。未設定(`None`)なら従来どおり f32 の`weight_t`で
    /// `sgemm`——既存挙動を変えない後方互換デフォルト。
    ///
    /// **正直な開示**: この開発機(GT730)に FP8 Tensor Core は無いため、
    /// これは「FP8 表現の重みを f32 へ復元してから f32 で積和する」
    /// ソフトウェア実装。利益は重みメモリ(1要素1バイト、f32 の 1/4)で
    /// あり演算速度ではない(`opencuda-blas` の同名関数の doc 参照)。
    fp8_weight: Option<opencuda_blas::QuantizedFp8Tensor>,
    /// INT8/INT4量子化重み(2026-11-20)。`forward`で融合CPU GEMMを通す。
    qint_weight: Option<QInt>,
}

/// 整数量子化した重み(`Precision::Int8` / `Precision::Int4`)。
#[derive(Debug, Clone)]
pub(crate) enum QInt {
    I8(opencuda_blas::QuantizedInt8Tensor),
    I4(opencuda_blas::QuantizedInt4Tensor),
}

/// 線形層の重みの精度(層ごとの精度表の要素、2026-11-20)。
/// 環境変数 `QWEN_PRECISION="int8,1:f32,24:fp8"` のように指定する
/// (最初の無印が既定、`層番号:精度`が層ごとの上書き)。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    F32,
    Fp8,
    Int8,
    Int4,
}

impl Precision {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Some(Self::F32),
            "fp8" | "f8" => Some(Self::Fp8),
            "int8" | "i8" => Some(Self::Int8),
            "int4" | "i4" => Some(Self::Int4),
            _ => None,
        }
    }
}

/// 層ごとの精度表。既定の精度+層番号ごとの上書き。
#[derive(Debug, Clone)]
pub struct PrecisionTable {
    pub default: Precision,
    pub overrides: Vec<(usize, Precision)>,
}

impl PrecisionTable {
    pub fn uniform(p: Precision) -> Self {
        Self { default: p, overrides: Vec::new() }
    }
    /// `"int8,1:f32,24:fp8"` を解釈する。解釈できない要素は無視せずエラー。
    pub fn parse(s: &str) -> Result<Self> {
        let mut t = Self::uniform(Precision::F32);
        for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            if let Some((l, p)) = part.split_once(':') {
                let layer: usize = l.trim().parse().map_err(|_| anyhow::anyhow!("bad layer index '{l}'"))?;
                let prec = Precision::parse(p).ok_or_else(|| anyhow::anyhow!("bad precision '{p}'"))?;
                t.overrides.push((layer, prec));
            } else {
                t.default = Precision::parse(part).ok_or_else(|| anyhow::anyhow!("bad precision '{part}'"))?;
            }
        }
        Ok(t)
    }
    pub fn for_layer(&self, i: usize) -> Precision {
        self.overrides.iter().rev().find(|(l, _)| *l == i).map(|(_, p)| *p).unwrap_or(self.default)
    }

    /// 起動時の自動選択(2026-11-20)。重みをf32で持った場合のバイト数`f32_bytes`、
    /// 使える空きメモリ`avail_bytes`、層数`n_layers`から精度表を決める。
    /// 空きの70%を重みの予算とする(KV・活性・OS用に残す)。
    /// 順に: f32が収まる→f32 / 全層INT8(1/4)が収まる→INT8(品質優先でFP8より速い)
    /// / 収まらなければINT8を土台に、収まるまで層をINT4へ(0〜2層と最終層は感度が高いので
    /// INT8のまま、中ほどの層から)/ 全層INT4(約1/8、感度の高い層を除く)でも
    /// 収まらなければエラー。層の重みは均等と近似する。
    pub fn auto_for_memory(f32_bytes: u64, avail_bytes: u64, n_layers: usize) -> Result<Self> {
        let budget = avail_bytes / 10 * 7;
        if f32_bytes <= budget {
            return Ok(Self::uniform(Precision::F32));
        }
        let int8 = f32_bytes / 4;
        if int8 <= budget {
            return Ok(Self::uniform(Precision::Int8));
        }
        // INT4にできる層: 感度の高い先頭3層と最終層を除く。
        let candidates: Vec<usize> = (3..n_layers.saturating_sub(1)).collect();
        // 1層をINT8→INT4にすると、その層ぶん(int8 / n_layers)の半分が減る。
        let per_layer_saving = int8 / (n_layers.max(1) as u64) / 2;
        let need = int8 - budget;
        let k = if per_layer_saving == 0 { usize::MAX } else { need.div_ceil(per_layer_saving) as usize };
        if k > candidates.len() {
            anyhow::bail!(
                "auto_for_memory: model needs ~{} MB even with INT4 layers, only {} MB budget",
                (int8 - candidates.len() as u64 * per_layer_saving) >> 20,
                budget >> 20
            );
        }
        let mut t = Self::uniform(Precision::Int8);
        // 中ほどから外側へ(感度が低い傾向。1.5Bの実測では6,20,7,9,10,18が低かった)。
        let mid = n_layers / 2;
        let mut order = candidates;
        order.sort_by_key(|&i| (i as i64 - mid as i64).abs());
        for &i in order.iter().take(k) {
            t.overrides.push((i, Precision::Int4));
        }
        Ok(t)
    }
}

#[cfg(test)]
mod auto_precision_tests {
    use super::*;
    const GB: u64 = 1 << 30;

    #[test]
    fn picks_f32_when_it_fits() {
        let t = PrecisionTable::auto_for_memory(6 * GB, 32 * GB, 28).unwrap();
        assert_eq!(t.default, Precision::F32);
        assert!(t.overrides.is_empty());
    }
    #[test]
    fn picks_int8_for_7b_on_32gb() {
        // 7B f32 は約30GB、予算22.4GB → INT8(約7.6GB)
        let t = PrecisionTable::auto_for_memory(30 * GB, 32 * GB, 28).unwrap();
        assert_eq!(t.default, Precision::Int8);
        assert!(t.overrides.is_empty());
    }
    #[test]
    fn mixes_int4_when_int8_does_not_fit() {
        // int8=8GB、予算7GB(空き10GB)→ INT4を足して収める。感度の高い層(0〜2,最終)は残す。
        let t = PrecisionTable::auto_for_memory(32 * GB, 10 * GB, 28).unwrap();
        assert_eq!(t.default, Precision::Int8);
        assert!(!t.overrides.is_empty());
        for (l, p) in &t.overrides {
            assert_eq!(*p, Precision::Int4);
            assert!(*l >= 3 && *l < 27, "sensitive layer {l} must stay INT8");
        }
    }
    #[test]
    fn errors_when_nothing_fits() {
        assert!(PrecisionTable::auto_for_memory(60 * GB, 8 * GB, 28).is_err());
    }
}

/// [`GptModel::set_matmul_dxil_offload`]で配線される、密GEMM専用の
/// D3D12 Computeオフロード先(2026-08-23新設)。
#[derive(Clone)]
pub struct DxilMatmulOffload {
    device: std::sync::Arc<dyn GpuDevice>,
    dxil: std::sync::Arc<Vec<u8>>,
    /// この`Linear`の重み行列(`weight_t`, in_dim×out_dim)をデバイスへ
    /// 常駐させたポインタ。重みは推論中不変なので、毎回H2D転送するのは
    /// 純粋な無駄(`lm_head`なら768×50257×4 ≒ 154MBを1トークンごとに
    /// 転送してしまう)。実測でこの常駐化により6〜10倍速くなった
    /// (`opencuda-blas/tests/sgemm_directx_bench.rs`参照)。
    ///
    /// 所有権は[`ResidentWeights`]が持ち、`GptModel`のdrop時にまとめて
    /// 解放される。
    b_ptr: opencuda_core::DevicePtr,
}

/// DXILオフロードでデバイス常駐させた重みの解放を担うRAIIハンドル
/// (2026-08-23新設)。`GptModel`が保持し、dropされた時点で全ポインタを
/// `device.free()`する。
pub struct ResidentWeights {
    device: std::sync::Arc<dyn GpuDevice>,
    ptrs: Vec<opencuda_core::DevicePtr>,
}

impl Drop for ResidentWeights {
    fn drop(&mut self) {
        for p in self.ptrs.drain(..) {
            if let Err(e) = self.device.free(p) {
                tracing::warn!("open-cuda-llm: failed to free resident DXIL weight buffer: {e}");
            }
        }
    }
}

impl std::fmt::Debug for DxilMatmulOffload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DxilMatmulOffload").field("device", &self.device.info().name).field("dxil_len", &self.dxil.len()).finish()
    }
}

impl Linear {
    fn random(rng: &mut SplitMix64, in_dim: usize, out_dim: usize) -> Self {
        let scale = 1.0 / (in_dim as f32).sqrt();
        Self { weight_t: random_vec(rng, in_dim * out_dim, scale), bias: vec![0.0; out_dim], in_dim, out_dim, spirv_matmul: None, dxil_offload: None, fp8_weight: None, qint_weight: None }
    }

    /// **2026-09-01新設**: 明示的な重み・バイアスから構築する
    /// (`fit_linear_adapter_output_layer`が最小二乗法で求めた係数を
    /// 実際の`Linear`として組み立てるために必要)。
    fn from_weights(weight_t: Vec<f32>, bias: Vec<f32>, in_dim: usize, out_dim: usize) -> Self {
        debug_assert_eq!(weight_t.len(), in_dim * out_dim);
        debug_assert_eq!(bias.len(), out_dim);
        Self { weight_t, bias, in_dim, out_dim, spirv_matmul: None, dxil_offload: None, fp8_weight: None, qint_weight: None }
    }

    /// **2026-09-01新設**: 全出力を常にゼロにする`Linear`(=このLinearの
    /// 出力は入力に依存せず常にゼロベクトル)。線形アダプタ層で
    /// Attentionサブ層の寄与を完全に無効化する(残差だけを通す)ために
    /// 使う。
    fn zeroed(in_dim: usize, out_dim: usize) -> Self {
        Self::from_weights(vec![0.0; in_dim * out_dim], vec![0.0; out_dim], in_dim, out_dim)
    }

    /// **2026-09-01新設**: 恒等写像(`out = in`、`in_dim == out_dim`が
    /// 前提)を計算する`Linear`。線形アダプタ層の`intermediate`
    /// サブ層に使い、`ln_2`(アフィン変換なし、標準化のみ)の出力を
    /// そのままGELUへ渡す(実質的な特徴量抽出はGELU自体が担う)。
    fn identity(dim: usize) -> Self {
        let mut weight_t = vec![0.0f32; dim * dim];
        for i in 0..dim {
            weight_t[i * dim + i] = 1.0;
        }
        Self::from_weights(weight_t, vec![0.0; dim], dim, dim)
    }

    fn forward(&self, device: &dyn GpuDevice, x: &[f32], seq_len: usize) -> Result<Vec<f32>> {
        debug_assert_eq!(x.len(), seq_len * self.in_dim);
        let mut out = vec![0.0f32; seq_len * self.out_dim];
        // DXILオフロードが配線済みなら、密GEMMだけをD3D12 Computeで実行する
        // (失敗した場合は黙って誤結果を返さず、そのままエラーを返す)。
        if let Some(off) = &self.dxil_offload {
            let result = opencuda_blas::sgemm_directx_resident_b(&*off.device, seq_len, self.in_dim, self.out_dim, x, off.b_ptr, &off.dxil)?;
            out.copy_from_slice(&result);
            for row in 0..seq_len {
                for c in 0..self.out_dim {
                    out[row * self.out_dim + c] += self.bias[c];
                }
            }
            return Ok(out);
        }
        // FP8 量子化済み重みが配線されていれば dequant-on-the-fly GEMM を通す。
        if let Some(q) = &self.fp8_weight {
            let result = opencuda_blas::sgemm_fp8_weight(device, seq_len, self.in_dim, self.out_dim, x, q)?;
            out.copy_from_slice(&result);
            for row in 0..seq_len {
                for c in 0..self.out_dim {
                    out[row * self.out_dim + c] += self.bias[c];
                }
            }
            return Ok(out);
        }
        if let (1, Some(QInt::I8(t))) = (seq_len, &self.qint_weight) {
            if t.group_size == self.out_dim && t.data.len() == self.in_dim * self.out_dim {
                let mut out = fast::matvec_i8(x, &t.data, &t.scales, self.out_dim);
                for (o, b) in out.iter_mut().zip(&self.bias) {
                    *o += b;
                }
                return Ok(out);
            }
        }
        if let Some(q) = &self.qint_weight {
            let result = match q {
                QInt::I8(t) => opencuda_blas::sgemm_int8_weight(seq_len, self.in_dim, self.out_dim, x, t)?,
                QInt::I4(t) => opencuda_blas::sgemm_int4_weight(seq_len, self.in_dim, self.out_dim, x, t)?,
            };
            out.copy_from_slice(&result);
            for row in 0..seq_len {
                for c in 0..self.out_dim {
                    out[row * self.out_dim + c] += self.bias[c];
                }
            }
            return Ok(out);
        }
        let spirv = self.spirv_matmul.as_deref().map(|v| v.as_slice());
        opencuda_blas::sgemm(device, seq_len, self.in_dim, self.out_dim, 1.0, x, &self.weight_t, 0.0, &mut out, spirv)?;
        for row in 0..seq_len {
            for c in 0..self.out_dim {
                out[row * self.out_dim + c] += self.bias[c];
            }
        }
        Ok(out)
    }

    /// この`Linear`の重みを FP8 量子化して`fp8_weight`へ格納する。
    /// `weight_t`(f32)はそのまま残す(DXIL/常駐経路が必要とする場合や、
    /// 量子化前後の比較検証のため)——真のメモリ削減が必要なら呼び出し側で
    /// クリアする。
    /// 重みをINT8/INT4へ量子化して`qint_weight`へ格納し、f32を解放する。
    /// グループは入力チャネル1行(out_dim要素)。
    fn quantize_to_int(&mut self, device: &dyn GpuDevice, bits: u8) -> Result<()> {
        let group = self.out_dim.max(1);
        self.qint_weight = Some(if bits == 8 {
            QInt::I8(opencuda_blas::quantize_int8(device, &self.weight_t, group)?)
        } else {
            QInt::I4(opencuda_blas::quantize_int4(device, &self.weight_t, std::env::var("QWEN_INT4_GROUP").ok().and_then(|v| v.parse().ok()).unwrap_or(128))?)
        });
        self.weight_t = Vec::new();
        Ok(())
    }

    fn quantize_to_fp8(&mut self, device: &dyn GpuDevice, format: opencuda_blas::Fp8Format) -> Result<()> {
        // 転置レイアウト(in_dim×out_dim, 行優先)の各行(= 出力チャネル方向で
        // なく入力チャネル 1 本ぶん)をグループにする。out_dim を group_size に
        // すると重みの1行が1スケールを共有する。
        let group = self.out_dim.max(1);
        let q = match format {
            opencuda_blas::Fp8Format::E4M3 => opencuda_blas::quantize_fp8_e4m3(device, &self.weight_t, group)?,
            opencuda_blas::Fp8Format::E5M2 => opencuda_blas::quantize_fp8_e5m2(device, &self.weight_t, group)?,
        };
        self.fp8_weight = Some(q);
        Ok(())
    }
}

struct LayerNorm {
    weight: Vec<f32>,
    bias: Vec<f32>,
    eps: f32,
}

impl LayerNorm {
    fn identity(dim: usize, eps: f32) -> Self {
        Self { weight: vec![1.0; dim], bias: vec![0.0; dim], eps }
    }

    fn forward(&self, x: &mut [f32], seq_len: usize, dim: usize) {
        for row in 0..seq_len {
            let slice = &mut x[row * dim..(row + 1) * dim];
            let mean: f32 = slice.iter().sum::<f32>() / dim as f32;
            let var: f32 = slice.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / dim as f32;
            let inv_std = 1.0 / (var + self.eps).sqrt();
            for (i, v) in slice.iter_mut().enumerate() {
                *v = (*v - mean) * inv_std * self.weight[i] + self.bias[i];
            }
        }
    }
}

/// `gelu_new`(GPT-2のHugging Face実装が使うtanh近似GELU、
/// `config.json`の`activation_function: "gelu_new"`に対応)。
/// `0.5x(1+tanh(sqrt(2/pi)(x+0.044715x^3)))`。
fn gelu_inplace(x: &mut [f32]) {
    const SQRT_2_OVER_PI: f64 = 0.7978845608028654;
    for v in x.iter_mut() {
        let xf = *v as f64;
        let inner = SQRT_2_OVER_PI * (xf + 0.044715 * xf.powi(3));
        *v = (0.5 * xf * (1.0 + inner.tanh())) as f32;
    }
}

/// **アーキテクチャ注記(2026-07-25、safetensorsローダー追加時に変更)**:
/// 当初は(BERT/GPT-1系と同じ)post-LN——Attention/FFNの後に残差加算+LN——
/// だったが、実在のGPT-2の学習済み重みをそのまま読み込んで意味のある
/// 出力を得るには、GPT-2が採用しているpre-LN(Attention/FFNの「前」に
/// 正規化を適用し、残差加算は正規化前の`hidden`に対して行う)へ構造を
/// 合わせる必要があったため変更した。ランダム初期化パス(`load_random`)
/// はpre-LN/post-LNどちらでも数学的な整合性(KVキャッシュ増分計算と
/// フルスクラッチ再計算の一致)に影響しないため、既存テストへの
/// 悪影響は無い。
struct DecoderLayer {
    ln_1: LayerNorm,
    /// Q/K/Vを1本に融合した`Linear`(`out_dim = 3*hidden`、列0..hidden=Q・
    /// hidden..2*hidden=K・2*hidden..3*hidden=V)。2026-08-04に3本の独立
    /// した`Linear`から統合(上記`load_conv1d`呼び出し箇所のコメント参照)。
    qkv: Linear,
    attn_out: Linear,
    ln_2: LayerNorm,
    intermediate: Linear,
    output: Linear,
    /// **2026-08-07新設**: [`GptModel::enable_mla_kv_compression`]配線先。
    /// ヘッドごとのMLA低ランク射影(`opencuda_blas::mla_compress_kv`/
    /// `mla_decompress_kv`土台)、`None`(既定)なら従来通りKVキャッシュを
    /// フル精度のまま保持する(後方互換、既存テストへの影響ゼロ)。
    mla: Option<Vec<MlaHeadProjection>>,
    /// **2026-09-01新設: Attentionサブ層を丸ごとスキップする軽量パス**。
    /// `true`のとき、`forward_step`/`forward_prefill`は`ln_1`・QKV射影・
    /// Attention計算(QKᵀ/softmax/P·V)・`attn_out`・KVキャッシュへの
    /// push を**一切実行せず**、残差(`hidden`)をそのままFFNサブ層へ
    /// 渡す。[`DecoderLayer::linear_adapter`]が構築するアダプタ層は
    /// `qkv`/`attn_out`が常にゼロ出力(=Attention寄与がゼロ)なので、
    /// このスキップは数値的にビット単位で等価でありながら、無駄な
    /// QKV射影・softmax・GEMMディスパッチを丸ごと省ける。既定は`false`
    /// (通常の層は従来通りAttentionを計算する、後方互換)。
    skip_attention: bool,
}

impl DecoderLayer {
    fn random(rng: &mut SplitMix64, hidden: usize, intermediate: usize, eps: f32) -> Self {
        Self {
            ln_1: LayerNorm::identity(hidden, eps),
            qkv: Linear::random(rng, hidden, 3 * hidden),
            attn_out: Linear::random(rng, hidden, hidden),
            ln_2: LayerNorm::identity(hidden, eps),
            intermediate: Linear::random(rng, hidden, intermediate),
            output: Linear::random(rng, intermediate, hidden),
            mla: None,
            skip_attention: false,
        }
    }

    /// **2026-09-01新設: 線形アダプタ層**。連続ブロック除去
    /// (`find_best_layer_block_to_remove`/`remove_layer_block`)後の
    /// 「除去した分は跡形もなく消える」設計に代わる新しい選択肢——
    /// 除去したブロックが実際に何を計算していたかを、最小二乗法で
    /// フィットした1層だけで近似する(SHIFT-LLM/SlimLLM等の closed-form
    /// 線形置換アプローチに着想を得た独自実装、arXiv:2608.25068/
    /// arXiv:2505.22689——**正直な開示**: これらはごく最近の論文であり、
    /// 本実装はその再現実装ではなく着想のみを借りた独自の簡略版)。
    ///
    /// 構造:
    /// - `ln_1`: アフィン変換なしのLayerNorm(既存の`identity`と同じ)
    /// - `qkv`/`attn_out`: **常にゼロを出力する`Linear`**——Attention
    ///   サブ層の寄与をゼロに潰し、残差(`hidden`)だけがそのまま通過
    ///   する。**2026-09-01**: 加えて`skip_attention = true`を立てる
    ///   ため、`forward_step`/`forward_prefill`はこの層のQKV射影・
    ///   softmax・P·V・`attn_out`・KVキャッシュpushを**そもそも実行
    ///   しない**(ゼロの`Linear`は数学的なフォールバックとしてのみ
    ///   残す)。従来は「出力を捨てるだけで計算コストは残る」設計
    ///   だったが、この軽量パスで無駄な演算・GEMMディスパッチを丸ごと
    ///   省ける(数値的にはビット単位で等価)。
    /// - `ln_2`: アフィン変換なしのLayerNorm(標準化のみ)
    /// - `intermediate`: 恒等写像の`Linear`(`intermediate_size ==
    ///   hidden_size`固定)——実質的な非線形特徴抽出は次のGELU自体が担う
    /// - `output`: **最小二乗法でフィットした`Linear`**(唯一の学習
    ///   パラメータ)——`GELU(LayerNorm(hidden_before))`を入力特徴量、
    ///   `hidden_after_original - hidden_before`(除去ブロックの残差
    ///   寄与)を目的変数として、勾配降下法を一切使わない閉形式の
    ///   リッジ回帰で求める。
    fn linear_adapter(hidden_size: usize, eps: f32, output_weight_t: Vec<f32>, output_bias: Vec<f32>) -> Self {
        Self {
            ln_1: LayerNorm::identity(hidden_size, eps),
            qkv: Linear::zeroed(hidden_size, 3 * hidden_size),
            attn_out: Linear::zeroed(hidden_size, hidden_size),
            ln_2: LayerNorm::identity(hidden_size, eps),
            intermediate: Linear::identity(hidden_size),
            output: Linear::from_weights(output_weight_t, output_bias, hidden_size, hidden_size),
            mla: None,
            skip_attention: true,
        }
    }

    /// 1トークン分(`hidden`は`hidden_size`長の単一行)を処理し、
    /// このレイヤーの`cache`へ今回のk/vを追加した上で出力を返す
    /// (causalマスクは「まだキャッシュに存在しない未来のトークンは
    /// そもそも追加されていない」ことで自然に実現される、明示的な
    /// マスク行列は不要)。pre-LN(GPT-2方式、上記構造体docコメント参照)。
    #[allow(clippy::too_many_arguments)]
    fn forward_step(
        &self,
        device: &dyn GpuDevice,
        hidden: &[f32],
        cache: &mut [KvCacheHead],
        hidden_size: usize,
        num_heads: usize,
        softmax_spirv: Option<&[u8]>,
        flash_spirv: Option<(&[u8], usize)>,
    ) -> Result<Vec<f32>> {
        // **2026-09-01: Attentionスキップ軽量パス**。`linear_adapter`が
        // 構築した層は`qkv`/`attn_out`が常にゼロ出力=Attention寄与が
        // ゼロなので、ln_1・QKV射影・softmax・P·V・attn_out・KVキャッシュ
        // pushを丸ごと省いて残差だけをFFNへ渡しても数値的にビット単位で
        // 等価。無駄なGEMM/softmaxディスパッチを削減する。
        if self.skip_attention {
            let hidden2 = hidden.to_vec();
            let mut normed2 = hidden2.clone();
            self.ln_2.forward(&mut normed2, 1, hidden_size);
            let mut intermediate = self.intermediate.forward(device, &normed2, 1)?;
            gelu_inplace(&mut intermediate);
            let ffn_out = self.output.forward(device, &intermediate, 1)?;
            let mut hidden3 = hidden2;
            for (a, b) in hidden3.iter_mut().zip(ffn_out.iter()) {
                *a += b;
            }
            return Ok(hidden3);
        }

        let head_dim = hidden_size / num_heads;

        let mut normed = hidden.to_vec();
        self.ln_1.forward(&mut normed, 1, hidden_size);

        // 2026-08-04: Q/K/Vを3回の別々のGEMMではなく、融合`c_attn`への
        // 1回のGEMMで計算し、出力を列方向に3分割する(下記`forward_prefill`
        // と全く同じ分割規約)。
        let qkv = self.qkv.forward(device, &normed, 1)?;
        let q = &qkv[0..hidden_size];
        let k = &qkv[hidden_size..2 * hidden_size];
        let v = &qkv[2 * hidden_size..3 * hidden_size];

        let mut context = vec![0.0f32; hidden_size];
        for (h, cache_head) in cache.iter_mut().enumerate().take(num_heads) {
            let col_start = h * head_dim;
            let q_h = &q[col_start..col_start + head_dim];
            let k_h = &k[col_start..col_start + head_dim];
            let v_h = &v[col_start..col_start + head_dim];

            let spirv = self.qkv.spirv_matmul.as_deref().map(|v| v.as_slice());
            let proj = self.mla.as_ref().map(|v| &v[h]);
            cache_head.push(device, k_h, v_h, proj, spirv)?;
            let n = cache_head.n;
            let (k_all, v_all) = cache_head.current_kv(device, head_dim, proj, spirv)?;

            // qを n 回複製して n x n の attention を計算し、先頭行(全行
            // 同一)だけを使う(モジュールdocコメント参照、素朴だが正しい)。
            let mut q_full = vec![0.0f32; n * head_dim];
            for row in q_full.chunks_exact_mut(head_dim) {
                row.copy_from_slice(q_h);
            }
            // **2026-08-07新設**: `flash_spirv`が配線済みなら、QKᵀ・softmax・
            // P·Vを1回のディスパッチで完結する`flash_attention_with_spirv`
            // (open-cuda側2026-08-07 HANDOFF「次にすべきこと(1)」対応)を使う。
            // `q_full`/`k_all`/`v_all`はいずれもすでに`n*head_dim`長(先頭行
            // 複製方式、モジュールdocコメント参照)で`flash_attention_with_
            // spirv`の`seq_len=n`契約とそのまま一致するため、追加の変換は
            // 不要。未配線(`None`、既定)の場合は従来通り
            // `scaled_dot_product_attention_with_spirv_and_softmax`
            // (GEMM+softmaxを別々にディスパッチする経路)にフォールバックする
            // (後方互換、既存呼び出し元・テストへの影響なし)。
            let out = if let Some((flash_bytes, block_size)) = flash_spirv {
                opencuda_blas::flash_attention_with_spirv(device, &q_full, &k_all, &v_all, n, head_dim, block_size, flash_bytes)?
            } else {
                opencuda_blas::scaled_dot_product_attention_with_spirv_and_softmax(
                    device,
                    &q_full,
                    &k_all,
                    &v_all,
                    n,
                    head_dim,
                    spirv,
                    softmax_spirv,
                )?
            };
            context[col_start..col_start + head_dim].copy_from_slice(&out[0..head_dim]);
        }

        let attn_dense = self.attn_out.forward(device, &context, 1)?;
        let mut hidden2 = hidden.to_vec();
        for (a, b) in hidden2.iter_mut().zip(attn_dense.iter()) {
            *a += b; // residual(正規化前のhiddenへ加算、pre-LN方式)
        }

        let mut normed2 = hidden2.clone();
        self.ln_2.forward(&mut normed2, 1, hidden_size);

        let mut intermediate = self.intermediate.forward(device, &normed2, 1)?;
        gelu_inplace(&mut intermediate);

        let ffn_out = self.output.forward(device, &intermediate, 1)?;
        let mut hidden3 = hidden2.clone();
        for (a, b) in hidden3.iter_mut().zip(ffn_out.iter()) {
            *a += b; // residual
        }

        Ok(hidden3)
    }

    /// **2026-08-04新設(プリフィル/デコード分離、`aruaru-llm`側
    /// 2026-07-26 HANDOFFで指摘された次の設計変更(a))**: プロンプト全体
    /// (`seq_len`トークン)を1回のバッチ処理として通す。`forward_step`が
    /// 1トークンずつ`seq_len=1`でLinear/GEMMを呼ぶのに対し、本メソッドは
    /// Q/K/V融合GEMM・`attn_out`・`intermediate`・`output`の4つのLinearを
    /// いずれも`seq_len=プロンプト長`の**本当のGEMM(m>1)**として1回ずつ
    /// 呼ぶ(レイヤーあたりのディスパッチ回数が`4*seq_len`から`4`へ削減)。
    /// Attention自体は引き続き位置ごとの因果性(causality)を守るため、
    /// 各行(トークン位置)を昇順に処理し、その位置までのキャッシュのみを
    /// 参照する(`forward_step`をprompt長ぶん呼んだ場合と全く同じ順序で
    /// KVキャッシュを構築・参照する)。
    ///
    /// **数値的な同値性の根拠**: LayerNorm・Linear(GEMM)・GELU・残差加算は
    /// いずれも「各行(トークン位置)ごとに独立」した計算であり、バッチ
    /// (`seq_len`行まとめて1回のGEMM)で計算しても、行ごとに`seq_len`回
    /// `forward_step`を呼んだ場合と同じ内積・同じ累積順序になる
    /// (`sgemm`のCPU素朴実装は出力の各要素を独立に`sum_k`で計算するため、
    /// `m`が1でもNでも各行の計算結果は変わらない)。Attentionもキャッシュへの
    /// push順序を`forward_step`の逐次呼び出しと同じ昇順に保つことで、
    /// 同一の入力から同一の出力が得られる。よって本メソッドは
    /// 「挙動を変えない最適化」であり、`forward_step`をprompt長ぶん
    /// ループした場合とビット完全に一致する(open-cuda-llm側テスト
    /// `prefill_batch_matches_sequential_forward_step`で検証)。
    #[allow(clippy::too_many_arguments)]
    fn forward_prefill(
        &self,
        device: &dyn GpuDevice,
        hidden_batch: &[f32],
        seq_len: usize,
        caches: &mut [KvCacheHead],
        hidden_size: usize,
        num_heads: usize,
        softmax_spirv: Option<&[u8]>,
        flash_spirv: Option<(&[u8], usize)>,
    ) -> Result<Vec<f32>> {
        debug_assert_eq!(hidden_batch.len(), seq_len * hidden_size);

        // **2026-09-01: Attentionスキップ軽量パス**(`forward_step`と同じ
        // 理由——`linear_adapter`層はAttention寄与がゼロなのでビット単位で
        // 等価)。バッチ全体のQKV射影・行ごとのsoftmax・P·V・`attn_out`の
        // 4回ぶんのGEMM/ディスパッチと、seq_len個ぶんのKVキャッシュpushを
        // 丸ごと省く。
        if self.skip_attention {
            let hidden2 = hidden_batch.to_vec();
            let mut normed2 = hidden2.clone();
            self.ln_2.forward(&mut normed2, seq_len, hidden_size);
            let mut intermediate = self.intermediate.forward(device, &normed2, seq_len)?;
            gelu_inplace(&mut intermediate);
            let ffn_out = self.output.forward(device, &intermediate, seq_len)?;
            let mut hidden3 = hidden2;
            for (a, b) in hidden3.iter_mut().zip(ffn_out.iter()) {
                *a += b;
            }
            return Ok(hidden3);
        }

        let head_dim = hidden_size / num_heads;

        let mut normed = hidden_batch.to_vec();
        self.ln_1.forward(&mut normed, seq_len, hidden_size);

        // 1回のバッチGEMM(m=seq_len)でQ/K/Vをまとめて計算する。
        let qkv = self.qkv.forward(device, &normed, seq_len)?;

        let mut context = vec![0.0f32; seq_len * hidden_size];
        for row in 0..seq_len {
            let qkv_row = &qkv[row * 3 * hidden_size..(row + 1) * 3 * hidden_size];
            let q_row = &qkv_row[0..hidden_size];
            let k_row = &qkv_row[hidden_size..2 * hidden_size];
            let v_row = &qkv_row[2 * hidden_size..3 * hidden_size];

            for (h, cache_head) in caches.iter_mut().enumerate().take(num_heads) {
                let col_start = h * head_dim;
                let q_h = &q_row[col_start..col_start + head_dim];
                let k_h = &k_row[col_start..col_start + head_dim];
                let v_h = &v_row[col_start..col_start + head_dim];

                let spirv = self.qkv.spirv_matmul.as_deref().map(|v| v.as_slice());
                let proj = self.mla.as_ref().map(|v| &v[h]);
                cache_head.push(device, k_h, v_h, proj, spirv)?;
                let n = cache_head.n;
                let (k_all, v_all) = cache_head.current_kv(device, head_dim, proj, spirv)?;

                let mut q_full = vec![0.0f32; n * head_dim];
                for q_full_row in q_full.chunks_exact_mut(head_dim) {
                    q_full_row.copy_from_slice(q_h);
                }
                // 上記`forward_step`と同じ理由(2026-08-07新設)でflash_spirv
                // 優先の分岐にする。
                let out = if let Some((flash_bytes, block_size)) = flash_spirv {
                    opencuda_blas::flash_attention_with_spirv(device, &q_full, &k_all, &v_all, n, head_dim, block_size, flash_bytes)?
                } else {
                    opencuda_blas::scaled_dot_product_attention_with_spirv_and_softmax(
                        device,
                        &q_full,
                        &k_all,
                        &v_all,
                        n,
                        head_dim,
                        spirv,
                        softmax_spirv,
                    )?
                };
                context[row * hidden_size + col_start..row * hidden_size + col_start + head_dim].copy_from_slice(&out[0..head_dim]);
            }
        }

        // 1回のバッチGEMM(m=seq_len)。
        let attn_dense = self.attn_out.forward(device, &context, seq_len)?;
        let mut hidden2 = hidden_batch.to_vec();
        for (a, b) in hidden2.iter_mut().zip(attn_dense.iter()) {
            *a += b;
        }

        let mut normed2 = hidden2.clone();
        self.ln_2.forward(&mut normed2, seq_len, hidden_size);

        // 1回のバッチGEMM(m=seq_len)。
        let mut intermediate = self.intermediate.forward(device, &normed2, seq_len)?;
        gelu_inplace(&mut intermediate);

        // 1回のバッチGEMM(m=seq_len)。
        let ffn_out = self.output.forward(device, &intermediate, seq_len)?;
        let mut hidden3 = hidden2.clone();
        for (a, b) in hidden3.iter_mut().zip(ffn_out.iter()) {
            *a += b;
        }

        Ok(hidden3)
    }
}

/// **2026-08-07新設**: [`opencuda_blas::mla_compress_kv`]/`mla_decompress_kv`を
/// ヘッド単位で使うための射影行列一式(DeepSeek-V3のMLA構想と同じ
/// down-projection/up-projectionのペア)。[`GptModel::enable_mla_kv_compression`]
/// が乱数初期化する——実運用の学習済み重みではない点は`opencuda-blas`側の
/// 既存の開示と同じ(このクレートでの「配線」は、計算経路が正しく
/// KVキャッシュ経路まで繋がることの実証が目的)。
/// **2026-08-08新設**: [`GptModel::enable_mla_kv_compression_calibrated`]の
/// 核心部分。`rows_flat`(`num_rows x dim`の実活性化行列、行優先)の非中心
/// 二次モーメント行列`XᵀX`(`dim x dim`、対称半正定値)を`nalgebra`の対称
/// 固有値分解で解き、固有値降順で上位`d_c`個の固有ベクトルを`down_proj`
/// (`dim x d_c`)の列として並べる。直交基底なので`up_proj`(`d_c x dim`)は
/// 単純に転置(このモジュールdocコメントの制約(a)参照)。
fn pca_top_directions(rows_flat: &[f32], num_rows: usize, dim: usize, d_c: usize) -> (Vec<f32>, Vec<f32>) {
    debug_assert_eq!(rows_flat.len(), num_rows * dim);
    let x = nalgebra::DMatrix::from_row_slice(num_rows, dim, rows_flat);
    let cov = x.transpose() * &x; // dim x dim
    let eig = nalgebra::SymmetricEigen::new(cov);

    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&a, &b| eig.eigenvalues[b].partial_cmp(&eig.eigenvalues[a]).unwrap_or(std::cmp::Ordering::Equal));

    let mut down_proj = vec![0f32; dim * d_c];
    for (col, &src_col) in order.iter().take(d_c).enumerate() {
        for row in 0..dim {
            down_proj[row * d_c + col] = eig.eigenvectors[(row, src_col)];
        }
    }
    let mut up_proj = vec![0f32; d_c * dim];
    for r in 0..d_c {
        for c in 0..dim {
            up_proj[r * dim + c] = down_proj[c * d_c + r];
        }
    }
    (down_proj, up_proj)
}

/// **2026-09-01新設**: [`DecoderLayer::linear_adapter`]の`output`
/// サブ層を、閉形式のリッジ回帰でフィットする。
///
/// `hidden_before_flat`/`hidden_after_flat`は`num_rows x hidden_size`の
/// 行優先配列(各行=1トークン位置の隠れ状態、除去対象ブロックの直前/
/// 直後で収集したもの)。まず`DecoderLayer::linear_adapter`が実際の
/// 推論時に計算するのと**全く同じ手順**(`LayerNorm::identity`で標準化
/// →`gelu_inplace`)で特徴量を再現し、目的変数は残差
/// (`hidden_after - hidden_before`、Attentionサブ層がゼロ・FFNサブ層の
/// 加算前の`hidden2`が`hidden_before`と一致するという設計上の前提に
/// 基づく)とする。
///
/// リッジ正則化(`ridge_lambda`)により、`num_rows < hidden_size`
/// (較正サンプルが次元数より少ない、劣決定系)の場合でも数値的に安定した
/// 解が得られる——完全な最小二乗解ではなく、正則化により大きすぎる
/// 重みへペナルティを課した近似解になる(過学習・数値的不安定性を
/// 避けるための標準的なテクニック)。
fn fit_linear_adapter_output_layer(hidden_size: usize, eps: f32, hidden_before_flat: &[f32], hidden_after_flat: &[f32], num_rows: usize, ridge_lambda: f32) -> Result<(Vec<f32>, Vec<f32>)> {
    debug_assert_eq!(hidden_before_flat.len(), num_rows * hidden_size);
    debug_assert_eq!(hidden_after_flat.len(), num_rows * hidden_size);
    anyhow::ensure!(num_rows > 0, "open-cuda-llm: fit_linear_adapter_output_layer: num_rows must be > 0");

    let ln = LayerNorm::identity(hidden_size, eps);
    let mut features = hidden_before_flat.to_vec();
    ln.forward(&mut features, num_rows, hidden_size);
    gelu_inplace(&mut features);

    let mut targets = vec![0.0f32; num_rows * hidden_size];
    for i in 0..targets.len() {
        targets[i] = hidden_after_flat[i] - hidden_before_flat[i];
    }

    // X = [features | 1] (num_rows x (hidden_size+1)), Y = targets (num_rows x hidden_size)。
    // (X^T X + λI) W = X^T Y を解く(閉形式リッジ回帰、勾配降下法は使わない)。
    let d = hidden_size;
    let mut x_aug = nalgebra::DMatrix::<f32>::zeros(num_rows, d + 1);
    for r in 0..num_rows {
        for c in 0..d {
            x_aug[(r, c)] = features[r * d + c];
        }
        x_aug[(r, d)] = 1.0;
    }
    let y = nalgebra::DMatrix::from_row_slice(num_rows, d, &targets);
    let xt = x_aug.transpose();
    let mut xtx = &xt * &x_aug; // (d+1) x (d+1)
    for i in 0..=d {
        xtx[(i, i)] += ridge_lambda;
    }
    let xty = &xt * &y; // (d+1) x d

    let w_aug = xtx.lu().solve(&xty).ok_or_else(|| anyhow::anyhow!("open-cuda-llm: fit_linear_adapter_output_layer: ridge regression normal equations are singular even after regularization (try a larger ridge_lambda)"))?;

    let mut output_weight_t = vec![0f32; d * d];
    for r in 0..d {
        for c in 0..d {
            output_weight_t[r * d + c] = w_aug[(r, c)];
        }
    }
    let output_bias: Vec<f32> = (0..d).map(|c| w_aug[(d, c)]).collect();
    Ok((output_weight_t, output_bias))
}

struct MlaHeadProjection {
    /// `head_dim x d_c`。
    down_proj: Vec<f32>,
    /// `d_c x head_dim`。
    up_proj: Vec<f32>,
    d_c: usize,
}

/// ヘッド単位のKVキャッシュ(`DecoderLayer::forward_step`内で使用)。
///
/// **2026-08-07変更**: [`MlaHeadProjection`]が渡された場合、フル精度の
/// `k`/`v`ではなく、低ランク射影された潜在表現(`k_latent`/`v_latent`、
/// `d_c`次元)のみを保持する(実際のメモリ削減の配線——
/// `opencuda-blas::mla_compress_kv`/`mla_decompress_kv`が単体の部品として
/// 存在するだけだった状態を、KVキャッシュの実経路まで繋いだ)。
/// `None`(既定)の場合は従来通りフル精度のまま`k`/`v`に積む
/// (後方互換、既存の数値一致テストへの影響ゼロ)。
struct KvCacheHead {
    k: Vec<f32>,
    v: Vec<f32>,
    k_latent: Vec<f32>,
    v_latent: Vec<f32>,
    /// INT8保持(2026-11-21、`push_q8`)。非空のときK/Vはこちらに入り、`k`/`v`は空。
    /// 1トークンごとに絶対値最大スケール(`k_s`/`v_s`)で量子化する。
    k_q: Vec<i8>,
    v_q: Vec<i8>,
    k_s: Vec<f32>,
    v_s: Vec<f32>,
    n: usize,
}

fn q8_row(x: &[f32], q: &mut Vec<i8>, s: &mut Vec<f32>) {
    let m = x.iter().fold(0f32, |a, &v| a.max(v.abs()));
    let sc = if m == 0.0 { 1.0 } else { m / 127.0 };
    s.push(sc);
    q.extend(x.iter().map(|&v| (v / sc).round().clamp(-127.0, 127.0) as i8));
}

fn dq8(q: &[i8], s: &[f32], head_dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(q.len());
    for (row, &sc) in q.chunks_exact(head_dim).zip(s) {
        out.extend(row.iter().map(|&v| v as f32 * sc));
    }
    out
}

impl KvCacheHead {
    fn empty() -> Self {
        Self { k: Vec::new(), v: Vec::new(), k_latent: Vec::new(), v_latent: Vec::new(), k_q: Vec::new(), v_q: Vec::new(), k_s: Vec::new(), v_s: Vec::new(), n: 0 }
    }

    /// 1トークンぶんをINT8で保持する(MLA圧縮とは併用しない)。
    fn push_q8(&mut self, k_row: &[f32], v_row: &[f32]) {
        q8_row(k_row, &mut self.k_q, &mut self.k_s);
        q8_row(v_row, &mut self.v_q, &mut self.v_s);
        self.n += 1;
    }

    /// 1クエリぶんの Attention。キャッシュを行列へ展開せず、行ごとに内積を取る。
    fn attend_one(&self, q: &[f32], out: &mut [f32]) {
        let d = q.len();
        let scale = 1.0 / (d as f32).sqrt();
        let mut p: Vec<f32> = if self.k_q.is_empty() {
            self.k.chunks_exact(d).map(|k| k.iter().zip(q).map(|(a, b)| a * b).sum::<f32>() * scale).collect()
        } else {
            self.k_q.chunks_exact(d).zip(&self.k_s).map(|(k, &s)| fast::dot_i8(q, k) * s * scale).collect()
        };
        fast::softmax(&mut p);
        out.fill(0.0);
        if self.v_q.is_empty() {
            for (v, &w) in self.v.chunks_exact(d).zip(&p) {
                for (o, x) in out.iter_mut().zip(v) {
                    *o += w * x;
                }
            }
        } else {
            for ((v, &s), &w) in self.v_q.chunks_exact(d).zip(&self.v_s).zip(&p) {
                fast::axpy_i8(out, v, w * s);
            }
        }
    }

    /// 保持中のK/Vを f32 の行列として返す(INT8保持なら復元、通常なら借用)。
    fn rows(&self, head_dim: usize) -> (std::borrow::Cow<'_, [f32]>, std::borrow::Cow<'_, [f32]>) {
        if self.k_q.is_empty() {
            (std::borrow::Cow::Borrowed(&self.k[..]), std::borrow::Cow::Borrowed(&self.v[..]))
        } else {
            (std::borrow::Cow::Owned(dq8(&self.k_q, &self.k_s, head_dim)), std::borrow::Cow::Owned(dq8(&self.v_q, &self.v_s, head_dim)))
        }
    }

    /// INT8保持で実際に確保しているバイト数(試験・測定用)。
    #[allow(dead_code)]
    fn stored_bytes(&self) -> usize {
        (self.k.len() + self.v.len() + self.k_latent.len() + self.v_latent.len() + self.k_s.len() + self.v_s.len()) * 4 + self.k_q.len() + self.v_q.len()
    }

    /// 1トークンぶん(`head_dim`長)のk/vをキャッシュへ追加する。
    /// `proj`が`Some`なら、フル精度のまま保持せず`mla_compress_kv`で
    /// `d_c`次元へ圧縮してから保存する(`spirv`は`sgemm`のVulkan経路用、
    /// 既存の`Linear::forward`呼び出しと同じ規約)。
    fn push(&mut self, device: &dyn GpuDevice, k_row: &[f32], v_row: &[f32], proj: Option<&MlaHeadProjection>, spirv: Option<&[u8]>) -> Result<()> {
        match proj {
            Some(p) => {
                let head_dim = k_row.len();
                let k_lat = opencuda_blas::mla_compress_kv(device, 1, head_dim, p.d_c, k_row, &p.down_proj, spirv)?;
                let v_lat = opencuda_blas::mla_compress_kv(device, 1, head_dim, p.d_c, v_row, &p.down_proj, spirv)?;
                self.k_latent.extend_from_slice(&k_lat);
                self.v_latent.extend_from_slice(&v_lat);
            }
            None => {
                self.k.extend_from_slice(k_row);
                self.v.extend_from_slice(v_row);
            }
        }
        self.n += 1;
        Ok(())
    }

    /// これまでキャッシュした`n x head_dim`のk/vを返す。`proj`が`Some`の
    /// 場合は潜在表現から`mla_decompress_kv`で復元する(学習済み重みを
    /// 使わない限り元のk/vとは一致しない点は`opencuda-blas`側の開示通り、
    /// このクレートはあくまで「復元してAttentionへ渡す」経路の配線を担う)。
    fn current_kv(&self, device: &dyn GpuDevice, head_dim: usize, proj: Option<&MlaHeadProjection>, spirv: Option<&[u8]>) -> Result<(Vec<f32>, Vec<f32>)> {
        match proj {
            Some(p) => {
                let k = opencuda_blas::mla_decompress_kv(device, self.n, p.d_c, head_dim, &self.k_latent, &p.up_proj, spirv)?;
                let v = opencuda_blas::mla_decompress_kv(device, self.n, p.d_c, head_dim, &self.v_latent, &p.up_proj, spirv)?;
                Ok((k, v))
            }
            None => {
                let (k, v) = self.rows(head_dim);
                Ok((k.into_owned(), v.into_owned()))
            }
        }
    }

    /// **2026-08-17新設(投機的デコード`GptModel::generate_speculative`
    /// 向け)**: キャッシュ長を`new_n`(`<= self.n`)へ巻き戻す。ドラフト
    /// モデルが提案した複数トークンをターゲットモデルで一括検証した後、
    /// 実際に採用された分だけを残して残りを捨てるために使う。
    /// **正直な開示・制約**: MLA低ランク圧縮(`k_latent`/`v_latent`が
    /// 非空)のキャッシュには未対応——`generate_speculative`側で
    /// MLA有効モデルを`ensure!`で拒否しているため、この関数が
    /// 実際にMLA圧縮キャッシュへ呼ばれることは無い前提。
    fn truncate(&mut self, new_n: usize, head_dim: usize) {
        debug_assert!(new_n <= self.n, "open-cuda-llm: KvCacheHead::truncate: new_n={new_n} must be <= current n={}", self.n);
        debug_assert!(self.k_latent.is_empty() && self.v_latent.is_empty(), "open-cuda-llm: KvCacheHead::truncate: MLA-compressed caches are not supported");
        self.k.truncate(new_n * head_dim);
        self.v.truncate(new_n * head_dim);
        self.k_q.truncate(new_n * head_dim);
        self.v_q.truncate(new_n * head_dim);
        self.k_s.truncate(new_n);
        self.v_s.truncate(new_n);
        self.n = new_n;
    }
}

/// 2つの等長ベクトルのコサイン類似度。いずれかのノルムが0(全ゼロ
/// ベクトル)の場合は比較不能なので`None`を返す(0除算を避ける、
/// 呼び出し側〈`analyze_layer_redundancy`〉はその位置をサンプルとして
/// 数えないだけで、処理全体は継続する)。
fn cosine_similarity(a: &[f32], b: &[f32]) -> Option<f32> {
    debug_assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        norm_a += (x as f64) * (x as f64);
        norm_b += (y as f64) * (y as f64);
    }
    if norm_a <= 0.0 || norm_b <= 0.0 {
        return None;
    }
    Some((dot / (norm_a.sqrt() * norm_b.sqrt())) as f32)
}

/// **2026-09-01新設**: [`GptModel::analyze_layer_redundancy`]が1層ぶん
/// 返すレポート。`block_influence`はShortGPT論文
/// ([arXiv:2403.03853](https://arxiv.org/abs/2403.03853))のBlock
/// Influence指標(`1 - 入力/出力のコサイン類似度`の平均)——低いほど
/// その層は恒等写像に近く冗長。
#[derive(Debug, Clone, serde::Serialize)]
pub struct LayerRedundancyReport {
    pub layer_index: usize,
    pub block_influence: f32,
    /// この平均の元になった実際のサンプル数(トークン位置×サンプル文数)。
    /// 極端に小さい場合、この推定は信頼性が低い(呼び出し側が判断できる
    /// よう常に開示する)。
    pub sample_count: usize,
}

/// **2026-09-01新設**: [`GptModel::find_best_layer_block_to_remove`]が
/// 選んだ、除去対象の連続ブロック。
#[derive(Debug, Clone, serde::Serialize)]
pub struct BlockRemovalCandidate {
    pub start: usize,
    pub len: usize,
    /// ブロック直前/直後の隠れ状態の平均コサイン類似度(1に近いほど
    /// 「除去してもほぼ変わらない」)。
    pub block_similarity: f32,
    pub sample_count: usize,
}

/// **2026-09-01新設**: [`GptModel::fold_block_with_linear_adapter`]の結果。
#[derive(Debug, Clone, serde::Serialize)]
pub struct AdapterFoldReport {
    pub original_layer_count: usize,
    pub layer_count_after: usize,
    pub block_start: usize,
    pub block_len: usize,
    /// 線形アダプタのフィットに使った実際のサンプル行数(トークン位置数)。
    /// `hidden_size`より大幅に少ない場合、フィット結果の信頼性は低い
    /// (呼び出し側が判断できるよう常に開示する)。
    pub fit_sample_rows: usize,
    /// **2026-09-01新設**: 実際に使われたリッジ正則化係数(呼び出し側が
    /// `Some`で上書きしなかった場合は既定値`1e-2`がそのまま入る)。
    pub ridge_lambda_used: f32,
    /// **2026-09-01新設**: 挿入したアダプタ層が、推論時にAttentionサブ層
    /// (QKV射影・softmax・P·V・`attn_out`・KVキャッシュpush)を**丸ごと
    /// スキップ**するかどうか。`true`(常に`true`)は「出力をゼロで捨てる
    /// だけ」の旧設計から、無駄な演算・GEMMディスパッチを実際に省く
    /// 軽量パス([`DecoderLayer`]の`skip_attention`)へ移行済みであることを
    /// 示す。数値的にはビット単位で等価。
    pub attention_compute_skipped: bool,
    pub disclosure: &'static str,
}

/// **2026-09-01新設**: [`GptModel::prune_redundant_layers`]の結果。
#[derive(Debug, Clone, serde::Serialize)]
pub struct LayerPruneReport {
    pub original_layer_count: usize,
    pub pruned_layer_count: usize,
    pub removed_layer_indices: Vec<usize>,
    pub disclosure: &'static str,
}

/// GPT系デコーダ本体。`load_random`(現状唯一のコンストラクタ、学習済み
/// 重みローダーは未実装)で生成し、`generate`で貪欲デコードする。
pub struct GptModel {
    config: GptConfig,
    word_embeddings: Vec<f32>,
    position_embeddings: Vec<f32>,
    layers: Vec<DecoderLayer>,
    final_ln: LayerNorm,
    lm_head: Linear,
    /// コンパイル済み`softmax.spv`(`opencuda_blas::softmax_vulkan_generic`が
    /// 期待するのと同じシェーダバイト列)。2026-08-06新設、
    /// [`set_softmax_spirv`](Self::set_softmax_spirv)経由で配線される。
    /// `None`のまま(既定)なら、`spirv_matmul`が配線済みでAttentionの
    /// GEMM自体はVulkan経由になっていても、softmaxステップは従来通り
    /// ホスト側CPU(rayon並列)のまま(`scaled_dot_product_attention_
    /// with_spirv_and_softmax`の後方互換フォールバック規約通り)。
    softmax_spirv: Option<std::sync::Arc<Vec<u8>>>,
    /// コンパイル済み`flash_attention.spv`+ディスパッチ時の`block_size`
    /// (`opencuda_blas::flash_attention_with_spirv`が期待するのと同じ
    /// シェーダバイト列)。2026-08-07新設、
    /// [`set_flash_attention_spirv`](Self::set_flash_attention_spirv)経由で
    /// 配線される。`Some`の場合、Attention計算は`softmax_spirv`経由の
    /// 「GEMM+softmaxを別々にディスパッチ」する経路より優先され、QKᵀ・
    /// softmax・P·Vを1回のディスパッチで完結するfused flash attention
    /// カーネルを使う(レイヤーあたりのAttentionディスパッチ回数が3回から
    /// 1回へ削減される)。`None`のまま(既定)なら従来通り
    /// `softmax_spirv`配線の有無に応じた経路のまま(後方互換)。
    flash_attn_spirv: Option<(std::sync::Arc<Vec<u8>>, usize)>,
    /// DXILオフロード(2026-08-23新設)でデバイス常駐させた重みの所有者。
    /// がdropされるとここから全バッファが解放される。
    dxil_resident_weights: Option<ResidentWeights>,
}

impl GptModel {
    pub fn config(&self) -> &GptConfig {
        &self.config
    }

    /// 決定的な疑似乱数(`seed`)で初期化されたモデルを構築する
    /// (学習済み重みローダーは次の増分、モジュールdocコメント参照)。
    pub fn load_random(config: GptConfig, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let hidden = config.hidden_size;
        let word_embeddings = random_vec(&mut rng, config.vocab_size * hidden, 0.02);
        let position_embeddings = random_vec(&mut rng, config.max_seq_len * hidden, 0.02);
        let layers = (0..config.num_layers)
            .map(|_| DecoderLayer::random(&mut rng, hidden, config.intermediate_size, config.layer_norm_eps))
            .collect();
        let final_ln = LayerNorm::identity(hidden, config.layer_norm_eps);
        let lm_head = Linear::random(&mut rng, hidden, config.vocab_size);
        Self { config, word_embeddings, position_embeddings, layers, final_ln, lm_head, softmax_spirv: None, flash_attn_spirv: None, dxil_resident_weights: None }
    }

    /// `dir`配下の`config.json`・`model.safetensors`(Hugging Face GPT-2形式、
    /// 例: `openai-community/gpt2`)を読み込む。`open-cuda-bert::BertModel::load`
    /// と同じ設計(config.json→safetensorsの順で読み、レイヤーごとに
    /// テンソル名`h.{i}.*`を辿る)。
    ///
    /// アーキテクチャ上の注意点(`BertModel::load`との違い):
    /// - GPT-2は`Conv1D`層(`[in_dim, out_dim]`のまま保存、転置不要)を使う。
    ///   `nn.Linear`(`[out_dim, in_dim]`、転置が必要)のBERTとは逆。
    /// - Q/K/Vは`c_attn`という1本の融合`Conv1D`(`[hidden, 3*hidden]`)に
    ///   まとまっているため、列方向に3分割する(`load_fused_qkv`)。
    /// - `lm_head`はトークン埋め込み`wte.weight`と重み共有(weight tying)
    ///   されており、safetensors内に別テンソルとして存在しない
    ///   ——`wte.weight`(`[vocab, hidden]`)を転置して使う。
    pub fn load(dir: &Path) -> Result<Self> {
        let config_json = std::fs::read_to_string(dir.join("config.json"))
            .with_context(|| format!("open-cuda-llm: failed to read config.json in {dir:?}"))?;
        let raw_config: GPT2Config = sonic_rs::from_str(&config_json).context("open-cuda-llm: failed to parse config.json")?;
        // GPTQ 等の整数量子化ブロック(あれば `Conv1D` 重みは
        // `.qweight`/`.scales`/`.qzeros` から逆量子化してロードする)。
        let quant: Option<QuantizationConfig> = raw_config.quantization_config.clone();
        if let Some(qc) = &quant {
            tracing::info!(
                "open-cuda-llm: config.json has quantization_config (method={}, bits={}, group_size={}); \
                 dequantizing Conv1D weights at load time",
                qc.quant_method, qc.bits, qc.group_size
            );
        }
        let config = raw_config.into_gpt_config()?;

        let weights_bytes = std::fs::read(dir.join("model.safetensors"))
            .with_context(|| format!("open-cuda-llm: failed to read model.safetensors in {dir:?}"))?;
        let tensors = safetensors::SafeTensors::deserialize(&weights_bytes).context("open-cuda-llm: failed to parse model.safetensors")?;

        let hidden = config.hidden_size;

        // 2026-07-27追記(実E2E検証で発見した実バグの修正): Hugging Face上の
        // GPT-2互換モデルは、変換元スクリプトによってテンソル名に
        // `transformer.`プレフィックスが付く場合(例: distilgpt2の
        // `distilbert/distilgpt2`)と付かない場合(例: openai-communityの
        // `gpt2`本体)が実際に混在する——同じGPT-2アーキテクチャでも
        // 保存規約が統一されていない。プレフィックスの有無を`wte.weight`
        // の存在で自動判定し、以降の全テンソル名にこの`key_prefix`を
        // 前置することで両方を吸収する(モデルごとの個別分岐は増やさない)。
        let key_prefix = if tensors.tensor("wte.weight").is_ok() {
            ""
        } else if tensors.tensor("transformer.wte.weight").is_ok() {
            "transformer."
        } else {
            ""
        };

        let word_embeddings = tensor_f32(&tensors, &format!("{key_prefix}wte.weight"))?;
        anyhow::ensure!(
            word_embeddings.len() == config.vocab_size * hidden,
            "open-cuda-llm: '{key_prefix}wte.weight' has {} elements, expected {}x{}",
            word_embeddings.len(),
            config.vocab_size,
            hidden
        );
        let position_embeddings = tensor_f32(&tensors, &format!("{key_prefix}wpe.weight"))?;
        anyhow::ensure!(
            position_embeddings.len() == config.max_seq_len * hidden,
            "open-cuda-llm: '{key_prefix}wpe.weight' has {} elements, expected {}x{}",
            position_embeddings.len(),
            config.max_seq_len,
            hidden
        );

        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let p = format!("{key_prefix}h.{i}");
            let qkv = load_conv1d_maybe_quant(&tensors, &format!("{p}.attn.c_attn"), hidden, 3 * hidden, quant.as_ref())?;
            layers.push(DecoderLayer {
                ln_1: load_layer_norm(&tensors, &format!("{p}.ln_1"), config.layer_norm_eps)?,
                qkv,
                attn_out: load_conv1d_maybe_quant(&tensors, &format!("{p}.attn.c_proj"), hidden, hidden, quant.as_ref())?,
                ln_2: load_layer_norm(&tensors, &format!("{p}.ln_2"), config.layer_norm_eps)?,
                intermediate: load_conv1d_maybe_quant(&tensors, &format!("{p}.mlp.c_fc"), hidden, config.intermediate_size, quant.as_ref())?,
                output: load_conv1d_maybe_quant(&tensors, &format!("{p}.mlp.c_proj"), config.intermediate_size, hidden, quant.as_ref())?,
                mla: None,
                skip_attention: false,
            });
        }

        let final_ln = load_layer_norm(&tensors, &format!("{key_prefix}ln_f"), config.layer_norm_eps)?;
        let lm_head = Linear {
            weight_t: transpose(&word_embeddings, config.vocab_size, hidden),
            bias: vec![0.0; config.vocab_size], // GPT-2のlm_headはbias無し(weight tying)
            in_dim: hidden,
            out_dim: config.vocab_size,
            spirv_matmul: None,
            dxil_offload: None,
            fp8_weight: None,
            qint_weight: None,
        };

        Ok(Self { config, word_embeddings, position_embeddings, layers, final_ln, lm_head, softmax_spirv: None, flash_attn_spirv: None, dxil_resident_weights: None })
    }

    /// コンパイル済み`matmul.spv`(`opencuda_blas::sgemm_vulkan_generic`が
    /// 期待するのと同じシェーダバイト列)をこのモデル内の全`Linear`
    /// (各レイヤーのQKV融合/attn_out/intermediate/output + `lm_head`)へ
    /// 配線する(2026-08-05新設)。呼び出し元(例: `aruaru-llm`の
    /// `--features real-vulkan`)が`opencuda-vulkan::real::VulkanDevice`を
    /// 使う場合はこれを呼んでから`generate`すること——呼ばなければ
    /// `sgemm`は`GemmPath::CpuNaive`(既存の既定挙動)のまま動く。
    ///
    /// **2026-08-05当時の開示(現在は解消済み)**: 当初はこの関数だけでは
    /// Attention計算(`opencuda_blas::scaled_dot_product_attention`が
    /// 内部で使う`launch_naive_gemm`経由のRustクロージャカーネル)側の
    /// 別のギャップ(`VulkanDevice::launch_kernel`が`KernelSource::SpirV`
    /// 以外を受け付けない)によりAttention自体がVulkanデバイス上で失敗
    /// していたが、`opencuda_blas::scaled_dot_product_attention_with_spirv`
    /// (2026-08-05、`open-cuda`側`CLAUDE.md`参照)の追加によりGEMM
    /// (QKᵀ・P·V)はVulkanディスパッチ可能になった。softmaxステップを
    /// GPU常駐にするには、別途[`set_softmax_spirv`](Self::set_softmax_spirv)
    /// を呼ぶこと(2026-08-06追加)。
    pub fn set_matmul_spirv(&mut self, spirv: Vec<u8>) {
        let spirv = std::sync::Arc::new(spirv);
        for layer in &mut self.layers {
            layer.qkv.spirv_matmul = Some(spirv.clone());
            layer.attn_out.spirv_matmul = Some(spirv.clone());
            layer.intermediate.spirv_matmul = Some(spirv.clone());
            layer.output.spirv_matmul = Some(spirv.clone());
        }
        self.lm_head.spirv_matmul = Some(spirv);
    }

    /// **2026-09-02新設**: このモデル内の全`Linear`(各レイヤーのQKV融合/
    /// attn_out/intermediate/output + `lm_head`)の重みを FP8(`format` =
    /// `Fp8Format::E4M3` または `E5M2`)量子化して保持させ、`forward`が
    /// `opencuda_blas::sgemm_fp8_weight`(dequant-on-the-fly GEMM)を通る
    /// ようにする。**opt-in**——呼ばなければ従来どおり f32 の重みで動く。
    ///
    /// **正直な開示**: この開発機(GT730)に FP8 Tensor Core は無いため、
    /// これは「FP8 表現の重みを f32 へ復元してから f32 で積和する」
    /// ソフトウェア実装。得られる利益は**重みメモリの削減(1要素1バイト、
    /// f32 の 1/4)**であり演算速度ではない。生成品質は FP8 の量子化誤差
    /// (E4M3 で相対 ~2^-3)ぶん劣化する——`enable_mla_kv_compression` 等と
    /// 同じく「配線が正しく動く+メモリを減らせる」ことの実証で、
    /// 「品質を維持する」とは主張しない。Hopper/Ada 実機が得られれば
    /// `opencuda-blas::select_gemm_path` からベンダー FP8 GEMM へ分岐する
    /// 余地を残してある。
    pub fn enable_fp8_weights(
        &mut self,
        device: &dyn GpuDevice,
        format: opencuda_blas::Fp8Format,
    ) -> Result<()> {
        for layer in &mut self.layers {
            layer.qkv.quantize_to_fp8(device, format)?;
            layer.attn_out.quantize_to_fp8(device, format)?;
            layer.intermediate.quantize_to_fp8(device, format)?;
            layer.output.quantize_to_fp8(device, format)?;
        }
        self.lm_head.quantize_to_fp8(device, format)?;
        Ok(())
    }

    /// **2026-08-23新設**: 密GEMM(各レイヤーのQKV融合/attn_out/
    /// intermediate/output + `lm_head`)を、渡された**DXIL実行可能な
    /// デバイス**(`opencuda-directx::real::DirectXDevice`)へオフロード
    /// するよう配線する。`dxil`には`opencuda-directx/shaders/matmul.dxil`
    /// と同一契約(引数6個 a/b/c/m/k/n、`numthreads(8,8,1)`)の
    /// 事前コンパイル済みバイト列を渡すこと。
    ///
    /// **正直な開示**(誇張しないための明記):
    /// - オフロードされるのは上記の密GEMMのみ。Attention
    ///   (QKᵀ・softmax・P·V)・LayerNorm・GELU・埋め込み参照は
    ///   引き続き`generate`へ渡した`device`(通常は`CpuDevice`、
    ///   `opencuda-blas`経由で`open-cpu`のSIMDディスパッチが効く)で
    ///   実行される。DirectXDevice は`KernelSource::Dxil`しか実行できず、
    ///   これらが使うRustクロージャカーネルを実行できないため。
    /// - `matmul.hlsl`はタイリング等の最適化をしていないnaive実装であり、
    ///   小さい行列ではPCIe転送・ディスパッチのオーバーヘッドがCPUを
    ///   上回る可能性がある。速度が上がるかどうかは実測すること。
    /// - `set_matmul_spirv`と併用した場合、`forward`ではDXILオフロードが
    ///   優先される(両方を配線する構成は想定していない)。
    /// - 全`Linear`の重みをデバイスVRAMへ常駐させる(GPT-2 124Mでおよそ
    ///   0.5GB)。VRAMが足りない等でアップロードに失敗した場合は、
    ///   途中まで確保したバッファを解放した上で`Err`を返し、モデルは
    ///   **一切変更しない**(部分配線という中途半端な状態を作らない)。
    ///
    /// **実測(2026-08-23、開発機 NVIDIA GeForce GT 730 + AVX2 CPU)**:
    /// この経路はCPU(AVX2)より**遅かった**(GPT-2形状のGEMMで3〜30倍
    /// 遅い、`opencuda-blas/tests/sgemm_directx_bench.rs`参照)。
    /// naiveなmatmulシェーダーと非力なGPUの組み合わせが原因。より強力な
    /// 統合GPU/弱いCPUの組み合わせでは有利になり得るが、**この開発機では
    /// 高速化は確認できていない**。必ず実測してから有効化すること。
    pub fn set_matmul_dxil_offload(&mut self, device: std::sync::Arc<dyn GpuDevice>, dxil: Vec<u8>) -> Result<()> {
        let dxil = std::sync::Arc::new(dxil);
        let mut resident = ResidentWeights { device: device.clone(), ptrs: Vec::new() };

        // まず全重みをアップロードし、対応する`DevicePtr`を集める
        // (ここで失敗しても`resident`のdropが確保済み分を解放する)。
        let mut ptrs: Vec<opencuda_core::DevicePtr> = Vec::new();
        {
            let mut upload = |w: &[f32]| -> Result<()> {
                let p = opencuda_blas::upload_resident_matrix(&*device, w)?;
                resident.ptrs.push(p);
                ptrs.push(p);
                Ok(())
            };
            for layer in &self.layers {
                upload(&layer.qkv.weight_t)?;
                upload(&layer.attn_out.weight_t)?;
                upload(&layer.intermediate.weight_t)?;
                upload(&layer.output.weight_t)?;
            }
            upload(&self.lm_head.weight_t)?;
        }

        // すべて成功してから配線する。
        let mut it = ptrs.into_iter();
        let mk = |ptr: opencuda_core::DevicePtr| DxilMatmulOffload { device: device.clone(), dxil: dxil.clone(), b_ptr: ptr };
        for layer in &mut self.layers {
            layer.qkv.dxil_offload = Some(mk(it.next().expect("qkv ptr")));
            layer.attn_out.dxil_offload = Some(mk(it.next().expect("attn_out ptr")));
            layer.intermediate.dxil_offload = Some(mk(it.next().expect("intermediate ptr")));
            layer.output.dxil_offload = Some(mk(it.next().expect("output ptr")));
        }
        self.lm_head.dxil_offload = Some(mk(it.next().expect("lm_head ptr")));

        self.dxil_resident_weights = Some(resident);
        Ok(())
    }

    /// **2026-08-24新設**: [`GptModel::set_matmul_dxil_offload`]の
    /// 「速いときだけ有効にする」版。
    ///
    /// このモデルの実際のGEMM形状(`hidden`→`3*hidden` / `hidden` /
    /// `intermediate`、`intermediate`→`hidden`、`hidden`→`vocab`)で
    /// D3D12経路とCPU(SIMD)経路を**その場で実測**し
    /// (`opencuda_blas::autotune::decide_dxil_offload`)、GPUの方が
    /// 速かった場合にのみ配線する。遅ければモデルは一切変更せず
    /// (CPU経路のまま)、判定結果だけを返す。
    ///
    /// これは2026-08-23のHANDOFFで判明した実問題への対処:
    /// 開発機(GT 730)ではD3D12経路がCPUより3〜30倍遅かったが、
    /// 過去HANDOFFのAdreno 619実機では逆にGPUが最大5.99倍速かった——
    /// どちらになるかはマシン依存なので、静的に決め打ちせず実測で決める。
    ///
    /// 環境変数`OPEN_CUDA_GEMM_OFFLOAD=gpu|cpu`で判定を上書きできる。
    /// 計測はVRAMの一時確保(最大形状で`k*n*4`バイト、GPT-2なら約154MB)を
    /// 伴い、確保に失敗した場合は`Err`を返す(モデルは無変更)。
    pub fn set_matmul_dxil_offload_if_faster(
        &mut self,
        device: std::sync::Arc<dyn GpuDevice>,
        dxil: Vec<u8>,
    ) -> Result<opencuda_blas::autotune::OffloadDecision> {
        let h = self.config.hidden_size;
        let i = self.config.intermediate_size;
        let v = self.config.vocab_size;
        // デコード時(m=1)の代表形状。生成時間の大半は1トークンずつの
        // デコードが占めるため、そちらの形状で判定する。
        let shapes = [(1, h, 3 * h), (1, h, h), (1, h, i), (1, i, h), (1, h, v)];
        let decision = opencuda_blas::autotune::decide_dxil_offload(&*device, &dxil, &shapes, 3)?;
        if decision.use_gpu {
            self.set_matmul_dxil_offload(device, dxil)?;
        }
        Ok(decision)
    }

    /// コンパイル済み`softmax.spv`(`opencuda_blas::softmax_vulkan_generic`
    /// が期待するのと同じシェーダバイト列)を配線する(2026-08-06新設)。
    /// [`set_matmul_spirv`](Self::set_matmul_spirv)と併用することで、
    /// Attention計算のQKᵀ・softmax・P·Vのすべてが実Vulkanデバイス上で
    /// ディスパッチされる(「GPU GEMM + CPU softmax」のハイブリッドから
    /// 「GPU GEMM + GPU softmax」への移行)。`set_matmul_spirv`を呼ばずに
    /// これだけ呼んでも、GEMM側が`GemmPath::VulkanGeneric`を選ばない
    /// 限りsoftmaxもCPUのままとなる(`opencuda_blas::scaled_dot_
    /// product_attention_with_spirv_and_softmax`の設計、GEMM経路と
    /// softmax経路を常に一致させる方針)。
    pub fn set_softmax_spirv(&mut self, spirv: Vec<u8>) {
        self.softmax_spirv = Some(std::sync::Arc::new(spirv));
    }

    /// **2026-08-07新設**: コンパイル済み`flash_attention.spv`
    /// (`opencuda_blas::flash_attention_with_spirv`が期待するのと同じ
    /// シェーダバイト列)を配線し、Attention計算をQKᵀ・softmax・P·Vが
    /// 1回のディスパッチで完結するfused flash attentionカーネルへ切り替える
    /// (open-cuda側2026-08-07 HANDOFF「次にすべきこと(1)」——
    /// `scaled_dot_product_attention_with_spirv_and_softmax`〈GEMM/softmax
    /// を別々にディスパッチ、レイヤーあたり3回〉から`flash_attention_with_
    /// spirv`〈1回〉への切り替え——への対応)。`set_matmul_spirv`/
    /// `set_softmax_spirv`と併用する必要はない(このモデルの内部Attention
    /// 経路では、`flash_attn_spirv`が`Some`の場合はそちらを優先し、
    /// `softmax_spirv`は無視する設計、他方Linear層のGEMM〈QKV/attn_out/
    /// intermediate/output〉は引き続き`set_matmul_spirv`で別途配線する
    /// 必要がある)。
    ///
    /// `block_size`は`opencuda_blas::flash_attention_with_spirv`の
    /// タイルサイズ引数(`0`はエラー、`head_dim`・`block_size`とも256を
    /// 超えるとシェーダの固定長ローカル配列の制約によりエラーになる、
    /// 詳細は`opencuda-blas`側のdocコメント参照)。
    pub fn set_flash_attention_spirv(&mut self, spirv: Vec<u8>, block_size: usize) {
        self.flash_attn_spirv = Some((std::sync::Arc::new(spirv), block_size));
    }

    /// **2026-08-07新設**: DeepSeek-V3のMLA(Multi-Head Latent Attention)に
    /// インスパイアされた低ランクKVキャッシュ圧縮(`opencuda_blas::
    /// mla_compress_kv`/`mla_decompress_kv`、2026-08-06追加)を、このモデルの
    /// 実際のKVキャッシュ経路(`forward_step`/`forward_prefill`が使う
    /// `KvCacheHead`)へ配線する(前回HANDOFF「次にすべきこと(1)」への対応、
    /// それまでは`opencuda-blas`単体の部品のまま呼び出し元が未接続だった)。
    ///
    /// `d_c`: ヘッドあたりの圧縮後次元(`head_dim`より小さい値を指定、
    /// `opencuda_blas::mla_memory_reduction_percent(head_dim, d_c)`で削減率を
    /// 事前に確認できる)。`seed`: 射影行列(`down_proj`/`up_proj`)の
    /// 決定的な乱数初期化シード。
    ///
    /// **正直な開示**: `opencuda-blas`側のdocコメント通り、射影行列は
    /// 学習済み重みではなく乱数初期化のため、圧縮・復元後のk/vは元の
    /// 値と一致しない(情報の一部が失われる)。この関数が担保するのは
    /// 「低ランク圧縮の計算経路が実際のKVキャッシュ・Attention計算まで
    /// 正しく配線され、`generate`がエンドツーエンドで動作する」ことで
    /// あり、生成品質の維持を主張するものではない——既に学習済みの
    /// モデル(`load`で読み込んだ実重み)にこれを適用すると出力の質が
    /// 劣化することが予想されるため、実運用では推奨しない
    /// (将来、学習済みのMLA射影重みを読み込めるようになった場合に
    /// 置き換えることを想定した土台)。
    ///
    /// `d_c >= head_dim`の場合はエラーを返す(圧縮になっていないため)。
    pub fn enable_mla_kv_compression(&mut self, d_c: usize, seed: u64) -> Result<()> {
        let head_dim = self.config.hidden_size / self.config.num_heads;
        anyhow::ensure!(d_c > 0 && d_c < head_dim, "open-cuda-llm: enable_mla_kv_compression: d_c={d_c} must satisfy 0 < d_c < head_dim={head_dim}");

        let mut rng = SplitMix64::new(seed);
        for layer in &mut self.layers {
            let projections = (0..self.config.num_heads)
                .map(|_| MlaHeadProjection {
                    down_proj: random_vec(&mut rng, head_dim * d_c, 0.02),
                    up_proj: random_vec(&mut rng, d_c * head_dim, 0.02),
                    d_c,
                })
                .collect();
            layer.mla = Some(projections);
        }
        Ok(())
    }

    /// **2026-08-08新設**: [`Self::enable_mla_kv_compression`]の乱数射影が
    /// 実測(このマシンのGT730、実GPT-2 124M重み)で生成品質を明確に劣化させた
    /// (反復・破綻した出力)ことを受けての対応。乱数射影の代わりに、
    /// **実際のサンプル文でプリフィルを走らせて集めた本物のK/V活性化統計に
    /// PCA(主成分分析、`kv`の非中心二次モーメント行列`kvᵀkv`の固有値分解)を
    /// 適用し、分散が最大の上位`d_c`個の方向を`down_proj`の基底として使う**。
    /// Johnson–Lindenstrauss型の乱数射影は次元`d_c`が大きい(理論上は
    /// 対象次元の対数のオーダー)場合にのみ距離をよく保存する保証があり、
    /// 本タスクのように`d_c=16`(`head_dim=64`からの75%圧縮)のような小さい
    /// 値では実データの分散構造を全く反映できない――これが乱数射影で品質が
    /// 崩壊した数学的な理由。PCAは逆に「実データの分散が集中する方向」を
    /// 直接見つけるため、この失敗モードに正面から対応する標準的な次元削減
    /// 手法(数十年来の線形代数、`nalgebra`の対称行列固有値分解を使用)。
    ///
    /// **設計上の制約(正直な開示)**: (a) 直交基底によるPCAのため
    /// `up_proj`は`down_proj`の転置に固定される(既存の`MlaHeadProjection`
    /// が`down_proj`/`up_proj`を独立フィールドとして持つ設計とは異なる
    /// 制約が入るが、直交射影の理論上は転置が最適な再構成行列であるため
    /// 問題にならない)。(b) 本実装はバイアス項(平均オフセット)を持たない
    /// ため、列平均を引く「中心化PCA」ではなく非中心(uncentered)PCAを使う
    /// ――`mla_compress_kv`/`mla_decompress_kv`が単純な行列積のみで平均加算
    /// を行わない既存契約に合わせた選択(中心化した場合、復元時に平均を
    /// 足し戻す処理が必要になり既存APIと非互換になるため)。(c)
    /// K活性化とV活性化は同じ`down_proj`/`up_proj`を共有する既存設計
    /// (`KvCacheHead::push`/`current_kv`参照)に合わせ、両方の活性化行列を
    /// 縦に連結してから単一のPCA基底を求める(K専用・V専用の別基底には
    /// していない)。(d) 較正に使う`sample_prompts`(すでにトークンID化済み、
    /// トークナイザはこのクレートの関知するところではないため呼び出し側で
    /// エンコード済みのものを渡す)がモデルの実運用時の入力分布を代表して
    /// いない場合、汎化しない可能性がある――較正プロンプトと全く異なる
    /// 話題・文体の入力では効果が薄れる、またはより悪化することもありうる
    /// (小サンプルでの過学習の一種)。呼び出し側は較正プロンプトと異なる
    /// held-outプロンプトで品質を確認すべき。
    ///
    /// 各ヘッドの較正データ行数が`d_c`未満の場合はエラーを返す
    /// (意味のあるPCA基底を作れないため、黙って劣化した基底を使わない)。
    pub fn enable_mla_kv_compression_calibrated(&mut self, d_c: usize, device: &dyn GpuDevice, sample_prompts: &[Vec<u32>]) -> Result<()> {
        let head_dim = self.config.hidden_size / self.config.num_heads;
        anyhow::ensure!(d_c > 0 && d_c < head_dim, "open-cuda-llm: enable_mla_kv_compression_calibrated: d_c={d_c} must satisfy 0 < d_c < head_dim={head_dim}");
        anyhow::ensure!(!sample_prompts.is_empty(), "open-cuda-llm: enable_mla_kv_compression_calibrated: sample_prompts must not be empty");
        anyhow::ensure!(
            self.layers.iter().all(|l| l.mla.is_none()),
            "open-cuda-llm: enable_mla_kv_compression_calibrated: some layers already have MLA compression enabled \
             (calibration must run against the uncompressed model, otherwise it would collect already-lossy latents \
             instead of real full-precision activations)"
        );

        let num_layers = self.config.num_layers;
        let num_heads = self.config.num_heads;
        let mut per_layer_head_rows: Vec<Vec<Vec<f32>>> = (0..num_layers).map(|_| vec![Vec::new(); num_heads]).collect();

        for prompt in sample_prompts {
            anyhow::ensure!(!prompt.is_empty(), "open-cuda-llm: enable_mla_kv_compression_calibrated: calibration prompt must not be empty");
            let mut caches = self.new_caches();
            self.forward_prefill_all_layers(device, prompt, 0, &mut caches)?;
            for (layer_idx, layer_caches) in caches.into_iter().enumerate() {
                for (head_idx, cache_head) in layer_caches.into_iter().enumerate() {
                    let bucket = &mut per_layer_head_rows[layer_idx][head_idx];
                    // proj=Noneでのプリフィルなので cache_head.k/.v はフル精度
                    // (KvCacheHead::pushのdocコメント参照)。K・V両方を縦に連結し、
                    // 同一のdown_proj/up_projで両方を扱う既存設計に合わせる。
                    bucket.extend_from_slice(&cache_head.k);
                    bucket.extend_from_slice(&cache_head.v);
                }
            }
        }

        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            let mut projections = Vec::with_capacity(num_heads);
            for (head_idx, rows_flat) in per_layer_head_rows[layer_idx].iter().enumerate() {
                let num_rows = rows_flat.len() / head_dim;
                anyhow::ensure!(
                    num_rows >= d_c,
                    "open-cuda-llm: enable_mla_kv_compression_calibrated: only {num_rows} calibration rows collected for \
                     layer {layer_idx} head {head_idx}, need >= d_c={d_c} for a meaningful PCA basis (pass longer/more sample prompts)"
                );
                let (down_proj, up_proj) = pca_top_directions(rows_flat, num_rows, head_dim, d_c);
                projections.push(MlaHeadProjection { down_proj, up_proj, d_c });
            }
            layer.mla = Some(projections);
        }
        Ok(())
    }

    /// 現在のレイヤー数。折りたたみ(`prune_redundant_layers`)後は
    /// 実際に減った値を返す。
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// **2026-09-01新設: レイヤー冗長性分析**(ShortGPT論文、
    /// [arXiv:2403.03853](https://arxiv.org/abs/2403.03853)の
    /// Block Influence指標、および同じ考え方のGromov et al.
    /// [arXiv:2403.17887](https://arxiv.org/abs/2403.17887))。
    ///
    /// # これは何か(正直な経緯)
    /// ユーザーから「DeepSeekの折りたたみ理論(Model Folding)を実装
    /// してほしい」との依頼を受け、日英2言語でGoogle/GitHub調査を
    /// 行った結果、**「DeepSeekのfolding理論」という技術は実在しない**
    /// ことが判明した(DeepSeekの実際の効率化技術はMLA・FP8混合精度・
    /// DeepSeekMoE等であり、いずれも「折りたたみ」ではない)。混同の
    /// 元と考えられるのは、無関係の**ICLR 2025論文「Model Folding」**
    /// (Wang, Šikić, Thiele, Saukh、
    /// [arXiv:2502.10216](https://arxiv.org/abs/2502.10216))——こちらは
    /// レイヤーをまたいだニューロン単位のk-meansクラスタリング+
    /// データフリーな分散補正という、本来ならず活性化統計プロファイリング
    /// (calibrationデータでの推論実行)を要する高度な手法。この
    /// クレートの`Linear`重みは公開アクセサを持たず(意図的な
    /// カプセル化)、ニューロン単位のクラスタリングを外部から実装
    /// するには大規模なAPI拡張が必要だったため、**論文のアルゴリズムを
    /// 忠実に再現するのではなく**、より単純で実装・検証が現実的な
    /// **層単位の冗長性検出+実際の層除去**(ShortGPT/Gromov et al.方式)
    /// を実装した——こちらも査読済み論文に基づく実在の圧縮手法であり、
    /// 「本物のModel Folding論文の簡易的代替」として位置づけている。
    ///
    /// # アルゴリズム
    /// 各デコーダ層について、その層への入力隠れ状態と出力隠れ状態の
    /// コサイン類似度を`sample_prompts`全体・全トークン位置で平均し、
    /// `Block Influence = 1 - 平均コサイン類似度`を計算する。BIが低い
    /// (入力≈出力)ほど、その層はほぼ恒等写像に近く**冗長**——除去しても
    /// モデル全体の出力への影響が小さいと推定できる。この読み取り専用の
    /// 分析だけでは、モデルの重みは一切変更しない。
    ///
    /// `sample_prompts`にはトピックを分散させた複数の文を渡すことを
    /// 推奨する(1文だけでは冗長性の推定が偏る)。
    pub fn analyze_layer_redundancy(&self, device: &std::sync::Arc<dyn GpuDevice>, sample_prompts: &[Vec<u32>]) -> Result<Vec<LayerRedundancyReport>> {
        anyhow::ensure!(!sample_prompts.is_empty(), "open-cuda-llm: analyze_layer_redundancy: sample_prompts must not be empty");
        let hidden_size = self.config.hidden_size;
        let n = self.layers.len();
        let mut sim_sums = vec![0.0f64; n];
        let mut sim_counts = vec![0usize; n];
        let softmax_spirv = self.softmax_spirv.as_deref().map(|v| v.as_slice());
        let flash_spirv = self.flash_attn_spirv.as_ref().map(|(bytes, bs)| (bytes.as_slice(), *bs));

        for prompt in sample_prompts {
            anyhow::ensure!(!prompt.is_empty(), "open-cuda-llm: analyze_layer_redundancy: sample prompt must not be empty");
            let seq_len = prompt.len();
            let mut caches = self.new_caches();
            let mut hidden_batch = self.embed_tokens(prompt, 0)?;
            for (layer_idx, (layer, cache)) in self.layers.iter().zip(caches.iter_mut()).enumerate() {
                let input_snapshot = hidden_batch.clone();
                hidden_batch = layer.forward_prefill(device.as_ref(), &hidden_batch, seq_len, cache, hidden_size, self.config.num_heads, softmax_spirv, flash_spirv)?;
                for row in 0..seq_len {
                    let a = &input_snapshot[row * hidden_size..(row + 1) * hidden_size];
                    let b = &hidden_batch[row * hidden_size..(row + 1) * hidden_size];
                    if let Some(sim) = cosine_similarity(a, b) {
                        sim_sums[layer_idx] += sim as f64;
                        sim_counts[layer_idx] += 1;
                    }
                }
            }
        }

        Ok((0..n)
            .map(|i| {
                let avg_sim = if sim_counts[i] > 0 { sim_sums[i] / sim_counts[i] as f64 } else { 0.0 };
                LayerRedundancyReport { layer_index: i, block_influence: (1.0 - avg_sim) as f32, sample_count: sim_counts[i] }
            })
            .collect())
    }

    /// **2026-09-01新設**: [`analyze_layer_redundancy`](Self::analyze_layer_redundancy)
    /// が返した`redundancy`をもとに、`block_influence`が
    /// `block_influence_threshold`未満(=ほぼ恒等写像=冗長)の層を
    /// **実際に`self.layers`から取り除く**——これは読み取り専用の分析
    /// ではなく、モデルの構造そのものを不可逆に変更する破壊的操作。
    /// 除去した分だけ`config.num_layers`も同期して減らす(KVキャッシュの
    /// 割り当て数〈`new_caches`〉と層数を必ず一致させるため、ここを
    /// 怠ると`forward_prefill_hidden`の`zip`が黙って後方の層を無視する
    /// 深刻なバグになる)。
    ///
    /// 安全策として、`redundancy`が全層を冗長と判定した場合でも
    /// **最低1層は必ず残す**(BIが最も低い順に間引き、上限で打ち切る)。
    ///
    /// # 正直な制約
    /// - MLA圧縮(`enable_mla_kv_compression*`)が有効な層は今回のスコープ
    ///   外——安全のため、いずれかの層に`mla.is_some()`があれば
    ///   エラーで拒否する(圧縮済みの潜在表現から層除去の妥当性を
    ///   検証する手段が無いため)。
    /// - `redundancy`は必ず直前に`analyze_layer_redundancy`で計算した
    ///   ものを渡すこと(`layer_index`が現在の`self.layers`と1対1で
    ///   対応している前提)——長さが一致しない場合はエラーで拒否する。
    /// - 少数のサンプル文から推定したBIはあくまでヒューリスティックで
    ///   あり、除去後の生成品質を保証しない(ShortGPT論文も同様の注意を
    ///   明記している)。呼び出し側は除去前後で実際に生成させて品質を
    ///   比較することを強く推奨する。
    pub fn prune_redundant_layers(&mut self, redundancy: &[LayerRedundancyReport], block_influence_threshold: f32) -> Result<LayerPruneReport> {
        anyhow::ensure!(redundancy.len() == self.layers.len(), "open-cuda-llm: prune_redundant_layers: redundancy.len()={} must match current layer_count()={}", redundancy.len(), self.layers.len());
        anyhow::ensure!(self.layers.iter().all(|l| l.mla.is_none()), "open-cuda-llm: prune_redundant_layers: MLA-compressed layers are not supported (cannot validate pruning against compressed latents)");

        let mut candidates: Vec<usize> = redundancy.iter().filter(|r| r.block_influence < block_influence_threshold).map(|r| r.layer_index).collect();
        let max_removable = self.layers.len().saturating_sub(1);
        if candidates.len() > max_removable {
            candidates.sort_by(|&a, &b| redundancy[a].block_influence.partial_cmp(&redundancy[b].block_influence).unwrap_or(std::cmp::Ordering::Equal));
            candidates.truncate(max_removable);
        }
        candidates.sort_unstable();

        let original_layer_count = self.layers.len();
        // インデックスがずれないよう、大きい方から削除する。
        for &idx in candidates.iter().rev() {
            self.layers.remove(idx);
        }
        self.config.num_layers = self.layers.len();

        Ok(LayerPruneReport {
            original_layer_count,
            pruned_layer_count: self.layers.len(),
            removed_layer_indices: candidates,
            disclosure: "これはICLR 2025 'Model Folding'論文(arXiv:2502.10216)のニューロン単位k-meansクラスタリングではなく、\
                ShortGPT(arXiv:2403.03853)/Gromov et al.(arXiv:2403.17887)方式の層単位Block Influence冗長性検出+\
                実際の層除去です。少数のサンプル文からの推定に基づくヒューリスティックであり、除去後の生成品質を保証しません。 / \
                This is NOT the neuron-level k-means clustering of the ICLR 2025 'Model Folding' paper (arXiv:2502.10216) — \
                it is layer-level Block Influence redundancy detection and actual layer removal, following ShortGPT \
                (arXiv:2403.03853) / Gromov et al. (arXiv:2403.17887). It is a heuristic based on a small sample of \
                prompts and does not guarantee post-pruning generation quality.",
        })
    }

    /// **2026-09-01新設: 連続ブロック探索による層除去(Gromov et al.
    /// 方式)**。ユーザーからの追加指示「極端な閾値での品質劣化を
    /// open-directx/open-cuda/aruaru-llm/open-cpuを駆使して改善して
    /// ほしい」への対応として、[`analyze_layer_redundancy`]/
    /// [`prune_redundant_layers`](既存、独立した層をそれぞれ個別の
    /// 閾値で判定する方式)の弱点を、**より論文に忠実なアルゴリズムへ
    /// 改良**する形で解決した。
    ///
    /// # 何が問題だったか(正直な原因分析)
    /// 旧`prune_redundant_layers`は「各層を個別にBIで判定し、閾値未満の
    /// 層をすべて集めて削除」という設計だった。閾値を緩めると
    /// **たまたま閾値を下回った層の集合**(連続とは限らない、モデル全体に
    /// 散らばりうる)がまとめて削除される——実測(distilgpt2、
    /// `block_influence_threshold=0.99`)では6層中5層(層1〜5)が一度に
    /// 削除され、"Theodoreodoreodore..."のような明確な破綻を招いた。
    /// これは「削除候補群を1つのまとまりとして評価していない」ことが
    /// 根本原因——Gromov et al.
    /// ([arXiv:2403.17887](https://arxiv.org/abs/2403.17887))は元々
    /// この失敗を避けるため、**削除したい層数を決めた上で、その本数分の
    /// 「連続する層のブロック」を総当たりで比較し、除去による影響
    /// (ブロック直前の隠れ状態とブロック直後の隠れ状態の角度距離)が
    /// 最小になる、たった1つの最適なブロックだけを選んで除去する**、
    /// という設計になっている——独立した層を寄せ集めるのではなく、
    /// 「このN層をまとめて削ったら実際にどれだけ変わるか」を候補ごとに
    /// 直接測る点が本質的な違い。
    ///
    /// # 実行経路(open-directx/open-cuda/open-cpu/aruaru-llmとの関係)
    /// この探索自体は`forward_prefill`(既存のAttention/GEMM計算)を
    /// 候補ブロック数ぶん繰り返すだけであり、計算内容自体は
    /// [`analyze_layer_redundancy`]と同じ土台を使う——つまりこの探索も
    /// **既存のデバイス抽象化(`device: &Arc<dyn GpuDevice>`)を通じて、
    /// `opencuda-cpu`(open-cpu連携のSIMD経路)・`opencuda-vulkan`
    /// (open-cuda内蔵Vulkan)・`opencuda-directx`(open-cuda内蔵DirectX、
    /// `set_matmul_dxil_offload`配線時)のいずれでも動く**設計のまま
    /// (呼び出し元の`aruaru-llm`が渡すデバイス次第)。新規のGPU固有コードを
    /// このメソッド専用に追加してはいない——改善したのは**アルゴリズムの
    /// 選び方**であり、計算基盤自体は既存のSET連携をそのまま再利用する。
    ///
    /// # 戻り値
    /// `(start, len)`が実際に選ばれた連続ブロック(`self.layers[start..
    /// start+len]`)、`block_similarity`はブロック除去前後の隠れ状態
    /// コサイン類似度(高いほど「除去しても実質同じ」に近い、
    /// [`LayerRedundancyReport::block_influence`]とは符号が逆——ここでは
    /// 直感的に「高いほど良い」候補を選ぶため類似度をそのまま返す)。
    ///
    /// `num_layers_to_remove`が現在の層数以上、または0の場合はエラー。
    pub fn find_best_layer_block_to_remove(&self, device: &std::sync::Arc<dyn GpuDevice>, sample_prompts: &[Vec<u32>], num_layers_to_remove: usize) -> Result<BlockRemovalCandidate> {
        anyhow::ensure!(!sample_prompts.is_empty(), "open-cuda-llm: find_best_layer_block_to_remove: sample_prompts must not be empty");
        let n = self.layers.len();
        anyhow::ensure!(num_layers_to_remove > 0 && num_layers_to_remove < n, "open-cuda-llm: find_best_layer_block_to_remove: num_layers_to_remove={num_layers_to_remove} must satisfy 0 < num_layers_to_remove < layer_count()={n}");
        anyhow::ensure!(self.layers.iter().all(|l| l.mla.is_none()), "open-cuda-llm: find_best_layer_block_to_remove: MLA-compressed layers are not supported");

        let hidden_size = self.config.hidden_size;
        let softmax_spirv = self.softmax_spirv.as_deref().map(|v| v.as_slice());
        let flash_spirv = self.flash_attn_spirv.as_ref().map(|(bytes, bs)| (bytes.as_slice(), *bs));

        // 各サンプル文について、全層通過後の隠れ状態を層ごとに記録しておく
        // (層0の入力=埋め込み直後、層iの出力=hidden_states[i+1])。
        // これを1回だけ計算し、あとは候補ブロックごとに配列のスライスを
        // 比較するだけにすることで、候補数(n - num_layers_to_remove + 1)
        // 分のforward再計算を避ける(O(n)回のforwardで済む設計)。
        let num_candidates = n - num_layers_to_remove + 1;
        let mut sim_sums = vec![0.0f64; num_candidates];
        let mut sim_counts = vec![0usize; num_candidates];

        for prompt in sample_prompts {
            anyhow::ensure!(!prompt.is_empty(), "open-cuda-llm: find_best_layer_block_to_remove: sample prompt must not be empty");
            let seq_len = prompt.len();
            let mut caches = self.new_caches();
            let mut hidden_states: Vec<Vec<f32>> = Vec::with_capacity(n + 1);
            hidden_states.push(self.embed_tokens(prompt, 0)?);
            for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
                let prev = hidden_states.last().unwrap();
                let next = layer.forward_prefill(device.as_ref(), prev, seq_len, cache, hidden_size, self.config.num_heads, softmax_spirv, flash_spirv)?;
                hidden_states.push(next);
            }

            for start in 0..num_candidates {
                let before = &hidden_states[start];
                let after = &hidden_states[start + num_layers_to_remove];
                for row in 0..seq_len {
                    let a = &before[row * hidden_size..(row + 1) * hidden_size];
                    let b = &after[row * hidden_size..(row + 1) * hidden_size];
                    if let Some(sim) = cosine_similarity(a, b) {
                        sim_sums[start] += sim as f64;
                        sim_counts[start] += 1;
                    }
                }
            }
        }

        let mut best_start = 0usize;
        let mut best_sim = f64::NEG_INFINITY;
        for start in 0..num_candidates {
            let avg = if sim_counts[start] > 0 { sim_sums[start] / sim_counts[start] as f64 } else { f64::NEG_INFINITY };
            if avg > best_sim {
                best_sim = avg;
                best_start = start;
            }
        }

        anyhow::ensure!(sim_counts[best_start] > 0, "open-cuda-llm: find_best_layer_block_to_remove: no similarity samples were collected (sample_prompts may be malformed)");
        Ok(BlockRemovalCandidate { start: best_start, len: num_layers_to_remove, block_similarity: best_sim as f32, sample_count: sim_counts[best_start] })
    }

    /// [`find_best_layer_block_to_remove`]が選んだ連続ブロックを**実際に
    /// 除去する**(破壊的操作)。`prune_redundant_layers`と同様、
    /// `config.num_layers`をレイヤー数に同期させる(必ず1層は残す——
    /// `find_best_layer_block_to_remove`自体が`num_layers_to_remove <
    /// layer_count()`を要求するため、ここでは追加の安全策チェックのみ)。
    pub fn remove_layer_block(&mut self, candidate: &BlockRemovalCandidate) -> Result<LayerPruneReport> {
        anyhow::ensure!(candidate.start + candidate.len <= self.layers.len(), "open-cuda-llm: remove_layer_block: candidate range [{}, {}) exceeds current layer_count()={}", candidate.start, candidate.start + candidate.len, self.layers.len());
        anyhow::ensure!(candidate.len < self.layers.len(), "open-cuda-llm: remove_layer_block: cannot remove all layers (must keep at least one)");
        let original_layer_count = self.layers.len();
        let removed_layer_indices: Vec<usize> = (candidate.start..candidate.start + candidate.len).collect();
        self.layers.drain(candidate.start..candidate.start + candidate.len);
        self.config.num_layers = self.layers.len();
        Ok(LayerPruneReport {
            original_layer_count,
            pruned_layer_count: self.layers.len(),
            removed_layer_indices,
            disclosure: "これはGromov et al.(arXiv:2403.17887)方式の連続ブロック探索による層除去です。\
                削除したい層数を固定した上で、その本数の連続する層の中で除去による影響(隠れ状態の変化)が\
                最小になる1つのブロックのみを選んで除去します(独立した層を寄せ集める旧方式より、除去する\
                層数が多い場合に品質を保ちやすい設計です)。fine-tuningによる補正(healing)は行っていない\
                データフリーな除去のため、除去後の生成品質は保証されません。 / \
                This is Gromov et al.-style (arXiv:2403.17887) contiguous block search layer removal. Given a fixed \
                number of layers to remove, it searches all contiguous blocks of that size and removes only the \
                single block whose removal changes the hidden state the least (more quality-preserving than \
                independently thresholding scattered layers when removing more than one layer). No fine-tuning \
                (healing) is applied — this is data-free removal, so post-removal generation quality is not \
                guaranteed.",
        })
    }

    /// **2026-09-01新設: 線形アダプタによる折りたたみ**。
    ///
    /// ユーザーからの追加指示「極端な予算(例: 6層中5層除去)での明確な
    /// 品質劣化を、open-directx/open-cuda/aruaru-llm/open-cpuを駆使して
    /// もう一度改善してほしい」への対応。[`remove_layer_block`]
    /// (ブロックを跡形もなく削除)とは異なり、こちらは除去した
    /// ブロックの代わりに**最小二乗法でフィットした1つの軽量な
    /// 線形アダプタ層**([`DecoderLayer::linear_adapter`]参照)を
    /// 挿入する——SHIFT-LLM/SlimLLM等の closed-form 線形置換手法
    /// (arXiv:2608.25068/arXiv:2505.22689)に着想を得た独自実装。
    ///
    /// `candidate`は`find_best_layer_block_to_remove`が選んだブロックを
    /// そのまま渡すこと(除去そのものではなく置換対象の指定として使う)。
    /// 層数は`candidate.len`本ぶん減るのではなく、`candidate.len - 1`本
    /// 減る(N層→1層のアダプタへ置換されるため)。
    ///
    /// # 正直な開示
    /// - Attentionサブ層の計算コスト自体はアダプタ層でも発生する(出力を
    ///   ゼロに潰しているだけで、QKV射影・softmax計算は実行される)——
    ///   「除去した分の計算コストが完全にゼロになる」わけではない。
    ///   ただし1ブロックにつき1層分の計算で済むため、複数層を
    ///   まとめて置き換える場合は正味の計算量削減にはなる。
    /// - 較正データ(`sample_prompts`)への最小二乗フィットであり、
    ///   較正データと分布が大きく異なる入力では近似精度が下がりうる。
    /// - 勾配降下法によるfine-tuning(healing)は一切行っていない
    ///   ——閉形式のリッジ回帰のみ。
    ///
    /// **2026-09-01追記**: `ridge_lambda`は`None`なら既定値`1e-2`
    /// (経験的に安定するとして選んだ値)を使う。呼び出し側が調整
    /// したい場合は`Some(value)`で明示的に上書きできる(HTTP API
    /// から`fold-layers`の`ridge_lambda`パラメータ経由で渡される、
    /// `aruaru-llm`側`generation::fold_active_model_with_linear_adapter`
    /// 参照)。`value`は正の有限数であること(0や負値・NaN・infは
    /// 数値的に不安定な解や特異行列エラーを招くため拒否する)。
    pub fn fold_block_with_linear_adapter(&mut self, device: &std::sync::Arc<dyn GpuDevice>, sample_prompts: &[Vec<u32>], candidate: &BlockRemovalCandidate, ridge_lambda: Option<f32>) -> Result<AdapterFoldReport> {
        anyhow::ensure!(!sample_prompts.is_empty(), "open-cuda-llm: fold_block_with_linear_adapter: sample_prompts must not be empty");
        anyhow::ensure!(candidate.start + candidate.len <= self.layers.len(), "open-cuda-llm: fold_block_with_linear_adapter: candidate range [{}, {}) exceeds current layer_count()={}", candidate.start, candidate.start + candidate.len, self.layers.len());
        anyhow::ensure!(self.layers.iter().all(|l| l.mla.is_none()), "open-cuda-llm: fold_block_with_linear_adapter: MLA-compressed layers are not supported");
        if let Some(lambda) = ridge_lambda {
            anyhow::ensure!(lambda.is_finite() && lambda > 0.0, "open-cuda-llm: fold_block_with_linear_adapter: ridge_lambda must be a finite positive number, got {lambda}");
        }

        let hidden_size = self.config.hidden_size;
        let eps = self.config.layer_norm_eps;
        let softmax_spirv = self.softmax_spirv.as_deref().map(|v| v.as_slice());
        let flash_spirv = self.flash_attn_spirv.as_ref().map(|(bytes, bs)| (bytes.as_slice(), *bs));

        let mut before_rows: Vec<f32> = Vec::new();
        let mut after_rows: Vec<f32> = Vec::new();
        let mut num_rows = 0usize;

        for prompt in sample_prompts {
            anyhow::ensure!(!prompt.is_empty(), "open-cuda-llm: fold_block_with_linear_adapter: sample prompt must not be empty");
            let seq_len = prompt.len();
            let mut caches = self.new_caches();
            let mut hidden = self.embed_tokens(prompt, 0)?;
            let mut block_input: Option<Vec<f32>> = None;
            for (layer_idx, (layer, cache)) in self.layers.iter().zip(caches.iter_mut()).enumerate() {
                if layer_idx == candidate.start {
                    block_input = Some(hidden.clone());
                }
                hidden = layer.forward_prefill(device.as_ref(), &hidden, seq_len, cache, hidden_size, self.config.num_heads, softmax_spirv, flash_spirv)?;
                if layer_idx == candidate.start + candidate.len - 1 {
                    let before = block_input.take().expect("block_input must have been set at layer_idx == candidate.start");
                    before_rows.extend_from_slice(&before);
                    after_rows.extend_from_slice(&hidden);
                    num_rows += seq_len;
                }
            }
        }
        anyhow::ensure!(num_rows > 0, "open-cuda-llm: fold_block_with_linear_adapter: no calibration rows were collected");

        // リッジ係数は経験的な既定値(較正サンプルが少ない=劣決定系に
        // なりやすいこの用途では、ある程度強めの正則化が数値的に安定)。
        // 2026-09-01: 呼び出し側が`ridge_lambda`で明示的に上書き可能に変更。
        const DEFAULT_RIDGE_LAMBDA: f32 = 1e-2;
        let ridge_lambda = ridge_lambda.unwrap_or(DEFAULT_RIDGE_LAMBDA);
        let (output_weight_t, output_bias) = fit_linear_adapter_output_layer(hidden_size, eps, &before_rows, &after_rows, num_rows, ridge_lambda)?;
        let adapter = DecoderLayer::linear_adapter(hidden_size, eps, output_weight_t, output_bias);

        let original_layer_count = self.layers.len();
        self.layers.splice(candidate.start..candidate.start + candidate.len, std::iter::once(adapter));
        self.config.num_layers = self.layers.len();

        Ok(AdapterFoldReport {
            original_layer_count,
            layer_count_after: self.layers.len(),
            block_start: candidate.start,
            block_len: candidate.len,
            fit_sample_rows: num_rows,
            ridge_lambda_used: ridge_lambda,
            attention_compute_skipped: true,
            disclosure: "除去したブロックの代わりに、最小二乗法(閉形式のリッジ回帰、勾配降下法は使わない)でフィットした\
                1つの軽量な線形アダプタ層を挿入しました(SHIFT-LLM/SlimLLM等のclosed-form線形置換手法に着想、\
                arXiv:2608.25068/arXiv:2505.22689——これらは非常に新しい論文であり、本実装は再現実装ではなく着想の\
                みを借りた独自の簡略版です)。何もしない単純な層除去より品質を保ちやすいことを期待した設計ですが、\
                較正データへのフィットに過ぎず、除去後の生成品質を保証するものではありません。\
                挿入したアダプタ層は推論時にAttentionサブ層(QKV射影・softmax・P·V・KVキャッシュ)を丸ごと\
                スキップするため、除去したブロックぶんのAttention計算コストは実際に削減されます\
                (旧設計は出力をゼロで捨てるだけで演算は残っていました)。 / \
                Instead of deleting the removed block outright, we inserted a single lightweight linear adapter \
                layer fit via closed-form ridge regression (no gradient descent) — inspired by SHIFT-LLM/SlimLLM-style \
                closed-form linear replacement techniques (arXiv:2608.25068 / arXiv:2505.22689; these are very \
                recent papers and this is our own simplified implementation inspired by the idea, not a faithful \
                reproduction). Designed to preserve quality better than plain deletion, but it is only a fit to the \
                calibration data and does not guarantee post-fold generation quality. The inserted adapter layer skips \
                the entire attention sub-layer at inference time (QKV projection, softmax, P·V, KV-cache push), so the \
                removed block's attention compute cost is genuinely eliminated (the previous design merely discarded the \
                output while still running the math).",
        })
    }

    /// 新規のKVキャッシュ集合(レイヤー数 x ヘッド数)を作る。
    fn new_caches(&self) -> Vec<Vec<KvCacheHead>> {
        (0..self.config.num_layers).map(|_| (0..self.config.num_heads).map(|_| KvCacheHead::empty()).collect()).collect()
    }

    /// 1トークンぶん進め、そのトークンの次を予測するロジット(語彙数長)を返す。
    fn forward_step(&self, device: &dyn GpuDevice, token_id: u32, pos: usize, caches: &mut [Vec<KvCacheHead>]) -> Result<Vec<f32>> {
        anyhow::ensure!(pos < self.config.max_seq_len, "open-cuda-llm: position {pos} exceeds max_seq_len {}", self.config.max_seq_len);
        let hidden_size = self.config.hidden_size;
        let tok = token_id as usize;
        anyhow::ensure!(tok < self.config.vocab_size, "open-cuda-llm: token id {tok} out of vocab range");

        let word_row = &self.word_embeddings[tok * hidden_size..(tok + 1) * hidden_size];
        let pos_row = &self.position_embeddings[pos * hidden_size..(pos + 1) * hidden_size];
        let mut hidden: Vec<f32> = word_row.iter().zip(pos_row.iter()).map(|(w, p)| w + p).collect();

        let softmax_spirv = self.softmax_spirv.as_deref().map(|v| v.as_slice());
        let flash_spirv = self.flash_attn_spirv.as_ref().map(|(bytes, bs)| (bytes.as_slice(), *bs));
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            hidden = layer.forward_step(device, &hidden, cache, hidden_size, self.config.num_heads, softmax_spirv, flash_spirv)?;
        }

        self.final_ln.forward(&mut hidden, 1, hidden_size);
        self.lm_head.forward(device, &hidden, 1)
    }

    /// `forward_prefill_all_layers`/`forward_prefill_all_layers_per_position`
    /// 共通のembedding+レイヤー通過部分。`start_pos`は`token_ids[0]`が
    /// 置かれる絶対位置(既存キャッシュに続けて追記する場合に使う、
    /// 2026-08-17新設——投機的デコードの検証バッチが、プロンプト直後
    /// ではなく既存キャッシュの続きから始まる位置埋め込みを正しく
    /// 計算するために必要になった)。プロンプトの初回呼び出しは
    /// `start_pos=0`を渡せば従来と完全に同じ挙動になる(後方互換)。
    /// トークン埋め込み+位置埋め込みの合算のみ(まだどのデコーダ層も
    /// 通していない、レイヤー0への入力)。**2026-09-01新設**:
    /// `forward_prefill_hidden`から埋め込み構築部分を切り出したもの
    /// (挙動は完全に無変更のリファクタリング)——
    /// [`analyze_layer_redundancy`](Self::analyze_layer_redundancy)が
    /// 同じ埋め込みロジックを再利用するために公開が必要になったため。
    fn embed_tokens(&self, token_ids: &[u32], start_pos: usize) -> Result<Vec<f32>> {
        let hidden_size = self.config.hidden_size;
        let mut hidden_batch = vec![0.0f32; token_ids.len() * hidden_size];
        for (row, &tok) in token_ids.iter().enumerate() {
            let pos = start_pos + row;
            anyhow::ensure!(pos < self.config.max_seq_len, "open-cuda-llm: position {pos} exceeds max_seq_len {}", self.config.max_seq_len);
            let tok = tok as usize;
            anyhow::ensure!(tok < self.config.vocab_size, "open-cuda-llm: token id {tok} out of vocab range");
            let word_row = &self.word_embeddings[tok * hidden_size..(tok + 1) * hidden_size];
            let pos_row = &self.position_embeddings[pos * hidden_size..(pos + 1) * hidden_size];
            let dst = &mut hidden_batch[row * hidden_size..(row + 1) * hidden_size];
            for (d, (w, p)) in dst.iter_mut().zip(word_row.iter().zip(pos_row.iter())) {
                *d = w + p;
            }
        }
        Ok(hidden_batch)
    }

    fn forward_prefill_hidden(&self, device: &dyn GpuDevice, token_ids: &[u32], start_pos: usize, caches: &mut [Vec<KvCacheHead>]) -> Result<Vec<f32>> {
        let hidden_size = self.config.hidden_size;
        let seq_len = token_ids.len();
        let mut hidden_batch = self.embed_tokens(token_ids, start_pos)?;

        let softmax_spirv = self.softmax_spirv.as_deref().map(|v| v.as_slice());
        let flash_spirv = self.flash_attn_spirv.as_ref().map(|(bytes, bs)| (bytes.as_slice(), *bs));
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            hidden_batch = layer.forward_prefill(device, &hidden_batch, seq_len, cache, hidden_size, self.config.num_heads, softmax_spirv, flash_spirv)?;
        }
        Ok(hidden_batch)
    }

    /// **2026-08-04新設**: プロンプト全体(`token_ids`)を`DecoderLayer::
    /// forward_prefill`でバッチ処理し、最終位置のロジットを返す
    /// (プリフィル/デコード分離、上記`forward_prefill`のdocコメント参照)。
    /// **2026-08-17変更**: `start_pos`引数を追加(`forward_prefill_hidden`
    /// 参照)——既存呼び出し元(プロンプトの初回prefill)は`start_pos=0`を
    /// 渡すことで挙動は完全に無変更。
    fn forward_prefill_all_layers(&self, device: &dyn GpuDevice, token_ids: &[u32], start_pos: usize, caches: &mut [Vec<KvCacheHead>]) -> Result<Vec<f32>> {
        let hidden_size = self.config.hidden_size;
        let seq_len = token_ids.len();
        let hidden_batch = self.forward_prefill_hidden(device, token_ids, start_pos, caches)?;

        // 最終位置のみLayerNorm+lm_headを適用すれば十分(`generate`が
        // 必要とするのは次トークン予測用のロジットのみのため、他の行を
        // 正規化する計算は省く)。
        let last_row_start = (seq_len - 1) * hidden_size;
        let mut last_hidden = hidden_batch[last_row_start..last_row_start + hidden_size].to_vec();
        self.final_ln.forward(&mut last_hidden, 1, hidden_size);
        self.lm_head.forward(device, &last_hidden, 1)
    }

    /// **2026-08-17新設(投機的デコード`generate_speculative`向け)**:
    /// `forward_prefill_all_layers`と同じバッチprefillを行うが、最終位置
    /// だけでなく**全位置**のロジットを返す(`seq_len * vocab_size`の
    /// フラット配列、行`i`が位置`start_pos+i`の次トークン予測に対応)。
    /// 投機的デコードの検証ステップでは、ドラフトモデルが提案した複数
    /// トークンそれぞれについてターゲットモデルの貪欲選択を知る必要が
    /// あるため、最終位置だけでは足りない。
    fn forward_prefill_all_layers_per_position(&self, device: &dyn GpuDevice, token_ids: &[u32], start_pos: usize, caches: &mut [Vec<KvCacheHead>]) -> Result<Vec<f32>> {
        let hidden_size = self.config.hidden_size;
        let seq_len = token_ids.len();
        let mut hidden_batch = self.forward_prefill_hidden(device, token_ids, start_pos, caches)?;
        self.final_ln.forward(&mut hidden_batch, seq_len, hidden_size);
        self.lm_head.forward(device, &hidden_batch, seq_len)
    }

    /// 貪欲デコード(argmax、サンプリング温度無し)で`max_new_tokens`個
    /// トークンを生成する。`prompt_ids`自体は出力に含めない
    /// (呼び出し側で連結すること)。繰り返しペナルティ無し
    /// (`repetition_penalty=1.0`)で`generate_with_repetition_penalty`を
    /// 呼ぶ薄いラッパー——既存呼び出し元の挙動は完全に無変更(後方互換)。
    ///
    /// **2026-08-04変更(プリフィル/デコード分離)**: プロンプトの初回
    /// forwardは`forward_prefill_all_layers`(バッチGEMM)で処理し、
    /// 生成された各トークンの逐次デコードは従来通り`forward_step`
    /// (`seq_len=1`)のままとする(`aruaru-llm`側CLAUDE.md 2026-07-26
    /// HANDOFFで指摘された設計変更(a))。
    pub fn generate(&self, device: &std::sync::Arc<dyn GpuDevice>, prompt_ids: &[u32], max_new_tokens: usize) -> Result<Vec<u32>> {
        self.generate_with_repetition_penalty(device, prompt_ids, max_new_tokens, 1.0)
    }

    /// `generate`と同じ貪欲デコードだが、既に登場したトークン(プロンプト+
    /// これまでに生成済みのトークン、両方を対象)のlogitへ繰り返しペナルティを
    /// 適用する(CTRL論文〈Keskar et al. 2019〉のrepetition penalty方式:
    /// logitが正なら`/penalty`、負なら`*penalty`——`penalty>1.0`で
    /// そのトークンが再び選ばれにくくなる)。
    ///
    /// `aruaru-llm`側ユーザー報告「しつこく繰り返すバグ」(対話ファイン
    /// チューニング無しの素のGPT-2貪欲デコードが同一文字列の無限ループに
    /// 陥る、既知のGPT-2系の劣化モード)への根本対応。`repetition_penalty
    /// =1.0`を渡すと`generate`と完全に同一の挙動になる(早期returnで
    /// 一切のペナルティ処理を行わない、既存テストとの数値一致を保証)。
    pub fn generate_with_repetition_penalty(
        &self,
        device: &std::sync::Arc<dyn GpuDevice>,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        repetition_penalty: f32,
    ) -> Result<Vec<u32>> {
        anyhow::ensure!(!prompt_ids.is_empty(), "open-cuda-llm: prompt_ids must not be empty");
        let device_ref = device.as_ref();
        let mut caches = self.new_caches();

        let mut logits = self.forward_prefill_all_layers(device_ref, prompt_ids, 0, &mut caches)?;
        let pos = prompt_ids.len();

        let mut seen: std::collections::HashSet<u32> = prompt_ids.iter().copied().collect();
        apply_repetition_penalty(&mut logits, &seen, repetition_penalty);

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut next = argmax(&logits);
        for pos_now in (pos..).take(max_new_tokens) {
            generated.push(next);
            seen.insert(next);
            if pos_now >= self.config.max_seq_len {
                break;
            }
            logits = self.forward_step(device_ref, next, pos_now, &mut caches)?;
            apply_repetition_penalty(&mut logits, &seen, repetition_penalty);
            next = argmax(&logits);
        }
        Ok(generated)
    }

    /// **2026-08-17新設**: 全レイヤー・全ヘッドのKVキャッシュを`new_n`
    /// トークン分へ巻き戻す(`KvCacheHead::truncate`参照)。
    fn truncate_caches(&self, caches: &mut [Vec<KvCacheHead>], new_n: usize) {
        let head_dim = self.config.hidden_size / self.config.num_heads;
        for layer_caches in caches.iter_mut() {
            for head_cache in layer_caches.iter_mut() {
                head_cache.truncate(new_n, head_dim);
            }
        }
    }

    /// **2026-08-17新設**: DeepSeekの「DSpark」(ロスレス投機的デコード、
    /// 2026-06-27公開・MITライセンス)・および学術的には
    /// Leviathan et al. 2023 "Fast Inference from Transformers via
    /// Speculative Decoding"に遡る手法を、貪欲デコード(このクレートが
    /// 唯一対応するデコード方式)向けに実装したもの。ユーザー承認
    /// (週次リサーチルーティンでのDSpark/llama.cpp Multi-Token
    /// Prediction調査結果への2026-08-17 YES回答)を受けて実装した。
    ///
    /// ## 目的(`aruaru-llm`側の既知のボトルネックへの対応)
    ///
    /// `aruaru-llm`のCLAUDE.mdは、GT730のような低性能GPUでは「1トークン
    /// デコードのGEMMが極めて軽く、Vulkanディスパッチの固定オーバー
    /// ヘッドが支配的になる」ことを複数回実測してきた。本関数は、軽量な
    /// `draft`モデル(例: `distilgpt2`)に複数トークンを先に提案させ、
    /// 本命の`self`(ターゲット、例: `gpt2-medium`)モデルは**1回の
    /// バッチprefillで複数トークンをまとめて検証**することで、ターゲット
    /// モデル側のディスパッチ回数を「採用トークン数」ではなく「ラウンド数」
    /// のオーダーへ削減する——ディスパッチ固定オーバーヘッドが支配的な
    /// 環境ほど効果が大きいはずだが、この初回実装では実機ベンチマークは
    /// 未実施(下記「正直な開示」参照、`aruaru-llm`側配線後に計測予定)。
    ///
    /// ## ロスレス性の根拠(貪欲デコード限定、誇張しない範囲での説明)
    ///
    /// ラウンドごとに、ドラフトモデルが提案した`x_0..x_{k-1}`のうち、
    /// ターゲットモデルが同じ位置で貪欲に選んだであろうトークンと一致
    /// する先頭`m`個(`0 <= m <= k`)をそのまま採用し、最初に食い違った
    /// 位置(または全て一致した場合はその直後の位置)ではターゲット自身の
    /// 貪欲選択を採用する。帰納的に、この手続きで生成される系列は
    /// `self.generate()`(ターゲット単体の貪欲デコード)と1トークン単位で
    /// ビット完全に一致する——ドラフトモデルの品質は出力の正しさには
    /// 一切影響せず、採用率(高速化率)にのみ影響する。この性質自体は
    /// テスト`generate_speculative_matches_plain_greedy_decode`で
    /// 数値的に検証している。
    ///
    /// ## 正直な開示・制約
    ///
    /// - サンプリング(温度・top-k/top-p)は未対応(このクレート全体が
    ///   貪欲デコードのみ対応のため、既存の`generate`と同じ制約)。
    /// - `self`(ターゲット)・`draft`は同じ語彙(トークナイザ・
    ///   `vocab_size`)を共有する前提——実運用では同じGPT-2ファミリー内の
    ///   異なるサイズ(例: ターゲット`gpt2-medium`+ドラフト`distilgpt2`)を
    ///   想定する。異なる場合はエラーを返す。
    /// - MLA低ランクKVキャッシュ圧縮(`enable_mla_kv_compression*`)が
    ///   有効なモデルは未対応(`KvCacheHead::truncate`が非圧縮キャッシュ
    ///   のみ対応のため)——該当する場合はエラーを返す。
    /// - 繰り返しペナルティ(`generate_with_repetition_penalty`)は未統合。
    /// - **速度面の実測結果(2026-08-17、CPU実行、誇張しない)**:
    ///   実重み(ターゲット`gpt2`124M・ドラフト`distilgpt2`82M、
    ///   `draft_k=4`・`max_new_tokens=16`)で計測したところ、採用率
    ///   80%(12/15)と高かったにもかかわらず、**素の`generate()`より
    ///   実際には遅かった**(plain=4.63秒 vs speculative=7.65秒、テスト
    ///   `real_gpt2_speculative_decoding_matches_plain_greedy_and_reports_
    ///   acceptance`の`--nocapture`実測)。CPU素朴GEMM実装では
    ///   ディスパッチ固定オーバーヘッドという「削減すべきコスト」自体が
    ///   ほぼ存在しないため、(a)ドラフトモデルの計算コスト、(b)検証
    ///   ラウンドごとにドラフト側のKVキャッシュを毎回truncate+再構築する
    ///   本実装のコスト、が純増分になってしまい逆効果だった。**本命の
    ///   対象は`aruaru-llm`が繰り返し記録してきたVulkanディスパッチ
    ///   オーバーヘッド支配的な環境(`--features real-vulkan`)であり、
    ///   その環境での速度検証は未実施**(次の増分、下記「次にすべき
    ///   こと」参照)——CPU実行での本結果だけを見て「投機的デコードは
    ///   有効」と主張することはしない。
    #[allow(clippy::too_many_arguments)]
    pub fn generate_speculative(
        &self,
        device: &std::sync::Arc<dyn GpuDevice>,
        draft: &GptModel,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        draft_k: usize,
    ) -> Result<(Vec<u32>, SpeculativeStats)> {
        anyhow::ensure!(!prompt_ids.is_empty(), "open-cuda-llm: generate_speculative: prompt_ids must not be empty");
        anyhow::ensure!(draft_k >= 1, "open-cuda-llm: generate_speculative: draft_k must be >= 1");
        anyhow::ensure!(
            self.config.vocab_size == draft.config.vocab_size,
            "open-cuda-llm: generate_speculative: target vocab_size={} != draft vocab_size={}",
            self.config.vocab_size,
            draft.config.vocab_size
        );
        anyhow::ensure!(
            self.layers.iter().all(|l| l.mla.is_none()) && draft.layers.iter().all(|l| l.mla.is_none()),
            "open-cuda-llm: generate_speculative: MLA-compressed models are not supported yet (KvCacheHead::truncate only handles full-precision caches)"
        );
        if max_new_tokens == 0 {
            return Ok((Vec::new(), SpeculativeStats::default()));
        }

        let device_ref = device.as_ref();
        let vocab = self.config.vocab_size;

        let mut target_caches = self.new_caches();
        let mut draft_caches = draft.new_caches();

        // プロンプトをそれぞれ独立にプリフィル(既存`generate`と同じ、
        // 挙動を変えない範囲での起点)。
        let target_prompt_logits = self.forward_prefill_all_layers(device_ref, prompt_ids, 0, &mut target_caches)?;
        let draft_prompt_logits = draft.forward_prefill_all_layers(device_ref, prompt_ids, 0, &mut draft_caches)?;

        let mut pos = prompt_ids.len();
        // t_0: プロンプト直後にターゲットモデルが貪欲に選ぶトークン
        // (ラウンド0のドラフト提案x_0と比較する基準)。
        let mut pending_target_pick = argmax(&target_prompt_logits);
        // ドラフトモデルの最初の提案x_0。
        let mut pending_draft_pick = argmax(&draft_prompt_logits);

        let mut output = Vec::with_capacity(max_new_tokens);
        let mut stats = SpeculativeStats::default();

        while output.len() < max_new_tokens {
            let remaining = max_new_tokens - output.len();
            let k = draft_k.min(remaining).min(self.config.max_seq_len.saturating_sub(pos)).max(1);

            // 1) ドラフトモデルでx_0..x_{k-1}を自己回帰的に提案する
            //    (ドラフト自身のKVキャッシュへ逐次push、この成長分は
            //    検証後に使い切り、下記4番で正確に作り直す)。
            let mut draft_tokens = Vec::with_capacity(k);
            let mut next_draft_input = pending_draft_pick;
            for i in 0..k {
                draft_tokens.push(next_draft_input);
                if i + 1 < k {
                    let logits = draft.forward_step(device_ref, next_draft_input, pos + i, &mut draft_caches)?;
                    next_draft_input = argmax(&logits);
                }
            }

            // 2) ターゲットモデルで一括検証(投機的デコードの高速化の核心
            //    ——k個のトークンをk回ではなく1回のバッチprefillで処理)。
            let verify_logits = self.forward_prefill_all_layers_per_position(device_ref, &draft_tokens, pos, &mut target_caches)?;

            // target_predictions[i] = ターゲットが位置pos+iで貪欲に選ぶ
            // トークン(i=0はプロンプト/前ラウンド由来のpending_target_pick、
            // i=1..kはverify_logitsの各行から)。
            let mut target_predictions = Vec::with_capacity(k + 1);
            target_predictions.push(pending_target_pick);
            for j in 0..k {
                target_predictions.push(argmax(&verify_logits[j * vocab..(j + 1) * vocab]));
            }

            stats.proposed += k;
            let mut m = 0usize;
            while m < k && draft_tokens[m] == target_predictions[m] {
                m += 1;
            }
            stats.accepted += m;
            let correction = target_predictions[m];

            // 3) 採用分をoutputへ反映(max_new_tokensの上限を超えない範囲)。
            for &tok in &draft_tokens[0..m] {
                if output.len() >= max_new_tokens {
                    break;
                }
                output.push(tok);
            }
            if output.len() < max_new_tokens {
                output.push(correction);
            }

            // 4) 次ラウンドに向けてターゲット・ドラフト双方のKVキャッシュを
            //    「実際に採用された系列(採用分+補正トークン)」だけに
            //    揃え直す(3番のmax_new_tokens上限による打ち切りとは独立に、
            //    次ラウンドを回さないループ終了時はこの後処理ごと省略しても
            //    正しさに影響しないため、ループ条件で自然に止まる)。
            self.truncate_caches(&mut target_caches, pos + m);
            let next_target_logits = self.forward_step(device_ref, correction, pos + m, &mut target_caches)?;
            pending_target_pick = argmax(&next_target_logits);

            draft.truncate_caches(&mut draft_caches, pos);
            let mut last_draft_logits = None;
            for (dpos, &tok) in (pos..).zip(draft_tokens[0..m].iter().chain(std::iter::once(&correction))) {
                last_draft_logits = Some(draft.forward_step(device_ref, tok, dpos, &mut draft_caches)?);
            }
            pending_draft_pick = argmax(&last_draft_logits.expect("committed list always has at least the correction token"));

            pos += m + 1;
        }

        output.truncate(max_new_tokens);
        Ok((output, stats))
    }
}

/// [`GptModel::generate_speculative`]の1呼び出し全体を通じた、ドラフト
/// モデルの提案採用状況(高速化率の目安)。
#[derive(Debug, Clone, Copy, Default)]
pub struct SpeculativeStats {
    /// ドラフトモデルが提案した(検証対象になった)トークンの総数。
    pub proposed: usize,
    /// そのうちターゲットモデルの貪欲選択と一致し実際に採用された数。
    pub accepted: usize,
}

impl SpeculativeStats {
    /// 採用率(0.0〜1.0)。`proposed==0`なら`0.0`。
    pub fn acceptance_rate(&self) -> f32 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f32 / self.proposed as f32
        }
    }
}

/// `logits`のうち`seen`に含まれるトークンIDへ繰り返しペナルティを適用する。
/// `penalty == 1.0`(既定・ペナルティ無し)の場合は`logits`を一切変更せず
/// 即座に返る——`generate`(既存呼び出し元)の数値的な挙動を完全に保つ。
fn apply_repetition_penalty(logits: &mut [f32], seen: &std::collections::HashSet<u32>, penalty: f32) {
    if penalty == 1.0 {
        return;
    }
    for &tok in seen {
        if let Some(logit) = logits.get_mut(tok as usize) {
            *logit = if *logit > 0.0 { *logit / penalty } else { *logit * penalty };
        }
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

/// UTF-8バイト単位の素朴なトークナイザ(語彙: 0..256がバイト値そのもの、
/// 256以降を特殊トークン用に予約)。本格的なBPE/SentencePieceの代わりに、
/// 追加のモデルファイルを一切必要としない自己完結な構成にするための
/// 設計判断(モジュールdocコメント参照)。
pub struct ByteTokenizer;

impl ByteTokenizer {
    pub const VOCAB_SIZE: usize = 256 + 4;
    pub const BOS: u32 = 256;
    pub const EOS: u32 = 257;

    pub fn encode(text: &str) -> Vec<u32> {
        text.bytes().map(|b| b as u32).collect()
    }

    /// 特殊トークン(256以上)は無視して復号する(不正なUTF-8境界は
    /// `String::from_utf8_lossy`で置換文字化)。
    pub fn decode(ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().filter(|&&id| id < 256).map(|&id| id as u8).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// GPT-2の`tokenizer.json`(Hugging Face fast tokenizer形式、バイトレベルBPE)を
/// ロードする薄いラッパー(`open-cuda-bert::BertTokenizer`と同じ設計)。
/// `GptModel::load`で読み込んだ実重みは、GPT-2自身のBPE語彙で学習された
/// ものなので、意味のある出力を得るには`ByteTokenizer`(語彙0..256=生バイト)
/// ではなく本トークナイザを使う必要がある——**正直な開示**: `ByteTokenizer`の
/// トークンIDはGPT-2のBPE語彙IDとは無関係(たまたま小さい整数という以外
/// 対応関係が無い)ため、実重み+`ByteTokenizer`の組み合わせでは意味のある
/// 生成は期待できない。実重みを試す場合は必ず本`GptTokenizer`を使うこと。
pub struct GptTokenizer {
    inner: tokenizers::Tokenizer,
}

impl GptTokenizer {
    pub fn load(dir: &Path) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("open-cuda-llm: failed to load tokenizer.json: {e}"))?;
        Ok(Self { inner })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self.inner.encode(text, false).map_err(|e| anyhow::anyhow!("open-cuda-llm: tokenizer encode failed: {e}"))?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner.decode(ids, true).map_err(|e| anyhow::anyhow!("open-cuda-llm: tokenizer decode failed: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opencuda_cpu::CpuDevice;
    use std::sync::Arc;

    fn device() -> Arc<dyn GpuDevice> {
        CpuDevice::new(0)
    }

    #[test]
    fn generates_requested_number_of_tokens_without_panicking() {
        let config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        let model = GptModel::load_random(config, 42);
        let device = device();
        let prompt = ByteTokenizer::encode("hi");
        let generated = model.generate(&device, &prompt, 8).unwrap();
        assert_eq!(generated.len(), 8);
        // decodeがpanicしないこと(語彙範囲外を混ぜても壊れない)も確認。
        let _ = ByteTokenizer::decode(&generated);
    }

    /// **2026-09-02新設**: `enable_fp8_weights` の配線検証。FP8 量子化した
    /// 重みで `generate()` が最後まで完走し(FP8 演算カーネル
    /// `sgemm_fp8_weight` が実際に呼ばれる)、量子化誤差ぶん出力が
    /// 変わり得るが空にはならず、E4M3 と E5M2 のどちらでも動くこと。
    #[test]
    fn fp8_weights_generate_end_to_end_for_both_e4m3_and_e5m2() {
        let device = device();
        let prompt = ByteTokenizer::encode("hi");
        let baseline = {
            let m = GptModel::load_random(GptConfig::tiny(ByteTokenizer::VOCAB_SIZE), 7);
            m.generate(&device, &prompt, 10).unwrap()
        };
        for fmt in [opencuda_blas::Fp8Format::E4M3, opencuda_blas::Fp8Format::E5M2] {
            let mut m = GptModel::load_random(GptConfig::tiny(ByteTokenizer::VOCAB_SIZE), 7);
            m.enable_fp8_weights(device.as_ref(), fmt).unwrap();
            let out = m.generate(&device, &prompt, 10).unwrap();
            assert_eq!(out.len(), 10, "{fmt:?}: fp8 generate must still produce all tokens");
            let _ = ByteTokenizer::decode(&out);
            // baseline は使うが厳密一致は求めない(FP8 は非可逆量子化)。
            let _ = &baseline;
        }
    }

    /// FP8 量子化→復元の往復が、重みの規模に対して妥当な相対誤差に
    /// 収まること(E4M3 は narrow-range で E5M2 より精度が高い)。
    #[test]
    fn fp8_quantized_linear_weight_roundtrip_error_is_bounded() {
        let device = device();
        let mut lin = Linear::random(&mut SplitMix64::new(3), 16, 8);
        let before = lin.weight_t.clone();
        lin.quantize_to_fp8(device.as_ref(), opencuda_blas::Fp8Format::E4M3).unwrap();
        let restored = opencuda_blas::dequantize_fp8(lin.fp8_weight.as_ref().unwrap());
        let rel: f32 = before
            .iter()
            .zip(&restored)
            .map(|(a, b)| (a - b).abs() / a.abs().max(1e-6))
            .sum::<f32>()
            / before.len() as f32;
        assert!(rel < 0.1, "mean relative FP8 roundtrip error {rel} too large");
    }

    /// **2026-08-17新設**: `generate_speculative`の核心的な正しさの検証
    /// ——ドラフトモデルにターゲットと同一のモデル(同一シード)を使うと、
    /// ドラフトの提案は常にターゲットの貪欲選択と一致する(採用率100%)
    /// はずであり、出力は`generate()`(ターゲット単体の貪欲デコード)と
    /// 完全に一致するはず。
    #[test]
    fn generate_speculative_with_identical_draft_matches_plain_greedy_decode_with_full_acceptance() {
        let config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        let target = GptModel::load_random(config.clone(), 7);
        let draft = GptModel::load_random(config, 7); // 同一シード=同一重み
        let device = device();
        let prompt = ByteTokenizer::encode("speculative decoding should be lossless");

        let plain = target.generate(&device, &prompt, 12).unwrap();
        let (speculative, stats) = target.generate_speculative(&device, &draft, &prompt, 12, 4).unwrap();

        assert_eq!(speculative, plain);
        assert_eq!(stats.proposed, stats.accepted, "identical draft/target should have 100% acceptance");
    }

    /// **2026-08-17新設**: ドラフトとターゲットが異なるモデル(異なる
    /// シード=異なる重み)の場合、提案は一部しか一致しないはずだが、
    /// それでも出力は`generate()`とビット完全に一致し続けなければ
    /// ならない(ロスレス性の本質的な検証、DSpark/Leviathan et al.の
    /// 手法が保証する性質)。
    #[test]
    fn generate_speculative_with_different_draft_still_matches_plain_greedy_decode() {
        let config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        let target = GptModel::load_random(config.clone(), 100);
        let draft = GptModel::load_random(config, 999); // 異なるシード=異なる重み
        let device = device();
        let prompt = ByteTokenizer::encode("a different draft model still has to be lossless");

        let plain = target.generate(&device, &prompt, 16).unwrap();
        let (speculative, stats) = target.generate_speculative(&device, &draft, &prompt, 16, 3).unwrap();

        assert_eq!(speculative, plain, "output must be byte-identical to plain greedy decode regardless of draft quality");
        assert!(stats.proposed > 0, "expected at least one speculative round to have proposed tokens");
    }

    /// 語彙サイズが異なるモデル同士は拒否されることを確認。
    #[test]
    fn generate_speculative_rejects_mismatched_vocab_size() {
        let device = device();
        let target = GptModel::load_random(GptConfig::tiny(300), 1);
        let draft = GptModel::load_random(GptConfig::tiny(200), 1);
        let prompt = vec![1u32, 2, 3];
        assert!(target.generate_speculative(&device, &draft, &prompt, 4, 2).is_err());
    }

    /// MLA圧縮を有効化したモデルはまだ未対応であることを確認
    /// (`KvCacheHead::truncate`が非圧縮キャッシュのみ対応のため)。
    #[test]
    fn generate_speculative_rejects_mla_compressed_target_or_draft() {
        let device = device();
        let config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        let mut target = GptModel::load_random(config.clone(), 1);
        target.enable_mla_kv_compression(2, 1).unwrap();
        let draft = GptModel::load_random(config, 1);
        let prompt = ByteTokenizer::encode("hi");
        assert!(target.generate_speculative(&device, &draft, &prompt, 4, 2).is_err());
    }

    /// **2026-08-07新設**: `enable_mla_kv_compression`をKVキャッシュ経路
    /// (`forward_step`/`forward_prefill`の両方、プリフィル+逐次デコード)へ
    /// 実際に配線したことのE2E検証。前回HANDOFF「次にすべきこと(1)」への
    /// 対応(それまでは`opencuda-blas::mla_compress_kv`/`mla_decompress_kv`が
    /// 単体の部品として実装されているだけで、呼び出し元が未接続だった)。
    #[test]
    fn mla_kv_compression_enabled_model_generates_without_panicking() {
        let config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE); // hidden=32, num_heads=4 => head_dim=8
        let mut model = GptModel::load_random(config, 123);
        model.enable_mla_kv_compression(2, 999).unwrap(); // head_dim=8 -> d_c=2 (75%削減)
        let device = device();
        let prompt = ByteTokenizer::encode("mla compression path");
        let generated = model.generate(&device, &prompt, 6).unwrap();
        assert_eq!(generated.len(), 6);
    }

    /// `d_c >= head_dim`は圧縮になっていないため拒否されることを確認。
    #[test]
    fn mla_kv_compression_rejects_non_reducing_d_c() {
        let config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE); // head_dim=8
        let mut model = GptModel::load_random(config, 1);
        assert!(model.enable_mla_kv_compression(8, 1).is_err());
        assert!(model.enable_mla_kv_compression(0, 1).is_err());
    }

    /// KVキャッシュ圧縮を有効にしたモデルと無効なモデルとで、同一プロンプト
    /// に対する生成結果が(射影が乱数のため情報が失われ)実際に異なりうる
    /// ことを確認する回帰テスト——「配線したが実は何も変わっていない
    /// (常に同じ経路に落ちる)」という見逃しを防ぐ。乱数の組み合わせ次第で
    /// 稀に一致する可能性はゼロではないため、複数シードで試して少なくとも
    /// 1つは異なることを確認する(フレーキーさを避ける設計)。
    #[test]
    fn mla_kv_compression_actually_changes_generation_versus_uncompressed() {
        let prompt = ByteTokenizer::encode("does compression change output");
        let device = device();
        let mut any_different = false;
        for seed in [1u64, 2, 3, 4, 5] {
            let config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
            let baseline = GptModel::load_random(config.clone(), seed);
            let out_baseline = baseline.generate(&device, &prompt, 6).unwrap();

            let mut compressed = GptModel::load_random(config, seed);
            compressed.enable_mla_kv_compression(2, seed).unwrap();
            let out_compressed = compressed.generate(&device, &prompt, 6).unwrap();

            if out_baseline != out_compressed {
                any_different = true;
                break;
            }
        }
        assert!(any_different, "expected mla-compressed KV cache path to actually be exercised (output should differ from uncompressed baseline for at least one seed)");
    }

    #[test]
    fn same_seed_and_prompt_produce_identical_output_deterministically() {
        let config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        let device = device();
        let prompt = ByteTokenizer::encode("determinism check");

        let model_a = GptModel::load_random(config.clone(), 7);
        let out_a = model_a.generate(&device, &prompt, 5).unwrap();

        let model_b = GptModel::load_random(config, 7);
        let out_b = model_b.generate(&device, &prompt, 5).unwrap();

        assert_eq!(out_a, out_b, "same seed should yield byte-identical generation (random weights, but deterministic RNG)");
    }

    #[test]
    fn different_seeds_produce_different_weights_and_usually_different_output() {
        let config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        let device = device();
        let prompt = ByteTokenizer::encode("seed sensitivity");

        let model_a = GptModel::load_random(config.clone(), 1);
        let out_a = model_a.generate(&device, &prompt, 5).unwrap();

        let model_b = GptModel::load_random(config, 2);
        let out_b = model_b.generate(&device, &prompt, 5).unwrap();

        assert_ne!(out_a, out_b, "different seeds should (with overwhelming probability) yield different random weights and thus different output");
    }

    /// KVキャッシュを使った逐次デコードの数値的な正しさの検証:
    /// 「1トークンずつキャッシュを積みながら計算したロジット」が、
    /// 「毎回シーケンス全体を(キャッシュ無しで)フルスクラッチ計算した
    /// ロジット」と一致することを確認する(causalマスクを明示的な
    /// マスク行列ではなく「キャッシュに未来のトークンを入れない」ことで
    /// 実現している設計の正しさを裏付ける、opencuda-blasの既存テスト
    /// (Flash Attention数値一致)と同じ考え方)。
    #[test]
    fn incremental_kv_cache_decoding_matches_full_recompute_at_each_position() {
        let config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        let model = GptModel::load_random(config.clone(), 99);
        let device = device();
        let tokens = ByteTokenizer::encode("abcde");

        // 増分キャッシュ版: forward_stepを直接呼び、各位置のロジットを記録。
        let mut caches = model.new_caches();
        let mut incremental_logits = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            let logits = model.forward_step(device.as_ref(), tok, pos, &mut caches).unwrap();
            incremental_logits.push(logits);
        }

        // フルスクラッチ版: 毎回新しいキャッシュで先頭から`pos`個を再計算。
        for (pos, _) in tokens.iter().enumerate() {
            let mut caches = model.new_caches();
            let mut logits = Vec::new();
            for (p, &tok) in tokens[..=pos].iter().enumerate() {
                logits = model.forward_step(device.as_ref(), tok, p, &mut caches).unwrap();
            }
            for (a, b) in logits.iter().zip(incremental_logits[pos].iter()) {
                assert!((a - b).abs() < 1e-4, "position {pos}: incremental={a} vs full-recompute={b}");
            }
        }
    }

    fn gpt2_model_dir() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/gpt2")
    }

    /// `distilgpt2`(2026-08-17、`generate_speculative`のドラフトモデルとして
    /// 使う実重み検証向けに新設)。
    fn distilgpt2_model_dir() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/distilgpt2")
    }

    /// 合成(ランダムだが正しい形状の)safetensorsファイルを作り、
    /// `GptModel::load`がテンソル名・形状の契約通りに読み込めることを検証する。
    /// 実GPT-2重み(500MB超)が無い環境でもローダーのロジック自体を
    /// 検証できるようにするための単体テスト(モジュールdocコメント/
    /// タスク指示の「ネットワーク不到達時は単体テストに留めてよい」に対応)。
    /// 合成safetensorsフィクスチャを作って`GptModel::load`する共通ヘルパー。
    /// `key_prefix`に`""`を渡せば`openai-community/gpt2`本体と同じ無印の
    /// テンソル名規約、`"transformer."`を渡せば`distilbert/distilgpt2`等
    /// 一部モデルで使われる`transformer.`プレフィックス付き規約を再現する
    /// (2026-07-27、実E2Eダウンロード検証でdistilgpt2のロードが
    /// `missing tensor 'wte.weight'`で失敗する実バグを発見したことへの
    /// 回帰テスト——`GptModel::load`が両方の規約を吸収できることを
    /// 検証する)。
    fn build_and_load_synthetic_model(dir_suffix: &str, key_prefix: &str) -> GptModel {
        build_and_load_synthetic_model_dtype(dir_suffix, key_prefix, safetensors::tensor::Dtype::F32)
    }

    /// **2026-09-01新設**: 合成safetensorsを任意のfloat dtype(F32/F16/
    /// BF16/F8_E4M3/F8_E5M2)で書き出して`GptModel::load`できることを
    /// 検証する。`tensor_f32`の半精度/FP8→f32変換経路の回帰テスト用。
    fn build_and_load_synthetic_model_dtype(dir_suffix: &str, key_prefix: &str, dtype: safetensors::tensor::Dtype) -> GptModel {
        use safetensors::tensor::{Dtype, TensorView};
        use std::collections::HashMap;

        // FP8はround-to-nearestエンコーダを持たないので、256コードを
        // 総当たりして最近傍を選ぶ(テストフィクスチャ専用、要素数が
        // 小さいので十分速い)。
        let f8_nearest = |v: f32, decode: fn(u8) -> f32| -> u8 {
            (0u16..256)
                .map(|c| c as u8)
                .filter(|&c| decode(c).is_finite())
                .min_by(|&a, &b| (decode(a) - v).abs().partial_cmp(&(decode(b) - v).abs()).unwrap())
                .unwrap()
        };
        let encode = |v: f32| -> Vec<u8> {
            match dtype {
                Dtype::F32 => v.to_le_bytes().to_vec(),
                Dtype::F16 => half::f16::from_f32(v).to_le_bytes().to_vec(),
                Dtype::BF16 => half::bf16::from_f32(v).to_le_bytes().to_vec(),
                Dtype::F8_E4M3 => vec![f8_nearest(v, f8_e4m3_to_f32)],
                Dtype::F8_E5M2 => vec![f8_nearest(v, f8_e5m2_to_f32)],
                other => panic!("test fixture: unsupported dtype {other:?}"),
            }
        };

        let vocab = 37usize;
        let hidden = 8usize;
        let n_head = 2usize;
        let n_layer = 1usize;
        let n_positions = 16usize;
        let inner = 4 * hidden;

        // 決定的な適当な値で埋めた各テンソルを用意する(数値の意味は無い、
        // 形状・テンソル名がGPT-2の契約と一致するかだけを検証する)。
        let mut rng = SplitMix64::new(1234);
        let mut buffers: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push = |name: String, shape: Vec<usize>, rng: &mut SplitMix64| {
            let len: usize = shape.iter().product();
            let data = random_vec(rng, len, 0.1);
            let bytes: Vec<u8> = data.iter().flat_map(|v| encode(*v)).collect();
            buffers.push((name, shape, bytes));
        };
        push(format!("{key_prefix}wte.weight"), vec![vocab, hidden], &mut rng);
        push(format!("{key_prefix}wpe.weight"), vec![n_positions, hidden], &mut rng);
        for i in 0..n_layer {
            let p = format!("{key_prefix}h.{i}");
            push(format!("{p}.ln_1.weight"), vec![hidden], &mut rng);
            push(format!("{p}.ln_1.bias"), vec![hidden], &mut rng);
            push(format!("{p}.attn.c_attn.weight"), vec![hidden, 3 * hidden], &mut rng);
            push(format!("{p}.attn.c_attn.bias"), vec![3 * hidden], &mut rng);
            push(format!("{p}.attn.c_proj.weight"), vec![hidden, hidden], &mut rng);
            push(format!("{p}.attn.c_proj.bias"), vec![hidden], &mut rng);
            push(format!("{p}.ln_2.weight"), vec![hidden], &mut rng);
            push(format!("{p}.ln_2.bias"), vec![hidden], &mut rng);
            push(format!("{p}.mlp.c_fc.weight"), vec![hidden, inner], &mut rng);
            push(format!("{p}.mlp.c_fc.bias"), vec![inner], &mut rng);
            push(format!("{p}.mlp.c_proj.weight"), vec![inner, hidden], &mut rng);
            push(format!("{p}.mlp.c_proj.bias"), vec![hidden], &mut rng);
        }
        push(format!("{key_prefix}ln_f.weight"), vec![hidden], &mut rng);
        push(format!("{key_prefix}ln_f.bias"), vec![hidden], &mut rng);

        let mut views: HashMap<String, TensorView> = HashMap::new();
        for (name, shape, bytes) in &buffers {
            views.insert(name.clone(), TensorView::new(dtype, shape.clone(), bytes).unwrap());
        }
        let serialized = safetensors::serialize(&views, None).unwrap();

        let dir = std::env::temp_dir().join(format!("open-cuda-llm-synthetic-gpt2-{dir_suffix}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.safetensors"), serialized).unwrap();
        std::fs::write(
            dir.join("config.json"),
            format!(
                r#"{{"vocab_size":{vocab},"n_embd":{hidden},"n_layer":{n_layer},"n_head":{n_head},"n_positions":{n_positions},"layer_norm_epsilon":1e-5}}"#
            ),
        )
        .unwrap();

        let model = GptModel::load(&dir).unwrap();
        assert_eq!(model.config().vocab_size, vocab);
        assert_eq!(model.config().hidden_size, hidden);
        assert_eq!(model.config().num_layers, n_layer);
        assert_eq!(model.layers.len(), n_layer);

        // ロードしたモデルで実際に生成が(パニックせず)動くことも確認する
        // (形状が正しいだけでなく、forward_step一式が最後まで通ることの検証)。
        let device = device();
        let generated = model.generate(&device, &[1, 2, 3], 4).unwrap();
        assert_eq!(generated.len(), 4);

        let _ = std::fs::remove_dir_all(&dir);
        model
    }

    #[test]
    fn load_parses_gpt2_shaped_safetensors_and_config_without_panicking() {
        build_and_load_synthetic_model("no-prefix", "");
    }

    /// 2026-07-27追記の回帰テスト: `transformer.`プレフィックス付きの
    /// テンソル名規約(distilgpt2等が実際に使う規約)でも`GptModel::load`
    /// が正しくロードできることを確認する(実際にHugging Faceから
    /// distilgpt2をダウンロードして`GET /v1/models/select`したところ
    /// `missing tensor 'wte.weight'`で失敗した実バグの回帰テスト)。
    #[test]
    fn load_parses_transformer_prefixed_safetensors_like_distilgpt2() {
        build_and_load_synthetic_model("transformer-prefix", "transformer.");
    }

    /// **2026-09-01新設**: `microsoft/DialoGPT-small`等の**F16**配布重みを
    /// `GptModel::load`が読めることの回帰テスト(`aruaru-llm`側でF16の
    /// ためカタログ追加を見送っていた——`aruaru-llm/CLAUDE.md`
    /// 2026-08-26エントリ)。合成F16 safetensorsをロード→生成まで通す。
    #[test]
    fn load_parses_f16_safetensors_like_dialogpt() {
        build_and_load_synthetic_model_dtype("f16", "transformer.", safetensors::tensor::Dtype::F16);
    }

    /// **2026-09-01新設**: BF16配布重み(近年の多くのモデル)を読めること。
    #[test]
    fn load_parses_bf16_safetensors() {
        build_and_load_synthetic_model_dtype("bf16", "", safetensors::tensor::Dtype::BF16);
    }

    /// **2026-09-01新設**: FP8 E4M3(いわゆる"FP8"/"HF8"、DeepSeek-V3等)
    /// 配布重みを読めること。
    #[test]
    fn load_parses_f8_e4m3_safetensors() {
        build_and_load_synthetic_model_dtype("f8e4m3", "", safetensors::tensor::Dtype::F8_E4M3);
    }

    /// **2026-09-01新設**: FP8 E5M2(いわゆる"BF8"、指数5ビットで範囲重視)
    /// 配布重みを読めること。
    #[test]
    fn load_parses_f8_e5m2_safetensors() {
        build_and_load_synthetic_model_dtype("f8e5m2", "transformer.", safetensors::tensor::Dtype::F8_E5M2);
    }

    /// **2026-09-01新設**: FP8デコーダが既知の代表値を正しく復元すること
    /// (OCP FP8仕様: E4M3はバイアス7・無限大なし・最大正規値448、
    /// E5M2はバイアス15・IEEE類似)。
    #[test]
    // ビットリテラルは FP8 のフィールド境界(符号1・指数4or5・仮数3or2)で
    // 区切っており等幅グルーピングにはできない(可読性のため意図的)。
    #[allow(clippy::unusual_byte_groupings)]
    fn fp8_decoders_match_known_values() {
        // E4M3: 0, +1(S=0 E=0111 M=000), -2(S=1 E=1000 M=000), 最大正規値448
        assert_eq!(f8_e4m3_to_f32(0x00), 0.0);
        assert_eq!(f8_e4m3_to_f32(0b0_0111_000), 1.0);
        assert_eq!(f8_e4m3_to_f32(0b1_1000_000), -2.0);
        assert_eq!(f8_e4m3_to_f32(0b0_1111_110), 448.0);
        assert!(f8_e4m3_to_f32(0b0_1111_111).is_nan(), "E4M3 S.1111.111 must be NaN");
        assert!(f8_e4m3_to_f32(0x08).is_finite(), "E4M3 has no infinities");
        // E5M2: 0, +1(E=01111 M=00), -0.5(E=01110 M=00), +inf(E=11111 M=00)
        assert_eq!(f8_e5m2_to_f32(0x00), 0.0);
        assert_eq!(f8_e5m2_to_f32(0b0_01111_00), 1.0);
        assert_eq!(f8_e5m2_to_f32(0b0_01110_00), 0.5);
        assert_eq!(f8_e5m2_to_f32(0b0_11111_00), f32::INFINITY);
        assert!(f8_e5m2_to_f32(0b0_11111_01).is_nan(), "E5M2 exp=11111 mant!=0 must be NaN");
        // 半精度→f32はhalfクレート委譲なので代表値のみ軽く確認
        assert_eq!(half::f16::from_le_bytes([0x00, 0x3c]).to_f32(), 1.0); // 0x3C00 = 1.0
        assert_eq!(half::bf16::from_le_bytes([0x80, 0x3f]).to_f32(), 1.0); // 0x3F80 = 1.0
    }

    /// **2026-09-02更新**: 生の整数 dtype(I8 等)は「対応外エラー」ではなく
    /// **直接キャストで読める**ようになった(scales/zeros を伴う GPTQ/AWQ の
    /// パック済み量子化とは別物、という前提でのサポート)。ここでは I8 の
    /// テンソルが実際に f32 へ変換されてロードが最後まで通ることを確認する。
    #[test]
    fn load_parses_i8_safetensors_by_direct_cast() {
        use safetensors::tensor::{Dtype, TensorView};
        use std::collections::HashMap;
        let mut views: HashMap<String, TensorView> = HashMap::new();
        // wte を [2,4] の I8。値は -3..4 の範囲(直接キャストで意味を持つ)。
        let wte: Vec<u8> = (0..8i32).map(|i| ((i - 3) as i8) as u8).collect();
        let ones8 = vec![1u8; 8];
        views.insert("transformer.wte.weight".into(), TensorView::new(Dtype::I8, vec![2, 4], &wte).unwrap());
        // 残りは合成モデルの最小構成(f32)——ここでは wte だけ I8 で足りる
        // ように、フルモデルではなく tensor_f32 単体を叩いて確認する。
        let serialized = safetensors::serialize(&views, None).unwrap();
        let st = safetensors::SafeTensors::deserialize(&serialized).unwrap();
        let out = tensor_f32(&st, "transformer.wte.weight").unwrap();
        assert_eq!(out, vec![-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]);
        let _ = ones8; // 未使用回避
    }

    /// **2026-09-02新設**: GPTQ(4bit)量子化済み `Conv1D` 重みを
    /// `load_conv1d_gptq` が正しく逆量子化すること。`w = (q - zero) * scale`
    /// という定義から合成し、ロード結果が厳密一致することを確認する。
    #[test]
    fn load_conv1d_gptq_dequantizes_a_synthetic_4bit_tensor_exactly() {
        use safetensors::tensor::{Dtype, TensorView};
        use std::collections::HashMap;

        let (in_dim, out_dim, bits) = (16usize, 8usize, 4usize);
        let pack = 32 / bits; // 8
        let group_size = 16usize; // 1 グループ
        // 決定的な q / zero / scale。
        let q = |i: usize, o: usize| -> u32 { ((i * 3 + o * 5) % 16) as u32 };
        let zero = |o: usize| -> u32 { (1 + o % 14) as u32 }; // 1..=14
        let scale = |o: usize| -> f32 { 0.01 * (o as f32 + 1.0) };

        // 期待する f32 重み。
        let mut expected = vec![0.0f32; in_dim * out_dim];
        for i in 0..in_dim {
            for o in 0..out_dim {
                expected[i * out_dim + o] = (q(i, o) as f32 - zero(o) as f32) * scale(o);
            }
        }

        // qweight: [in_dim/pack, out_dim] の i32、dim0 方向に pack 個詰める。
        let mut qweight = vec![0u32; (in_dim / pack) * out_dim];
        for i in 0..in_dim {
            for o in 0..out_dim {
                let row = i / pack;
                let shift = (i % pack) * bits;
                qweight[row * out_dim + o] |= (q(i, o) & 0xF) << shift;
            }
        }
        // qzeros: [1, out_dim/pack] の i32。sym_zero_plus_one なので (zero-1) を格納。
        let mut qzeros = vec![0u32; out_dim / pack];
        for o in 0..out_dim {
            let shift = (o % pack) * bits;
            qzeros[o / pack] |= ((zero(o) - 1) & 0xF) << shift;
        }
        // scales: [1, out_dim] の f32。
        let scales: Vec<f32> = (0..out_dim).map(scale).collect();

        let to_bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let scales_bytes: Vec<u8> = scales.iter().flat_map(|x| x.to_le_bytes()).collect();
        let qw_b = to_bytes(&qweight);
        let qz_b = to_bytes(&qzeros);

        let mut views: HashMap<String, TensorView> = HashMap::new();
        views.insert("h.0.attn.c_attn.qweight".into(), TensorView::new(Dtype::I32, vec![in_dim / pack, out_dim], &qw_b).unwrap());
        views.insert("h.0.attn.c_attn.qzeros".into(), TensorView::new(Dtype::I32, vec![1, out_dim / pack], &qz_b).unwrap());
        views.insert("h.0.attn.c_attn.scales".into(), TensorView::new(Dtype::F32, vec![1, out_dim], &scales_bytes).unwrap());
        let serialized = safetensors::serialize(&views, None).unwrap();
        let st = safetensors::SafeTensors::deserialize(&serialized).unwrap();

        let qc = QuantizationConfig {
            bits: bits as u32,
            group_size: group_size as i64,
            quant_method: "gptq".into(),
            desc_act: false,
            sym_zero_plus_one: true,
        };
        let lin = load_conv1d_gptq(&st, "h.0.attn.c_attn", in_dim, out_dim, &qc).unwrap();
        assert_eq!(lin.weight_t.len(), in_dim * out_dim);
        for (idx, (&got, &exp)) in lin.weight_t.iter().zip(&expected).enumerate() {
            assert!((got - exp).abs() < 1e-6, "idx {idx}: got {got}, expected {exp}");
        }
        assert_eq!(lin.bias, vec![0.0f32; out_dim], "missing bias defaults to zeros");
    }

    /// **2026-09-02新設**: AWQ(INT4、interleave パック)量子化済み
    /// `Conv1D` 重みを `load_conv1d_awq` が正しく逆量子化すること。
    /// `w = (q - z) * scale`、ニブルは `AWQ_ORDER = [0,2,4,6,1,3,5,7]`。
    #[test]
    fn load_conv1d_awq_dequantizes_a_synthetic_interleaved_4bit_tensor_exactly() {
        use safetensors::tensor::{Dtype, TensorView};
        use std::collections::HashMap;

        let awq_order = super::AWQ_PACK_ORDER;
        let (in_dim, out_dim, bits) = (16usize, 8usize, 4usize);
        let pack = 32 / bits; // 8
        let group_size = 8usize; // 2 グループ
        let num_groups = in_dim / group_size;
        let packed_out = out_dim / pack; // 1

        let q = |i: usize, o: usize| -> u32 { ((i * 7 + o * 3) % 16) as u32 };
        let zero = |g: usize, o: usize| -> u32 { ((g * 2 + o) % 16) as u32 };
        let scale = |g: usize, o: usize| -> f32 { 0.005 * ((g * out_dim + o) as f32 + 1.0) };

        let mut expected = vec![0.0f32; in_dim * out_dim];
        for i in 0..in_dim {
            let g = i / group_size;
            for o in 0..out_dim {
                expected[i * out_dim + o] = (q(i, o) as f32 - zero(g, o) as f32) * scale(g, o);
            }
        }

        // qweight: [in_dim, out_dim/pack]、論理列 o は AWQ_ORDER[o%pack] 番目のニブル。
        let mut qweight = vec![0u32; in_dim * packed_out];
        for i in 0..in_dim {
            for o in 0..out_dim {
                let shift = awq_order[o % pack] * bits;
                qweight[i * packed_out + o / pack] |= (q(i, o) & 0xF) << shift;
            }
        }
        // qzeros: [num_groups, out_dim/pack]、同じ interleave。実値をそのまま格納。
        let mut qzeros = vec![0u32; num_groups * packed_out];
        for g in 0..num_groups {
            for o in 0..out_dim {
                let shift = awq_order[o % pack] * bits;
                qzeros[g * packed_out + o / pack] |= (zero(g, o) & 0xF) << shift;
            }
        }
        // scales: [num_groups, out_dim]。
        let mut scales = vec![0.0f32; num_groups * out_dim];
        for g in 0..num_groups {
            for o in 0..out_dim {
                scales[g * out_dim + o] = scale(g, o);
            }
        }

        let to_bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let qw_b = to_bytes(&qweight);
        let qz_b = to_bytes(&qzeros);
        let sc_b: Vec<u8> = scales.iter().flat_map(|x| x.to_le_bytes()).collect();

        let mut views: HashMap<String, TensorView> = HashMap::new();
        views.insert("h.0.attn.c_attn.qweight".into(), TensorView::new(Dtype::I32, vec![in_dim, packed_out], &qw_b).unwrap());
        views.insert("h.0.attn.c_attn.qzeros".into(), TensorView::new(Dtype::I32, vec![num_groups, packed_out], &qz_b).unwrap());
        views.insert("h.0.attn.c_attn.scales".into(), TensorView::new(Dtype::F32, vec![num_groups, out_dim], &sc_b).unwrap());
        let serialized = safetensors::serialize(&views, None).unwrap();
        let st = safetensors::SafeTensors::deserialize(&serialized).unwrap();

        let qc = QuantizationConfig {
            bits: bits as u32,
            group_size: group_size as i64,
            quant_method: "awq".into(),
            desc_act: false,
            sym_zero_plus_one: true,
        };
        let lin = load_conv1d_awq(&st, "h.0.attn.c_attn", in_dim, out_dim, &qc).unwrap();
        assert_eq!(lin.weight_t.len(), in_dim * out_dim);
        for (idx, (&got, &exp)) in lin.weight_t.iter().zip(&expected).enumerate() {
            assert!((got - exp).abs() < 1e-6, "idx {idx}: got {got}, expected {exp}");
        }

        // load_conv1d_maybe_quant が quant_method="awq" で AWQ 経路を選ぶこと。
        let lin2 = load_conv1d_maybe_quant(&st, "h.0.attn.c_attn", in_dim, out_dim, Some(&qc)).unwrap();
        assert_eq!(lin2.weight_t, lin.weight_t);
    }

    /// **2026-09-03新設**: `quantize_conv1d_awq`(AWQ 量子化器)→ safetensors
    /// 直列化 → `load_conv1d_awq`(逆量子化ロード)のラウンドトリップ。
    /// **決定的だが「実重みに近い」乱数 f32 の Conv1D 重み**を量子化し、
    /// 読み戻した `weight_t` が元の値から AWQ 非対称 INT4 の想定誤差
    /// (グループ幅 ÷ 15 = scale の半分程度)以内であることを確認する。
    /// これで検証上限は「合成テンソルの厳密一致」から「実重み相当での
    /// 量子化誤差評価」へ引き上がる(正直な開示: 実 AutoAWQ が書き出した
    /// ワイヤ形式との互換性そのものは、実出力が無いため引き続き未検証)。
    #[test]
    fn awq_quantize_then_load_round_trips_within_int4_error_bounds() {
        use safetensors::tensor::{Dtype, TensorView};
        use std::collections::HashMap;

        let (in_dim, out_dim, group_size) = (64usize, 24usize, 16usize);
        // ざらついた分布の擬似「実重み」(振幅・符号ともばらつく)。
        let mut w = vec![0.0f32; in_dim * out_dim];
        let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
        for v in w.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s >> 40) as f32 / (1u64 << 24) as f32; // [0,1)
            *v = (u - 0.5) * 0.4; // ~[-0.2, 0.2]
        }

        let (qweight, qzeros, scales) = quantize_conv1d_awq(&w, in_dim, out_dim, group_size);
        let pack = 8usize;
        let num_groups = in_dim / group_size;
        assert_eq!(qweight.len(), in_dim * (out_dim / pack));
        assert_eq!(qzeros.len(), num_groups * (out_dim / pack));
        assert_eq!(scales.len(), num_groups * out_dim);

        let to_bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let qw_b = to_bytes(&qweight);
        let qz_b = to_bytes(&qzeros);
        let sc_b: Vec<u8> = scales.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut views: HashMap<String, TensorView> = HashMap::new();
        views.insert("h.0.mlp.c_fc.qweight".into(), TensorView::new(Dtype::I32, vec![in_dim, out_dim / pack], &qw_b).unwrap());
        views.insert("h.0.mlp.c_fc.qzeros".into(), TensorView::new(Dtype::I32, vec![num_groups, out_dim / pack], &qz_b).unwrap());
        views.insert("h.0.mlp.c_fc.scales".into(), TensorView::new(Dtype::F32, vec![num_groups, out_dim], &sc_b).unwrap());
        let serialized = safetensors::serialize(&views, None).unwrap();
        let st = safetensors::SafeTensors::deserialize(&serialized).unwrap();

        let qc = QuantizationConfig {
            bits: 4,
            group_size: group_size as i64,
            quant_method: "awq".into(),
            desc_act: false,
            sym_zero_plus_one: true,
        };
        let lin = load_conv1d_awq(&st, "h.0.mlp.c_fc", in_dim, out_dim, &qc).unwrap();
        assert_eq!(lin.weight_t.len(), in_dim * out_dim);

        // グループごとの scale を再計算し、誤差 <= scale * 0.75 を確認。
        let mut max_rel = 0.0f32;
        for g in 0..num_groups {
            for o in 0..out_dim {
                let scale = scales[g * out_dim + o].max(1e-12);
                for i in (g * group_size)..((g + 1) * group_size) {
                    let orig = w[i * out_dim + o];
                    let got = lin.weight_t[i * out_dim + o];
                    let err = (orig - got).abs();
                    assert!(
                        err <= scale * 0.75,
                        "g{g} o{o} i{i}: |{orig} - {got}| = {err} > 0.75*scale ({})",
                        scale * 0.75
                    );
                    max_rel = max_rel.max(err / scale);
                }
            }
        }
        // 非対称 INT4 なら誤差は概ね scale/2 以内に収まる。
        assert!(max_rel <= 0.6, "worst-case error {max_rel} of a scale is too large for asymmetric INT4");
    }

    /// AWQ(パック順が異なる)は `load_conv1d_gptq` からは正直なエラーを返すこと
    /// (AWQ 対応は `load_conv1d_awq` / `load_conv1d_maybe_quant` 経由)。
    #[test]
    fn load_conv1d_gptq_rejects_awq_method() {
        let empty: std::collections::HashMap<String, safetensors::tensor::TensorView> = std::collections::HashMap::new();
        let serialized = safetensors::serialize(&empty, None).unwrap();
        let st = safetensors::SafeTensors::deserialize(&serialized).unwrap();
        let qc = QuantizationConfig {
            bits: 4,
            group_size: 128,
            quant_method: "awq".into(),
            desc_act: false,
            sym_zero_plus_one: true,
        };
        let err = match load_conv1d_gptq(&st, "h.0.attn.c_attn", 16, 8, &qc) {
            Ok(_) => panic!("expected AWQ to be rejected"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("awq") || err.contains("AWQ"), "unexpected error: {err}");
    }

    /// 実GPT-2(124M、`openai-community/gpt2`のsafetensors)がこのマシンに
    /// ダウンロード済みの場合のみ実行する検証。**正直な開示**: 完全に流暢な
    /// 文章生成を検証しているのではなく、(a) 実重みが実際にロードできる
    /// こと、(b) ランダム初期化(`load_random`)と実重み(`load`)とで、
    /// 同一プロンプトに対する貪欲デコードの出力トークン列が異なる
    /// (=重みが実際に使われている、配線ミスで常に同じ出力になっていない)
    /// ことを確認するに留める。GPT-2自身のBPEトークナイザ(`GptTokenizer`)
    /// を使う。
    #[test]
    fn real_gpt2_weights_load_and_produce_output_distinct_from_random_init() {
        let dir = gpt2_model_dir();
        if !dir.join("model.safetensors").exists() {
            eprintln!("skipping: real GPT-2 weights not present at {dir:?} (see CLAUDE.md HANDOFF for download instructions)");
            return;
        }

        let model = GptModel::load(&dir).unwrap();
        assert_eq!(model.config().vocab_size, 50257);
        assert_eq!(model.config().hidden_size, 768);
        assert_eq!(model.config().num_layers, 12);
        assert_eq!(model.config().num_heads, 12);

        let tokenizer = GptTokenizer::load(&dir).unwrap();
        let prompt_ids = tokenizer.encode("The quick brown fox").unwrap();
        assert!(!prompt_ids.is_empty());

        let device = device();
        let real_out = model.generate(&device, &prompt_ids, 12).unwrap();
        let real_text = tokenizer.decode(&real_out).unwrap();
        eprintln!("real GPT-2 weights greedy continuation: {real_text:?} (token ids: {real_out:?})");

        // 同じプロンプト・同じトークナイザ語彙空間で、ランダム初期化モデルと
        // 生成結果が異なることを確認する(重みが実際に効いていることの
        // 最低限の裏付け——出力が「流暢」であることまでは主張しない)。
        let random_config = GptConfig {
            vocab_size: model.config().vocab_size,
            hidden_size: model.config().hidden_size,
            num_layers: model.config().num_layers,
            num_heads: model.config().num_heads,
            intermediate_size: model.config().intermediate_size,
            max_seq_len: model.config().max_seq_len,
            layer_norm_eps: model.config().layer_norm_eps,
        };
        let random_model = GptModel::load_random(random_config, 42);
        let random_out = random_model.generate(&device, &prompt_ids, 12).unwrap();
        let random_text = tokenizer.decode(&random_out).unwrap();
        eprintln!("random-init weights greedy continuation: {random_text:?} (token ids: {random_out:?})");

        assert_ne!(real_out, random_out, "real GPT-2 weights should produce different greedy output than random init for the same prompt");
    }

    /// **2026-09-01新設**: 実**F16**配布重み(`microsoft/DialoGPT-small`、
    /// 117M、GPT-2アーキテクチャそのまま、Reddit対話でファイン
    /// チューニング済み、MIT)を`GptModel::load`が読めることの実機E2E。
    /// `aruaru-llm`側でこのモデルはF16のためカタログ追加を見送っていた
    /// (`aruaru-llm/CLAUDE.md` 2026-08-26エントリ)——今回`tensor_f32`が
    /// F16→f32変換に対応したことで解消できるはずなので実重みで裏取りする。
    /// `models/dialogpt-small/`(`.gitignore`対象、`config.json` +
    /// `model.safetensors`〈F16, 335MB〉+ `tokenizer.json`〈gpt2から流用、
    /// vocab_size 50257が一致〉)が置かれている場合のみ実行、`--ignored`。
    #[test]
    #[ignore]
    fn real_f16_dialogpt_small_weights_load_and_generate() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/dialogpt-small");
        if !dir.join("model.safetensors").exists() {
            eprintln!("skipping: DialoGPT-small (F16) not present at {dir:?}");
            return;
        }

        // F16重みが panic せずロードできること(修正前はここで
        // 'tensor ... has unexpected dtype F16 (expected F32)' で失敗していた)。
        let model = GptModel::load(&dir).unwrap();
        assert_eq!(model.config().vocab_size, 50257);
        assert_eq!(model.config().hidden_size, 768);
        assert_eq!(model.config().num_layers, 12);
        assert_eq!(model.config().num_heads, 12);

        let tokenizer = GptTokenizer::load(&dir).unwrap();
        let prompt_ids = tokenizer.encode("Hello, how are you today?").unwrap();
        assert!(!prompt_ids.is_empty());

        let device = device();
        let out = model
            .generate_with_repetition_penalty(&device, &prompt_ids, 20, 1.3)
            .unwrap();
        let text = tokenizer.decode(&out).unwrap();
        eprintln!("DialoGPT-small (F16) greedy+rep-penalty continuation: {text:?}");
        assert_eq!(out.len(), 20);

        // F16重みが実際に効いていることの最低限の裏取り: 同一形状の
        // ランダム初期化と生成結果が異なること。
        let random_config = GptConfig {
            vocab_size: model.config().vocab_size,
            hidden_size: model.config().hidden_size,
            num_layers: model.config().num_layers,
            num_heads: model.config().num_heads,
            intermediate_size: model.config().intermediate_size,
            max_seq_len: model.config().max_seq_len,
            layer_norm_eps: model.config().layer_norm_eps,
        };
        let random_out = GptModel::load_random(random_config, 7)
            .generate_with_repetition_penalty(&device, &prompt_ids, 20, 1.3)
            .unwrap();
        assert_ne!(out, random_out, "F16 DialoGPT weights should produce different output than random init");
    }

    /// **2026-08-17新設**: `generate_speculative`を実重み(ターゲット
    /// `gpt2`124M・ドラフト`distilgpt2`82M、同じGPT-2ファミリー・同じ
    /// GPT-2 BPE語彙)で検証する。型チェック・合成フィクスチャだけで
    /// 完了と報告しない方針の実践——ロスレス性(`generate()`とのビット
    /// 完全一致)・採用率・大まかな所要時間差を実際に計測して記録する。
    #[test]
    fn real_gpt2_speculative_decoding_matches_plain_greedy_and_reports_acceptance() {
        let target_dir = gpt2_model_dir();
        let draft_dir = distilgpt2_model_dir();
        if !target_dir.join("model.safetensors").exists() || !draft_dir.join("model.safetensors").exists() {
            eprintln!(
                "skipping: real gpt2/distilgpt2 weights not present at {target_dir:?} / {draft_dir:?} \
                 (see CLAUDE.md HANDOFF for download instructions)"
            );
            return;
        }

        let target = GptModel::load(&target_dir).unwrap();
        let draft = GptModel::load(&draft_dir).unwrap();
        assert_eq!(target.config().vocab_size, draft.config().vocab_size, "gpt2 and distilgpt2 must share the same GPT-2 BPE vocabulary");

        let tokenizer = GptTokenizer::load(&target_dir).unwrap();
        let prompt_ids = tokenizer.encode("The quick brown fox").unwrap();
        let device = device();
        let max_new_tokens = 16;

        let t0 = std::time::Instant::now();
        let plain = target.generate(&device, &prompt_ids, max_new_tokens).unwrap();
        let plain_elapsed = t0.elapsed();

        let t1 = std::time::Instant::now();
        let (speculative, stats) = target.generate_speculative(&device, &draft, &prompt_ids, max_new_tokens, 4).unwrap();
        let speculative_elapsed = t1.elapsed();

        assert_eq!(speculative, plain, "speculative decoding output must be byte-identical to plain greedy decode on real weights");

        eprintln!(
            "generate_speculative (real gpt2 target + distilgpt2 draft, draft_k=4, max_new_tokens={max_new_tokens}): \
             plain={plain_elapsed:?}, speculative={speculative_elapsed:?}, \
             acceptance={}/{} ({:.1}%)",
            stats.accepted,
            stats.proposed,
            stats.acceptance_rate() * 100.0
        );
    }

    /// **2026-08-10新設**: `aruaru-llm`側ユーザー報告「しつこく繰り返す
    /// バグ」(対話ファインチューニング無しの素のGPT-2貪欲デコードが
    /// "Student: Hello"等の同一文字列を無限ループする)に対する
    /// `generate_with_repetition_penalty`の実効性を実GPT-2 124M重みで
    /// 検証する。open-english側と同じプロンプト構造(会話プロンプト+
    /// "Student: <発話>\nTrainer:")で再現し、ペナルティ無し版が実際に
    /// "Student:"を繰り返すこと、ペナルティ適用版がその繰り返しを避ける
    /// (生成列内の"Student:"相当のトークン列の出現回数が減る)ことを確認。
    #[test]
    fn repetition_penalty_reduces_degenerate_loop_on_real_gpt2_weights() {
        let dir = gpt2_model_dir();
        if !dir.join("model.safetensors").exists() {
            eprintln!("skipping: real GPT-2 weights not present at {dir:?} (see CLAUDE.md HANDOFF for download instructions)");
            return;
        }

        let model = GptModel::load(&dir).unwrap();
        let tokenizer = GptTokenizer::load(&dir).unwrap();
        let prompt = "You are a friendly English conversation trainer at a maid cafe.\nStudent: Hello\nTrainer:";
        let prompt_ids = tokenizer.encode(prompt).unwrap();
        assert!(!prompt_ids.is_empty());

        let device = device();
        let no_penalty = model.generate_with_repetition_penalty(&device, &prompt_ids, 40, 1.0).unwrap();
        let with_penalty = model.generate_with_repetition_penalty(&device, &prompt_ids, 40, 1.3).unwrap();

        let no_penalty_text = tokenizer.decode(&no_penalty).unwrap();
        let with_penalty_text = tokenizer.decode(&with_penalty).unwrap();
        eprintln!("no repetition penalty : {no_penalty_text:?}");
        eprintln!("repetition_penalty=1.3: {with_penalty_text:?}");

        let count_student = |s: &str| s.matches("Student:").count();
        let no_penalty_repeats = count_student(&no_penalty_text);
        let with_penalty_repeats = count_student(&with_penalty_text);

        // ペナルティ無し版は実際に劣化ループへ陥ること(この既知の失敗
        // モードを再現できていること自体の裏取り)を確認したうえで、
        // ペナルティ版がその繰り返し回数を実際に減らすことを検証する。
        assert!(no_penalty_repeats >= 2, "expected the unpenalized baseline to actually exhibit the known repetition loop, got: {no_penalty_text:?}");
        assert!(
            with_penalty_repeats < no_penalty_repeats,
            "repetition_penalty=1.3 should reduce 'Student:' recurrences versus no penalty (no_penalty={no_penalty_repeats}, with_penalty={with_penalty_repeats})"
        );

        // penalty=1.0の場合は`generate`(既存API)と完全に同一の出力になる
        // ことも確認する(後方互換性の実証)。
        let via_generate = model.generate(&device, &prompt_ids, 40).unwrap();
        assert_eq!(via_generate, no_penalty, "generate() must be byte-identical to generate_with_repetition_penalty(..., 1.0)");
    }

    /// **2026-08-08新設**: [`GptModel::enable_mla_kv_compression_calibrated`]
    /// (PCA較正版MLA)の実証テスト。実GPT-2 124M重みで、(a)非圧縮、
    /// (b)乱数射影MLA(`enable_mla_kv_compression`、既知の劣化)、
    /// (c)PCA較正版MLA(`enable_mla_kv_compression_calibrated`)の3経路を
    /// 同一プロンプト・同一`d_c`で比較し、実際に生成された文字列を
    /// `eprintln!`で残す(数値上の改善だけでなく、読み手が実際に文章を
    /// 見て判断できるようにする、タスク指示「fabricate結果しない」への
    /// 対応)。較正プロンプトとは別のheld-outプロンプトでも実行し、
    /// 較正データへの過学習でないかを正直に確認する。
    #[test]
    fn calibrated_pca_mla_kv_compression_on_real_gpt2_weights() {
        let dir = gpt2_model_dir();
        if !dir.join("model.safetensors").exists() {
            eprintln!("skipping calibrated PCA MLA test: real GPT-2 weights not present at {dir:?}");
            return;
        }

        let tokenizer = GptTokenizer::load(&dir).unwrap();
        let device: std::sync::Arc<dyn GpuDevice> = CpuDevice::new(0);

        // head_dim = 768/12 = 64 のうち d_c=16 (75%圧縮)、タスク指示の
        // 数値と一致させる。
        let d_c = 16;

        let calibration_prompts_text = [
            "The weather today is quite pleasant and sunny.",
            "In economics, supply and demand determine prices in a market.",
            "She walked into the kitchen and started making breakfast.",
            "The history of ancient Rome spans over a thousand years.",
            "Computers process information using binary logic circuits.",
            "The mountain trail was steep but offered a beautiful view.",
            "Scientists discovered a new species of frog in the rainforest.",
            "He picked up his guitar and began to play a soft melody.",
        ];
        let calibration_prompts: Vec<Vec<u32>> = calibration_prompts_text.iter().map(|t| tokenizer.encode(t).unwrap()).collect();

        let test_prompt_calibration_style = "The quick brown fox";
        let test_prompt_holdout = "def compute_gradient(weights, learning_rate):";

        for (label, prompt_text) in [("calibration-style prompt", test_prompt_calibration_style), ("held-out prompt", test_prompt_holdout)] {
            let prompt_ids = tokenizer.encode(prompt_text).unwrap();

            // (a) 非圧縮ベースライン
            let baseline_model = GptModel::load(&dir).unwrap();
            let baseline_out = baseline_model.generate(&device, &prompt_ids, 16).unwrap();
            let baseline_text = tokenizer.decode(&baseline_out).unwrap();

            // (b) 乱数射影MLA(既知の劣化)
            let mut random_mla_model = GptModel::load(&dir).unwrap();
            random_mla_model.enable_mla_kv_compression(d_c, 999).unwrap();
            let random_mla_out = random_mla_model.generate(&device, &prompt_ids, 16).unwrap();
            let random_mla_text = tokenizer.decode(&random_mla_out).unwrap();

            // (c) PCA較正版MLA
            let mut pca_mla_model = GptModel::load(&dir).unwrap();
            pca_mla_model.enable_mla_kv_compression_calibrated(d_c, device.as_ref(), &calibration_prompts).unwrap();
            let pca_mla_out = pca_mla_model.generate(&device, &prompt_ids, 16).unwrap();
            let pca_mla_text = tokenizer.decode(&pca_mla_out).unwrap();

            eprintln!("=== {label} ({prompt_text:?}) ===");
            eprintln!("  uncompressed         : {baseline_text:?}");
            eprintln!("  random-projection MLA: {random_mla_text:?}");
            eprintln!("  PCA-calibrated MLA    : {pca_mla_text:?}");

            // 正直な最低限のassert: PCA較正版は乱数射影版と異なる(=実際に
            // 別の基底を使っている)ことのみ機械的に確認する。「PCA版の方が
            // 流暢である」ことは自動テストでは判定できない主観的な質なので、
            // 上記eprintln!の実文字列を人間が読んで判断する設計。
            assert_ne!(
                random_mla_out, pca_mla_out,
                "PCA-calibrated and random-projection MLA should use genuinely different projection bases and thus usually diverge in output"
            );
        }
    }

    /// **2026-08-04新設**: プリフィル/デコード分離(`forward_prefill_all_layers`)
    /// +QKV融合GEMM(`DecoderLayer::qkv`)というディスパッチ削減最適化が、
    /// 「挙動を変えない最適化」であることの回帰テスト。プロンプトを
    /// バッチ処理する`GptModel::generate`(内部で`forward_prefill_all_layers`
    /// を使う)の出力が、1トークンずつ`forward_step`をループする素朴な
    /// リファレンス実装と完全に一致する(ビット完全)ことを確認する。
    #[test]
    fn prefill_batch_generate_matches_token_by_token_forward_step_reference() {
        let config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        let model = GptModel::load_random(config, 2026);
        let device = device();
        let prompt = ByteTokenizer::encode("prefill batching regression check");

        // 最適化されたパス(forward_prefill_all_layers経由)。
        let optimized = model.generate(&device, &prompt, 10).unwrap();

        // リファレンス実装: forward_stepを1トークンずつ呼ぶだけの素朴な
        // ループ(最適化前の`generate`のロジックをそのままここへ複製)。
        let mut caches = model.new_caches();
        let mut pos = 0usize;
        let mut logits = Vec::new();
        for &tok in &prompt {
            logits = model.forward_step(device.as_ref(), tok, pos, &mut caches).unwrap();
            pos += 1;
        }
        let mut reference = Vec::with_capacity(10);
        let mut next = argmax(&logits);
        for _ in 0..10 {
            reference.push(next);
            if pos >= model.config().max_seq_len {
                break;
            }
            logits = model.forward_step(device.as_ref(), next, pos, &mut caches).unwrap();
            pos += 1;
            next = argmax(&logits);
        }

        assert_eq!(optimized, reference, "prefill-batched generate() must match token-by-token forward_step reference exactly (behavior-preserving optimization)");
    }

    /// 上記と同じ趣旨だが、単一トークンのプロンプト(`seq_len=1`)という
    /// 境界ケースでも一致することを確認する(バッチ処理コードパスが
    /// `seq_len=1`のときも正しく`forward_step`ループの特殊ケースとして
    /// 振る舞うことの検証)。
    #[test]
    fn prefill_batch_generate_matches_reference_for_single_token_prompt() {
        let config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        let model = GptModel::load_random(config, 4242);
        let device = device();
        let prompt = ByteTokenizer::encode("x");
        assert_eq!(prompt.len(), 1);

        let optimized = model.generate(&device, &prompt, 6).unwrap();

        let mut caches = model.new_caches();
        let mut pos = 0usize;
        let mut logits = Vec::new();
        for &tok in &prompt {
            logits = model.forward_step(device.as_ref(), tok, pos, &mut caches).unwrap();
            pos += 1;
        }
        let mut reference = Vec::with_capacity(6);
        let mut next = argmax(&logits);
        for _ in 0..6 {
            reference.push(next);
            if pos >= model.config().max_seq_len {
                break;
            }
            logits = model.forward_step(device.as_ref(), next, pos, &mut caches).unwrap();
            pos += 1;
            next = argmax(&logits);
        }

        assert_eq!(optimized, reference);
    }

    /// 2026-08-05配線の実機検証: `GptModel::set_matmul_spirv`経由で
    /// `Linear::forward`が実際に`GemmPath::VulkanGeneric`を使うように
    /// なり、CPU実行(`GemmPath::CpuNaive`)と数値一致する出力を返すことを
    /// 実Vulkanハードウェア上で確認する。実Vulkan環境(このマシンでは
    /// NVIDIA GeForce GT 730)と事前コンパイル済み`matmul.spv`
    /// (`examples/matmul_vulkan_real/shaders/matmul.spv`、
    /// `tools/compile-vulkan-shaders.*`で生成)の両方が必要——どちらか
    /// 欠けている環境(CI等)では誤魔化さずスキップする
    /// (`opencuda-blas`の同種テストと同じ方針)。
    ///
    /// **意図的に`Linear::forward`単体を叩き、`GptModel::generate`は
    /// 呼ばない(正直な開示・スコープの境界)**: 最初はモデル全体の
    /// `generate()`をCPU/Vulkan両方で実行し出力一致を見る設計で書いたが、
    /// 実機で実行したところ`VulkanDevice::launch_kernel`が
    /// `kernel source not supported by this backend: Native`で
    /// **panicすることを実際に確認した**——`scaled_dot_product_attention`
    /// が内部で使う`launch_naive_gemm`はSPIR-Vではなく
    /// `KernelSource::Native`(Rustクロージャ)を要求するため、
    /// `VulkanDevice`(SPIR-Vカーネルしか受理しない実装)へ渡すと
    /// Attention計算そのものが即座に失敗する。これは今回のGEMM配線
    /// 修正とは別の、独立したギャップ(SPIR-V版のattentionカーネルが
    /// 存在しない)であり、本テストのスコープでは解消しない
    /// (`CLAUDE.md`HANDOFFに記録)。そのため本テストは、実際に
    /// Vulkan経路を通る範囲——`Linear::forward`(GEMM)——だけを直接
    /// 検証範囲とし、Attentionを経由する`generate()`は使わない。
    #[test]
    fn set_matmul_spirv_makes_linear_forward_use_vulkan_and_matches_cpu_output() {
        let spirv_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/matmul_vulkan_real/shaders/matmul.spv");
        let spirv = match std::fs::read(&spirv_path) {
            Ok(bytes) => bytes,
            Err(e) => {
                eprintln!(
                    "skipping set_matmul_spirv test: matmul.spv not compiled at {}: {e} \
                     (run tools/compile-vulkan-shaders.* first)",
                    spirv_path.display()
                );
                return;
            }
        };

        let vulkan_device = match opencuda_vulkan::VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skipping set_matmul_spirv test: no real Vulkan device available: {e}");
                return;
            }
        };
        let vulkan_device: std::sync::Arc<dyn GpuDevice> = vulkan_device;
        let cpu_device: std::sync::Arc<dyn GpuDevice> = opencuda_cpu::CpuDevice::new(0);

        let mut rng = SplitMix64::new(42);
        let mut linear = Linear::random(&mut rng, 16, 24);
        let x: Vec<f32> = (0..3 * 16).map(|i| (i % 5) as f32 * 0.1).collect();

        let cpu_out = linear.forward(cpu_device.as_ref(), &x, 3).unwrap();

        linear.spirv_matmul = Some(std::sync::Arc::new(spirv));
        let vulkan_out = linear.forward(vulkan_device.as_ref(), &x, 3).unwrap();

        assert_eq!(cpu_out.len(), vulkan_out.len());
        for (i, (&cv, &vv)) in cpu_out.iter().zip(vulkan_out.iter()).enumerate() {
            assert!((cv - vv).abs() < 1e-3, "idx {i}: cpu={cv}, vulkan={vv}");
        }
    }

    /// 2026-08-05(続き)追加: 上のテストが書かれた時点では
    /// `scaled_dot_product_attention`がVulkanデバイス上で
    /// `KernelSource::Native`を要求し即座にpanicしたため、`generate()`
    /// 全体をVulkanで動かす検証は意図的に外していた
    /// (`opencuda-blas`側に`scaled_dot_product_attention_with_spirv`
    /// を新設し、`DecoderLayer::forward_step`/`forward_prefill`の
    /// 呼び出し箇所を切り替えたことで解消——このテストがその
    /// エンドツーエンド検証)。`GptModel::set_matmul_spirv`を呼んだ
    /// モデルに対して`generate()`を実Vulkanハードウェア(NVIDIA GT 730)
    /// 上で実行し、CPU実行(spirv未設定のモデル)と生成トークン列が
    /// 完全一致することを確認する。
    #[test]
    fn generate_end_to_end_matches_cpu_on_real_vulkan_hardware_after_set_matmul_spirv() {
        let spirv_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/matmul_vulkan_real/shaders/matmul.spv");
        let spirv = match std::fs::read(&spirv_path) {
            Ok(bytes) => bytes,
            Err(e) => {
                eprintln!(
                    "skipping generate_end_to_end test: matmul.spv not compiled at {}: {e} \
                     (run tools/compile-vulkan-shaders.* first)",
                    spirv_path.display()
                );
                return;
            }
        };

        let vulkan_device = match opencuda_vulkan::VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skipping generate_end_to_end test: no real Vulkan device available: {e}");
                return;
            }
        };
        let vulkan_device: std::sync::Arc<dyn GpuDevice> = vulkan_device;
        let cpu_device: std::sync::Arc<dyn GpuDevice> = opencuda_cpu::CpuDevice::new(0);

        let config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        let prompt = ByteTokenizer::encode("hi");

        let cpu_model = GptModel::load_random(config.clone(), 42);
        let cpu_out = cpu_model.generate(&cpu_device, &prompt, 6).unwrap();

        let mut vulkan_model = GptModel::load_random(config, 42);
        vulkan_model.set_matmul_spirv(spirv);
        // 本題: これまで`VulkanDevice::launch_kernel`が
        // `kernel source not supported by this backend: Native`で
        // panicしていた経路。scaled_dot_product_attention_with_spirvへの
        // 切り替えにより、ここでpanicせず最後まで完走することを確認する。
        let vulkan_out = vulkan_model.generate(&vulkan_device, &prompt, 6).unwrap();

        assert_eq!(cpu_out, vulkan_out, "CPU and Vulkan generation should produce byte-identical token sequences for the same seed/prompt");
    }

    /// **2026-08-23新設**: `set_matmul_dxil_offload`(密GEMMのD3D12
    /// Computeオフロード)を配線したモデルの`generate()`が、実D3D12
    /// ハードウェア上で最後まで完走し、純CPU実行と生成トークン列が
    /// 完全一致することを確認する(上のVulkan版に対応するDirectX版)。
    ///
    /// D3D12デバイスを作れない環境(非Windows・ドライバ無し)では
    /// 失敗ではなくスキップする(既存のVulkan実機テストと同じ方針)。
    #[test]
    #[cfg(windows)]
    fn generate_end_to_end_matches_cpu_on_real_d3d12_after_set_matmul_dxil_offload() {
        const MATMUL_DXIL: &[u8] = include_bytes!("../../opencuda-directx/shaders/matmul.dxil");

        let dx_device = match opencuda_directx::real::DirectXDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skipping generate_end_to_end (dxil) test: no real D3D12 device available: {e}");
                return;
            }
        };
        let dx_device: std::sync::Arc<dyn GpuDevice> = dx_device;
        let cpu_device: std::sync::Arc<dyn GpuDevice> = opencuda_cpu::CpuDevice::new(0);

        let config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        let prompt = ByteTokenizer::encode("hi");

        let cpu_model = GptModel::load_random(config.clone(), 42);
        let cpu_out = cpu_model.generate(&cpu_device, &prompt, 6).unwrap();

        let mut dx_model = GptModel::load_random(config, 42);
        dx_model.set_matmul_dxil_offload(dx_device, MATMUL_DXIL.to_vec()).expect("wire dxil offload");
        // 密GEMMだけがD3D12へ行き、Attention/LayerNorm/GELUはCPUデバイス
        // 上で走るハイブリッド構成。`generate`へ渡すのはCPUデバイス。
        let dx_out = dx_model.generate(&cpu_device, &prompt, 6).unwrap();

        assert_eq!(
            cpu_out, dx_out,
            "CPU-only and DXIL-offloaded generation should produce identical token sequences for the same seed/prompt"
        );
    }

    /// **2026-08-06新設**: `set_matmul_spirv`に加えて`set_softmax_spirv`も
    /// 呼んだ場合(「GPU GEMM + GPU softmax」経路)でも、`generate()`が
    /// 実Vulkanハードウェア上で最後まで完走し、CPU実行と生成トークン列が
    /// 完全一致することを確認する(直上テストの「GPU GEMM + CPU softmax」
    /// 版に対応するGPU常駐softmax版)。
    #[test]
    fn generate_end_to_end_matches_cpu_on_real_vulkan_hardware_after_set_matmul_and_softmax_spirv() {
        let matmul_spirv_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/matmul_vulkan_real/shaders/matmul.spv");
        let matmul_spirv = match std::fs::read(&matmul_spirv_path) {
            Ok(bytes) => bytes,
            Err(e) => {
                eprintln!(
                    "skipping generate_end_to_end (matmul+softmax) test: matmul.spv not compiled at {}: {e} \
                     (run tools/compile-vulkan-shaders.* first)",
                    matmul_spirv_path.display()
                );
                return;
            }
        };
        let softmax_spirv_path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/softmax_vulkan_real/shaders/softmax.spv");
        let softmax_spirv = match std::fs::read(&softmax_spirv_path) {
            Ok(bytes) => bytes,
            Err(e) => {
                eprintln!(
                    "skipping generate_end_to_end (matmul+softmax) test: softmax.spv not compiled at {}: {e} \
                     (run tools/compile-vulkan-shaders.* first)",
                    softmax_spirv_path.display()
                );
                return;
            }
        };

        let vulkan_device = match opencuda_vulkan::VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skipping generate_end_to_end (matmul+softmax) test: no real Vulkan device available: {e}");
                return;
            }
        };
        let vulkan_device: std::sync::Arc<dyn GpuDevice> = vulkan_device;
        let cpu_device: std::sync::Arc<dyn GpuDevice> = opencuda_cpu::CpuDevice::new(0);

        let config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        let prompt = ByteTokenizer::encode("hi");

        let cpu_model = GptModel::load_random(config.clone(), 42);
        let cpu_out = cpu_model.generate(&cpu_device, &prompt, 6).unwrap();

        let mut vulkan_model = GptModel::load_random(config, 42);
        vulkan_model.set_matmul_spirv(matmul_spirv);
        vulkan_model.set_softmax_spirv(softmax_spirv);
        let vulkan_out = vulkan_model.generate(&vulkan_device, &prompt, 6).unwrap();

        assert_eq!(
            cpu_out, vulkan_out,
            "CPU and Vulkan(GPU GEMM + GPU softmax) generation should produce byte-identical token sequences for the same seed/prompt"
        );
    }

    /// **2026-08-07新設**: `set_flash_attention_spirv`(本HANDOFF増分、
    /// open-cuda側2026-08-07 HANDOFF「次にすべきこと(1)」——素朴な
    /// `scaled_dot_product_attention_with_spirv_and_softmax`から
    /// `flash_attention_with_spirv`〈1ディスパッチで完結するfused
    /// カーネル〉への切り替え——への対応)を配線した場合でも、`generate()`
    /// が実Vulkanハードウェア上で最後まで完走し、CPU実行と生成トークン列が
    /// 完全一致することを確認する。上記2テスト(GEMM+CPU softmax /
    /// GEMM+GPU softmax)と並ぶ第3の経路。
    #[test]
    fn generate_end_to_end_matches_cpu_on_real_vulkan_hardware_after_set_matmul_and_flash_attention_spirv() {
        let matmul_spirv_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/matmul_vulkan_real/shaders/matmul.spv");
        let matmul_spirv = match std::fs::read(&matmul_spirv_path) {
            Ok(bytes) => bytes,
            Err(e) => {
                eprintln!(
                    "skipping generate_end_to_end (matmul+flash_attention) test: matmul.spv not compiled at {}: {e} \
                     (run tools/compile-vulkan-shaders.* first)",
                    matmul_spirv_path.display()
                );
                return;
            }
        };
        let flash_spirv_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/flash_attention_vulkan_real/shaders/flash_attention.spv");
        let flash_spirv = match std::fs::read(&flash_spirv_path) {
            Ok(bytes) => bytes,
            Err(e) => {
                eprintln!(
                    "skipping generate_end_to_end (matmul+flash_attention) test: flash_attention.spv not compiled at {}: {e} \
                     (run tools/compile-vulkan-shaders.* first)",
                    flash_spirv_path.display()
                );
                return;
            }
        };

        let vulkan_device = match opencuda_vulkan::VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skipping generate_end_to_end (matmul+flash_attention) test: no real Vulkan device available: {e}");
                return;
            }
        };
        let vulkan_device: std::sync::Arc<dyn GpuDevice> = vulkan_device;
        let cpu_device: std::sync::Arc<dyn GpuDevice> = opencuda_cpu::CpuDevice::new(0);

        let config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        let prompt = ByteTokenizer::encode("hi");

        let cpu_model = GptModel::load_random(config.clone(), 42);
        let cpu_out = cpu_model.generate(&cpu_device, &prompt, 6).unwrap();

        let mut vulkan_model = GptModel::load_random(config, 42);
        vulkan_model.set_matmul_spirv(matmul_spirv);
        // block_size=4: GptConfig::tiny()のhead_dim=32/4=8、キャッシュ長も
        // 今回のプロンプト長(2〜8トークン程度)で256を大きく下回るため、
        // シェーダのMAX_DIM=256制約には掛からない。
        vulkan_model.set_flash_attention_spirv(flash_spirv, 4);
        let vulkan_out = vulkan_model.generate(&vulkan_device, &prompt, 6).unwrap();

        assert_eq!(
            cpu_out, vulkan_out,
            "CPU and Vulkan(GPU GEMM + fused flash attention) generation should produce byte-identical token sequences for the same seed/prompt"
        );
    }

    /// **2026-08-07新設**: `enable_mla_kv_compression`で配線したKVキャッシュ
    /// 圧縮経路が、実Vulkanハードウェア(NVIDIA GT 730)上でも
    /// `mla_compress_kv`/`mla_decompress_kv`のVulkan経路(`spirv`引数付き)を
    /// 通してエラー無く最後まで完走することを確認する。`set_matmul_spirv`
    /// (GEMM)経由でMLAの圧縮・復元用GEMMにも同じ`matmul.spv`が渡るため、
    /// これが実Vulkanデバイス上でのMLA配線の実機検証にあたる(前回HANDOFF
    /// 「次にすべきこと(1)」の最終検証)。CPU版とのトークン列一致は
    /// 主張しない(射影行列が乱数のため、CPU/Vulkanどちらの経路でも
    /// 情報の一部が失われる非可逆変換であり、両者が一致する保証は無い
    /// ——実際に確認したいのは「実機で最後まで動くこと」)。
    #[test]
    fn mla_kv_compression_completes_on_real_vulkan_hardware() {
        let spirv_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/matmul_vulkan_real/shaders/matmul.spv");
        let spirv = match std::fs::read(&spirv_path) {
            Ok(bytes) => bytes,
            Err(e) => {
                eprintln!("skipping mla_kv_compression_completes_on_real_vulkan_hardware: matmul.spv not compiled at {}: {e}", spirv_path.display());
                return;
            }
        };

        let vulkan_device = match opencuda_vulkan::VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skipping mla_kv_compression_completes_on_real_vulkan_hardware: no real Vulkan device available: {e}");
                return;
            }
        };
        let vulkan_device: std::sync::Arc<dyn GpuDevice> = vulkan_device;

        let config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE); // hidden=32, num_heads=4 => head_dim=8
        let mut model = GptModel::load_random(config, 7);
        model.set_matmul_spirv(spirv);
        model.enable_mla_kv_compression(2, 42).unwrap(); // 75%削減

        let prompt = ByteTokenizer::encode("mla on real vulkan hardware");
        let generated = model.generate(&vulkan_device, &prompt, 6).unwrap();
        assert_eq!(generated.len(), 6, "generate() should complete end-to-end through the compressed KV cache path on real Vulkan hardware");
    }

    /// **2026-09-01新設**: `analyze_layer_redundancy`+`prune_redundant_layers`
    /// の基本動作。ランダム初期化の小型モデル(層数を6に増やしたもの、
    /// `tiny`の2層では冗長性の差が観測しにくいため)で、(a) BIレポートが
    /// 全層ぶん返ること、(b) 閾値を非常に高く(実質全層が対象になる値)
    /// 設定した場合でも「最低1層は残す」安全策が働くこと、を検証する。
    #[test]
    fn analyze_and_prune_redundant_layers_respects_min_one_layer_safety_cap() {
        let mut config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        config.num_layers = 6;
        let mut model = GptModel::load_random(config, 11);
        let device = device();
        let prompts = vec![ByteTokenizer::encode("the weather today is sunny and warm"), ByteTokenizer::encode("stock markets rose sharply this quarter"), ByteTokenizer::encode("she walked slowly through the old library")];

        let redundancy = model.analyze_layer_redundancy(&device, &prompts).unwrap();
        assert_eq!(redundancy.len(), 6);
        for r in &redundancy {
            assert!(r.sample_count > 0, "layer {} should have collected at least one similarity sample", r.layer_index);
            assert!(r.block_influence.is_finite());
        }

        // 閾値を極端に高く設定 = 全層が「冗長」と判定される病的なケース。
        // それでも最低1層は残るはず(安全策)。
        let report = model.prune_redundant_layers(&redundancy, 999.0).unwrap();
        assert_eq!(report.original_layer_count, 6);
        assert_eq!(report.pruned_layer_count, 1, "even a pathological all-redundant case must keep at least one layer");
        assert_eq!(report.removed_layer_indices.len(), 5);
        assert_eq!(model.layer_count(), 1);
        assert_eq!(model.config().num_layers, 1, "config.num_layers must stay in sync with the actual layer count (cache allocation depends on it)");

        // 折りたたみ後もgenerate()が最後まで動作すること(KVキャッシュの
        // 割り当て数と層数がずれていれば、ここでpanicか不整合が起きる)。
        let prompt = ByteTokenizer::encode("after pruning");
        let generated = model.generate(&device, &prompt, 4).unwrap();
        assert_eq!(generated.len(), 4);
    }

    /// 閾値を非常に低く(実質どの層も下回らない値)設定した場合は、
    /// 何も除去されずレイヤー数が不変であること(誤って全部消してしまう
    /// バグが無いことの確認)。
    #[test]
    fn prune_redundant_layers_removes_nothing_below_a_permissive_threshold() {
        let mut config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        config.num_layers = 4;
        let mut model = GptModel::load_random(config, 3);
        let device = device();
        let prompts = vec![ByteTokenizer::encode("a short sample sentence")];
        let redundancy = model.analyze_layer_redundancy(&device, &prompts).unwrap();

        let report = model.prune_redundant_layers(&redundancy, -1.0).unwrap();
        assert_eq!(report.pruned_layer_count, 4);
        assert!(report.removed_layer_indices.is_empty());
        assert_eq!(model.layer_count(), 4);
    }

    /// `redundancy`の件数がモデルの現在の層数と食い違う場合は、黙って
    /// 誤ったインデックスを削除せず正直にエラーを返すこと。
    #[test]
    fn prune_redundant_layers_rejects_mismatched_redundancy_length() {
        let config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE); // 2 layers
        let mut model = GptModel::load_random(config, 5);
        let bogus_redundancy = vec![LayerRedundancyReport { layer_index: 0, block_influence: 0.0, sample_count: 1 }];
        let err = model.prune_redundant_layers(&bogus_redundancy, 0.5).unwrap_err();
        assert!(err.to_string().contains("must match current layer_count"));
    }

    /// **2026-09-01新設**: `find_best_layer_block_to_remove`が返す候補は
    /// 常に妥当な範囲(`start+len <= layer_count()`)であり、
    /// `remove_layer_block`で実際に指定した本数ぶんだけ層数が減ること。
    #[test]
    fn find_best_layer_block_to_remove_returns_a_valid_contiguous_range() {
        let mut config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        config.num_layers = 8;
        let mut model = GptModel::load_random(config, 21);
        let device = device();
        let prompts = vec![ByteTokenizer::encode("the weather today is sunny and warm"), ByteTokenizer::encode("stock markets rose sharply this quarter"), ByteTokenizer::encode("she walked slowly through the old library")];

        let candidate = model.find_best_layer_block_to_remove(&device, &prompts, 3).unwrap();
        assert_eq!(candidate.len, 3);
        assert!(candidate.start + candidate.len <= 8);
        assert!(candidate.sample_count > 0);
        assert!(candidate.block_similarity.is_finite());

        let report = model.remove_layer_block(&candidate).unwrap();
        assert_eq!(report.original_layer_count, 8);
        assert_eq!(report.pruned_layer_count, 5);
        assert_eq!(report.removed_layer_indices.len(), 3);
        assert_eq!(model.layer_count(), 5);
        assert_eq!(model.config().num_layers, 5);

        // 折りたたみ後もgenerate()が最後まで動作すること。
        let prompt = ByteTokenizer::encode("after block removal");
        let generated = model.generate(&device, &prompt, 4).unwrap();
        assert_eq!(generated.len(), 4);
    }

    /// 0本・全層本数以上の除去要求は正直にエラーで拒否されること
    /// (「全部消す」を許すと壊れたモデルが残ってしまうため)。
    #[test]
    fn find_best_layer_block_to_remove_rejects_out_of_range_counts() {
        let mut config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        config.num_layers = 4;
        let model = GptModel::load_random(config, 9);
        let device = device();
        let prompts = vec![ByteTokenizer::encode("a short sample sentence")];

        assert!(model.find_best_layer_block_to_remove(&device, &prompts, 0).is_err());
        assert!(model.find_best_layer_block_to_remove(&device, &prompts, 4).is_err()); // == layer_count(), must keep >=1
        assert!(model.find_best_layer_block_to_remove(&device, &prompts, 5).is_err()); // > layer_count()
    }

    /// **2026-09-01新設**: `fold_block_with_linear_adapter`の基本動作
    /// (ランダム初期化の小型モデルで、実重み不要のまま検証)。
    /// N層のブロックが**1層のアダプタへ置換**されること(=層数は
    /// `N-1`だけ減る、`remove_layer_block`の「N層丸ごと削除」とは
    /// 減り方が異なる)、折りたたみ後もgenerate()が動作することを確認。
    #[test]
    fn fold_block_with_linear_adapter_replaces_a_block_with_a_single_layer() {
        let mut config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE); // hidden_size=32
        config.num_layers = 8;
        let mut model = GptModel::load_random(config, 33);
        let device = device();
        let prompts: Vec<Vec<u32>> = ["the weather today is sunny and warm outside", "stock markets rose sharply again this quarter", "she walked slowly through the old quiet library", "computers process information using binary logic"].iter().map(|s| ByteTokenizer::encode(s)).collect();

        let candidate = model.find_best_layer_block_to_remove(&device, &prompts, 3).unwrap();
        let report = model.fold_block_with_linear_adapter(&device, &prompts, &candidate, None).unwrap();

        assert_eq!(report.original_layer_count, 8);
        assert_eq!(report.layer_count_after, 6, "an N=3 block should become 1 adapter layer, so layer count drops by N-1=2, not by N=3");
        assert_eq!(model.layer_count(), 6);
        assert_eq!(model.config().num_layers, 6, "config.num_layers must stay in sync with the actual layer count");
        assert!(report.fit_sample_rows > 0);

        let prompt = ByteTokenizer::encode("after linear adapter folding");
        let generated = model.generate(&device, &prompt, 4).unwrap();
        assert_eq!(generated.len(), 4);
    }

    /// **2026-09-01新設**: `ridge_lambda`を明示的に上書きできること、
    /// 結果の`ridge_lambda_used`に実際に使われた値が反映されること、
    /// 既定値(`None`)を渡した場合と異なる値になることを確認する。
    #[test]
    fn fold_block_with_linear_adapter_honors_explicit_ridge_lambda() {
        let mut config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        config.num_layers = 8;
        let mut model_default = GptModel::load_random(config.clone(), 33);
        let mut model_custom = GptModel::load_random(config, 33);
        let device = device();
        let prompts: Vec<Vec<u32>> = ["the weather today is sunny and warm outside", "stock markets rose sharply again this quarter"].iter().map(|s| ByteTokenizer::encode(s)).collect();

        let candidate_default = model_default.find_best_layer_block_to_remove(&device, &prompts, 3).unwrap();
        let report_default = model_default.fold_block_with_linear_adapter(&device, &prompts, &candidate_default, None).unwrap();
        assert_eq!(report_default.ridge_lambda_used, 1e-2, "None must fall back to the documented default 1e-2");

        let candidate_custom = model_custom.find_best_layer_block_to_remove(&device, &prompts, 3).unwrap();
        let report_custom = model_custom.fold_block_with_linear_adapter(&device, &prompts, &candidate_custom, Some(5.0)).unwrap();
        assert_eq!(report_custom.ridge_lambda_used, 5.0, "an explicit Some(value) must be used as-is and reported back");
    }

    /// **2026-09-01新設**: `linear_adapter`層のAttentionスキップ軽量パス
    /// (`skip_attention = true`)が、Attentionを実際に計算してゼロ出力を
    /// 捨てる旧経路と**ビット単位で完全一致**すること。無駄な演算を
    /// 省くだけの最適化であって、生成結果を1トークンも変えないことを
    /// 保証する(挙動を変えない最適化の実証)。
    #[test]
    fn linear_adapter_attention_skip_is_bitwise_identical_to_computing_zeroed_attention() {
        let mut config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        config.num_layers = 8;
        let device = device();
        let prompts: Vec<Vec<u32>> = ["the weather today is sunny and warm outside", "stock markets rose sharply again this quarter", "she walked slowly through the old quiet library"]
            .iter()
            .map(|s| ByteTokenizer::encode(s))
            .collect();

        // スキップ経路(既定)
        let mut model_skip = GptModel::load_random(config.clone(), 33);
        let candidate = model_skip.find_best_layer_block_to_remove(&device, &prompts, 3).unwrap();
        let report = model_skip.fold_block_with_linear_adapter(&device, &prompts, &candidate, None).unwrap();
        assert!(report.attention_compute_skipped, "the adapter layer must report that attention compute is skipped");

        // 同一の折りたたみを行った上で、アダプタ層の`skip_attention`を
        // 明示的に`false`へ戻す(=Attentionを実際に計算しゼロ出力を捨てる
        // 旧経路)。
        let mut model_compute = GptModel::load_random(config, 33);
        let candidate2 = model_compute.find_best_layer_block_to_remove(&device, &prompts, 3).unwrap();
        model_compute.fold_block_with_linear_adapter(&device, &prompts, &candidate2, None).unwrap();
        model_compute.layers[candidate2.start].skip_attention = false;

        let prompt = ByteTokenizer::encode("verifying the attention skip fast path");
        let out_skip = model_skip.generate(&device, &prompt, 12).unwrap();
        let out_compute = model_compute.generate(&device, &prompt, 12).unwrap();
        assert_eq!(out_skip, out_compute, "attention-skip fast path must produce byte-identical output to computing zeroed attention");
    }

    /// **2026-09-01新設**: 非正の値・NaN・infの`ridge_lambda`は、数値的に
    /// 不安定な解や特異行列エラーを招く前に、正直な`ensure!`エラーで
    /// 即座に拒否されること(サイレントに変な解を返さない)。
    #[test]
    fn fold_block_with_linear_adapter_rejects_invalid_ridge_lambda() {
        let mut config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        config.num_layers = 4;
        let device = device();
        let prompts: Vec<Vec<u32>> = vec![ByteTokenizer::encode("a short calibration sentence")];

        for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut model = GptModel::load_random(config.clone(), 55);
            let candidate = model.find_best_layer_block_to_remove(&device, &prompts, 2).unwrap();
            let err = model.fold_block_with_linear_adapter(&device, &prompts, &candidate, Some(bad)).unwrap_err();
            assert!(err.to_string().contains("ridge_lambda must be a finite positive number"), "unexpected error for ridge_lambda={bad}: {err}");
        }
    }

    /// `candidate`が現在の層数を超える範囲を指す場合は、黙って壊れた
    /// スプライスを行わず正直にエラーを返すこと。
    #[test]
    fn fold_block_with_linear_adapter_rejects_out_of_range_candidate() {
        let mut config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        config.num_layers = 2;
        let mut model = GptModel::load_random(config, 44);
        let device = device();
        let prompts = vec![ByteTokenizer::encode("a short sample sentence")];
        let bogus = BlockRemovalCandidate { start: 1, len: 5, block_similarity: 0.9, sample_count: 1 };
        let err = model.fold_block_with_linear_adapter(&device, &prompts, &bogus, None).unwrap_err();
        assert!(err.to_string().contains("exceeds current layer_count"));
    }

    /// **本命の実測検証**: 実GPT-2 124M重みで、旧方式(独立閾値で6層中5層を
    /// 一度に削除、CLAUDE.mdに記録した実測では明確な破綻を招いた)と
    /// 新方式(連続ブロック探索で同じ5層削除を行うが、最良のブロックを
    /// 選ぶ)を比較する。新方式は必ずしも劣化を完全に防ぐわけではない
    /// (5/6層を消すという極端な設定である以上、大きな劣化は避けられない)
    /// が、少なくとも「妥当な1つのブロックを選んだ結果」であることを
    /// 示す——`--ignored`指定時のみ実行(実重みが必要なため)。
    #[test]
    #[ignore]
    fn manual_compare_independent_threshold_vs_block_search_on_real_gpt2_weights() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/gpt2");
        if !dir.join("model.safetensors").exists() {
            eprintln!("skipping: no real GPT-2 weights");
            return;
        }
        let tokenizer = GptTokenizer::load(&dir).unwrap();
        let device: std::sync::Arc<dyn GpuDevice> = opencuda_cpu::CpuDevice::new(0);
        let prompts: Vec<Vec<u32>> = ["The weather today is quite pleasant and sunny.", "In economics, supply and demand determine prices in a market.", "She walked into the kitchen and started making breakfast."]
            .iter()
            .map(|s| tokenizer.encode(s).unwrap())
            .collect();
        let sample_prompt = tokenizer.encode("The weather today is quite pleasant and sunny.").unwrap();

        // 繰り返しペナルティ無しの素の貪欲デコードは、distilgpt2では
        // 折りたたみ無しでも新行の反復のような劣化に陥りやすい
        // (aruaru-llm側`default_repetition_penalty()`が既定`1.3`を
        // 使っているのと同じ理由)。素の`generate()`ではなく
        // `generate_with_repetition_penalty(..., 1.3)`を使い、
        // 実運用に近い条件で比較する。
        const REPETITION_PENALTY: f32 = 1.3;
        let uncompressed = GptModel::load(&dir).unwrap();
        let baseline_output = uncompressed.generate_with_repetition_penalty(&device, &sample_prompt, 20, REPETITION_PENALTY).unwrap();
        eprintln!("baseline (6 layers, no removal): {:?}", tokenizer.decode(&baseline_output).unwrap());

        // 予算(削除する層数)を1・2・5と変えて、それぞれブロック探索の
        // 結果を実測する。5(=6層中5層)は前回の独立閾値方式で明確な破綻を
        // 招いた極端なケース、1・2はより現実的な軽度の削減。
        for &n_remove in &[1usize, 2, 5] {
            let mut model = GptModel::load(&dir).unwrap();
            let candidate = model.find_best_layer_block_to_remove(&device, &prompts, n_remove).unwrap();
            model.remove_layer_block(&candidate).unwrap();
            let output = model.generate(&device, &sample_prompt, 20).unwrap();
            let text = tokenizer.decode(&output).unwrap();
            eprintln!(
                "remove {n_remove} layer(s): candidate=(start={}, len={}, block_similarity={:.4}) -> output={text:?}",
                candidate.start, candidate.len, candidate.block_similarity
            );
        }
    }

    /// **本命の実測検証(2026-09-01追加)**: 極端な予算(6層中5層除去)で、
    /// 「跡形もなく削除」(`remove_layer_block`)と「線形アダプタで置換」
    /// (`fold_block_with_linear_adapter`)を実GPT-2重みで直接比較する。
    /// `--ignored`指定時のみ実行(実重みが必要なため)。
    #[test]
    #[ignore]
    fn manual_compare_plain_removal_vs_linear_adapter_at_extreme_budget_on_real_gpt2_weights() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/distilgpt2");
        if !dir.join("model.safetensors").exists() {
            eprintln!("skipping: no real GPT-2 weights");
            return;
        }
        let tokenizer = GptTokenizer::load(&dir).unwrap();
        let device: std::sync::Arc<dyn GpuDevice> = opencuda_cpu::CpuDevice::new(0);
        // 較正データを前回(3文)より増やす——線形アダプタのフィットは
        // hidden_size(distilgpt2で768)本の未知数を持つため、サンプル行数
        // (文数×トークン長)が多いほどリッジ回帰の推定が安定する。
        let calibration_texts = [
            "The weather today is quite pleasant and sunny.",
            "In economics, supply and demand determine prices in a market.",
            "She walked into the kitchen and started making breakfast.",
            "The history of ancient Rome spans over a thousand years.",
            "Computers process information using binary logic circuits.",
            "The mountain trail was steep but offered a beautiful view.",
            "Scientists discovered a new species of frog in the rainforest.",
            "He picked up his guitar and began to play a soft melody.",
        ];
        let prompts: Vec<Vec<u32>> = calibration_texts.iter().map(|s| tokenizer.encode(s).unwrap()).collect();
        let sample_prompt = tokenizer.encode("The weather today is quite pleasant and sunny.").unwrap();

        // 繰り返しペナルティ無しの素の貪欲デコードは、distilgpt2では
        // 折りたたみ無しでも新行の反復のような劣化に陥りやすい
        // (aruaru-llm側`default_repetition_penalty()`が既定`1.3`を
        // 使っているのと同じ理由)。素の`generate()`ではなく
        // `generate_with_repetition_penalty(..., 1.3)`を使い、
        // 実運用に近い条件で比較する。
        const REPETITION_PENALTY: f32 = 1.3;
        let uncompressed = GptModel::load(&dir).unwrap();
        let baseline_output = uncompressed.generate_with_repetition_penalty(&device, &sample_prompt, 20, REPETITION_PENALTY).unwrap();
        eprintln!("baseline (6 layers, no removal): {:?}", tokenizer.decode(&baseline_output).unwrap());

        for &n_remove in &[2usize, 5] {
            let candidate = {
                let m = GptModel::load(&dir).unwrap();
                m.find_best_layer_block_to_remove(&device, &prompts, n_remove).unwrap()
            };
            eprintln!("--- n_remove={n_remove}: candidate=(start={}, len={}, block_similarity={:.4}) ---", candidate.start, candidate.len, candidate.block_similarity);

            let mut removed_model = GptModel::load(&dir).unwrap();
            removed_model.remove_layer_block(&candidate).unwrap();
            let removed_output = removed_model.generate_with_repetition_penalty(&device, &sample_prompt, 20, REPETITION_PENALTY).unwrap();
            eprintln!("  plain removal ({} layers left): {:?}", removed_model.layer_count(), tokenizer.decode(&removed_output).unwrap());

            let mut adapter_model = GptModel::load(&dir).unwrap();
            let report = adapter_model.fold_block_with_linear_adapter(&device, &prompts, &candidate, None).unwrap();
            let adapter_output = adapter_model.generate_with_repetition_penalty(&device, &sample_prompt, 20, REPETITION_PENALTY).unwrap();
            eprintln!("  linear adapter ({} layers left, fit_sample_rows={}): {:?}", report.layer_count_after, report.fit_sample_rows, tokenizer.decode(&adapter_output).unwrap());
        }
    }
}

#[cfg(test)]
mod bench_manual {
    use super::*;
    use opencuda_cpu::CpuDevice;
    use std::sync::Arc;
    use std::time::Instant;

    /// **2026-09-01新設(Model Folding 3手法のGPU実行経路実測)**: ユーザー
    /// 指示「Model Folding(層冗長性検出+除去+線形アダプタ)をVulkan/
    /// DirectXの実GPU実行経路で計測せよ、現状CPU実行のみで実測されている」
    /// への対応。既存の`generate()`用GPU配線パターン(`set_matmul_spirv`/
    /// `set_matmul_dxil_offload`)をそのまま`analyze_layer_redundancy`/
    /// `find_best_layer_block_to_remove`/`fold_block_with_linear_adapter`
    /// (いずれも内部で`forward_prefill`を呼ぶだけで、この3手法専用の
    /// 新規GPUコードは書いていない——`device: &Arc<dyn GpuDevice>`引数を
    /// そのまま素通しする既存設計のおかげでそのまま流用できる)へ適用し、
    /// CPU/Vulkan/DirectXの3経路で実際に所要時間を計測する。
    ///
    /// **正直な開示(実行環境依存、誇張しないこと)**: 実Vulkan/DirectX
    /// デバイスが構築できない環境(GPU非搭載・ドライバ無し・
    /// `matmul.spv`/`matmul.dxil`未コンパイル)では、該当経路をスキップ
    /// して`eprintln!`で明示する(既存の`generate_end_to_end_matches_cpu_
    /// on_real_*`系テストと同じ設計方針)。過去のHANDOFF(2026-08-04〜
    /// 2026-08-23)で繰り返し実測されている通り、GT 730のような非力な
    /// discrete GPUではVulkan/DirectXディスパッチの固定オーバーヘッドが
    /// CPU実行より支配的になり**遅くなる**ことが多い——本テストは
    /// 「動くこと」の実証と「実測値の記録」が目的であり、GPU経路が
    /// 必ず速くなることを主張しない。`--ignored`指定時のみ実行
    /// (実重み・実GPUが必要なため)。
    #[test]
    #[ignore]
    fn manual_bench_fold_layers_cpu_vs_vulkan_vs_directx_on_real_gpt2_weights() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/gpt2");
        if !dir.join("model.safetensors").exists() {
            eprintln!("skipping: no real GPT-2 weights");
            return;
        }
        let tokenizer = GptTokenizer::load(&dir).unwrap();
        let prompts: Vec<Vec<u32>> = [
            "The weather today is quite pleasant and sunny.",
            "In economics, supply and demand determine prices in a market.",
            "She walked into the kitchen and started making breakfast.",
            "Computers process information using binary logic circuits.",
        ]
        .iter()
        .map(|s| tokenizer.encode(s).unwrap())
        .collect();

        let cpu_device: Arc<dyn GpuDevice> = CpuDevice::new(0);

        // --- CPU経路(既存の実測基準、常に実行) ---
        {
            let model = GptModel::load(&dir).unwrap();
            let t0 = Instant::now();
            let redundancy = model.analyze_layer_redundancy(&cpu_device, &prompts).unwrap();
            let t_analyze = t0.elapsed();
            let t1 = Instant::now();
            let candidate = model.find_best_layer_block_to_remove(&cpu_device, &prompts, 2).unwrap();
            let t_block_search = t1.elapsed();
            let mut adapter_model = GptModel::load(&dir).unwrap();
            let t2 = Instant::now();
            let _report = adapter_model.fold_block_with_linear_adapter(&cpu_device, &prompts, &candidate, None).unwrap();
            let t_linear_adapter = t2.elapsed();
            eprintln!(
                "[CPU]      analyze_layer_redundancy={t_analyze:?} (layers={}), find_best_layer_block_to_remove={t_block_search:?} (block_similarity={:.4}), fold_block_with_linear_adapter={t_linear_adapter:?}",
                redundancy.len(),
                candidate.block_similarity
            );
        }

        // --- Vulkan経路(実デバイス+コンパイル済みmatmul.spvが必要) ---
        let matmul_spirv_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/matmul_vulkan_real/shaders/matmul.spv");
        match (opencuda_vulkan::VulkanDevice::new(0), std::fs::read(&matmul_spirv_path)) {
            (Ok(vk), Ok(spirv)) => {
                let vk_device: Arc<dyn GpuDevice> = vk;
                let mut model = GptModel::load(&dir).unwrap();
                model.set_matmul_spirv(spirv.clone());
                let t0 = Instant::now();
                let redundancy = model.analyze_layer_redundancy(&vk_device, &prompts).unwrap();
                let t_analyze = t0.elapsed();
                let t1 = Instant::now();
                let candidate = model.find_best_layer_block_to_remove(&vk_device, &prompts, 2).unwrap();
                let t_block_search = t1.elapsed();
                let mut adapter_model = GptModel::load(&dir).unwrap();
                adapter_model.set_matmul_spirv(spirv);
                let t2 = Instant::now();
                let _report = adapter_model.fold_block_with_linear_adapter(&vk_device, &prompts, &candidate, None).unwrap();
                let t_linear_adapter = t2.elapsed();
                eprintln!(
                    "[Vulkan]   analyze_layer_redundancy={t_analyze:?} (layers={}), find_best_layer_block_to_remove={t_block_search:?} (block_similarity={:.4}), fold_block_with_linear_adapter={t_linear_adapter:?}",
                    redundancy.len(),
                    candidate.block_similarity
                );
            }
            (Err(e), _) => eprintln!("skipping Vulkan path: no real Vulkan device available: {e}"),
            (_, Err(e)) => eprintln!("skipping Vulkan path: matmul.spv not compiled at {matmul_spirv_path:?}: {e} (run tools/compile-vulkan-shaders.* first)"),
        }

        // --- DirectX経路(Windows専用、実D3D12デバイス+matmul.dxilが必要) ---
        #[cfg(windows)]
        {
            const MATMUL_DXIL: &[u8] = include_bytes!("../../opencuda-directx/shaders/matmul.dxil");
            match opencuda_directx::real::DirectXDevice::new(0) {
                Ok(dx) => {
                    let dx_arc: Arc<dyn GpuDevice> = dx;
                    let mut model = GptModel::load(&dir).unwrap();
                    model.set_matmul_dxil_offload(dx_arc, MATMUL_DXIL.to_vec()).expect("wire dxil offload");
                    // set_matmul_dxil_offloadは各Linearへ専用のD3D12
                    // デバイス参照を個別に持たせる設計(既存の
                    // generate_end_to_end_matches_cpu_on_real_d3d12_after_
                    // set_matmul_dxil_offloadテストと同じパターン)——
                    // Attention/LayerNorm/GELU自体はCPUデバイス上で計算する
                    // ハイブリッド構成のため、呼び出し時の`device`引数は
                    // 従来通りCPUデバイスを渡す。
                    let t0 = Instant::now();
                    let redundancy = model.analyze_layer_redundancy(&cpu_device, &prompts).unwrap();
                    let t_analyze = t0.elapsed();
                    let t1 = Instant::now();
                    let candidate = model.find_best_layer_block_to_remove(&cpu_device, &prompts, 2).unwrap();
                    let t_block_search = t1.elapsed();

                    let mut adapter_model = GptModel::load(&dir).unwrap();
                    let dx2 = opencuda_directx::real::DirectXDevice::new(0).unwrap();
                    let dx2_arc: Arc<dyn GpuDevice> = dx2;
                    adapter_model.set_matmul_dxil_offload(dx2_arc, MATMUL_DXIL.to_vec()).expect("wire dxil offload (adapter model)");
                    let t2 = Instant::now();
                    let _report = adapter_model.fold_block_with_linear_adapter(&cpu_device, &prompts, &candidate, None).unwrap();
                    let t_linear_adapter = t2.elapsed();
                    eprintln!(
                        "[DirectX]  analyze_layer_redundancy={t_analyze:?} (layers={}), find_best_layer_block_to_remove={t_block_search:?} (block_similarity={:.4}), fold_block_with_linear_adapter={t_linear_adapter:?}",
                        redundancy.len(),
                        candidate.block_similarity
                    );
                }
                Err(e) => eprintln!("skipping DirectX path: no real D3D12 device available: {e}"),
            }
        }
        #[cfg(not(windows))]
        eprintln!("skipping DirectX path: not a Windows build");
    }

    /// 手動実行専用(既定のcargo testでは実行しない、`--ignored`指定時のみ)。
    /// 実GPT-2 124M重みでプロンプト長ごとのgenerate()所要時間を計測し、
    /// プリフィルバッチ化の効果を実測するためのベンチマーク。
    #[test]
    #[ignore]
    fn manual_bench_real_gpt2_generate_timing() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/gpt2");
        if !dir.join("model.safetensors").exists() {
            eprintln!("skipping: no real GPT-2 weights");
            return;
        }
        let model = GptModel::load(&dir).unwrap();
        let tokenizer = GptTokenizer::load(&dir).unwrap();
        let device: Arc<dyn GpuDevice> = CpuDevice::new(0);
        let prompt = tokenizer.encode("The quick brown fox jumps over the lazy dog and continues running through the forest").unwrap();
        eprintln!("prompt_len={}", prompt.len());
        let start = Instant::now();
        let out = model.generate(&device, &prompt, 20).unwrap();
        let elapsed = start.elapsed();
        eprintln!("generate(20 new tokens) elapsed={elapsed:?}, out_len={}", out.len());
    }

    /// **2026-09-01新設**: 線形アダプタ折りたたみで挿入した層の
    /// Attentionスキップ軽量パス(`DecoderLayer::skip_attention`)が、
    /// Attentionを実際に計算してゼロ出力を捨てる旧経路と比べて実際に
    /// 速いことを実測する。合成乱数重み(実GPT-2重み不要)で、大きな
    /// ブロック(12層中8層)を1つのアダプタ層へ折りたたんだモデルの
    /// `generate()`所要時間を、`skip_attention=true`(既定)と
    /// `skip_attention=false`(旧経路相当)で比較する。`--ignored`時のみ。
    #[test]
    #[ignore]
    fn manual_bench_attention_skip_vs_computed_zeroed_attention() {
        let mut config = GptConfig::tiny(ByteTokenizer::VOCAB_SIZE);
        config.hidden_size = 256;
        config.num_heads = 8;
        config.intermediate_size = 256;
        config.num_layers = 12;
        let device: Arc<dyn GpuDevice> = CpuDevice::new(0);
        let prompts: Vec<Vec<u32>> = ["the weather today is sunny and warm outside and pleasant", "stock markets rose sharply again this quarter across the board"]
            .iter()
            .map(|s| ByteTokenizer::encode(s))
            .collect();
        let prompt = ByteTokenizer::encode("benchmarking the attention skip fast path against the old computed path");

        let mut model_skip = GptModel::load_random(config.clone(), 7);
        let candidate = model_skip.find_best_layer_block_to_remove(&device, &prompts, 8).unwrap();
        model_skip.fold_block_with_linear_adapter(&device, &prompts, &candidate, None).unwrap();

        let mut model_compute = GptModel::load_random(config, 7);
        let candidate2 = model_compute.find_best_layer_block_to_remove(&device, &prompts, 8).unwrap();
        model_compute.fold_block_with_linear_adapter(&device, &prompts, &candidate2, None).unwrap();
        model_compute.layers[candidate2.start].skip_attention = false;

        // ウォームアップ(初回のアロケータ・キャッシュ効果を排除)
        let _ = model_skip.generate(&device, &prompt, 4).unwrap();
        let _ = model_compute.generate(&device, &prompt, 4).unwrap();

        const ITERS: u32 = 5;
        let t0 = Instant::now();
        for _ in 0..ITERS {
            let _ = model_skip.generate(&device, &prompt, 24).unwrap();
        }
        let skip_elapsed = t0.elapsed() / ITERS;
        let t1 = Instant::now();
        for _ in 0..ITERS {
            let _ = model_compute.generate(&device, &prompt, 24).unwrap();
        }
        let compute_elapsed = t1.elapsed() / ITERS;
        eprintln!(
            "attention-skip fast path: {skip_elapsed:?}/gen  vs  computed-zeroed-attention: {compute_elapsed:?}/gen  (folded 8-of-12 layers into 1 adapter)"
        );
    }

    /// **2026-09-01新設**: 実GPT-2 124M重みでの、Attentionスキップ軽量パス
    /// のCPU実測。gpt2(12層)の連続6層を1つの線形アダプタへ折りたたみ、
    /// `generate()`の所要時間を`skip_attention=true`(既定)と`false`
    /// (Attentionを実際に計算しゼロ出力を捨てる旧経路相当)で比較する。
    /// あわせて両者の生成トークン列が**バイト単位で完全一致**すること
    /// (=挙動を変えない最適化であること)も実重みで確認する。
    /// `--ignored`時のみ実行(実重みが必要なため)。
    #[test]
    #[ignore]
    fn manual_bench_attention_skip_on_real_gpt2_weights() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/gpt2");
        if !dir.join("model.safetensors").exists() {
            eprintln!("skipping: no real GPT-2 weights");
            return;
        }
        let tokenizer = GptTokenizer::load(&dir).unwrap();
        let device: Arc<dyn GpuDevice> = CpuDevice::new(0);
        let prompts: Vec<Vec<u32>> = [
            "The weather today is quite pleasant and sunny.",
            "In economics, supply and demand determine prices in a market.",
            "She walked into the kitchen and started making breakfast.",
        ]
        .iter()
        .map(|s| tokenizer.encode(s).unwrap())
        .collect();
        let prompt = tokenizer.encode("The quick brown fox jumps over the lazy dog and keeps going").unwrap();

        let candidate = {
            let m = GptModel::load(&dir).unwrap();
            m.find_best_layer_block_to_remove(&device, &prompts, 6).unwrap()
        };
        eprintln!("candidate: start={}, len={}, block_similarity={:.4}", candidate.start, candidate.len, candidate.block_similarity);

        let mut model_skip = GptModel::load(&dir).unwrap();
        model_skip.fold_block_with_linear_adapter(&device, &prompts, &candidate, None).unwrap();

        let mut model_compute = GptModel::load(&dir).unwrap();
        model_compute.fold_block_with_linear_adapter(&device, &prompts, &candidate, None).unwrap();
        model_compute.layers[candidate.start].skip_attention = false;

        // 挙動を変えない最適化であることを実重みで確認
        let out_skip_check = model_skip.generate(&device, &prompt, 16).unwrap();
        let out_compute_check = model_compute.generate(&device, &prompt, 16).unwrap();
        assert_eq!(out_skip_check, out_compute_check, "attention-skip must be byte-identical to computed-zeroed-attention on real GPT-2 weights");
        eprintln!("byte-identical output confirmed: {:?}", tokenizer.decode(&out_skip_check).unwrap());

        let _ = model_skip.generate(&device, &prompt, 4).unwrap();
        let _ = model_compute.generate(&device, &prompt, 4).unwrap();

        const ITERS: u32 = 3;
        let t0 = Instant::now();
        for _ in 0..ITERS {
            let _ = model_skip.generate(&device, &prompt, 20).unwrap();
        }
        let skip_elapsed = t0.elapsed() / ITERS;
        let t1 = Instant::now();
        for _ in 0..ITERS {
            let _ = model_compute.generate(&device, &prompt, 20).unwrap();
        }
        let compute_elapsed = t1.elapsed() / ITERS;
        eprintln!(
            "[real GPT-2 124M, folded {}-of-12 layers] attention-skip: {skip_elapsed:?}/gen  vs  computed-zeroed-attention: {compute_elapsed:?}/gen",
            candidate.len
        );
    }
}
