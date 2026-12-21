#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwedit::moss {

struct MossDiTConfig {
  std::int32_t dim = 3072;
  std::int32_t ffn_dim = 8192;
  std::int32_t num_heads = 24;
  std::int32_t num_layers = 42;
  std::int32_t text_dim = 4096;
  std::int32_t freq_dim = 256;
  std::int32_t latent_channels = 128;
  float rope_base = 10000.0f;
  float rms_eps = 1e-6f;
};

struct Qwen35TextConfig {
  std::int32_t hidden_size = 4096;
  std::int32_t intermediate_size = 12288;
  std::int32_t num_layers = 32;
  std::int32_t num_attention_heads = 16;
  std::int32_t num_key_value_heads = 4;
  std::int32_t head_dim = 256;
  float partial_rotary_factor = 0.25f;
  float rope_theta = 10000000.0f;
  float rms_eps = 1e-6f;
  std::int32_t linear_num_key_heads = 16;
  std::int32_t linear_num_value_heads = 32;
  std::int32_t linear_head_dim = 128;
  std::int32_t linear_conv_width = 4;
  std::int32_t vocab_size = 248320;
  std::vector<std::string> layer_types;  // "linear_attention" or "full_attention"
};

struct Flux2VaeConfig {
  std::int32_t latent_channels = 32;
  std::int32_t out_channels = 3;
  std::int32_t norm_num_groups = 32;
  float batch_norm_eps = 1e-4f;
  std::vector<std::int32_t> decoder_block_out_channels = {96, 192, 384, 384};
  std::int32_t layers_per_block = 2;
  bool mid_block_add_attention = true;
};

struct MossManifest {
  std::string model_id = "moss-image-sft-4step";
  std::string model_family = "moss_image";
  std::string quant_mode = "int4_g64";
  std::int32_t default_steps = 4;
  float default_guidance = 1.0f;
  float default_shift = 5.0f;
  std::vector<std::int32_t> default_uncond_skip_layers = {22};
  std::string dit_file = "dit.qpack";
  std::string lora_file;  // Optional unmerged rescaled-FP16 LoRA pack (e.g. "lora.qpack")
  std::string text_encoder_file = "text_encoder.qpack";
  std::string vae_file = "vae.qpack";
  std::string tokenizer_file = "tokenizer.json";
  MossDiTConfig dit;
  Qwen35TextConfig text_encoder;
  Flux2VaeConfig vae;

  static MossManifest load(const std::filesystem::path& model_dir) {
    const auto p = model_dir / "manifest.json";
    std::ifstream ifs(p);
    if (!ifs) throw std::runtime_error("Cannot open model manifest: " + p.string());
    nlohmann::json j;
    ifs >> j;

    MossManifest m;
    m.model_id = j.value("model_id", m.model_id);
    m.model_family = j.value("model_family", m.model_family);
    m.quant_mode = j.value("quant_mode", m.quant_mode);
    m.default_steps = j.value("default_steps", m.default_steps);
    m.default_guidance = j.value("default_guidance", m.default_guidance);
    m.default_shift = j.value("default_shift", m.default_shift);
    if (j.contains("default_uncond_skip_layers")) {
      m.default_uncond_skip_layers = j["default_uncond_skip_layers"].get<std::vector<std::int32_t>>();
    }
    m.dit_file = j.value("dit_file", m.dit_file);
    m.lora_file = j.value("lora_file", std::string());
    m.text_encoder_file = j.value("text_encoder_file", m.text_encoder_file);
    m.vae_file = j.value("vae_file", m.vae_file);
    m.tokenizer_file = j.value("tokenizer_file", m.tokenizer_file);

    if (j.contains("dit")) {
      const auto& d = j["dit"];
      m.dit.dim = d.value("dim", m.dit.dim);
      m.dit.ffn_dim = d.value("ffn_dim", m.dit.ffn_dim);
      m.dit.num_heads = d.value("num_heads", m.dit.num_heads);
      m.dit.num_layers = d.value("num_layers", m.dit.num_layers);
      m.dit.text_dim = d.value("text_dim", m.dit.text_dim);
      m.dit.freq_dim = d.value("freq_dim", m.dit.freq_dim);
      m.dit.latent_channels = d.value("latent_channels", m.dit.latent_channels);
      m.dit.rope_base = d.value("rope_base", m.dit.rope_base);
    }
    if (j.contains("text_encoder")) {
      const auto& t = j["text_encoder"];
      m.text_encoder.hidden_size = t.value("hidden_size", m.text_encoder.hidden_size);
      m.text_encoder.intermediate_size = t.value("intermediate_size", m.text_encoder.intermediate_size);
      m.text_encoder.num_layers = t.value("num_layers", m.text_encoder.num_layers);
      m.text_encoder.num_attention_heads = t.value("num_attention_heads", m.text_encoder.num_attention_heads);
      m.text_encoder.num_key_value_heads = t.value("num_key_value_heads", m.text_encoder.num_key_value_heads);
      m.text_encoder.head_dim = t.value("head_dim", m.text_encoder.head_dim);
      m.text_encoder.partial_rotary_factor = t.value("partial_rotary_factor", m.text_encoder.partial_rotary_factor);
      m.text_encoder.rope_theta = t.value("rope_theta", m.text_encoder.rope_theta);
      m.text_encoder.rms_eps = t.value("rms_eps", m.text_encoder.rms_eps);
      m.text_encoder.linear_num_key_heads = t.value("linear_num_key_heads", m.text_encoder.linear_num_key_heads);
      m.text_encoder.linear_num_value_heads = t.value("linear_num_value_heads", m.text_encoder.linear_num_value_heads);
      m.text_encoder.linear_head_dim = t.value("linear_head_dim", m.text_encoder.linear_head_dim);
      m.text_encoder.vocab_size = t.value("vocab_size", m.text_encoder.vocab_size);
      if (t.contains("layer_types")) {
        m.text_encoder.layer_types = t["layer_types"].get<std::vector<std::string>>();
      }
    }
    if (m.text_encoder.layer_types.empty()) {
      m.text_encoder.layer_types.resize(static_cast<std::size_t>(m.text_encoder.num_layers));
      for (std::int32_t i = 0; i < m.text_encoder.num_layers; ++i) {
        m.text_encoder.layer_types[static_cast<std::size_t>(i)] =
            ((i + 1) % 4 == 0) ? "full_attention" : "linear_attention";
      }
    }
    if (j.contains("vae")) {
      const auto& v = j["vae"];
      m.vae.latent_channels = v.value("latent_channels", m.vae.latent_channels);
      m.vae.out_channels = v.value("out_channels", m.vae.out_channels);
      m.vae.norm_num_groups = v.value("norm_num_groups", m.vae.norm_num_groups);
      m.vae.batch_norm_eps = v.value("batch_norm_eps", m.vae.batch_norm_eps);
      if (v.contains("decoder_block_out_channels")) {
        m.vae.decoder_block_out_channels =
            v["decoder_block_out_channels"].get<std::vector<std::int32_t>>();
      }
      m.vae.layers_per_block = v.value("layers_per_block", m.vae.layers_per_block);
      m.vae.mid_block_add_attention = v.value("mid_block_add_attention", m.vae.mid_block_add_attention);
    }
    return m;
  }
};

}  // namespace qwedit::moss
