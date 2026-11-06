# Chrome-10B：32 kHz 立体声 T2A 生成

纯音频生成模型，先做文本生成音频（T2A），视频放到最后一个阶段。音频链路基本复刻 MiniMax-H3：同一套 Audio VAE、同一种单流 packed DiT、同一套 rectified flow。本工程链路说明在 `docs/chrome_pipeline.html`。H3 的分析笔记在 `docs/minimax_h3_analysis.html`。

`MiniMax-H3`、`DiffSynth-Studio` 和 `VR-Foley-5.5B` 只读，作为参考实现和数据来源，不在里面改代码。本工程的代码、配置和脚本都放在 `Chrome-10B/` 下。

当前进度：S0 的 codec 复刻和 H3 权重对齐已完成；S1 数据管线已完成，VR-Foley 的五个数据源已经建好索引。S2 的 T2A 生成链路已经搭好并在 500 条上跑通（训练 / 验证 / 续训 / preview / 推理 / 导出），DDP、FSDP2、HSDP 三种并行都验证过，10B 在单机 8 卡 FSDP 上能训。下一步是 1B 消融。

## 已定的决定

| 项 | 决定 |
|---|---|
| VAE 路线 | 冻结 H3 的 Audio VAE，不重训。DiT 直接在它的白化 latent 上训练，白化统计量沿用 H3 的 |
| 文本编码器 | Qwen3-VL 系列，和 H3 一致。本地是 H3 的 Qwen3-VL-32B 完整权重（64 层 + 视觉塔），加载时只建前 50 层；最终用多大规模，在 1B 消融里定 |
| 任务 | 前期只训 T2A；结构上保留视频位置（AdaLN 三档、MM-RoPE 的 h/w 轴），S5 加视频时不改骨架 |

## 阶段

| 阶段 | 内容 | 状态 |
|---|---|---|
| S0 基础设施 | codec 复刻，H3 权重严格加载，decode/encode 对齐，导出往返 | 已完成 |
| S1 数据管线 | 清单 → 每个源一份 Arrow 索引，整秒长度策略，多源加权混合，按 token 预算打包，可续训；VR-Foley 五个源已建索引 | 已完成 |
| S2 T2A 生成链路 | 文本编码器 + 缓存、DiT（packing、MM-RoPE、AdaLN）、flow、task / trainer（DDP / FSDP2 / HSDP）、推理、导出；500 条上端到端已跑通。接下来 1B 消融，定文本编码器规模、shift、数据配比、AdaLN 形式、文本归一化 | 框架完成，消融未开始 |
| S3 10B 预训练 | 用 S2 定下的配方 | 规划 |
| S4 后训练 | CFG 蒸馏，少步蒸馏 | 规划 |
| S5 视频 | 接 VisualVAE，同一序列联合去噪 | 规划 |

## 音频约定

改动只在 `configs/_base_/audio_spec.yaml` 一处做，codec、数据和 DiT 的配置都继承它。代码里的换算统一走 `chrome/spec.py` 的 `AudioSpec`。

| 项 | 值 |
|---|---|
| 波形 | 32 kHz 立体声，`[C=2, N]` float32 |
| hop | 800 个采样点，即每秒 40 帧 latent（每个声道各一套） |
| latent | 每声道 32 通道，`[..., C, 32, T]` |
| 时长 | 4–15 秒；1 秒正好 40 帧，按整秒分桶不需要取整 |
| DiT 行数 | 每个声道每帧占一行：`rows = frames × 2`，15 秒是 600 帧、1200 行 |

单声道复制成左右相同；多于两声道的，额外声道按 0.7071 的权重折进左右（`chrome/data/audio_io.py` 的 `to_stereo`，逻辑同 VR-Foley）。训练读取时峰值超过 0.95 才整体缩小，更小的不放大，和 VR-Foley 相同（`data.peak`）；`load_audio` 默认不动峰值（`peak=None`）。

## 编解码器（已实现）

`chrome/codec/` 的 `ChromeAudioVAE` 复刻 H3 Audio VAE，state dict 的键名和 H3 一致，原始权重用 `strict=True` 直接加载，不需要改名钩子。

结构：DAC 编码器 → 因果注意力瓶颈 → 对角高斯 → BigVGAN 解码器。网络本身是单声道（`in_channels=1`），立体声折进 batch 维，左右声道共享全部权重，codec 内部不混合左右。

| 部分 | 结构 | 参数 |
|---|---|---|
| encoder | Snake 激活，下采样率 `[2,4,4,5,5]`，宽度 64 → 2048 | 73.72M |
| pre_block | `AttnProjection`：8 头因果注意力，多头输出取平均，再从 256 池化到 32；外加 GeGLU | 12.67M |
| heads | `mean_proj` / `logs_proj` 都是 `Conv1d(32,32,1)`，`dec_in_proj` 为 32 → 2048 | 0.07M |
| decoder | BigVGAN，上采样率 `[5,5,2,2,2,2,2]`、核 `[9,9,4,4,4,4,4]`、初始 1024 通道；AMP 残差块核 3/7/11、膨胀 1/3/5；抗混叠 SnakeBeta（logscale）；末端 clamp 到 [-1,1]，不用 tanh，`conv_post` 无 bias | 64.87M |
| 合计 | | 151.3M |

接口：

- `encode_audio(wave [..., C, N])` → 白化后的后验均值 `[..., C, 32, ceil(N/800)]`，float32，不带梯度。右侧补零到 800 的整数倍。
- `decode_audio(latent [..., C, 32, T])` → `[..., C, T·800]`。
- 训练用 `forward(audio, sample=True)`，返回 `(recon, posterior)`；`encode_posterior` 返回 `DiagonalGaussian`，其中 `logs` 是 log σ。
- DiT 只吃后验均值，不采样。

权重归一化用老式的 `weight_g` / `weight_v` 两个参数，前向时用 `torch._weight_norm` 合成权重。官方的 `init_weights` 对参数化后的 weight norm 卷积实际不起作用；这里按它 docstring 的本意实现：v 取截断正态（std 0.02），g 取 1。

白化：`(μ − mean) / std`，每个通道一对，左右声道共用同一对。数值放在 `LatentStats` 里，不进 state dict，模型转 bf16 时也不会丢精度。

权重格式（`chrome/codec/h3_io.py`）：

- **bundle**：`FL2VA/audio_vae`，由 `config.json` 指向 `config.yaml`、`metadata.json` 和 `model.safetensors`。metadata 里没有解码器核大小，按采样率查表：32000 对应 `(9,9,4,4,4,4,4)`。
- **diffusers**：根目录的 `audio_vae`，一个 `config.json` 加 `diffusion_pytorch_model.safetensors`。和 bundle 的权重逐位相同。导出一律写这个格式，额外记 `attn_proj`、`snake_logscale`、`use_tanh_at_final`、`use_bias_at_final`。
- 两种格式都把 `latents_mean` / `latents_std` 写在 `config.json` 里。

### 在 8 条 preview 音频上实测（H3 原权重，每条 10 秒）

- 白化后每个通道的 std 在 0.42–0.56 之间，不是 1。H3 给的 `latents_std` 大约是这批音频实测值的 2 倍，DiT 看到的数据幅度只有噪声的一半左右，相当于把信噪比调度整体挪了一截。VAE 冻结、统计量沿用 H3，这个偏移在 S2 调 shift 时一起看。
- 后验接近确定性：σ 中位数约 0.005，每维 KL 约 5.3。H3 VAE 实际接近普通自编码器，KL 权重很小。
- 人声的高频损失明显：vocal lyric 在 8–16 kHz 只保留了 29% 的能量，其他音频在 57–80%。
- mel_l1 在 0.15–0.32 之间（中文女声最高）。SI-SDR 差异很大：rain −19.6 dB，rock drums 17.7 dB。

## H3 对齐检查

`tests/test_h3_parity.py`，入口 `scripts/vae/check_h3_parity.sh`。检查时关闭 TF32，容差 1e-4。共 14 项：

1. 两种格式都能严格加载，配置等于 `configs/vae/model_h3.yaml`，并且符合音频约定。
2. 随机 latent 下 decode 对比官方 bundle：1.7e-6。
3. encode 的 mean / logs 对比官方子模块：7.5e-5 / 5.2e-6；encode、白化后的 `encode_audio`、`decode_audio` 对比 DiffSynth：9.6e-5 / 5.7e-5 / 2.8e-7。
4. 左右声道相同则 latent 相同；批量编码等于逐条编码，误差为 0。
5. 导出再加载，逐位一致。
6. 真实音频：用 `mel_l1 < 0.5` 作门槛；SI-SDR、σ、KL、白化统计只写进报告。

真实音频不用 SI-SDR 作门槛，原因是 GAN 解码器重建雨声这类噪声纹理时频谱对、相位是新生成的，官方模型自己在 rain 上就是 −19.57 dB。结果写在 `outputs/vae/parity/report.json`，每条音频另存 `<label>_src.wav` 和 `<label>_rec.wav`，可以直接试听对比。

## DiT（已实现，`chrome/dit/`）

照搬 H3 的约定，只是把规模缩小。参数名和 DiffSynth 的 `MiniMaxH3DiT` 一致：

- 单流 packed varlen 序列，一个包里放多个样本。模态标签：VIDEO=0、TEXT=1、AUDIO=2、PAD=-1。
- AdaLN 分三档模态，按 `unique_t × 3 + tag` 取值，只在不同的 t 上计算。纯音频阶段只用到 TEXT 和 AUDIO，但保留三档。
- MM-RoPE 覆盖 (t, h, w) 三轴，每轴 16 个频率，在 head_dim 128 的前 96 维上做 split-half 旋转。音频第 k 帧的 t 是 `text_len + k`；左右耳靠 w 区分，钉在画布左右两端（`_INTERP=32`），T2A 暂用 16:9 默认画布（`w_L≈−5.17`、`w_R≈36.16`）。
- 文本先过 `condition_proj` 投到 hidden，再过 2 层 token refiner；MLP 用 SwiGLU；Q/K 做 RMSNorm。
- 文本行的 AdaLN 时间步跟音频（`t_audio`），S5 加视频后也不改。H3 里文本行用的是 `t_video`，T2A 没有视频，所以这里不跟 H3。
- 音频每行的输入、输出都是 32 维，即一个声道一帧。

**待定风险：左右耳的 w 绑在视频画幅上。** H3 的 `_audio_w_axis` 取视频网格 `w_grid` 的首尾两列，画幅一变，两耳的 w 和间距都变：16:9 是 −5.17 / 36.16（间距 41.3），1:1 是 0 / 31（31.0），9:16 是 3.91 / 27.09（23.2）。绑定的出发点（推测，H3 没有公开消融）是让音频和视频 patch 共用同一条 w 尺，左耳在 RoPE 上离左半屏近，给声像和画面位置的对应提供先验。代价是 T2A 没有画布只能硬选一组值，S5 多画幅时立体声位置信号会偏移，而且文本固定在 w=0，离左耳近、离右耳远。S5 前要在三条里选：保持 H3 原样、T2A 按 S5 画幅集合随机抽 w、或者把音频 w 和画幅解绑。

用 DiffSynth 的 `MiniMaxH3DiT` 按预设在 meta device 上实例化数出的参数（AdaLN 含最终层）：

| 预设 | 层数 | hidden | 头 | FFN | time_emb | 总参数 | 主干 | AdaLN |
|---|---|---|---|---|---|---|---|---|
| `tiny` | 2 | 256 | — | — | — | 只用来跑通管线 | | |
| `1b` | 24 | 1536 | 12×128 | 4608 | 768 | 1.320B | 0.736B | 0.513B（39%） |
| `10b` | 28 | 4096 | 32×128 | 12288 | 2048 | 10.822B | 6.107B | 4.247B（39%） |
| H3（参考） | 50 | 5376 | 56×128 | 14336 | 2688 | 33.123B | 19.268B | 13.039B（39%） |

AdaLN 每层是 `Linear(time_emb → hidden × 18)`，18 = 3 档模态 × 6 个调制量（两组 scale / shift / gate），所以参数随 time_emb 和 hidden 同时增长。10B 每个 token 实际参与计算的只有主干加 refiner 约 6.5B；AdaLN 前向几乎不花算力，但 Adam 状态要存约 68 GB。H3 的模态特异参数主要放在 AdaLN，不能直接砍，S2 在 1B 上对比独立 AdaLN 和共享式（adaLN-single 一类）。`text_dim` 从 5120 换到 2560 只差几 M。

## Flow matching 与采样（已实现，`chrome/flow/`）

- Rectified flow：`x_t = (1−σ)·x0 + σ·ε`，目标 `v = ε − x0`。
- 采样 σ：`σ = s·u / (1 + (s−1)·u)`，u 是均匀分布。音频 `s = 3`，H3 视频是 12（见 `audio_scheduler/` 和 `scheduler/`）。训练和推理用同一个 shift。
- AdaLN 的时间输入是 `t = 1 − σ`。参考行和干净行固定为 t = 1.0，不进损失。
- 采样器：Euler，η = 0。采样器按名字注册（`flow/sampler.py` 的 `register_sampler`），S4 的少步采样器加在旁边，配置 `preview.sampler` / `infer.sampler` 切换。
- CFG：训练时 10% 丢掉 caption，无条件输入是单个空格 `" "` 重新编码（1 个 token，H3 默认 negative_prompt 也是它），不是把 embedding 置零，也不用 `""`（0 个 token）。H3 自己的权重已经做过 CFG 蒸馏，我们从零训，S4 再蒸。

## 文本（已实现，`chrome/text/`）

H3 用 Qwen3-VL-32B（原 64 层，hidden 5120，vocab 151936）。本地 `${paths.h3_text_encoder}` 存的是完整权重（64 层语言模型 + 视觉塔 + lm_head，66.7 GB）；DiffSynth 加载时建 `Qwen3VLModel`（不带 lm_head），只建前 50 层（`num_retained_layers=50`），`language_model.norm` 换成 Identity，取第 50 层未过 norm 的 hidden states，维度 5120。50 层约 24.4B 参数，每 token 前向约 49 GFLOP。

用 H3 仓库自带的 tokenizer（`${paths.h3_tokenizer}`）。`tokenizer_config.json` 新增了 7 个 token（151669–151675）：`<d>`、`</d>`、`<|cutoff|>`、`<|lyrics_start|>`、`<|lyrics_end|>`、`<|caption_start|>`、`<|caption_end|>`；T2VA 的 caption 只用到 `<d>` / `</d>`。`[MUSIC]`、`[SPEECH]`、`<S>`、`<E>` 都是普通 BPE 切分。这 7 个 id 的 embedding 范数约 0.50，和没用到的 padding 行一样（正常 token 中位数约 1.15），说明 H3 没训练过它们，只当标记用。新增 token 只写在 `tokenizer_config.json` 里，单独读 `tokenizer.json` 会把 `<d>` 拆成字符，所以要经 `AutoTokenizer.from_pretrained(目录)` 加载（`chrome/data/captions.py`）。换更小的 Qwen3-VL 时把 H3 的 tokenizer 目录拷过去即可。

纯文本输入时视觉塔不参与，MRoPE 三轴位置相同、退化成 1D，T2A 阶段不加载视觉塔。

编码器按名字注册（`qwen3_vl`，单测用 `random`），外面套一层 `CachedTextEncoder`：内存 LRU → 磁盘（每条 caption 一个 safetensors，按编码器指纹分目录，原子写，多 rank 共享）→ 编码器。编码器在第一次缓存未命中时才加载，所以缓存填满的训练不会加载 Qwen。`scripts/text/cache_text.sh` 预填缓存，同时把前 `text_cache.stats_captions` 条的逐维 mean / std 写到 `<cache dir>/stats.safetensors`。

**第 50 层的异常值（实测）。** 这是 LLM 常见的 massive activation，不是个别 caption 的问题：每条 caption 的第 0 个 token 在第 731 维约 15872，整行 RMS 约 224；其它 token 的行 RMS 约 4.25，26600 行里只有 1 行超过 500。影响：第 731 列约占 `condition_proj` 自身梯度的 75%，但只占全模型梯度的 0.7%；refiner 最后的 RMSNorm 逐行归一化，进主干时这一行已经不突出。所以默认 `dit.text_norm: none`（和 H3 一样），另外有两个消融选项：

- `rmsnorm`：`condition_proj` 前逐行 RMSNorm。
- `stats`：用 `stats.safetensors` 逐维标准化，统计包含第 0 个 token（第 731 维的 std 因此变大，标准化后不会炸），可配 `dit.text_clip`（例如 8）截断。统计量存成 DiT 的 buffer，跟 checkpoint 走。

Qwen 规模主要是算力问题：截断 32B 编码一条约 200 token 的 caption 约 10 TFLOP，1B DiT 训一个 15 秒样本约 7 TFLOP，10B 约 55 TFLOP。离线缓存每条约 2 MB，1000 万条约 20 TB。1B 消融时比较更小的 Qwen3-VL 和截断后的 32B；保持 VL 系列，S5 才有现成的视觉语义通路。

## 数据管线（已实现）

清单 → 每个数据源一份 Arrow 索引 → 按权重混合、按 token 预算打包的 batch → 在线读波形。VAE 在训练时在线编码，不存 latent。全部参数在 `configs/data/t2a_base.yaml`，数据源列表在 `configs/data/sources_vrfoley.yaml`。

**索引**（`chrome/data/index.py`，`scripts/data/build_index.sh`）

- 清单是 JSONL 或 Parquet，可以给文件或目录。列名先用 `columns` 里配的，再退回 VR-Foley 的候选：音频 `path / audio / audio_filepath / wav`，caption `resp / caption / normalized_text / text`，时长 `duration / audio_duration`。
- JSONL 按字节切块（`data.build.chunk_mb`，默认 64 MB），Parquet 按 row group，多进程扫描。每行依次检查：keep 条件、音频路径、caption、preview 排除列表、坏文件列表、时长（清单里没有就读文件头）、长度策略、caption 不超过 512 token。每种丢弃原因都计数，写进 `meta.json`。
- 产物是 `outputs/data/index/<source>/index.arrow`（内存映射，DataLoader 的 worker 共享页缓存）和 `meta.json`。配置和清单文件（大小、mtime）都没变就跳过。改 `weight` / `task` 不用重建；改了影响行内容的字段（`max_records`、列名、keep、fit、long、时长范围、tokenizer、排除列表），loader 会报错，提示重建哪个源。
- 去重和验证集都看音频路径的 blake2b 哈希：同一路径只留第一条；哈希落在每百万 `holdout_ppm`（默认 500）以内的行留作验证，加数据不会改变已有行的归属。`max_records` 按哈希序截断，重建结果不变。

**长度策略**：只出整秒长度（4–15 s），一条样本的音频行数就是 80 × 秒。

- 超出整秒不到 `slack_seconds`（0.1 s）的尾巴直接裁掉。
- `fit: pad`（默认）：向上取整，补不到 1 秒的静音，语音和音效保留结尾。`fit: crop`（音乐）：向下取整，随机取窗。
- 超过 15.1 s：`long: drop`（默认，整段的 caption 对不上片段）或 `long: crop`（随机取 15 s 窗口）。

**采样**（`chrome/data/sampler.py`）

- 每个源用 `max_records` 按路径哈希序截成固定条数（重建结果不变）。不写 `weight` 时，抽源概率正比于留下的训练行数，所以混合比就是你写的条数。仍可写 `weight` 做额外加权。shard 是本 rank 在一个按 (seed, 源名, 源 epoch) 打乱的排列上取 `[rank::world]`，同一 epoch 内各 rank 不重叠。
- 打包：每条的代价是 80 × 秒 + caption token 数，累加到 `max_tokens`（默认 16384）就封包，放不下的那条留到下一个包，不丢样本。一个包里时长是混合的。
- 续训：sampler 给最近发出的每个 batch 存一份状态。训练器保存 `sampler.state_dict(batch["batch_id"])`，恢复时传给 `build_train_loader(..., state=...)`，从下一个 batch 接着出，取窗位置和 caption dropout 也一样（由每条样本的种子决定）。某个源的索引重建过，就只有这个源从下一个 epoch 重新开始。

**读取**（`chrome/data/dataset.py`、`batch.py`、`loader.py`）

- 要裁的文件只解码需要的那一段（soundfile seek，不行再用 torchaudio 的 `frame_offset`）；重采样核按采样率对缓存。之后转立体声 → 32 kHz → 裁或补到整秒 → 限峰值。
- 解码失败的文件追加进 `outputs/data/bad_audio.txt`（加文件锁；VR-Foley 的坏文件列表也一起读），换同源随机一条训练行。
- caption dropout 10%，无条件 caption 是 `" "`（token 220）。
- batch 里的 `waves` 是长度各异的列表。`encode_waves(vae, waves)` 只把等长的片段拼成一批编码：实测把短片段补零到长片段再编码，最后约 10 帧 latent 会变（最大差 1.08），所以不补零。
- 验证集：每个源取哈希最小的 `val.per_source`（256）条验证行，取中间窗口，不做 dropout，不跨源打包，每次是同一批。
- 验证分组：源上写 `group: <名>` 后，同组的源在验证里算作一个源。整组共 `val.per_source` 条，按 task 平均分配（某个 task 的 holdout 不够时，剩下的名额分给其他 task），同一 task 内跨源按哈希取最小的若干条。loss 记为 `loss/<组>/<task>`，同时汇总为 `loss/<组>`。控制台只显示顶层名（未分组的源名 + 组名），每个 task 的分项写进 log.jsonl 和 TensorBoard。`group` 不进指纹，加上或去掉都不需要重建索引。WorldSpeech 的 `&ws` 锚点带 `group: ws`（`sources_t2a_ws.yaml` 和 `sources_worldspeech.yaml` 都有）。`t2a_10b_s20_ws` 的验证集为 VR-Foley 1237 条（和 s20 相同）+ ws 256 条（9 种语言各约 30 条，ru 的 holdout 只有 17 条），共 1493 条。

训练器里这样接：

```python
from chrome.data.batch import encode_waves
from chrome.data.loader import build_train_loader

loader, sampler = build_train_loader(cfg, rank, world_size, state=ckpt.get("data"))
for batch in loader:
    latents = encode_waves(vae, batch["waves"], device)   # list of [2, 32, 40·s]
    ids = batch["input_ids"]                              # list of caption token ids
    ...
    ckpt["data"] = sampler.state_dict(batch["batch_id"])
```

加一个数据源：在 `data.sources` 里加一项（`name`、`paths`、`max_records`，按需写 `columns` / `keep` / `fit` / `long`），然后 `bash scripts/data/build_index.sh data.only=[新源名]`。`keep` 的值写成列表表示「取其中任一个」，例如 `qa_risk_level: [clean, medium]`。

**音频内嵌在 Parquet 里的数据（HF `datasets` 格式，如 WorldSpeech）**（`chrome/data/blobs.py`、`scripts/data/migrate_audio.sh`、`scripts/data/repack_audio.sh`）

- HF 分片把整个文件的音频放在一个 ZSTD 字典页里（每个文件 1 个 row group、1024 行、约 110 MB），读任意一条都要解压整列，没法按条随机读。所以要转存：音频字节原样拷进未压缩的 Arrow 文件，不重编码，同时带上 `segment_id` 列。写完先读回来和 parquet 的字节逐批比对，一致才改名成正式文件。Arrow 记录源分片的大小和 mtime，没变就跳过。Opus 本身已压缩，Arrow 和 parquet 基本一样大。
- **WorldSpeech 用 Arrow 替代 parquet**：`scripts/data/migrate_audio.sh` 把 `data/<locale>/<分片>.parquet` 转成同目录的 `<分片>.arrow`，再拿 `qa_sidecar/<locale>/<分片>.parquet` 核对行数和 `segment_id`。`migrate.delete=true` 时，只删除校验和 sidecar 都通过的 parquet；失败的分片保留 parquet，脚本最后列出来并以退出码 1 结束。中断后重跑会接着做；每个分片的结果追加到 `outputs/data/migrate_worldspeech.jsonl`。sidecar 带有 HF 分片除音频外的全部列，parquet 删除后它就是唯一的元数据，不要覆盖其中的原始列。
- 空音频：`cn_ug`、`kh_km`、`la_lo`、`mm_my`、`vn_vi` 五个语种上游只发布了元数据（`worldspeech_language_coverage.json` 的 `metadata_only`，`audio_in_repo: false`）。2026-10-21 扫了全部 14,056 个 parquet 的 footer：这 5 个语种的 1,356 个分片、1,295,991 行音频全为 null，其余分片没有任何 null。迁移照样写 Arrow（null 原样保留，只有几十 KB），但整片没音频的分片在 `delete=true` 时保留 parquet，日志和报告里标 `no_audio`。建索引时 null 音频的行按 `no_audio` 丢弃（在 `keep` 之前判断，丢弃统计如实反映），不会进训练。
- 迁移后的数据源以 sidecar 为清单：`paths` 指向 `qa_sidecar/<locale>`，`blobs` 指向 `data/`。清单本身不含音频、但写了 `blobs` 的 parquet，第 i 行的音频就是 `<blobs>/<locale>/<分片>.arrow#i`；行数或 `segment_id` 对不上、Arrow 缺失都直接报错。Arrow 的大小和 mtime 也进清单指纹，重转后会重建索引。
- 清单 parquet 自带音频的数据源仍走 `repack_audio.sh`：转存到 `<blobs>/<locale>/<分片名>.arrow`，伴生 parquet（`sidecar`）按行顺序 join，行数不同、`row_index` 或 `segment_id` 对不上都直接报错，同名列以伴生表为准。
- 索引里的音频路径是引用 `<文件>.arrow#<行号>`；读取时内存映射取出这一条的字节，再走和普通文件相同的解码路径（soundfile，失败再用 torchaudio；要裁窗时在内存文件上 seek）。坏文件列表、去重、验证集划分照常按这个字符串处理。训练时不读任何 parquet。
- 数据源新增三个键：`include`（目录里分片名的 glob，`train-*.parquet` 把 test 分片排除在外）、`sidecar`、`blobs`。没写这三个键的源，指纹和以前一样。
- 只含 WorldSpeech 的数据配置是 `configs/data/t2a_worldspeech.yaml`（源列表在 `sources_worldspeech.yaml`，迁移参数在它的 `migrate:` 段），用来先跑通新语种，再并进训练配比。片段 3–20 s，各语种不设上限，索引单独放在 `outputs/data/index_ws`（训练配置给部分 locale 设了 `max_records`，同一个源两个配置不一致时不能共用索引目录，否则互相覆盖）。每个有音频的语种一个源（123 个，`ws_<locale>`），筛选条件写在 YAML 锚点 `worldspeech_source` 里共用：`qa_risk_level` 为 clean/medium，`cer ≤ 0.25`（`sources_t2a_ws.yaml` 里的同名锚点要一起改）。`include: "*train-*.parquet"` 是为了把 `in_as_air-train-*`、`tz_sw_bunge-train-*` 这类带前缀的分片名也算进来（13 个语种）；写成 `train-*` 会漏掉它们。按语种控制数据量：在该语种那一行写 `max_hours: 500`（按训练片段秒数累加，即 inspect 的 hours 口径，取路径哈希顺序的前缀，调大只会追加行），也可以用 `max_records`（行数，两者都写取更小的那个）或 `weight`（采样权重，不用重建）。改上限只重建这个语种；没写 `max_hours` 的源指纹不变。
- 并入训练：`configs/train/t2a_10b_s20_ws.yaml`，源列表在 `configs/data/sources_t2a_ws.yaml`（VR-Foley 五个源照抄，加阿中英法德日韩俄西 9 种语言、30 个 locale；粤语 `ws_yue_hk` 的 task 记为 `speech_zh`）。不写 weight，按保留行数混合。每种语言的 WorldSpeech 部分最多 50 万条（不含 hifitts2 / zhizhou）：超出的英、法、西按各 locale 在该语言里的占比分配 `max_records`（按 sidecar 在 cer ≤ 0.25、3–20 s 条件下的条数算），其余语言全保留，合计约 239 万条；筛选条件或 sidecar 变了要重算。意大利语 WorldSpeech 里没有，pt_br 是固定 28 s 窗口、20 s 以内只剩 933 行，两者留到第二期；训练行数不足 2,000 的 locale 和加泰罗尼亚语 `ws_ca_es` 不接入。韩语转写上游就没有空格和标点，推理时提示词也按这个写法。
- 质量分档（2026-10-23 加入，s20_ws 之后的配置使用）：阈值写在 `configs/data/t2a_base.yaml` 的 `data.quality`，每档有 `cer_max`、`snr_min`、`dnsmos_ovr_min`，锚点的 `keep` 用 `${...}` 引用。共四档：
  - `ws_large`（en / fr）：cer ≤ 0.2、snr ≥ 8、dnsmos_ovr ≥ 2.5。行数超过 50 万预算，收紧只是换掉一部分行，训练行数不变。
  - `ws_es`（es）：cer ≤ 0.2、snr ≥ 6、dnsmos_ovr ≥ 2.5。es_es 大多在 snr 8 以下，snr ≥ 8 会让它从 53.8 万掉到 8.9 万，所以门槛放低一些。
  - `ws_cjk`（zh_tw、yue_hk、ja_jp、ko_kr）：cer ≤ 0.22、snr ≥ 3、dnsmos_ovr ≥ 2。这几种语言按字算 cer，同样的错误得分更高。
  - `ws_small`（其余语言）：cer ≤ 0.2、snr ≥ 3、dnsmos_ovr ≥ 2。

  `sources_t2a_ws_cv.yaml` 里 `&ws` 是 `ws_small`，`&ws_large` / `&ws_es` / `&ws_cjk` 各自重写整个 `keep`（YAML merge 是浅合并）。`sources_worldspeech.yaml` 的 4 个中日韩 locale 用 `&ws_cjk`，其余用 `ws_small`。cer 必须有值；snr / dnsmos_ovr 达到阈值（≥）或缺失就保留，写 `null` 就关掉这一项；命令行可以直接覆盖，例如 `data.quality.ws_cjk.cer_max=0.25`。`sources_t2a_ws.yaml`（s20_ws）没有改，它的索引照旧有效。阈值进 `ws_*` 的指纹，改了就要原位重建这 30 个源；要等 s20_ws 停下来再重建，否则它的 loader worker 重开 `index.arrow` 时会按旧行号读到新的行。en / fr / es 的 `max_records` 按 50 万 × 各 locale 在该语言里的占比分配（按所在档位统计全部 sidecar），改 `ws_large` / `ws_es` 就要重算。

  按全部 sidecar 统计（clean/medium、3–20 s 的基础上，括号里是原来只看 cer ≤ 0.25 时的行数）：
  - 大语种：en 64.7 万（73.5 万）、fr 53.3 万（120.7 万）、es 76.1 万（132.2 万；es_es 21.1 万，占 28%），都还超过 50 万，训练行数不变。
  - 中日韩：zh_tw 14.4 万 + yue_hk 6.9 万 = 21.3 万（约 29 万）、ja 5.6 万（7.4 万）、ko 6.6 万（7.8 万）。
  - 其余小语种：ar 15.7 万（17.9 万）、de 19.6 万（23.0 万）、ru 3.2 万（3.8 万）。

  小语种的损失主要来自 cer 收紧；只看 SNR / DNSMOS（≥ 3 / ≥ 2）各语言只少 1–5%。这 30 个 locale 没有一行缺 snr / dnsmos_ovr，也没有 NaN。
- hifitts2 的 WER 过滤（2026-10-23，只在 `sources_t2a_ws_cv.yaml`）：`keep: wer ≤ data.quality.hifitts2.wer_max`（暂定 0.2，每行都有 wer）。manifest 共 1131 万行，3–20 s 的有 1090 万行，WER 分位数 p50 = 0、p90 = 0.107、p99 = 0.267；WER ≤ 0.2 的有 1062 万行（97.4%），远多于 300 万的 `max_records`，所以收紧只是换掉一部分行（当前 300 万行里约 8 万行被换掉）。阈值再收紧也不会少数据：WER < 0.1 还有 962 万行，< 0.05 还有 779 万行。它和 s20_ws 共用 `index_s20/hifitts2`，同样要等 s20_ws 停下再重建。
- 抽样种子 `sample_seed`（2026-10-23）：`max_records` / `max_hours` 截取的是按路径哈希排好的随机顺序的前 N 行，不是 manifest 的前面（music 6 个 manifest 各被选中 46.1–46.6%，每个文件前后半各占一半），但这个顺序是固定的，每次重建都是同一批。`data.source_defaults.sample_seed`（或单个源的 `sample_seed`）设成一个数字后，截取前先用 splitmix64(key, seed) 重新排序，换种子就换一批随机子集；`null` 是原来的顺序。holdout 仍按 `key % 1e6`，验证片段不变。没有上限的源种子不进指纹，不会重建；有上限但行数不满上限的源（freesound、audioset）内容不变，但指纹变了要重建一次。`t2a_10b_s20_ws_cv.yaml` 设了 `sample_seed: 1`，music 上限改成 180 万（可用 430 万，和 s20_ws 那批预计重叠约 47%）；zhizhou 500 万 / 880 万（约 57%）、hifitts2 300 万 / 1060 万（约 28%）。测试见 `check_max_records`。
- 语音静音补齐 `data.loader.silence_pad`（2026-10-23，`chrome/data/silence.py`，默认 `enabled: false`）：针对“短文本 + 长时长被拖慢”的推理问题。语音片段都是按自身长度截的，文本总是铺满窗口，模型学不到“说完就停”。开启后，每个 batch 打包关闭时剩下的空余行数（`max_tokens − 已用`，平均约 2%）按整秒分给 batch 里随机几条 `speech_*` 源的片段：每条加 1–3 s，且加长后的窗口 ≤ 1.6 倍原时长、≤ `audio.max_seconds`。语音本身不拉伸，静音默认 70% 放在后面（开头留 0–0.7 s）、15% 放在前面（结尾留 0–0.7 s）、15% 前后随机分，语音和静音相接的边做 20 ms 淡入淡出。加长秒数由 hash(seed, rank, batch_id) 决定，不消耗 sampler 的随机流，所以开或关时 batch 的组成、行、裁窗、caption dropout 完全一样，断点续训也能复现；关掉时 sampler 发 4 元组，和之前的训练逐位一致。验证集和 preview 从不补。在真实 ws_cv 索引上模拟 3000 个 batch：约 15% 的语音片段会被补，平均 +1.7 s，窗口倍数中位 1.2，batch 填充率从 97.9% 升到 99.8%。开关：`data.loader.silence_pad.enabled=true|false`；bench 会打印补齐的比例，导出的 wav 文件名带 `_pad<N>`。测试见 `check_silence_pad`。
- zhizhou 的质量阈值（2026-10-23，只在 `sources_t2a_ws_cv.yaml`）：`cer ≤ data.quality.zhizhou.cer_max`（0.24，s20_ws 是 0.25）且 `dnsmos ≥ data.quality.zhizhou.dnsmos_min`（2），缺 cer 或 dnsmos 的行照样通过（全表 2083 万行里有 1038 万行没有 cer，`chat2025` 那批 90% 缺失；3–20 s 里 41% 没有 dnsmos）。3–20 s、`bw_flag: ok` 的通过行数：只看 cer 0.25 时 926 万，cer 0.24 后 922 万，再加 dnsmos ≥ 2 后 880 万（去掉 41.6 万，普通话 4.5%、粤语 8.5%、闽南语 8.8%），仍远多于 500 万的 `max_records`，所以只是换掉一部分行。cer > 0.25 的行按条数 95.6% 是普通话，主要是 6 个字以内的短句；按比例看方言高得多（粤语中位数 1.0、闽南语 0.8），转写来自 paraformer，方言转写不可靠。它也和 s20_ws 共用 `index_s20/zhizhou`，要等 s20_ws 停下再重建。
  2026-10-28 再收紧：`bw_flag ∈ data.quality.zhizhou.bw_flag`（[ok, likely_8k]，新纳入电话带宽的 likely_8k）、`loudness_flag ∈ [normal, quiet, loud]`（排除 silence；抽样里没见到 loud，有的话也保留）、cer ≤ 0.22、dnsmos ≥ 2.2。按 10 万行抽样（文件 40 个位置各 2500 行）：bw_flag 为 ok 62% / inflated 25% / hf_limited 10% / likely_8k 2.4%，loudness_flag 为 normal 75% / quiet 25% / silence 0.1%，没有缺失（缺失的会被列表条件丢掉）。3–20 s 通过约 889 万行（旧规则抽样估 888 万，实际 880 万），likely_8k 占通过行约 3%；仍远超 500 万上限，只是换行。指纹 c0010d81df3414a9 → 2fc07445954890f2，zhizhou 要重建。
- 语言均衡 `data.loader.language_balance`（2026-10-28，`chrome/data/balance.py`，默认 `enabled: false`）：默认按训练行数混合，日语 0.58%、闽南语 0.14%，很容易被中英文淹没。开启后对匹配 `tasks`（`speech_*`）的每种语言（一个 task）做温度采样：在语音总占比不变的前提下，份额 ∝ 行数^alpha；同一语言内多个源仍按行数分，音乐 / 音效占比不变。`max_epochs` 限制被上调的语言在整个计划（`train.max_steps × world × grad_accum` 个 `max_tokens` 的 batch）内最多重复几轮，超出部分按同样的温度分给其他语言；任何语言都不会低于原来的份额。权重不进索引指纹，也不在 sampler 状态里，开关都不用重建，可直接续训。粤语（ws_yue_hk、cv_yue、cv_zh_hk）改成单独的 `speech_yue`（zhizhou 里的粤语行仍在 speech_zh），验证集的 ws / cv 组因此多一个 task，`loss/cv/speech_zh` 和 `loss/ws/speech_zh` 的组成会变。真实索引上 7 卡、accum 2、10 万步（约 398 条/步）：alpha 0.8 时 zh 35.8%→30.1%（2.3 轮）、en 25.5%→22.9%、yue 0.68%→1.27%、ja 0.58%→1.11%（5.4 轮）、ko 0.46%→0.93%、nan 0.14%→0.35%（7.2 轮），没有语言碰到 10 轮上限，抽 4000 个 batch 实测份额与目标一致；alpha 0.5 时小语种都被限在约 10 轮，zh 降到 21%。inspect 也会按开关打印份额和轮数。测试见 `check_language_balance`。
- 下一次实验的收紧（2026-10-28，`sources_t2a_ws_cv.yaml`）：
  - hifitts2 `wer_max` 0.2 → 0.18：3–20 s 的 1090 万行里约 1042 万通过（抽样 95.6%），仍远超 300 万上限，只是换行。
  - WorldSpeech 英语单独一档 `&ws_en` / `data.quality.ws_en`（cer ≤ 0.15，snr ≥ 8，dnsmos_ovr ≥ 2.5），法语仍用 `ws_large`（cer 0.2）。只算 `*train-*` 分片：cer 0.2 时 64.7 万行，0.15 时 57.6 万（en_us 52.8 万），仍超 50 万，各 locale 上限 ×0.868 重算（au 3156、jm 842、ke 11108、nz 548、sl 7263、us 457954、zm 19129）。保留行的 cer 分位数 p50 0.066 / p90 0.154，所以 0.15 大约去掉最差的 10%。
  - CV 英语没有 wer / cer 字段（朗读语音，没做 ASR 打分），只能按 `bw_flag` 过滤：全表 hf_limited 57.8 万、inflated 25.3 万、likely_22k 19.6 万、likely_16k 13.6 万、likely_8k 1.6 万、ok 1325、silence 17。`cv_en` 用 `data.quality.cv.en_bw_flag` 白名单排除 likely_8k 和 silence；它的 keep 覆盖了 `&cv` 的，所以重复写了 loudness_flag。
  - music `max_records` 1.8M → 1.5M。`sample_seed` 不变时截取顺序相同，1.5M 是现在 1.8M 的子集；要换一批就给 music 单独设 `sample_seed`。
  - `t2a_10b_s20_ws_cv.yaml` 的 `data.source_defaults.sample_seed` 1 → 2：所有有上限的源重新随机抽一批（与种子 1 的预计重合 ≈ 上限 / 合格行数：music ~35%、hifitts2 ~29%、zhizhou ~56%、cv_en ~17%），holdout 和验证片段不变。连同上面的收紧共 40 个源过期要重建（另有 11 个无上限且条件没变的 ws 源不动）；freesound / audioset 行数没到上限，内容不变但指纹变了也要重建一次。
- CommonVoice 的响度过滤（2026-10-28）：jsonl_chrome 更新后每行带 `loudness_flag`，`commonvoice_source`（`&cv`）加了 `keep: loudness_flag ∈ data.quality.cv.loudness_flag`（[normal, quiet, loud]，排除 silence 和 hot），16 个 cv_* 都继承。每个文件抽 10 处各 500 行：normal 82.7%、quiet 13.5%、loud 3.7%、silence 0.06%、hot 0.04%，没有缺失；silence 主要在 zh-CN（0.8%），hot 在 zh-CN（0.4%），所以几乎不减数据。preview 集里 14 个 CV 片段都是 normal / quiet，不受影响。16 个 cv_* 都要重建。
- keep 的丢弃按字段计数：`meta.json` 的 `drops` 里写 `keep:<字段>`（第一个不满足的字段，以前统一记作 `keep_filter`），因字段缺失而放行的行数记在 `keep_missing`，inspect 的 Dropped rows 一节也会显示。范围条件里 null、空字符串和 NaN 都算缺失，`allow_missing: false` 时丢弃（以前 NaN 会被当成通过）。
- `data.exclude` 进每个源的指纹。`t2a_10b_s20_ws` 的 exclude 仍是 `preview_set_s20.json`，这样运行中的 s20 读的 VR-Foley 索引原样复用；WorldSpeech 的 preview 片段取自 holdout（本来就不参与训练），只写进 `preview.set`（`preview_set_s20_ws.json`）。`t2a_worldspeech.yaml` 也用 `preview_set_s20.json`，筛出的行和 holdout 与训练索引一致。验证集用默认的 `max_total_clips` 2048（WorldSpeech 按一个组计，见上面的“验证分组”）。
- 时长下限可以按源设：源上写 `min_seconds: 3` 就覆盖 `audio.min_seconds`。指纹按实际生效的下限算，所以不写的源、或写的值和全局一致的源，指纹都不变。`t2a_10b_s20_ws` 把 `audio.min_seconds` 设为 3（语音源和推理、preview 都能到 3 s），music / freesound / audioset 显式写 `min_seconds: 4`，沿用 s20 的索引；hifitts2、zhizhou 会在 `index_s20` 原位重建，之后 `t2a_10b_s20` 配置会认为这两个索引过期。`t2a_worldspeech.yaml` 也是 3 s。

```bash
bash scripts/data/migrate_audio.sh migrate.dry_run=true                          # 只报告要转存 / 删除哪些分片
bash scripts/data/migrate_audio.sh migrate.locales=[yue_hk]                      # 转存一个语种，保留 parquet
bash scripts/data/migrate_audio.sh migrate.locales=[yue_hk] migrate.delete=true  # 再删掉它校验通过的 parquet
bash scripts/data/migrate_audio.sh migrate.workers=32 migrate.delete=true        # 全部 128 个语种
bash scripts/data/build_index.sh --config configs/data/t2a_worldspeech.yaml
bash scripts/data/inspect_data.sh --config configs/data/t2a_worldspeech.yaml
bash scripts/data/bench_loader.sh --config configs/data/t2a_worldspeech.yaml bench.output_dir=outputs/data/bench_ws
```

yue_hk 实测（2026-10-20，`max_seconds=15`，迁移前的旧流程：Arrow 在 `outputs/data/audio_arrow`、清单是 HF parquet）：169 个 train 分片、172,104 行，转存 17.4 GiB 用时 19 s（约 2 GB/s，32 进程）。建索引 91 s，留下 82,345 条训练行加 48 条验证行，共 297 h。丢弃：超过 15 s 的 72,935 条，`qa_risk_level=high` 的 16,560 条，短于 4 s 的 216 条。片段几乎都在 11–15 s，90% 需要补齐。loader 单进程 12 个 worker 跑到 7.8 batch/s、174 条/s，包填充率 97%。Opus 解码比读 wav 慢（同配置下 VR-Foley 五个源是 32 batch/s），但 10B 每步 3.4 s，仍有二十多倍余量。`resp` 里的 `[Cantonese][Cantonese]` 按原样保留。

**CommonVoice 26.0**（`scripts/data/prepare_commonvoice.sh`、`configs/data/sources_t2a_ws_cv.yaml`、`configs/train/t2a_10b_s20_ws_cv.yaml`）

- 原始清单：`${paths.commonvoice_raw}`（`ASR/jsonl/commonvoice_<locale>_26.0.resp.jsonl`），16 个 locale：ar de en es fr it ja ko nan-tw pt ru th yue zh-CN zh-HK zh-TW，共 340 万行。普通 JSONL，不需要转存：`path` 指向 mp3（32 / 48 kHz 单声道，libsndfile 1.2.2 直接解，约 3–4 ms/条），`duration` 和文件一致，`resp` 已是 `[SPEECH]: <d>[语言][方言][性别][年龄] 文本</d>`（性别、年龄可缺，和 zhizhou 同一写法）。只含 validated 子集，`set` 的 train / dev / test 全部拿来训练，验证集照常按路径哈希留出。没有 cer / dnsmos 之类的质量列，众包录音，音质不如 hifitts2。
- 方言标签对齐 WorldSpeech：原始 es 全标 `[Spanish][Peninsular]`（其中 35% 是墨西哥口音），en 全标 `[English][English]`，zh-HK 标 `[Cantonese][Hong Kong]`。`prepare_commonvoice.sh` 按说话人的 `accents` 字段改写 es / en 的方言标签（Mexican / Argentinian（Rioplatense）/ Chilean / Peninsular（西班牙本土，加那利群岛除外）；American / British / Indian / Canadian / Australian / South African / Scottish / Irish / Northern Irish / New Zealand / Welsh / Filipino / Hong Kong / Singaporean / Malaysian / Caribbean），口音为空、识别不了或多个口音互相矛盾时用通用标签 `[Spanish][Spanish]` / `[English][English]`；zh-HK 改为 `[Cantonese][Cantonese]`；其余 locale 原样复制。只改 `resp` 和 `dialect`，原标签留在 `dialect_cv`。输出到 `${paths.commonvoice_jsonl}`（`ASR/jsonl_chrome/`，含 `report.json` 映射计数），训练读这一份。
- 源：每个 locale 一个（`cv_<locale>`），锚点 `&cv` 带 `group: cv`、`columns: {caption: resp, duration: duration}`、`holdout_ppm: 2000`（`cv_ko` 只有 1.7k 行，用 20000），保证每种语言有二十条以上的 holdout。task 沿用 WorldSpeech 的 `speech_<lang>`，新增 `speech_it`、`speech_pt`、`speech_th`、`speech_nan`；zh-CN、zh-TW、yue、zh-HK 都记为 `speech_zh`。闽南语 `cv_nan_tw` 的 77% 短于 3 s，单独写 `min_seconds: 2`，其余 3 s。
- 配额（每种语言的 CommonVoice 部分）：en 20 万（hifitts2 + WorldSpeech 已有 350 万），de / fr / es 各 30 万，其余全部保留。2026-10-23 建索引（`index_s20`，32 进程共 237 s）后留下 1,583,291 条训练行、2,586 h，另有 6,588 条 holdout；在整个混合（1489 万条、40,708 h）里按行数占 10.6%、按时长占 6.4%（CV 平均 5.9 s，比其他语音短）。各源训练行数：en 200,000 / de 300,000 / fr 300,000 / es 300,000 / it 189,352 / ru 43,099 / zh_cn 45,193 / th 43,108 / ar 38,915 / pt 32,943 / ja 27,571 / nan_tw 19,853 / zh_hk 15,961 / yue 14,673 / zh_tw 11,108 / ko 1,515。除配额截掉的部分外，丢弃的几乎都是 `too_short`。
- 并入训练：`t2a_10b_s20_ws_cv.yaml` 继承 `t2a_10b_s20_ws.yaml`，源列表 `sources_t2a_ws_cv.yaml` 把 `sources_t2a_ws.yaml` 整份照抄（列表会被替换，不会合并，两份要一起改），后面加 16 个 `cv_*`。`index_root` 和 `data.exclude` 不变，s20_ws 的索引原样复用，只新建 `cv_*`。验证集多一个 cv 组 256 条（13 种语言，每种约 20 条）。`preview.set` 用 `preview_set_s20_ws.json` 的 32 条加 14 条 CommonVoice holdout，每种语言一条（`cv en british`、`cv es mexican`、`cv minnan` 等），GT 导出在 `outputs/eval/preview_gt_s20_ws_cv/`。Qwen3-ASR 不支持闽南语，`preview_cv_minnan` 的 ASR 结果记为 unknown，没有参考意义。

```bash
bash scripts/data/prepare_commonvoice.sh
bash scripts/data/build_index.sh --config configs/train/t2a_10b_s20_ws_cv.yaml data.build.workers=32
bash scripts/data/inspect_data.sh --config configs/train/t2a_10b_s20_ws_cv.yaml
bash scripts/train/dump_preview_gt.sh configs/train/t2a_10b_s20_ws_cv.yaml --out outputs/eval/preview_gt_s20_ws_cv
bash scripts/train/train_t2a.sh configs/train/t2a_10b_s20_ws_cv.yaml
```

### VR-Foley 五个源的实测（2026-10-12）

| 源 | 任务 | 清单行数 | 训练行 | 验证行 | 小时 | caption token p50 / p95 | 权重 | 按时长占比 |
|---|---|---|---|---|---|---|---|---|
| music | 音乐 | 4,322,339 | 4,300,539 | 2,201 | 11,936 | 151 / 167 | 0.9 | 9.9% |
| freesound | 音效 | 424,648 | 424,422 | 213 | 1,177 | 90 / 160 | 0.35 | 3.9% |
| audioset | 音效 | 490,000 | 489,540 | 279 | 1,356 | 141 / 222 | 0.35 | 3.9% |
| hifitts2 | 英文语音 | 11,311,053 | 8,648,398 | 4,349 | 23,649 | 41 / 61 | 3.5 | 38.1% |
| zhizhou | 中文语音 | 20,828,636 | 7,006,825 | 3,582 | 15,577 | 39 / 59 | 5.0 | 44.2% |

- 配比改成每个源自己的 `max_records`（music 90 万 / freesound 35 万 / audioset 35 万 / hifitts2 350 万 / zhizhou 500 万）。改数字后必须重建该源索引。zhizhou 全是 16 kHz（8 kHz 以上没有能量），按时长仍会偏多，S2 定配比时要重点看。
- 主要丢弃：zhizhou 的 keep 条件（`bw_flag=ok`、`cer≤0.3`）去掉 866 万条，短于 4 s 的 377 万条；HiFiTTS-2 超过 15 s 的 172 万条、短于 4 s 的 93 万条；音乐 caption 超过 512 token 的约 2 万条。
- 语音 88% 的片段是补齐的（平均补约 0.5 s 静音）；音乐、FreeSound、AudioSet 99% 是 10 s。
- 索引共 9.3 GB。五个源 64 进程 6 分钟建完；改成 64 MB 分块、`encode_batch_fast` 之后，FreeSound 从 77 s 降到 21 s。瓶颈是 caption 分词，不是 JSON 解析。
- loader 单进程 12 个 worker：32 batch/s、665 条/s，包的填充率 96%，各源实际占比和权重一致，约 4000 条里没有解码失败。读数据不会是瓶颈；在线 VAE 编码才是（15 s 立体声 fp32 约 148 ms，和 10B DiT 每条样本一步的计算量相当）。S2 实测：10B 每步 3.4 s 里 VAE 占 0.93 s（见「S2 训练框架」的实测）。

### 其它

- `configs/eval/preview_set.json` 共 18 条，从 VR-Foley 复制而来：音乐 3 条，英文语音 2 条，中文语音 9 条（普通话男女各年龄段、四川话、粤语、台湾腔、耳语、唱歌），FreeSound 2 条，AudioSet 2 条（鸟叫、雨声）。建索引时这些路径会被排除。对齐检查只用其中 8 条，见 `configs/vae/h3_frozen.yaml` 的 `clip_labels`。
- 16 kHz 的语音库升到 32 kHz 后，8 kHz 以上没有能量，配比过大会拉低高频。

## S2 训练框架（已实现）

分四层，每层只经一个接口和别的层打交道；扩展时只动一层：

| 层 | 位置 | 管什么 | 扩展方式 |
|---|---|---|---|
| Task | `chrome/tasks/` | 数据、条件怎么来（VAE / 文本 / packing）、loss、preview 渲染什么 | `@register_task("名字")`，配置 `task.kind`。S4 蒸馏、S5 视频各加一个 |
| Layout | `chrome/dit/layout.py` | 一条样本往 packed 序列里放哪些段（`[text \| audio L \| audio R]`） | `@register_layout`，配置 `layout.kind`。S5 加视频段，packer 和 DiT 不动 |
| Parallel | `chrome/train/parallel.py` | 模型怎么物化、初始化、包装、梯度怎么同步 | `ddp` / `fsdp`（`shard_size` 设了就是 HSDP），配置 `train.parallel` |
| Trainer | `chrome/train/trainer.py` | 优化器、LR、EMA、梯度累积、日志、验证、preview、checkpoint、续训 | 与任务无关，一般不用改 |

另外 `chrome/flow/sampler.py`（采样器注册）、`chrome/text/`（编码器注册）、`chrome/pipeline/t2a.py`（推理）各自独立。

`Task` 要实现的方法：`build_model`（在 meta device 上调用，冻结的部分在这里冻结）、`init_model`、`train_loader(rank, world, state)`、`val_loader`、`prepare(batch)`（返回模型输入、样本数、填充率、各阶段耗时）、`loss(model, inputs, generators)`（返回总 loss、每样本 loss、按组 loss）。可选：`grad_groups`（日志里分组看梯度范数）、`preview_items`、`preview`。latent 缓存以后只改 `T2ATask.prepare`。

**模型构建流程**：在 meta device 上建模型（10B 建好约 1 s，不占内存）→ `parallel.setup` 先分片（FSDP），再 `to_empty` 物化，再用同一个种子调用 `init_weights`。`init_weights` 覆盖所有参数和 buffer（RoPE 频率、text stats 也在里面），并且能处理 DTensor，所以 meta 上初始化和直接在设备上初始化结果一样（有单测）。

**FSDP2 的设定**（`fully_shard`，`MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32, cast_forward_inputs=False)`）：

- 每个 refiner block 和主干 block 各是一个分片单元，root 最后分片。fp32 主权重、梯度、Adam 状态都按分片存，计算用 bf16。
- `cast_forward_inputs=False`：RoPE 位置是 fp64、时间步要全精度，不能被自动转成 bf16。
- root 也设 `reshard_after_forward=True`：否则 no-grad 前向（验证、preview）之后，root 会一直留着已经 gather 的旧权重，EMA 换权重和下一次优化器更新都看不到。验证、preview、EMA 换权重前后还会显式 `parallel.reshard()`。
- 所有 rank 的前向次数必须一样（每次前向都有 all-gather）。验证集在各 rank 上分得不均时，batch 少的 rank 补跑重复的前向；preview 平均分到各 rank，不够的用最后一条补齐。
- EMA 只存本 rank 的分片（fp32），存盘时包成 DTensor。preview 用 `ema.swapped()` 临时换上 EMA 权重。
- HSDP：`shard_size=S` 时建 `("replicate","shard")` 二维 mesh，日志打 `hsdp R×S`。多机时设成 8，分片只在机内做，机间做数据并行。
- 梯度裁剪自己实现：各 rank 算本地平方和，在分片组上 all-reduce，再统一缩放。

DDP 设 `broadcast_buffers=False`，验证和 preview 走未包装的模型（DDP 每次前向都会同步 buffer，各 rank 次数不同时会卡住）。

**Checkpoint 格式**（`chrome/train/checkpoint.py`）：

```text
<run_dir>/config.yaml  log.jsonl  samples/step_*/
<run_dir>/checkpoints/latest                       最新一个完整的 step 目录名
<run_dir>/checkpoints/step_0001000/
    state/                torch.distributed.checkpoint（DCP）：model、ema（完整 model state，含 buffer）、optimizer
    trainer.pt            scheduler、step、dit 配置、并行方式、world size（rank 0 最后写，有它才算完整）
    data_rank*.pt         每个 rank 的 sampler 状态
    ema.safetensors       可选：train.export=ema 或 export_t2a.sh 导出的单文件 fp32 权重
```

DCP 加载时会自动重新分片，所以换卡数、DDP 和 FSDP 互换都能续训。单进程推理直接读 `state/`（不建进程组时 DCP 走 no_dist 模式），不必先导出。`load_weights` 优先读 `<weights>.safetensors`，没有就读 `state/[weights]`。`train.init_from` 只拿权重开新 run（不带优化器和数据状态），可以是 run 目录、step 目录或 .safetensors 文件。

**日志**（每 `log_every` 步，各 rank 平均）：loss（总体和每个源）、LR、梯度范数（总的和 `condition_proj` / `adaln` 分组）、每步秒数，拆成 `data`（等 loader）、`cond`（再分 `vae` / `text` / `pack`）、`model`（前向 + 反向）、每 rank 条数、填充率、显存峰值。`log.jsonl` 每条记录带 `batch_id`，可以和续训前后逐条对照。

### 实测（2026-10-13，单机 8 卡，每卡 140 GB）

条件阶段的耗时几乎全是 audio VAE：一个 16k 行的包（约 188 s 音频，按长度分 8 组编码）编码约 0.93 s；文本从缓存读约 10 ms，packing 约 3 ms。

| 跑法 | 结果 |
|---|---|
| tiny，500 条，DDP 8 卡，600 步（`t2a_smoke`） | train loss 1.26 → 0.33，val 0.39；preview 在 `outputs/train/t2a_smoke/samples/` |
| 端到端检查（`check_t2a_smoke.sh`，约 200 s） | 同一份初始权重下 DDP 和 FSDP 每步 loss 的相对差最大 4.4e-4，val 相对差 7e-5；FSDP 在第 10 步中断后续训，batch 完全相同，loss 相对差 2.1e-5；HSDP 2×2 和 `text_norm=stats` 都能训；从 `state/` 推理和从导出权重推理逐位相同 |
| 1.32B，FSDP 8 卡，16k token/卡 | 显存峰值 9.3 GB；稳定 1.57 s/步，其中 model 0.62 s、VAE 0.90 s（VAE 占 57%）；20 步 loss 1.23 → 0.53，val 0.53；checkpoint 写 7 s |
| 10.82B，FSDP 8 卡，16k token/卡，激活重算 | 显存峰值 34.8 GB；稳定后 3.4 s/步，其中 model 2.4 s、VAE 0.93 s；每卡约 20 条，填充率 0.97；第一步 31 s（预热）；10 步 loss 1.26 → 0.81；checkpoint 162 GB，写 41 s |
| 10.82B，关掉激活重算 | 显存不够（OOM）。保持 `gradient_checkpointing: true` |

10B 的 model 部分约 6.0e14 FLOP / 2.4 s，即每卡约 250 TFLOPS（不算重算）。在线 VAE 串行占了 10B 步时的 27%、1B 的 57%；做 latent 缓存或把 VAE 编码挪到另一个 stream 和 DiT 重叠，10B 约快 1.4 倍，1B 约快 2.5 倍。1B 消融前最值得先做这一项。

## 目录

已有：

```text
Chrome-10B/
├── skills.md
├── requirements.txt
├── docs/chrome_pipeline.html         本工程链路说明（数据处理 / VAE / DiT / RoPE / 条件）
├── docs/minimax_h3_analysis.html     H3 分析笔记
├── docs/training_stability.html      训练稳定性：1B 后期发散复盘、监控指标、告警手册
├── chrome/
│   ├── spec.py                       AudioSpec：秒 ↔ 采样点 ↔ 帧 ↔ 行
│   ├── config.py                     load_config：_base_ 继承 + 插值 + 命令行覆盖
│   ├── codec/
│   │   ├── audio_vae.py              AudioVAEConfig、ChromeAudioVAE
│   │   ├── whitening.py              LatentStats
│   │   ├── h3_io.py                  读 bundle / diffusers，导出为 diffusers
│   │   └── modules/                  conv、activations、alias_free、encoder、attn_proj、gaussian、bigvgan
│   ├── data/
│   │   ├── audio_io.py               read_audio、read_audio_window、resample（核缓存）、to_stereo、limit_peak、load_audio、save_audio
│   │   ├── manifest.py               JSONL / Parquet 清单：列名候选、keep 过滤、分块、伴生表 join
│   │   ├── blobs.py                  Parquet 内嵌音频 → Arrow 转存 / 原地迁移，`<文件>.arrow#<行>` 引用的读取
│   │   ├── captions.py               H3 tokenizer 加载、caption → ids、NULL_CAPTION
│   │   ├── index.py                  LengthPolicy、SourceSpec、并行建索引、SourceIndex
│   │   ├── sampler.py                MixtureBatchSampler（加权混合、token 打包、续训）、验证集用的固定 batch
│   │   ├── dataset.py                T2ADataset、BadAudioList
│   │   ├── batch.py                  collate_t2a、encode_waves（等长分组编码）
│   │   ├── loader.py                 build_train_loader、build_val_loader
│   │   └── cli.py                    build / inspect / bench
│   ├── text/
│   │   ├── base.py                   TextEncoder 接口、注册表、build_text_encoder
│   │   ├── qwen.py                   截断的 Qwen3-VL（前 N 层，末层不过 norm）
│   │   ├── random.py                 固定随机表（单测、空跑）
│   │   └── cache.py                  CachedTextEncoder：内存 LRU → 磁盘 → 编码器（懒加载）
│   ├── dit/
│   │   ├── config.py                 DiTConfig（预设的 schema；text_norm / text_clip）
│   │   ├── packing.py                Segment、pack：多样本拼一条 varlen 序列，补到 64 的倍数
│   │   ├── layout.py                 Layout 注册表；T2ALayout = [text | audio L | audio R]
│   │   ├── rope.py                   MMRoPE、StereoW（两耳的 w）
│   │   ├── adaln.py                  PerLayerAdaLN / SharedAdaLN、AdaLNTable
│   │   ├── attention.py              varlen 注意力（flash / sdpa）
│   │   ├── layers.py                 DiT block、token refiner
│   │   └── model.py                  ChromeDiT（init_weights、shard_units、set_text_stats）
│   ├── flow/
│   │   ├── schedule.py               shift、TimestepSampler、inference_sigmas
│   │   ├── objective.py              x_σ、v = ε − x0
│   │   └── sampler.py                Sampler 注册表、EulerSampler
│   ├── tasks/
│   │   ├── base.py                   Task 接口、注册表、Generators / LossOutput / Prepared
│   │   └── t2a.py                    T2ATask、encode_t2a、t2a_flow_loss
│   ├── pipeline/t2a.py               T2APipeline：from_run、generate（CFG、每条独立种子）
│   ├── train/
│   │   ├── dist.py                   torchrun 环境、单进程退化、all_reduce_max
│   │   ├── parallel.py               DDPParallel、FSDPParallel（含 HSDP）、分片 EMA
│   │   ├── checkpoint.py             run 目录、DCP 存取、load_weights、export_weights
│   │   ├── trainer.py                与任务无关的 Trainer
│   │   └── cli.py                    train / infer / text-cache / export
│   ├── eval/recon.py                 si_sdr、mel_l1、log_stft_l1、highband_ratio、stereo_report、clip_metrics
│   └── eval/stability.py             各 t 下的 AdaLN 调制幅度、Adam 能量分布、grad_norm 趋势（diagnose_t2a.sh）
├── configs/
│   ├── _base_/{audio_spec,paths}.yaml
│   ├── vae/model_h3.yaml             H3 VAE 结构，键名对应 AudioVAEConfig 的字段
│   ├── vae/h3_frozen.yaml            冻结的 H3 VAE + 对齐检查参数
│   ├── data/t2a_base.yaml            数据管线参数（索引、长度、loader、验证集、bench）
│   ├── data/sources_vrfoley.yaml     VR-Foley 的五个数据源和权重
│   ├── data/sources_worldspeech.yaml WorldSpeech 各语种（qa_sidecar 清单 + data/ 下的 Arrow 音频），t2a_worldspeech.yaml 单独使用
│   ├── data/sources_t2a_ws.yaml      VR-Foley 五个源 + WorldSpeech 9 种语言的 30 个 locale（t2a_10b_s20_ws 用）
│   ├── data/sources_t2a_ws_cv.yaml   sources_t2a_ws.yaml + CommonVoice 16 个 locale（t2a_10b_s20_ws_cv 用）
│   ├── dit/{tiny,1b,10b}.yaml        DiT 预设
│   ├── text/{qwen3vl_32b,random}.yaml
│   ├── train/t2a_base.yaml           task / layout / flow / train / preview / infer / text_cache 全部参数
│   ├── train/t2a_smoke.yaml          tiny + 500 条，DDP
│   ├── train/t2a_1b.yaml             1B 消融基线，FSDP
│   ├── train/t2a_1b_s20_ws_cv.yaml   1B，20 s 多语言（数据与 t2a_10b_s20_ws_cv 一致），从 t2a_1b step 100k 的 EMA 续训
│   ├── train/t2a_10b.yaml            10B，FSDP（多机时 shard_size=8 即 HSDP）
│   ├── train/t2a_10b_s20.yaml        10B，20 s，从 t2a_10b 的 EMA 初始化
│   ├── train/t2a_10b_s20_ws.yaml     10B，20 s，加入 WorldSpeech，从 t2a_10b_s20 的 EMA 初始化
│   ├── train/t2a_10b_s20_ws_cv.yaml  10B，20 s，再加入 CommonVoice，从 t2a_10b_s20_ws 的 EMA 初始化
│   └── eval/preview_set{,_s20,_s20_ws,_s20_ws_cv}.json
├── scripts/
│   ├── env.sh                        PYTHON、PYTHONPATH
│   ├── vae/check_h3_parity.sh
│   ├── data/{migrate_audio,repack_audio,prepare_commonvoice,build_index,inspect_data,bench_loader,check_data_pipeline}.sh
│   ├── data/export_worldspeech_jsonl.sh  WorldSpeech → 每个 locale 一个 CV 风格 jsonl（path 为 arrow 引用）；--check 用 jsonl 重建索引并与 index_s20 比对
│   ├── text/cache_text.sh            预填文本缓存 + 写 stats.safetensors
│   ├── text/cache_text_multi.sh      多卡并行预填（每卡一个分片，text_cache.shards / shard）
│   ├── dit/check_t2a_stack.sh        S2 单测（CPU 即可）
│   ├── train/train_t2a.sh            torchrun 启动，单机 / 多机
│   ├── train/export_t2a.sh           checkpoint → 单文件 safetensors
│   ├── train/check_t2a_smoke.sh      S2 端到端检查（8 卡）
│   ├── train/diagnose_t2a.sh         训练稳定性诊断（CPU，读 checkpoint + log.jsonl）
│   └── infer/infer_t2a.sh
├── tests/{test_h3_parity,test_data_pipeline,test_t2a_stack,test_t2a_e2e,test_stability}.py
└── outputs/                          运行产物；数据索引 outputs/data/index/，文本缓存 outputs/text_cache/，训练 outputs/train/

## 配置和脚本约定

- 配置用 OmegaConf。`_base_` 可以是单个路径或列表，按顺序合并，自身最后合并；然后应用命令行的 `key=value` 覆盖，再解析 `${...}` 插值。
- 配置里的相对路径从 `Chrome-10B/` 根目录算起。脚本先 `cd` 到根目录再 `source scripts/env.sh`，所以从哪里调用都可以。
- 每个脚本的头部都写可以直接复制运行的命令。额外参数原样透传成配置覆盖。
- 外部路径只写在 `configs/_base_/paths.yaml` 里：H3 权重根目录、两种 VAE 目录、文本编码器、tokenizer、DiffSynth、VR-Foley、音频数据根目录、preview 清单、输出目录、数据索引目录。
- 列表里有 `${...}` 插值时写成块列表（`- ${paths.x}`）。写成 `[${paths.x}]` 时 YAML 会把 `{` 当成映射，解析失败。

## 已知坑

- 系统自带的 `python3` 没有 safetensors，要用 ovi 环境（`scripts/env.sh` 里的 `PYTHON`）。
- 直接 `import diffsynth` 会经 `diffsynth/core/loader/config.py` 去导入 modelscope，而 ovi 里没装。对齐检查的做法是：在 `sys.modules` 里放空的 `diffsynth`、`diffsynth.core`、`diffsynth.models` 和一个 `diffsynth.core.attention`（einops 重排加 SDPA），然后只加载 `minimax_h3_audio_vae.py` 这一个文件。DiffSynth 加载权重前，`pre_block.attn.{q_bias,v_bias,zero_k_bias}` 要加 `.weight` 后缀。
- 官方 bundle 的 `MiniMaxH3AudioVAE` 只暴露 `decode`；要编码，得手动走 `.model` 的 `encoder → pre_block → mean_proj`。
- 做对齐时要关掉 TF32。打开时 decode 对比官方的误差是 1.1e-3，encode 对比 DiffSynth 是 4.9e-2；关掉后都在 1e-4 以内。
- GAN 解码器的重建质量要看频谱指标（mel_l1），不要看 SI-SDR。
- VAE 批量编码只能拼等长片段。补零后一起编码，被补的片段最后约 10 帧 latent 会变（编码器的感受野伸进了补零区）。
- H3 tokenizer 必须经 `AutoTokenizer.from_pretrained(目录)` 加载，直接读 `tokenizer.json` 会把 `<d>` 拆开，id 全错。
- 建索引的时间主要花在 caption 分词上；用 `encode_batch_fast`（不算 offset），速度约 2.7 倍，id 完全相同。
- FSDP 下所有 rank 的前向次数必须相同，否则卡在 all-gather 直到超时（`train.dist_timeout_minutes`）。任务里新加的验证、preview 逻辑都要按这个补齐。
- FSDP 的 `MixedPrecisionPolicy` 默认会把前向输入转成 bf16，RoPE 位置和时间步会因此丢精度，所以要设 `cast_forward_inputs=False`。
- root 模块不 reshard 的话，no-grad 前向之后会一直留着 gather 好的旧权重，EMA 换权重会失效。
- 10B 关掉激活重算会 OOM（16k token/卡）。
- 带 `log.jsonl` 的 run 目录重跑同一命令会续训（`train.resume=auto`）；要从头开始，加 `train.resume=null` 或换 `train.run_name`。
- 恒定 lr 2e-4 的 1B 在 94k 步后发散：σ → 1 时的 AdaLN 调制涨到约 400，梯度 99.96% 集中在 `final_layer.audio_out`。`grad_clip` 挡不住（Adam 对梯度尺度不敏感）。现在的 1B 配置改用余弦 lr 加 `keep_every` 里程碑；要盯 `mod/final_shift_t0`、`gn/final_layer`、`loss_sigma/*`，并用 `scripts/train/diagnose_t2a.sh` 检查。详见 `docs/training_stability.html`。
- 那次 1B 只留下了 step 100000，而它已经在发散区里（grad_norm 约 13；EMA 0.999 只平均约 1k 步）。从它的 EMA 续训时，第 1 步 grad_norm 约 12，几乎全在 `gn/final_layer`。
- `WorldSpeech/jsonl_chrome/` 里的数值保留 3 位小数。cer / snr / dnsmos_ovr 舍入后，过阈值的结果会变，所以从这份 jsonl 建的 ws_* 索引和 `index_s20` 约有 0.4% 的行不同。需要逐行一致时，用 `--decimals -1` 导出全精度版本。
- `outputs/text_cache/52d74b8f6762` 被误删过约 22% 的前缀目录（2026-11-05），1B / 10B 多语言混合约有 25% 的 caption 要重新编码。缺口用 `cache_text_multi.sh` 补；`stats.safetensors` 还在，补的时候加 `text_cache.stats_captions=0`，不要覆盖它。

## 环境与命令

用 conda 环境 `ovi`（torch 2.6、torchaudio 2.6、omegaconf 2.3），依赖见 `requirements.txt`。

```bash
cd Chrome-10B

# S0：H3 Audio VAE 对齐检查（约 15 秒，单卡）
CUDA_VISIBLE_DEVICES=0 bash scripts/vae/check_h3_parity.sh

# 只跑一条 4 秒的音频，输出另放一处
CUDA_VISIBLE_DEVICES=0 bash scripts/vae/check_h3_parity.sh parity.clip_seconds=4 parity.clip_labels='[solo piano]' parity.output_dir=outputs/vae/parity_smoke

# 换解释器
PYTHON=/path/to/python bash scripts/vae/check_h3_parity.sh

# S1：数据管线自检（合成音频，CPU，约 25 秒）
bash scripts/data/check_data_pipeline.sh

# 建索引：没变的源自动跳过；只重建某个源
bash scripts/data/build_index.sh
bash scripts/data/build_index.sh data.only=[zhizhou] data.build.force=true

# WorldSpeech 导出 jsonl（训练仍读 qa_sidecar parquet + blobs）；再用 jsonl 重建指定索引，与 index_s20 比对
bash scripts/data/export_worldspeech_jsonl.sh
bash scripts/data/export_worldspeech_jsonl.sh --check ws_ar_bh ws_en_us

# 每个源的行数、时长、丢弃原因、长度分布、混合后的占比和 epoch 数
bash scripts/data/inspect_data.sh inspect.world_size=64 inspect.steps=300000

# loader 吞吐，顺便写出几条音频和 caption 到 outputs/data/bench/ 试听；加 VAE 编码要一张空闲的卡
bash scripts/data/bench_loader.sh
CUDA_VISIBLE_DEVICES=0 bash scripts/data/bench_loader.sh bench.vae=true

# S2：单测（CPU，约 15 秒）和端到端检查（8 卡，约 200 秒；--keep 保留产物）
CUDA_VISIBLE_DEVICES="" bash scripts/dit/check_t2a_stack.sh
bash scripts/train/check_t2a_smoke.sh --keep

# 预填文本缓存并写 text stats（一张卡，第一次会加载 Qwen3-VL-32B/50）
CUDA_VISIBLE_DEVICES=0 bash scripts/text/cache_text.sh configs/train/t2a_smoke.yaml
# 多卡并行补缓存（只补缺的；保留现有 stats.safetensors）
GPUS=0,1,2,3,4,5,6 bash scripts/text/cache_text_multi.sh configs/train/t2a_1b_s20_ws_cv.yaml text_cache.stats_captions=0 text_cache.batch=256

# 训练：默认用所有可见卡；同一命令重跑即续训
bash scripts/train/train_t2a.sh configs/train/t2a_smoke.yaml                                   # tiny，500 条，DDP
bash scripts/train/train_t2a.sh configs/train/t2a_smoke.yaml train.parallel.kind=fsdp train.run_name=t2a_smoke_fsdp
bash scripts/train/train_t2a.sh configs/train/t2a_1b.yaml                                      # 1B，FSDP
bash scripts/train/train_t2a.sh configs/train/t2a_1b.yaml dit.adaln=shared train.run_name=t2a_1b_shared
bash scripts/train/train_t2a.sh configs/train/t2a_1b.yaml dit.text_norm=stats dit.text_clip=8 train.run_name=t2a_1b_stats
bash scripts/train/train_t2a.sh configs/train/t2a_1b_s20_ws_cv.yaml                            # 1B 多语言续训，60k 步
bash scripts/train/train_t2a.sh configs/train/t2a_10b.yaml data.loader.subset=100 train.max_steps=20 train.run_name=t2a_10b_dry
bash scripts/train/train_t2a.sh configs/train/t2a_10b.yaml                                     # 10B，单机 8 卡 FSDP
# 多机（每台机器各跑一次，NODE_RANK 不同）：机内分片、机间复制（HSDP）
NNODES=4 NODE_RANK=0 MASTER_ADDR=10.0.0.1 bash scripts/train/train_t2a.sh configs/train/t2a_10b.yaml train.parallel.shard_size=8

# 推理（直接读分片 checkpoint，默认 latest 的 EMA）
CUDA_VISIBLE_DEVICES=0 bash scripts/infer/infer_t2a.sh outputs/train/t2a_smoke 'infer.prompts=["Heavy rain on a tin roof."]'
CUDA_VISIBLE_DEVICES=0 bash scripts/infer/infer_t2a.sh outputs/train/t2a_smoke infer.prompt_file=configs/eval/preview_set.json infer.steps=30

# 导出单文件 fp32 权重：<run>/checkpoints/<step>/ema.safetensors
bash scripts/train/export_t2a.sh outputs/train/t2a_10b
bash scripts/train/export_t2a.sh outputs/train/t2a_10b --checkpoint 2000 --weights model

# 训练稳定性诊断（CPU）：grad_norm 趋势、各 t 下的 AdaLN 调制幅度、Adam 能量分布；自检约 3 秒
bash scripts/train/diagnose_t2a.sh outputs/train/t2a_1b --optimizer
bash scripts/train/diagnose_t2a.sh outputs/train/t2a_10b_s20_ws_cv --weights model
python tests/test_stability.py
```

在代码里使用：

```python
from chrome.codec import load_h3_audio_vae

vae = load_h3_audio_vae("/mnt/data04/480634/public/2_CKPT/3_PreTRAINED/MiniMax-H3/FL2VA/audio_vae", device="cuda")
latent = vae.encode_audio(wave)      # [2, N] -> [2, 32, T]，已白化
wave_rec = vae.decode_audio(latent)  # [2, 32, T] -> [2, T*800]
```
