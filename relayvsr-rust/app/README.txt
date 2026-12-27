VSR Studio for macOS — RelayVSR + SeedVR2 + Apple HQ4 三路线视频超分工作台

0. 超分路线选择
   App 顶部可切换 3 种内嵌超分路线：
   - RelayVSR（4× / 2×）：快速视频超分，W8A8 / BF16，支持 2× 快速模式。
   - SeedVR2（任意分辨率 / 1× / 2× / 自动 / 自定义）：视频与图像恢复/超分，
     支持时空 VAE tiling、任意比例（如 3.5x）、1080 最短边等；2× 速度较慢、内存占用高。
   - Apple HQ4（原生 4× + 插帧）：无需模型权重，使用 VideoToolbox VTFrameProcessor
     做 HQ 4× 超分（macOS 26+，输入每边 ≤1920）与帧率转换插帧（2×/3×/5×，macOS 15.4+）。

1. 权重 / 模型（统一目录）
   三个引擎共用统一模型根目录，默认 ~/VSRStudio/models（环境变量 VSR_MODELS_DIR 可覆盖）：
     ~/VSRStudio/models/RelayVSR/                  RelayVSR 权重
     ~/VSRStudio/models/SeedVR2/seedvr2-3b-8bit/   SeedVR2 8-bit 模型（transformer/、vae/）
   App 的“模型目录（统一根目录）”区域可选择/打开根目录，并按当前路线一键下载：
     - RelayVSR 路线：下载 RelayVSR 权重（约 15 GB，从 hf-mirror 下载后自动生成 W8A8）
     - SeedVR2 路线：下载 SeedVR2 8-bit（约 4.4 GB）
     - Apple HQ4 无模型文件，由系统管理
   RelayVSR W8A8 只需下面 3 个文件，BF16 另需 generator_bf16：
     generator_w8a8.safetensors   4.6 GB   int8-only W8A8 权重；--gen w8a8 优先加载
     decoder_fp32.safetensors     122 MB   解码器（加载时转 fp16）
     prompt_bf16.safetensors      4 MB     文本条件权重
     generator_bf16.safetensors   9.3 GB   bf16 生成器；--gen bf16、现场量化 W8A8 需要
   命令行也可指定/下载：--weights DIR、relayvsr-mac --download-weights；旧版
   ./weights、~/Downloads/RelayVSR/weights、~/models/seedvr2-3b-8bit 仍会自动回退兼容。

   Apple HQ4 无需任何权重；HQ4 需要 macOS 26+ 且 Apple ML 模型已下载。

2. 使用 App
   把 .mp4 / .mov（SeedVR2 也支持 .png / .jpg）拖入窗口，或点“选择文件…”。
   RelayVSR：选择 W8A8/BF16、4×/2×、快速 2×（仅 2×）、window、CRF、seed，点“开始超分”。
   SeedVR2：选择量化、分辨率（1×/2×/自动/自定义）、颜色校正、
            VAE tiling、低内存、时序 chunk/overlap、seed，点“开始超分”。
   Apple HQ4：选择 HQ 4× 超分开关、插帧倍数（关/2×/3×/5×）、CRF（默认 10），点“开始超分”。
   默认输出到：
     ~/Downloads/<原名>_x<缩放>_r.<原扩展名>（RelayVSR）
     ~/Downloads/<原名>_seedvr2_<分辨率>.<原扩展名>（SeedVR2）
     ~/Downloads/<原名>_hq4x[_<N>x].mp4 或 _interp<N>x.mp4（Apple HQ4）
   seed 可点“随机”立即换值，或勾选“每次随机”每次运行自动换值（1…999999999）。
   “命令形式”区域显示当前参数对应的完整命令，可一键复制。

3. 命令行
   /Applications/VSRStudio.app/Contents/MacOS/relayvsr-mac input.mp4 output.mp4 \
     --weights ~/VSRStudio/models/RelayVSR --gen w8a8 --scale 4 \
     --window 16 --seed random --crf 18
   /Applications/VSRStudio.app/Contents/MacOS/relayvsr-mac --download-weights
   /Applications/VSRStudio.app/Contents/MacOS/seedvr2-mac --video-path input.mp4 \
     -o output.mp4 --model ~/VSRStudio/models/SeedVR2/seedvr2-3b-8bit -r 1x --seed 42 --profile
   /Applications/VSRStudio.app/Contents/MacOS/seedvr2-mac --download-model \
     --model AbstractFramework/seedvr2-3b-8bit
   /Applications/VSRStudio.app/Contents/MacOS/hq4-mac input.mp4 out.mp4 --hq4 --interp 2 --crf 10
   pkg 安装后也可直接用 /usr/local/bin/{relayvsr,relayvsr-mac,seedvr2,hq4,hq4-mac}。
   三个引擎均为单一 Rust 二进制，视频抽帧/编码/音频 remux 已内置于对应二进制。
   RelayVSR 选项：--gen w8a8|bf16、--scale 4|2、--fast（仅 2×）、--window N、--limit N、
         --seed S|random、--crf N、--noise file.f32、--weights dir、
         --shader path、--png-io、--keep。
   SeedVR2 选项：--model/-m、--quantize/-q、--resolution/-r（1x/2x/auto/像素/3.5x）、
         --color-correction wavelet|lab|off、--vae-tiling/--no-vae-tiling、
         --temporal-chunk-size、--temporal-chunk-overlap、--low-ram 等，详见 --help。
   HQ4 选项：--hq4（默认开）、--no-hq4、--interp 1..16、--crf N（默认 10）、
         --limit N、--output/-o，详见 --help。

4. 系统要求与说明
   Apple Silicon（M5 系列，Metal 4 TensorOps）、macOS 26。
   三个引擎均已内嵌 ffmpeg/ffprobe（含 dylib，重定位归档写入二进制），首次运行自动解压到
   ~/Library/Caches/VSRStudio/ffmpeg-<hash>/，不依赖 Homebrew/系统安装 ffmpeg。
   权重/模型不随 App 分发。当前为 ad-hoc 签名；若系统拦截，右键“打开”，或：
     xattr -dr com.apple.quarantine /Applications/VSRStudio.app
   完整文档见项目根目录 README.md、relayvsr-rust/README.md、seedvr2-rust/README.md 与 hq4-rust/README.md。
