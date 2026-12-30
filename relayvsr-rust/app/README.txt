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
     ~/VSRStudio/models/RelayVSR/                  RelayVSR x4 权重（真实目录）
     ~/VSRStudio/models/RelayVSR_x2/               RelayVSR x2 权重（真实目录）
     ~/VSRStudio/models/SeedVR2/seedvr2-3b-8bit/   SeedVR2 8-bit 模型（transformer/、vae/）
   App 的“模型目录（统一根目录）”区域可选择/打开根目录，并按当前路线一键下载：
     - RelayVSR 路线：下载 RelayVSR INT8 ConvRot（Comfy-Org/RelayVSR，x4/x2 约 5.3 GB，
       源顺序 ModelScope → hf-mirror → Hugging Face，校验大小 + SHA-256）
     - SeedVR2 路线：下载 SeedVR2 8-bit（约 4.4 GB）
     - Apple HQ4 无模型文件，由系统管理
   下载/推理日志实时流式显示并解析进度，运行或下载中可点“取消”；下载前校验磁盘空间，
   完成后校验文件大小/完整性。
   RelayVSR INT8 只需下面 2 个文件（x4 放 RelayVSR/，x2 放 RelayVSR_x2/）：
     generator_x4_convrot.safetensors / generator_x2_convrot.safetensors  约 4.81 GiB
     decoder_fp32.safetensors     约 122 MB   解码器（加载时转 fp16）
     Comfy-Org INT8 生成器自带 positive_conditioning，无需 prompt_bf16.safetensors。
     BF16 模式需 generator_bf16.safetensors（9.3 GB），可用
     relayvsr-mac --download-weights --download-legacy-bf16 --download-keep-bf16 下载。
   命令行也可指定/下载：--weights DIR、relayvsr-mac --download-weights [--scale 2]；旧版
   ./weights、~/Downloads/RelayVSR/weights、~/models/seedvr2-3b-8bit 仍会自动回退兼容；
   本机旧位置（~/vsr/weights、~/models/seedvr2-3b-8bit）的兼容软链接已移除，文件全部在统一目录。

   Apple HQ4 无需任何权重；HQ4 需要 macOS 26+ 且 Apple ML 模型已下载。

2. 使用 App
   把 .mp4 / .mov（SeedVR2 也支持 .png / .jpg）拖入窗口，或点“选择文件…”。
   RelayVSR：选择 W8A8/BF16、4×/2×、快速 2×（仅 2×）、质量档（高保真 bit-exact /
            均衡 window 24，480p 24f 约 -25% 耗时、约 40 dB PSNR）、window、CRF、seed，
            点“开始超分”。
   SeedVR2：选择量化、分辨率（1×/2×/自动/自定义）、颜色校正、
            VAE tiling、低内存、自动 chunk（默认，按内存预算自动选 chunk 并自动缩小 tile）/
            手动时序 chunk/overlap、seed，点“开始超分”。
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
   RelayVSR 选项：--gen w8a8|bf16、--scale 4|2、--fast（仅 2×）、--quality high|balanced、
         --window N、--limit N、--seed S|random、--crf N、--noise file.f32、--weights dir、
         --shader path、--png-io、--keep；下载：--download-weights（默认 INT8）、--scale 4|2、
         --download-legacy-bf16、--download-no-w8、--download-keep-bf16。
         --native/--hq4/--interp 为兼容入口，转发给同目录 hq4-mac。
   SeedVR2 选项：--model/-m、--quantize/-q、--resolution/-r（1x/2x/auto/像素/3.5x）、
         --color-correction wavelet|lab|off、--vae-tiling/--no-vae-tiling、
         --temporal-chunk-size、--temporal-chunk-overlap、--low-ram 等，详见 --help。
   HQ4 选项：--hq4（默认开）、--no-hq4、--interp 1..16、--crf N（默认 10）、
         --limit N、--output/-o，详见 --help。

4. 系统要求与说明
   Apple Silicon（M5 系列，Metal 4 TensorOps）、macOS 26。
   App 内三个引擎共享 Contents/Resources/ffmpeg 一份 ffmpeg/ffprobe（含 dylib）；
   单独构建的 target/release/* CLI 仍内嵌 ffmpeg 归档，首次运行解压到
   ~/Library/Caches/VSRStudio/ffmpeg-<hash>/，均不依赖 Homebrew/系统安装 ffmpeg。
   权重/模型不随 App 分发。当前为 ad-hoc 签名；若系统拦截，右键“打开”，或：
     xattr -dr com.apple.quarantine /Applications/VSRStudio.app
   完整文档见项目根目录 README.md、relayvsr-rust/README.md、seedvr2-rust/README.md 与 hq4-rust/README.md。
