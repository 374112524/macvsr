import SwiftUI
import AppKit
import UniformTypeIdentifiers

@main
struct VSRStudioApp: App {
    var body: some Scene {
        WindowGroup {
            ContentView()
                .frame(minWidth: 780, idealWidth: 880, minHeight: 700, idealHeight: 800)
        }
        .windowStyle(.titleBar)
    }
}

struct ContentView: View {
    private static func homePath(_ sub: String) -> String {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(sub).path
    }

    // 超分路线：relay = RelayVSR（4×/2×），seedvr2 = SeedVR2（任意分辨率），hq4 = Apple 原生 HQ4/插帧
    @State private var engine = ProcessInfo.processInfo.environment["VSR_UI_INITIAL_ENGINE"] ?? "relay"

    // 通用
    @State private var inputURL: URL?
    @State private var outputDir = homePath("Downloads")
    @State private var seed = 42
    @State private var randomSeedEachRun = false
    @State private var status = ""
    @State private var progressText = ""
    @State private var runningProcess: Process?
    @State private var downloadProcess: Process?
    @State private var cancelRequested = false
    @State private var isRunning = false
    @State private var isDownloading = false
    @State private var isTargeted = false
    @State private var showAdvanced = false
    @State private var showLog = false
    private static let logDefault = "就绪：拖入视频或点击输入区即可开始。"
    @State private var log = "就绪：拖入视频或点击输入区即可开始。"
    @State private var showInputPanel = false
    @State private var showModelsPanel = false
    @State private var showOutputPanel = false

    // 统一模型根目录：RelayVSR -> <root>/RelayVSR；SeedVR2 -> <root>/SeedVR2/seedvr2-3b-8bit
    @State private var modelRootDir = homePath("VSRStudio/models")

    // RelayVSR 参数
    @State private var gen = "w8a8"
    @State private var scale = 4
    @State private var fast = false
    @State private var windowSize = 16
    @State private var crf = 18
    @State private var relayQuality = "high"

    // SeedVR2 参数
    @State private var seedQuantize = 0
    @State private var seedResolution = "1x"
    @State private var seedCustomResolution = ""
    @State private var seedColorCorrection = "wavelet"
    @State private var seedVaeTiling = true
    @State private var seedLowRam = false
    @State private var seedChunkAuto = true
    @State private var seedChunkSize = 49
    @State private var seedChunkOverlap = 16

    // Apple 原生 HQ4 / 插帧参数
    @State private var hq4Enabled = true
    @State private var hq4Interp = 1
    @State private var hq4Crf = 10

    private var isSeedVR2: Bool { engine == "seedvr2" }
    private var isHQ4: Bool { engine == "hq4" }

    private var relayWeightsDir: String {
        modelRootDir + (scale == 2 ? "/RelayVSR_x2" : "/RelayVSR")
    }
    private var seedModelDir: String { modelRootDir + "/SeedVR2/seedvr2-3b-8bit" }

    private var relayPath: String {
        let macos = Bundle.main.executableURL?.deletingLastPathComponent().path ?? ""
        return macos + "/relayvsr-mac"
    }

    private var seedvr2Path: String {
        let macos = Bundle.main.executableURL?.deletingLastPathComponent().path ?? ""
        return macos + "/seedvr2-mac"
    }

    private var hq4Path: String {
        let macos = Bundle.main.executableURL?.deletingLastPathComponent().path ?? ""
        return macos + "/hq4-mac"
    }

    private var inputIsImage: Bool {
        guard let ext = inputURL?.pathExtension.lowercased() else { return false }
        return ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "heic"].contains(ext)
    }

    private var effectiveSeedResolution: String {
        if seedResolution == "custom" {
            let t = seedCustomResolution.trimmingCharacters(in: .whitespacesAndNewlines)
            return t.isEmpty ? "1x" : t
        }
        return seedResolution
    }

    private func fileSize(_ path: String) -> Int64 {
        (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? NSNumber)?.int64Value ?? 0
    }

    private func hasRelayWeights() -> Bool {
        let w8 = relayWeightsDir + "/generator_w8a8.safetensors"
        let x4 = relayWeightsDir + "/generator_x4_convrot.safetensors"
        let x2 = relayWeightsDir + "/generator_x2_convrot.safetensors"
        let bf16 = relayWeightsDir + "/generator_bf16.safetensors"
        return fileSize(w8) >= 4_000_000_000
            || fileSize(x4) >= 4_000_000_000
            || fileSize(x2) >= 4_000_000_000
            || fileSize(bf16) >= 9_500_000_000
    }

    private var assetsOK: Bool {
        let fm = FileManager.default
        if isHQ4 { return true }
        if isSeedVR2 {
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: seedModelDir, isDirectory: &isDir), isDir.boolValue else { return false }
            let tDir = seedModelDir + "/transformer"
            let vDir = seedModelDir + "/vae"
            let tFiles = (try? fm.contentsOfDirectory(atPath: tDir)) ?? []
            let vFiles = (try? fm.contentsOfDirectory(atPath: vDir)) ?? []
            let tOK = tFiles.contains { $0.hasSuffix(".safetensors") }
            let vOK = vFiles.contains { $0.hasSuffix(".safetensors") || $0.hasSuffix(".pth") }
            if tOK && vOK { return true }
            let contents = (try? fm.contentsOfDirectory(atPath: seedModelDir)) ?? []
            return contents.contains { $0.hasSuffix(".safetensors") || $0.hasSuffix(".pth") }
        }
        if gen == "bf16" {
            return fileSize(relayWeightsDir + "/generator_bf16.safetensors") >= 9_500_000_000
        }
        return hasRelayWeights()
    }

    private var assetHint: String {
        if isSeedVR2 {
            return "SeedVR2 模型目录缺失或不完整：\(seedModelDir)（可点击“下载 SeedVR2 8-bit”）"
        }
        if gen == "bf16" {
            return "权重目录缺少完整 generator_bf16.safetensors：\(relayWeightsDir)（BF16 需命令行 --download-weights --download-legacy-bf16 --download-keep-bf16）"
        }
        return "权重目录缺少完整 INT8 权重（generator_x4/x2_convrot.safetensors）：\(relayWeightsDir)（点击下方下载约 5.3 GB）"
    }

    private var outputPath: String {
        let stem = inputURL?.deletingPathExtension().lastPathComponent ?? (isSeedVR2 ? "media" : "video")
        let ext = (inputURL?.pathExtension ?? "").isEmpty ? (inputIsImage ? "png" : "mp4") : inputURL!.pathExtension
        if isHQ4 {
            let tags: [String]
            if hq4Enabled {
                var t = ["hq4x"]
                if hq4Interp > 1 { t.append("\(hq4Interp)x") }
                tags = t
            } else {
                tags = ["interp\(hq4Interp)x"]
            }
            return outputDir + "/" + stem + "_" + tags.joined(separator: "_") + ".mp4"
        }
        if isSeedVR2 {
            let tag = effectiveSeedResolution
                .replacingOccurrences(of: ".", with: "p")
                .replacingOccurrences(of: "/", with: "-")
            return outputDir + "/" + stem + "_seedvr2_" + tag + "." + ext
        }
        return outputDir + "/" + stem + "_x\(scale)_r." + ext
    }

    private var commandTokens: [String] {
        if isHQ4 {
            var args = [hq4Path, inputURL?.path ?? "", outputPath, "--crf", String(hq4Crf)]
            if !hq4Enabled { args.append("--no-hq4") }
            if hq4Interp > 1 { args += ["--interp", String(hq4Interp)] }
            return args
        }
        if isSeedVR2 {
            let inputFlag = inputIsImage ? "--image-path" : "--video-path"
            var args = [seedvr2Path,
                        inputFlag, inputURL?.path ?? "",
                        "--output", outputPath,
                        "--model", seedModelDir,
                        "--resolution", effectiveSeedResolution,
                        "--seed", String(seed),
                        "--color-correction", seedColorCorrection]
            if seedQuantize > 0 { args += ["--quantize", String(seedQuantize)] }
            args.append(seedVaeTiling ? "--vae-tiling" : "--no-vae-tiling")
            if seedLowRam { args.append("--low-ram") }
            if !inputIsImage && !seedChunkAuto {
                args += ["--temporal-chunk-size", String(seedChunkSize),
                         "--temporal-chunk-overlap", String(seedChunkOverlap)]
            }
            if !inputIsImage && seedVaeTiling {
                args.append("--auto-shrink-tile")
            }
            args += ["--profile", "--replace"]
            return args
        }
        let effWindow = relayQuality == "balanced" ? 24 : windowSize
        var args = [relayPath, inputURL?.path ?? "", outputPath,
                    "--weights", relayWeightsDir,
                    "--gen", gen,
                    "--window", String(effWindow),
                    "--seed", String(seed),
                    "--crf", String(crf),
                    "--scale", String(scale)]
        if relayQuality == "balanced" { args += ["--quality", "balanced"] }
        if fast && scale == 2 { args.append("--fast") }
        return args
    }

    private var commandString: String {
        commandTokens.map(shellQuote).joined(separator: " ")
    }

    private func shellQuote(_ s: String) -> String {
        if !s.isEmpty, s.range(of: #"^[A-Za-z0-9_./:=+,@-]+$"#, options: .regularExpression) != nil {
            return s
        }
        return "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    private static func randomSeedValue() -> Int { Int.random(in: 1...999_999_999) }

    private func processEnvironment() -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = "/opt/homebrew/bin:/opt/local/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        env["VSR_MODELS_DIR"] = modelRootDir
        if let res = Bundle.main.resourceURL?.path {
            let shared = res + "/ffmpeg"
            if FileManager.default.isExecutableFile(atPath: shared + "/bin/ffmpeg") {
                env["VSR_FFMPEG_DIR"] = shared
            }
        }
        return env
    }

    private func run() {
        guard let input = inputURL, !isRunning, !isDownloading else { return }
        if !isSeedVR2 && inputIsImage {
            status = "RelayVSR 与 Apple HQ4 只支持视频文件；图片请切换到 SeedVR2 路线"
            return
        }
        if isHQ4 && !hq4Enabled && hq4Interp < 2 {
            status = "Apple HQ4：至少开启 HQ 4× 超分，或选择插帧倍数"
            return
        }
        guard assetsOK else {
            status = assetHint
            return
        }
        let enginePath = isHQ4 ? hq4Path : (isSeedVR2 ? seedvr2Path : relayPath)
        if !FileManager.default.isExecutableFile(atPath: enginePath) {
            status = "缺少内嵌引擎：\(enginePath)"
            return
        }
        if randomSeedEachRun { seed = Self.randomSeedValue() }
        cancelRequested = false
        progressText = ""
        isRunning = true
        showLog = true
        status = "运行中…"
        log = "执行命令:\n\(commandString)\n\n"

        let tokens = commandTokens
        let accessGranted = input.startAccessingSecurityScopedResource()
        let path = enginePath

        DispatchQueue.global(qos: .userInitiated).async {
            defer {
                if accessGranted { input.stopAccessingSecurityScopedResource() }
            }
            let task = Process()
            task.executableURL = URL(fileURLWithPath: path)
            task.arguments = tokens
            task.environment = self.processEnvironment()
            let pipe = Pipe()
            task.standardOutput = pipe
            task.standardError = pipe
            do {
                try task.run()
            } catch {
                DispatchQueue.main.async {
                    self.status = "启动失败: \(error.localizedDescription)"
                    self.isRunning = false
                    self.runningProcess = nil
                }
                return
            }
            DispatchQueue.main.async { self.runningProcess = task }
            let handle = pipe.fileHandleForReading
            while true {
                let chunk = handle.availableData
                if chunk.isEmpty { break }
                let text = String(decoding: chunk, as: UTF8.self)
                DispatchQueue.main.async {
                    self.log += text
                    self.updateProgress()
                }
            }
            task.waitUntilExit()
            let code = task.terminationStatus
            DispatchQueue.main.async {
                let cancelled = self.cancelRequested
                self.status = cancelled ? "已取消" : (code == 0 ? "完成：\(self.outputPath)" : "失败（退出码 \(code)）")
                self.isRunning = false
                self.runningProcess = nil
                self.cancelRequested = false
                self.progressText = ""
            }
        }
    }

    private func lastMatch(_ pattern: String, in text: String) -> [String]? {
        guard let re = try? NSRegularExpression(pattern: pattern) else { return nil }
        let ns = text as NSString
        let matches = re.matches(in: text, range: NSRange(location: 0, length: ns.length))
        guard let m = matches.last else { return nil }
        return (0..<m.numberOfRanges).map { idx in
            let r = m.range(at: idx)
            return r.location == NSNotFound ? "" : ns.substring(with: r)
        }
    }

    private func updateProgress() {
        let tail = String(log.suffix(2400))
        if let m = lastMatch(#"\[rvs\] progress (\d+)/(\d+)"#, in: tail), m.count >= 3 {
            progressText = "帧 \(m[1])/\(m[2])"
        } else if let m = lastMatch(#"\[relay-download\]\s+(\S+):[^\n]*?\((\d+)%\)"#, in: tail), m.count >= 3 {
            progressText = "\(m[1]) \(m[2])%"
        } else if let m = lastMatch(#"SeedVR2 chunk (\d+)/(\d+) \((\d+)%\)"#, in: tail), m.count >= 4 {
            progressText = "chunk \(m[1])/\(m[2]) \(m[3])%"
        } else if let m = lastMatch(#"Denoising (\d+)/(\d+) \((\d+)%\)"#, in: tail), m.count >= 4 {
            progressText = "去噪 \(m[1])/\(m[2]) \(m[3])%"
        } else if let m = lastMatch(#"(\d{1,3})%"#, in: tail), m.count >= 2 {
            progressText = "\(m[1])%"
        }
        if !progressText.isEmpty && (isRunning || isDownloading) {
            status = (isRunning ? "运行中… " : "下载中… ") + progressText
        }
    }

    private func cancelActive() {
        guard isRunning || isDownloading else { return }
        cancelRequested = true
        status = "正在取消…"
        let p = isRunning ? runningProcess : downloadProcess
        if let p = p {
            let pid = p.processIdentifier
            if pid > 0 {
                // Also terminate direct children (ffmpeg / parallel curl) so
                // they do not keep running after the CLI is cancelled.
                let k = Process()
                k.executableURL = URL(fileURLWithPath: "/usr/bin/pkill")
                k.arguments = ["-TERM", "-P", "\(pid)"]
                try? k.run()
                k.waitUntilExit()
            }
            p.terminate()
            DispatchQueue.global().asyncAfter(deadline: .now() + 3.0) {
                if p.isRunning {
                    kill(p.processIdentifier, SIGKILL)
                }
            }
        }
    }

    private func chooseFolder(_ kind: FolderKind) {
        switch kind {
        case .models: showModelsPanel = true
        case .output: showOutputPanel = true
        }
    }

    private func openOutputDir() {
        NSWorkspace.shared.open(URL(fileURLWithPath: outputDir))
    }

    private func openModelsDir() {
        let fm = FileManager.default
        try? fm.createDirectory(atPath: modelRootDir, withIntermediateDirectories: true)
        NSWorkspace.shared.open(URL(fileURLWithPath: modelRootDir))
    }

    private func downloadModels() {
        guard !isRunning, !isDownloading else { return }
        if isHQ4 {
            status = "Apple HQ4 由系统管理，无需下载模型"
            return
        }
        let fm = FileManager.default
        do {
            try fm.createDirectory(atPath: modelRootDir, withIntermediateDirectories: true)
        } catch {
            status = "无法创建模型目录：\(error.localizedDescription)"
            return
        }
        var env = processEnvironment()
        let tokens: [String]
        if isSeedVR2 {
            try? fm.createDirectory(atPath: modelRootDir + "/SeedVR2", withIntermediateDirectories: true)
            tokens = [seedvr2Path, "--download-model", "--model", "AbstractFramework/seedvr2-3b-8bit"]
        } else {
            let wdir = relayWeightsDir
            try? fm.createDirectory(atPath: wdir, withIntermediateDirectories: true)
            env["RELAYVSR_WEIGHTS"] = wdir
            var dl = [relayPath, "--download-weights", "--weights", wdir]
            if scale == 2 { dl += ["--scale", "2"] }
            tokens = dl
        }
        guard fm.isExecutableFile(atPath: tokens[0]) else {
            status = "缺少内嵌引擎：\(tokens[0])"
            return
        }
        cancelRequested = false
        progressText = ""
        isDownloading = true
        showLog = true
        status = "下载中…"
        log = "执行命令:\n" + tokens.map(shellQuote).joined(separator: " ") + "\n\n"

        DispatchQueue.global(qos: .userInitiated).async {
            let task = Process()
            task.executableURL = URL(fileURLWithPath: tokens[0])
            task.arguments = Array(tokens.dropFirst())
            task.environment = env
            let pipe = Pipe()
            task.standardOutput = pipe
            task.standardError = pipe
            do {
                try task.run()
            } catch {
                DispatchQueue.main.async {
                    self.log += "启动失败: \(error.localizedDescription)\n"
                    self.status = "下载启动失败"
                    self.isDownloading = false
                    self.downloadProcess = nil
                }
                return
            }
            DispatchQueue.main.async { self.downloadProcess = task }
            let handle = pipe.fileHandleForReading
            while true {
                let chunk = handle.availableData
                if chunk.isEmpty { break }
                let text = String(decoding: chunk, as: UTF8.self)
                DispatchQueue.main.async {
                    self.log += text
                    self.updateProgress()
                }
            }
            task.waitUntilExit()
            let code = task.terminationStatus
            DispatchQueue.main.async {
                let cancelled = self.cancelRequested
                self.status = cancelled ? "下载已取消" : (code == 0 ? "下载完成：\(self.isSeedVR2 ? self.seedModelDir : self.relayWeightsDir)" : "下载失败（退出码 \(code)）")
                self.isDownloading = false
                self.downloadProcess = nil
                self.cancelRequested = false
                self.progressText = ""
            }
        }
    }

    private func copyCommand() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(commandString, forType: .string)
        status = "命令已复制到剪贴板"
    }

    private var engineName: String {
        isSeedVR2 ? "SeedVR2" : (isHQ4 ? "Apple HQ4" : "RelayVSR")
    }

    private var modelDirHint: String {
        isSeedVR2 ? seedModelDir : relayWeightsDir
    }

    private func fieldLabel(_ text: String) -> some View {
        Text(text).font(.callout).foregroundColor(.secondary)
            .frame(width: 58, alignment: .leading)
    }

    @ViewBuilder
    private func card<Content: View>(@ViewBuilder _ content: () -> Content) -> some View {
        content()
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 12).fill(Color(NSColor.controlBackgroundColor)))
            .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.primary.opacity(0.07), lineWidth: 1))
    }

    @ViewBuilder
    private func engineCard(id: String, title: String, subtitle: String, icon: String) -> some View {
        let selected = engine == id
        Button {
            if !selected { engine = id }
        } label: {
            HStack(spacing: 10) {
                Image(systemName: icon)
                    .font(.title3)
                    .foregroundColor(selected ? .accentColor : .secondary)
                VStack(alignment: .leading, spacing: 3) {
                    Text(title).font(.headline)
                    Text(subtitle).font(.caption).foregroundColor(.secondary)
                }
                Spacer(minLength: 0)
            }
            .padding(10)
            .frame(maxWidth: .infinity, minHeight: 56, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 10)
                .fill(selected ? Color.accentColor.opacity(0.12) : Color(NSColor.controlBackgroundColor)))
            .overlay(RoundedRectangle(cornerRadius: 10)
                .stroke(selected ? Color.accentColor : Color.primary.opacity(0.08), lineWidth: selected ? 1.5 : 1))
            .contentShape(RoundedRectangle(cornerRadius: 10))
        }
        .buttonStyle(.plain)
        .disabled(isRunning || isDownloading)
    }

    @ViewBuilder
    private var inputCard: some View {
        card {
            ZStack {
                RoundedRectangle(cornerRadius: 10)
                    .stroke(isTargeted ? Color.accentColor : Color.secondary.opacity(0.3),
                            style: StrokeStyle(lineWidth: isTargeted ? 2 : 1, dash: [5]))
                    .background(RoundedRectangle(cornerRadius: 10)
                        .fill(isTargeted ? Color.accentColor.opacity(0.08) : Color.primary.opacity(0.02)))
                if let url = inputURL {
                    HStack(spacing: 12) {
                        Image(systemName: inputIsImage ? "photo" : "film")
                            .font(.title2).foregroundColor(.accentColor)
                        VStack(alignment: .leading, spacing: 4) {
                            Text(url.lastPathComponent).font(.headline).lineLimit(1)
                            Text(outputPath)
                                .font(.caption).foregroundColor(.secondary)
                                .lineLimit(1).truncationMode(.middle)
                        }
                        Spacer()
                        Button("更换…") { showInputPanel = true }.disabled(isRunning)
                        Button { inputURL = nil } label: { Image(systemName: "xmark.circle.fill") }
                            .buttonStyle(.plain).foregroundColor(.secondary)
                            .disabled(isRunning).help("移除已选文件")
                    }
                    .padding(.horizontal, 16)
                } else {
                    HStack(spacing: 14) {
                        Image(systemName: isSeedVR2 ? "photo.stack" : "film.stack")
                            .font(.title2).foregroundColor(.accentColor)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(isSeedVR2 ? "拖入视频或图片" : "拖入视频文件")
                                .font(.headline)
                            Text(isSeedVR2 ? "支持 .mp4 / .mov / .png / .jpg，或点击浏览" : "支持 .mp4 / .mov，或点击浏览")
                                .font(.caption).foregroundColor(.secondary)
                        }
                        Spacer()
                        Button("选择文件…") { showInputPanel = true }
                            .disabled(isRunning)
                    }
                    .padding(.horizontal, 16)
                }
            }
            .frame(height: 86)
            .contentShape(Rectangle())
            .onTapGesture {
                if !isRunning && inputURL == nil { showInputPanel = true }
            }
            .onDrop(of: [UTType.movie.identifier, UTType.image.identifier, "public.file-url", "public.item"],
                    isTargeted: $isTargeted) { providers in
                guard let p = providers.first else { return false }
                _ = p.loadObject(ofClass: URL.self) { url, _ in
                    if let u = url { DispatchQueue.main.async { self.inputURL = u } }
                }
                return true
            }
        }
    }

    @ViewBuilder
    private var paramsCard: some View {
        card {
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 8) {
                    fieldLabel("输出目录")
                    TextField("", text: $outputDir)
                    Button { chooseFolder(.output) } label: { Image(systemName: "folder") }
                        .help("选择输出目录")
                    Button { openOutputDir() } label: { Image(systemName: "arrow.up.forward.square") }
                        .help("在访达中打开")
                }

                Divider().opacity(0.5)

                if isHQ4 {
                    HStack(spacing: 12) {
                        fieldLabel("超分")
                        Toggle("HQ 4×（系统原生）", isOn: $hq4Enabled)
                        Spacer()
                    }
                    HStack(spacing: 12) {
                        fieldLabel("插帧")
                        Picker("", selection: $hq4Interp) {
                            Text("关").tag(1)
                            Text("2×").tag(2)
                            Text("3×").tag(3)
                            Text("5×").tag(5)
                        }.pickerStyle(.segmented).frame(width: 220)
                        Text("CRF").foregroundColor(.secondary).font(.callout)
                        TextField("", value: $hq4Crf, formatter: NumberFormatter()).frame(width: 56)
                    }
                    Text("输入每边 16–1920，输出固定 4×；需 macOS 26+ 并已下载 Apple 模型（插帧需 macOS 15.4+）。")
                        .font(.caption).foregroundColor(.secondary)
                } else if !isSeedVR2 {
                    HStack(spacing: 12) {
                        fieldLabel("倍率")
                        Picker("", selection: $scale) {
                            Text("4×").tag(4)
                            Text("2×（真 2×）").tag(2)
                        }.pickerStyle(.segmented).frame(width: 180)
                        if scale == 2 {
                            Toggle("快速 2×", isOn: $fast)
                                .help("先降采样再用 4× 模型生成，速度更快但非模型原生 2×")
                        }
                        Spacer()
                        Picker("", selection: $gen) {
                            Text("W8A8（快）").tag("w8a8")
                            Text("BF16（高保真）").tag("bf16")
                        }.pickerStyle(.segmented).frame(width: 200)
                    }
                    HStack(spacing: 12) {
                        fieldLabel("画质")
                        Picker("", selection: $relayQuality) {
                            Text("高保真（bit-exact）").tag("high")
                            Text("均衡（快约 25%，约 40 dB）").tag("balanced")
                        }.pickerStyle(.segmented).frame(width: 330)
                        Spacer()
                    }
                } else {
                    HStack(spacing: 12) {
                        fieldLabel("分辨率")
                        Picker("", selection: $seedResolution) {
                            Text("1×").tag("1x")
                            Text("2×").tag("2x")
                            Text("自动").tag("auto")
                            Text("自定义").tag("custom")
                        }.pickerStyle(.segmented).frame(width: 240)
                        if seedResolution == "custom" {
                            TextField("1080 或 3.5x", text: $seedCustomResolution).frame(width: 100)
                        }
                        Spacer()
                        Text("量化").foregroundColor(.secondary).font(.callout)
                        Picker("", selection: $seedQuantize) {
                            Text("自动").tag(0)
                            Text("8-bit").tag(8)
                            Text("6-bit").tag(6)
                            Text("5-bit").tag(5)
                            Text("4-bit").tag(4)
                            Text("3-bit").tag(3)
                        }.frame(width: 90)
                    }
                    HStack(spacing: 12) {
                        fieldLabel("色彩")
                        Picker("", selection: $seedColorCorrection) {
                            Text("wavelet").tag("wavelet")
                            Text("lab").tag("lab")
                            Text("off").tag("off")
                        }.frame(width: 110)
                        Spacer()
                        Toggle("VAE tiling", isOn: $seedVaeTiling)
                        Toggle("低内存", isOn: $seedLowRam)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private var modelCard: some View {
        card {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Label(assetsOK ? "模型已就绪" : "模型未就绪",
                          systemImage: assetsOK ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                        .font(.callout)
                        .foregroundColor(assetsOK ? .green : .orange)
                    Text(isHQ4 ? "由 macOS 自动管理，无需下载" : modelDirHint)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundColor(.secondary)
                        .lineLimit(1).truncationMode(.middle)
                    Spacer()
                    if !isHQ4 {
                        Button(isDownloading ? "下载中…" : (isSeedVR2 ? "下载模型（约 4.4 GB）" : "下载模型（约 5.3 GB）")) {
                            downloadModels()
                        }
                        .disabled(isRunning || isDownloading)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private var advancedCard: some View {
        card {
            DisclosureGroup(isExpanded: $showAdvanced) {
                VStack(alignment: .leading, spacing: 10) {
                    Divider().opacity(0.4)
                    HStack(spacing: 8) {
                        fieldLabel("模型目录")
                        TextField("", text: $modelRootDir)
                            .disabled(isRunning || isDownloading)
                        Button { chooseFolder(.models) } label: { Image(systemName: "folder") }
                            .help("选择模型根目录")
                        Button { openModelsDir() } label: { Image(systemName: "arrow.up.forward.square") }
                            .help("打开模型根目录")
                    }
                    if !isHQ4 {
                        HStack(spacing: 8) {
                            fieldLabel("随机种子")
                            TextField("", value: $seed, formatter: NumberFormatter()).frame(width: 90)
                            Button("随机") { seed = Self.randomSeedValue() }.disabled(isRunning)
                            Toggle("每次随机", isOn: $randomSeedEachRun).disabled(isRunning)
                        }
                    }
                    if !isHQ4 && !isSeedVR2 {
                        HStack(spacing: 8) {
                            fieldLabel("窗口 / CRF")
                            TextField("", value: $windowSize, formatter: NumberFormatter()).frame(width: 64)
                                .disabled(relayQuality == "balanced")
                            Text("CRF").font(.callout).foregroundColor(.secondary)
                            TextField("", value: $crf, formatter: NumberFormatter()).frame(width: 56)
                            if relayQuality == "balanced" {
                                Text("均衡档固定 window=24").font(.caption).foregroundColor(.secondary)
                            }
                        }
                    }
                    if isSeedVR2 {
                        HStack(spacing: 8) {
                            Toggle("自动 chunk", isOn: $seedChunkAuto)
                                .disabled(inputIsImage)
                                .help("按内存预算自动规划 4n+1 chunk")
                            Text("chunk").font(.callout).foregroundColor(.secondary)
                            TextField("", value: $seedChunkSize, formatter: NumberFormatter()).frame(width: 56)
                                .disabled(inputIsImage || seedChunkAuto)
                            Text("overlap").font(.callout).foregroundColor(.secondary)
                            TextField("", value: $seedChunkOverlap, formatter: NumberFormatter()).frame(width: 56)
                                .disabled(inputIsImage || seedChunkAuto)
                        }
                        Text("自动 chunk 会同时缩小 VAE tile 以控制内存；手动 chunk 需满足 4n+1。")
                            .font(.caption).foregroundColor(.secondary)
                    }
                }
            } label: {
                Text("高级设置").font(.callout).foregroundColor(.secondary)
            }
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            // 顶部：标题 + 引擎卡片切换
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    Text("VSR Studio").font(.title2).bold()
                    Text(engineName).font(.callout).foregroundColor(.secondary)
                    Spacer()
                    if isRunning || isDownloading {
                        HStack(spacing: 6) {
                            ProgressView().scaleEffect(0.7)
                            Text(isRunning ? "处理中" : "下载中").font(.caption).foregroundColor(.secondary)
                        }
                    }
                }
                HStack(spacing: 10) {
                    engineCard(id: "relay", title: "RelayVSR", subtitle: "4× / 2× 模型超分", icon: "film.stack")
                    engineCard(id: "seedvr2", title: "SeedVR2", subtitle: "任意倍率 · 支持图片", icon: "sparkles.rectangle.stack")
                    engineCard(id: "hq4", title: "Apple HQ4", subtitle: "原生 4× + 插帧", icon: "wand.and.stars")
                }
            }
            .padding(.horizontal, 20).padding(.top, 18).padding(.bottom, 4)

            ScrollView {
                VStack(spacing: 12) {
                    inputCard
                    paramsCard
                    modelCard
                    advancedCard

                    card {
                        DisclosureGroup(isExpanded: $showLog) {
                            VStack(alignment: .leading, spacing: 6) {
                                HStack {
                                    Spacer()
                                    Button("清空") { log = Self.logDefault }
                                        .font(.caption).controlSize(.small)
                                }
                                ScrollView {
                                    Text(log)
                                        .font(.system(size: 11, design: .monospaced))
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                        .textSelection(.enabled)
                                }
                                .frame(height: 130)
                            }
                            .padding(.top, 6)
                        } label: {
                            Text("运行日志").font(.callout).foregroundColor(.secondary)
                        }
                    }
                }
                .padding(20)
            }

            Divider()

            // 底部操作栏
            HStack(spacing: 12) {
                Text(status.isEmpty ? "就绪" : status)
                    .font(.callout)
                    .foregroundColor(status.contains("失败") ? .red : .secondary)
                    .lineLimit(2)
                Spacer()
                Button("复制命令") { copyCommand() }
                    .help(commandString)
                Button("打开输出目录") { openOutputDir() }
                if isRunning || isDownloading {
                    Button("取消") { cancelActive() }
                }
                Button("开始超分") { run() }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .disabled(inputURL == nil || isRunning || isDownloading)
            }
            .padding(.horizontal, 20).padding(.vertical, 12)
        }
        .background(Color(NSColor.windowBackgroundColor))
        .fileImporter(isPresented: $showInputPanel,
                      allowedContentTypes: isSeedVR2 ? [UTType.movie, UTType.image] : [UTType.movie],
                      allowsMultipleSelection: false) { result in
            if case .success(let urls) = result, let u = urls.first {
                inputURL = u
                status = "已选择 \(u.lastPathComponent)"
            }
        }
        .fileImporter(isPresented: $showModelsPanel, allowedContentTypes: [UTType("public.folder")!], allowsMultipleSelection: false) { result in
            if case .success(let urls) = result, let u = urls.first { modelRootDir = u.path }
        }
        .fileImporter(isPresented: $showOutputPanel, allowedContentTypes: [UTType("public.folder")!], allowsMultipleSelection: false) { result in
            if case .success(let urls) = result, let u = urls.first { outputDir = u.path }
        }
    }
}

enum FolderKind { case models, output }
