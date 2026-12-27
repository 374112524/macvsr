import SwiftUI
import AppKit
import UniformTypeIdentifiers

@main
struct VSRStudioApp: App {
    var body: some Scene {
        WindowGroup {
            ContentView()
                .frame(minWidth: 920, minHeight: 700)
        }
        .windowStyle(.titleBar)
    }
}

struct ContentView: View {
    private static func homePath(_ sub: String) -> String {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(sub).path
    }

    // 超分路线：relay = RelayVSR（4×/2×），seedvr2 = SeedVR2（任意分辨率），hq4 = Apple 原生 HQ4/插帧
    @State private var engine = "relay"

    // 通用
    @State private var inputURL: URL?
    @State private var outputDir = homePath("Downloads")
    @State private var seed = 42
    @State private var randomSeedEachRun = false
    @State private var log = "就绪。VSR Studio 支持 3 种超分路线：RelayVSR（4×/2×）、SeedVR2（任意分辨率，支持图片）、Apple HQ4（原生 4× + 插帧）。\n把视频拖到上方，或点击“选择文件”。统一模型根目录默认 ~/VSRStudio/models（RelayVSR/、SeedVR2/）。"
    @State private var status = ""
    @State private var isRunning = false
    @State private var isDownloading = false
    @State private var isTargeted = false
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

    // SeedVR2 参数
    @State private var seedQuantize = 0
    @State private var seedResolution = "1x"
    @State private var seedCustomResolution = ""
    @State private var seedColorCorrection = "wavelet"
    @State private var seedVaeTiling = true
    @State private var seedLowRam = false
    @State private var seedChunkSize = 49
    @State private var seedChunkOverlap = 16

    // Apple 原生 HQ4 / 插帧参数
    @State private var hq4Enabled = true
    @State private var hq4Interp = 1
    @State private var hq4Crf = 10

    private var isSeedVR2: Bool { engine == "seedvr2" }
    private var isHQ4: Bool { engine == "hq4" }

    private var relayWeightsDir: String { modelRootDir + "/RelayVSR" }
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

    private var assetsOK: Bool {
        let fm = FileManager.default
        if isHQ4 { return true }
        if isSeedVR2 {
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: seedModelDir, isDirectory: &isDir), isDir.boolValue else { return false }
            let contents = (try? fm.contentsOfDirectory(atPath: seedModelDir)) ?? []
            return contents.contains { !$0.hasPrefix(".") }
        }
        if gen == "bf16" {
            return fm.fileExists(atPath: relayWeightsDir + "/generator_bf16.safetensors")
        }
        return fm.fileExists(atPath: relayWeightsDir + "/generator_w8a8.safetensors")
            || fm.fileExists(atPath: relayWeightsDir + "/generator_bf16.safetensors")
    }

    private var assetHint: String {
        if isSeedVR2 {
            return "SeedVR2 模型目录缺失或为空：\(seedModelDir)（可点击“下载 SeedVR2 8-bit”）"
        }
        return gen == "bf16"
            ? "权重目录缺少 generator_bf16.safetensors：\(relayWeightsDir)"
            : "权重目录缺少 generator_w8a8.safetensors 或 generator_bf16.safetensors：\(relayWeightsDir)"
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
            if !inputIsImage {
                args += ["--temporal-chunk-size", String(seedChunkSize),
                         "--temporal-chunk-overlap", String(seedChunkOverlap)]
            }
            args += ["--profile", "--replace"]
            return args
        }
        var args = [relayPath, inputURL?.path ?? "", outputPath,
                    "--weights", relayWeightsDir,
                    "--gen", gen,
                    "--window", String(windowSize),
                    "--seed", String(seed),
                    "--crf", String(crf),
                    "--scale", String(scale)]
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
        isRunning = true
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
                }
                return
            }
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            task.waitUntilExit()
            let out = String(data: data, encoding: .utf8) ?? ""
            let code = task.terminationStatus
            DispatchQueue.main.async {
                self.log += out
                self.status = code == 0 ? "完成：\(self.outputPath)" : "失败（退出码 \(code)）"
                self.isRunning = false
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
            tokens = [relayPath, "--download-weights", "--weights", wdir]
        }
        guard fm.isExecutableFile(atPath: tokens[0]) else {
            status = "缺少内嵌引擎：\(tokens[0])"
            return
        }
        isDownloading = true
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
                }
                return
            }
            let handle = pipe.fileHandleForReading
            while true {
                let chunk = handle.availableData
                if chunk.isEmpty { break }
                let text = String(decoding: chunk, as: UTF8.self)
                DispatchQueue.main.async { self.log += text }
            }
            task.waitUntilExit()
            let code = task.terminationStatus
            DispatchQueue.main.async {
                self.status = code == 0 ? "下载完成：\(self.isSeedVR2 ? self.seedModelDir : self.relayWeightsDir)" : "下载失败（退出码 \(code)）"
                self.isDownloading = false
            }
        }
    }

    private func copyCommand() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(commandString, forType: .string)
        status = "命令已复制到剪贴板"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("VSR Studio")
                    .font(.title2).bold()
                Text("视频超分工作台 · 3 种超分路线")
                    .font(.caption).foregroundColor(.secondary)
                Spacer()
            }
            Picker("超分路线", selection: $engine) {
                Text("RelayVSR（4× / 2×）").tag("relay")
                Text("SeedVR2（任意分辨率）").tag("seedvr2")
                Text("Apple HQ4（原生 4× + 插帧）").tag("hq4")
            }
            .pickerStyle(.segmented)
            .disabled(isRunning)

            GroupBox(isSeedVR2 ? "输入视频 / 图片（可拖入）" : (isHQ4 ? "输入视频（Apple 原生 HQ4 / 插帧，可拖入）" : "输入视频（可拖入）")) {
                ZStack {
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(isTargeted ? Color.accentColor : Color.secondary.opacity(0.5),
                                style: StrokeStyle(lineWidth: 2, dash: [6]))
                        .background(isTargeted ? Color.accentColor.opacity(0.12) : Color.gray.opacity(0.06))
                    VStack(spacing: 6) {
                        Image(systemName: isSeedVR2 ? "sparkles.rectangle.stack" : (isHQ4 ? "wand.and.stars" : "film.stack"))
                            .font(.system(size: 34))
                        Text(inputURL?.lastPathComponent ?? (isSeedVR2 ? "把 .mp4 / .mov / .png / .jpg 拖到这里" : "把 .mp4 / .mov 拖到这里"))
                            .font(.headline)
                        Button(isSeedVR2 ? "选择文件…" : "选择视频…") { showInputPanel = true }
                            .disabled(isRunning)
                    }
                    .padding()
                }
                .frame(height: 120)
                .onDrop(of: [UTType.movie.identifier, UTType.image.identifier, "public.file-url", "public.item"], isTargeted: $isTargeted) { providers in
                    guard let p = providers.first else { return false }
                    _ = p.loadObject(ofClass: URL.self) { url, _ in
                        if let u = url { DispatchQueue.main.async { self.inputURL = u } }
                    }
                    return true
                }
            }

            GroupBox("模型目录（统一根目录，三个引擎共用）") {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("根目录").frame(width: 78, alignment: .leading)
                        TextField("", text: $modelRootDir)
                            .disabled(isRunning || isDownloading)
                        Button("选择…") { chooseFolder(.models) }
                            .disabled(isRunning || isDownloading)
                        Button("打开") { openModelsDir() }
                    }
                    HStack(spacing: 8) {
                        Text(isHQ4 ? "HQ4 模型" : (isSeedVR2 ? "SeedVR2 目录" : "RelayVSR 权重"))
                            .frame(width: 78, alignment: .leading)
                        Text(isHQ4 ? "Apple 系统自动管理，无需模型目录" : (isSeedVR2 ? seedModelDir : relayWeightsDir))
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundColor(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .textSelection(.enabled)
                        Spacer()
                        if !isHQ4 {
                            Label(assetsOK ? "已就绪" : "未下载 / 缺失",
                                  systemImage: assetsOK ? "checkmark.circle.fill" : "arrow.down.circle")
                                .font(.caption)
                                .foregroundColor(assetsOK ? .green : .orange)
                            Button(isDownloading ? "下载中…" : (isSeedVR2 ? "下载 SeedVR2 8-bit（约 4.4 GB）" : "下载 RelayVSR 权重（约 15 GB）")) {
                                downloadModels()
                            }
                            .disabled(isRunning || isDownloading)
                        }
                    }
                    Text("目录结构：<根目录>/RelayVSR/、<根目录>/SeedVR2/seedvr2-3b-8bit/；下载使用 hf-mirror.com 镜像。")
                        .font(.caption).foregroundColor(.secondary)
                }
                .padding(4)
            }

            GroupBox("参数") {
                Form {
                    HStack {
                        Text("输出目录").frame(width: 78, alignment: .leading)
                        TextField("", text: $outputDir)
                        Button("…") { chooseFolder(.output) }
                        Button("打开") { openOutputDir() }
                    }
                    if isHQ4 {
                        HStack {
                            Text("HQ 超分").frame(width: 78, alignment: .leading)
                            Toggle("4× 超分（VTFrameProcessor）", isOn: $hq4Enabled)
                            Text("CRF").frame(width: 40, alignment: .leading)
                            TextField("", value: $hq4Crf, formatter: NumberFormatter()).frame(width: 60)
                        }
                        HStack {
                            Text("插帧").frame(width: 78, alignment: .leading)
                            Picker("", selection: $hq4Interp) {
                                Text("关").tag(1)
                                Text("2×").tag(2)
                                Text("3×").tag(3)
                                Text("5×").tag(5)
                            }.pickerStyle(.segmented).frame(width: 200)
                            Text(hq4Interp > 1 ? "输出帧率 = 输入帧率 × \(hq4Interp)" : "不插帧")
                                .font(.caption).foregroundColor(.secondary)
                        }
                        Text("HQ4 输入每边 16–1920，输出固定为输入 4×；需要 macOS 26+ 且已下载 Apple ML 模型。插帧需要 macOS 15.4+。关闭 HQ4 时可仅做插帧。")
                            .font(.caption).foregroundColor(.secondary)
                    } else if !isSeedVR2 {
                        HStack {
                            Text("生成精度").frame(width: 78, alignment: .leading)
                            Picker("", selection: $gen) {
                                Text("W8A8（快）").tag("w8a8")
                                Text("BF16（高保真）").tag("bf16")
                            }.pickerStyle(.segmented)
                            Text("缩放").frame(width: 40, alignment: .leading)
                            Picker("", selection: $scale) {
                                Text("4×").tag(4)
                                Text("2×").tag(2)
                            }.pickerStyle(.segmented).frame(width: 120)
                            Toggle("快速 2×", isOn: $fast).disabled(scale != 2)
                        }
                        HStack {
                            Text("window").frame(width: 78, alignment: .leading)
                            TextField("", value: $windowSize, formatter: NumberFormatter()).frame(width: 70)
                            Text("CRF").frame(width: 40, alignment: .leading)
                            TextField("", value: $crf, formatter: NumberFormatter()).frame(width: 60)
                        }
                    } else {
                        HStack {
                            Text("量化").frame(width: 78, alignment: .leading)
                            Picker("", selection: $seedQuantize) {
                                Text("自动").tag(0)
                                Text("8-bit").tag(8)
                                Text("6-bit").tag(6)
                                Text("5-bit").tag(5)
                                Text("4-bit").tag(4)
                                Text("3-bit").tag(3)
                            }.frame(width: 100)
                            Text("分辨率").frame(width: 46, alignment: .leading)
                            Picker("", selection: $seedResolution) {
                                Text("1×").tag("1x")
                                Text("2×").tag("2x")
                                Text("自动").tag("auto")
                                Text("自定义").tag("custom")
                            }.frame(width: 120)
                            if seedResolution == "custom" {
                                TextField("1080 / 3.5x", text: $seedCustomResolution).frame(width: 100)
                            }
                            Text("颜色").frame(width: 36, alignment: .leading)
                            Picker("", selection: $seedColorCorrection) {
                                Text("wavelet").tag("wavelet")
                                Text("lab").tag("lab")
                                Text("off").tag("off")
                            }.frame(width: 110)
                        }
                        HStack {
                            Toggle("VAE tiling", isOn: $seedVaeTiling)
                            Toggle("低内存", isOn: $seedLowRam)
                            Text("时序 chunk").frame(width: 68, alignment: .leading)
                            TextField("", value: $seedChunkSize, formatter: NumberFormatter()).frame(width: 56)
                                .disabled(inputIsImage)
                            Text("overlap").frame(width: 52, alignment: .leading)
                            TextField("", value: $seedChunkOverlap, formatter: NumberFormatter()).frame(width: 56)
                                .disabled(inputIsImage)
                        }
                    }
                    if !isHQ4 {
                        HStack {
                            Text("seed").frame(width: 78, alignment: .leading)
                            TextField("", value: $seed, formatter: NumberFormatter()).frame(width: 90)
                            Button("随机") { seed = Self.randomSeedValue() }
                                .disabled(isRunning)
                                .help("随机生成 seed（1…999999999）")
                            Toggle("每次随机", isOn: $randomSeedEachRun)
                                .disabled(isRunning)
                                .help("每次点“开始超分”时自动换一个随机 seed，日志与命令中会记录实际值")
                        }
                    }
                }
                .padding(4)
            }

            HStack {
                Button(isRunning ? "运行中…" : (isDownloading ? "下载中…" : "开始超分")) { run() }
                    .buttonStyle(.borderedProminent)
                    .disabled(inputURL == nil || isRunning || isDownloading)
                Button("复制命令") { copyCommand() }
                Button("打开输出目录") { openOutputDir() }
                Spacer()
                if !assetsOK && !isHQ4 {
                    Label(isSeedVR2 ? "模型缺失" : "权重缺失", systemImage: "exclamationmark.triangle").foregroundColor(.orange)
                }
                Text(status).font(.caption).foregroundColor(.secondary)
            }

            GroupBox("命令形式（VSR Studio 内嵌 RelayVSR / SeedVR2 / HQ4 引擎）") {
                TextEditor(text: .constant(commandString))
                    .font(.system(size: 11, design: .monospaced))
                    .frame(height: 56)
                    .disabled(true)
            }

            GroupBox("日志") {
                ScrollView {
                    Text(log)
                        .font(.system(size: 11, design: .monospaced))
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .textSelection(.enabled)
                }
                .frame(height: 170)
            }
        }
        .padding()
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
