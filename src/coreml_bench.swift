// Runs an exported FetalVision Core ML model natively (CPU / GPU / Neural Engine) and reports latency.
// usage: swift src/coreml_bench.swift <model.mlmodel> <input.f32> <output.f32> <n_timing> <all|cpu|gpu>
// input.f32: N images of 1x1x224x320 float32 (row-major). output.f32: all outputs of all images, outputs sorted by name.
import CoreML
import Foundation

let a = CommandLine.arguments
let H = 224, W = 320, per = H * W
let units: MLComputeUnits = a[5] == "cpu" ? .cpuOnly : (a[5] == "gpu" ? .cpuAndGPU : .all)
let compiled = try MLModel.compileModel(at: URL(fileURLWithPath: a[1]))
let cfg = MLModelConfiguration()
cfg.computeUnits = units
let model = try MLModel(contentsOf: compiled, configuration: cfg)
let data = try Data(contentsOf: URL(fileURLWithPath: a[2]))
var floats = [Float](repeating: 0, count: data.count / 4)
_ = floats.withUnsafeMutableBytes { data.copyBytes(to: $0) }
let nImg = floats.count / per
let names = model.modelDescription.outputDescriptionsByName.keys.sorted()

func input(_ i: Int) throws -> MLDictionaryFeatureProvider {
    let arr = try MLMultiArray(shape: [1, 1, NSNumber(value: H), NSNumber(value: W)], dataType: .float32)
    let p = arr.dataPointer.bindMemory(to: Float.self, capacity: per)
    for j in 0..<per { p[j] = floats[i * per + j] }
    return try MLDictionaryFeatureProvider(dictionary: ["image": arr])
}

var outAll = [Float]()
var shapes = [String]()
for i in 0..<nImg {
    let out = try model.prediction(from: try input(i))
    for n in names {
        let m = out.featureValue(for: n)!.multiArrayValue!
        if i == 0 { shapes.append("\(n):\(m.shape)") }
        for k in 0..<m.count { outAll.append(m[k].floatValue) }
    }
}
let x0 = try input(0)
for _ in 0..<5 { _ = try model.prediction(from: x0) }
let t0 = Date()
let nT = Int(a[4])!
for _ in 0..<nT { _ = try model.prediction(from: x0) }
let ms = Date().timeIntervalSince(t0) / Double(nT) * 1000
try outAll.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: URL(fileURLWithPath: a[3]))
print("OUTPUTS \(shapes.joined(separator: " "))")
print(String(format: "LATENCY_MS %.3f", ms))
