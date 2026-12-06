import Foundation

@main
struct MetricHistoryChecks {
    static func check(_ condition: @autoclosure () -> Bool, _ message: String) {
        precondition(condition(), message)
    }
    static func main() {
        var buffer = MetricHistoryBuffer()
        check(buffer.append(.init(timestamp:100,values:["power.system":10])),"first sample")
        check(!buffer.append(.init(timestamp:100,values:["power.system":99])),"duplicate timestamp")
        check(!buffer.append(.init(timestamp:100.2,values:[:])),"bounded sampling")
        check(buffer.append(.init(timestamp:100.5,values:["power.system":20])),"new sample")
        check(buffer.samples.count==2 && buffer.samples[0].values["power.system"]==10,"observed values retained")
        buffer.clear()
        for tick in 0..<10000 { buffer.append(.init(timestamp:Double(tick)/2,values:["memory.used":15])) }
        check(buffer.samples.count==3601,"capacity")
        check(buffer.samples.last!.timestamp-buffer.samples.first!.timestamp==1800,"retention")
        check(buffer.append(.init(timestamp:5,values:[:])) && buffer.samples.count==1,"clock rollback")
        buffer.clear()
        check(buffer.samples.isEmpty && !buffer.append(.init(timestamp:.nan,values:[:])),"clear and invalid time")
        let gaps:[MetricHistorySample] = [
            .init(timestamp:1,values:["gpu":0]),.init(timestamp:2,values:["gpu":.nan]),
            .init(timestamp:3,values:["gpu":50]),.init(timestamp:10,values:["gpu":75])]
        let segments=metricPlotSegments(gaps,key:"gpu")
        check(segments.count==3 && segments[0].first!.value==0,"unavailable and time gaps; real zeros")
        check(gaps[1].values["gpu"]==nil,"nonfinite reading omitted")
        let samples=(0..<1800).map { MetricHistorySample(timestamp:Double($0),values:["swap":$0==937 ? 500 : 0]) }
        let reduced=metricPlotSegments(samples,key:"swap",limit:160)[0]
        check(reduced.count<=162 && reduced.contains { $0.value==500 },"bounded plot preserves spike")
        check(reduced.first!.timestamp==0 && reduced.last!.timestamp==1799,"plot endpoints")
        print("Metric history checks passed: sampling, retention, rollback, gaps, zeros and spike preservation")
    }
}
