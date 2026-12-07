import SwiftUI

private struct HistorySeries: Identifiable {
    let key: String
    let label: String
    let color: Color
    var id: String { key }
}

private struct HistoryGroup: Identifiable {
    let title: String
    let unit: String
    let series: [HistorySeries]
    var bounds: ClosedRange<Double>? = nil
    var zeroBased = true
    var step = false
    var labels: [(Double, String)]? = nil
    var id: String { title }
}

struct MetricHistoryView: View {
    @ObservedObject var store: HudStore
    @State private var minutes = 5
    @State private var pausedAt: Date?
    @State private var pausedSamples: [MetricHistorySample]?

    private var groups: [HistoryGroup] { [
        .init(title: "Power", unit: "W", series: [.init(key:"power.system",label:"Mac",color:.blue),.init(key:"power.cpu",label:"CPU",color:.orange),.init(key:"power.gpu",label:"GPU",color:.purple)]),
        .init(title: "Memory", unit: "GiB", series: [.init(key:"memory.used",label:"Used",color:.blue),.init(key:"memory.headroom",label:"Headroom",color:.green),.init(key:"memory.swap",label:"Swap used",color:.orange),.init(key:"memory.total",label:"Total",color:.gray)]),
        .init(title: "Memory activity", unit: "MiB/s", series: [.init(key:"flow.compress",label:"Compression",color:.purple),.init(key:"flow.swapout",label:"Swap-out",color:.orange)]),
        .init(title: "CPU activity", unit: "%", series: [.init(key:"cpu.p",label:"P-cores",color:.blue),.init(key:"cpu.e",label:"E-cores",color:.teal)],bounds:0...100),
        .init(title: "GPU activity", unit: "%", series: [.init(key:"gpu.active",label:"Active",color:.purple)],bounds:0...100),
        .init(title: "Die temperature", unit: "°C", series: [.init(key:"thermal.die",label:"Die",color:.orange)],zeroBased:false),
        .init(title: "Memory bus power", unit: "W", series: [.init(key:"power.bus",label:"DRAM + controller",color:.teal)]),
        .init(title: "GPU P-state", unit: "index", series: [.init(key:"gpu.pstate",label:"Weighted state",color:.purple)]),
        .init(title: "Fan speed", unit: "RPM", series: [.init(key:"fan.rpm",label:"Fan",color:.teal)]),
        .init(title: "Fan level", unit: "%", series: [.init(key:"fan.percent",label:"Fan",color:.teal)],bounds:0...100),
        .init(title: "Battery", unit: "%", series: [.init(key:"battery.percent",label:"Charge",color:.green)],bounds:0...100),
        .init(title: "Power source", unit: "", series: [.init(key:"battery.source",label:"Source",color:.blue)],bounds:0...1,step:true,labels:[(0,"Mains"),(1,"Battery")]),
        .init(title: "Memory pressure", unit: "", series: [.init(key:"memory.pressure",label:"macOS",color:.orange)],bounds:1...4,step:true,labels:[(1,"Normal"),(2,"Warning"),(4,"Critical")]),
        .init(title: "Policy pressure", unit: "%", series: [.init(key:"pressure.cpu",label:"CPU",color:.blue),.init(key:"pressure.gpu",label:"GPU",color:.purple),.init(key:"pressure.memory",label:"Memory",color:.orange),.init(key:"pressure.thermal",label:"Thermal",color:.red),.init(key:"pressure.overall",label:"Overall",color:.primary)],bounds:0...100),
        .init(title: "Allowed agent duty", unit: "%", series: [.init(key:"policy.duty",label:"Allowed",color:.blue)],bounds:0...100,step:true),
        .init(title: "Agent memory", unit: "MiB", series: [.init(key:"agent.memory",label:"Footprint",color:.blue),.init(key:"agent.kv",label:"KV / recurrent",color:.purple)]),
        .init(title: "Agent CPU", unit: "% · 100 = one core", series: [.init(key:"agent.cpu",label:"Main process",color:.blue)]),
        .init(title: "Agent context", unit: "tokens", series: [.init(key:"agent.context",label:"In use",color:.blue),.init(key:"agent.budget",label:"Budget",color:.gray)]),
        .init(title: "Agent generation", unit: "tok/s", series: [.init(key:"agent.tps",label:"Decode",color:.purple)]),
        .init(title: "Waiting observations", unit: "count", series: [.init(key:"agent.pending",label:"Pending",color:.orange)],step:true),
    ] }

    var body: some View {
        let end = pausedAt ?? Date()
        let start = end.addingTimeInterval(-Double(minutes * 60))
        let all = pausedSamples ?? store.metricHistory.samples
        let samples = all.filter { $0.timestamp >= start.timeIntervalSince1970 && $0.timestamp <= end.timeIntervalSince1970 }
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    Text("MAC HISTORY").font(.system(size:11,weight:.bold,design:.monospaced))
                    Text(store.snapshot?.mode == "preview" ? "Preview · test feed, no model" : "Local history · up to 30 minutes while the HUD is open")
                        .font(.system(size:10)).foregroundStyle(.secondary)
                }
                Spacer()
                Button(pausedAt == nil ? "Pause" : "Resume") {
                    if pausedAt == nil { pausedAt = Date(); pausedSamples = store.metricHistory.samples }
                    else { pausedAt = nil; pausedSamples = nil }
                }.disabled(all.isEmpty)
                Button("Clear") { store.metricHistory.clear(); pausedAt = nil; pausedSamples = nil }
                    .help("Clear the chart history in this HUD session")
            }
            HStack {
                Text("Time window").fixedSize()
                Picker("Time window",selection:$minutes) {
                    ForEach([1,5,15,30],id:\.self) { Text("\($0)m").tag($0) }
                }.pickerStyle(.segmented).labelsHidden().frame(width:180)
                Spacer()
                Text(pausedAt == nil ? "● Live" : "Paused")
                    .foregroundStyle(pausedAt == nil ? Color.green : .secondary)
                Text("\(samples.count) samples").foregroundStyle(.secondary)
            }.font(.system(size:10,design:.monospaced))
            if let last = all.last, pausedAt == nil, Date().timeIntervalSince1970 - last.timestamp > 3 {
                Text("No new sample for \(Int(max(0, Date().timeIntervalSince1970-last.timestamp)))s")
                    .font(.caption).foregroundStyle(.orange)
            }
            if samples.isEmpty {
                VStack(spacing:8) {
                    Image(systemName:"chart.xyaxis.line").font(.title)
                    Text("Waiting for metric samples in this time window…")
                    Text("Charts fill as new agent readings arrive.").foregroundStyle(.secondary)
                }.font(.caption).frame(maxWidth:.infinity,minHeight:480)
            } else if store.debugVisible {
                ScrollView {
                    LazyVGrid(columns:[GridItem(.flexible()),GridItem(.flexible())],spacing:10) {
                        ForEach(groups) { group in
                            HistoryChartCard(group:group,samples:samples,start:start,end:end)
                        }
                    }.padding(.bottom,4)
                }.frame(height:480)
            }
            Text("Gaps mean no reading. Bus watts measure memory-system power, not bandwidth in GB/s.")
                .font(.system(size:9)).foregroundStyle(.secondary)
        }.textSelection(.enabled)
    }
}

private struct HistoryChartCard: View {
    let group: HistoryGroup
    let samples: [MetricHistorySample]
    let start: Date
    let end: Date

    private func number(_ value: Double) -> String {
        if abs(value) >= 100 { return String(format:"%.0f",value) }
        return String(format:"%.1f",value)
    }

    var body: some View {
        let plots = group.series.map { metricPlotSegments(samples,key:$0.key) }
        let values = plots.flatMap { $0.flatMap { $0.map(\.value) } }
        let lower = group.bounds?.lowerBound ?? (group.zeroBased ? 0 : floor((values.min() ?? 0)-3))
        let upper = group.bounds?.upperBound ?? max(lower+1,ceil((values.max() ?? 0)+(group.zeroBased ? max(1,(values.max() ?? 0)*0.08) : 3)))
        VStack(alignment:.leading,spacing:6) {
            HStack {
                Text(group.title).font(.system(size:11,weight:.semibold))
                Spacer()
                Text(group.unit).font(.system(size:9)).foregroundStyle(.secondary)
            }
            Canvas { context,size in
                let left:CGFloat = group.labels == nil ? 40 : 51
                let rect = CGRect(x:left,y:8,width:max(1,size.width-left-7),height:max(1,size.height-25))
                func y(_ value:Double)->CGFloat { rect.maxY-CGFloat((value-lower)/(upper-lower))*rect.height }
                func x(_ t:Double)->CGFloat { rect.minX+CGFloat((t-start.timeIntervalSince1970)/max(1,end.timeIntervalSince(start)))*rect.width }
                let ticks = group.labels ?? [(lower,number(lower)),((lower+upper)/2,number((lower+upper)/2)),(upper,number(upper))]
                for (value,label) in ticks {
                    var grid=Path();grid.move(to:CGPoint(x:rect.minX,y:y(value)));grid.addLine(to:CGPoint(x:rect.maxX,y:y(value)))
                    context.stroke(grid,with:.color(.secondary.opacity(0.14)),lineWidth:0.5)
                    context.draw(Text(label).font(.system(size:8,design:.monospaced)).foregroundColor(.secondary),at:CGPoint(x:rect.minX-5,y:y(value)),anchor:.trailing)
                }
                for (index,segments) in plots.enumerated() {
                    for segment in segments {
                        var path=Path()
                        for (i,point) in segment.enumerated() {
                            let position=CGPoint(x:x(point.timestamp),y:y(point.value))
                            if i==0 { path.move(to:position) }
                            else {
                                if group.step { path.addLine(to:CGPoint(x:position.x,y:y(segment[i-1].value))) }
                                path.addLine(to:position)
                            }
                        }
                        context.stroke(path,with:.color(group.series[index].color),lineWidth:1.5)
                        if segment.count==1,let p=segment.first {
                            context.fill(Path(ellipseIn:CGRect(x:x(p.timestamp)-2,y:y(p.value)-2,width:4,height:4)),with:.color(group.series[index].color))
                        }
                    }
                }
                for fraction in [0.0,0.5,1.0] {
                    let date=start.addingTimeInterval(end.timeIntervalSince(start)*fraction)
                    context.draw(Text(date,style:.time).font(.system(size:8,design:.monospaced)).foregroundColor(.secondary),at:CGPoint(x:rect.minX+CGFloat(fraction)*rect.width,y:size.height-3),anchor:fraction==0 ? .leading : fraction==1 ? .trailing : .center)
                }
                if values.isEmpty {
                    context.draw(Text("Unavailable").font(.caption).foregroundColor(.secondary),at:CGPoint(x:rect.midX,y:rect.midY))
                }
            }.frame(height:112).accessibilityLabel("\(group.title) over time")
            LazyVGrid(columns:[GridItem(.flexible(),alignment:.leading),GridItem(.flexible(),alignment:.leading)],alignment:.leading,spacing:3) {
                ForEach(group.series) { series in
                    let value=samples.last?.values[series.key]
                    HStack(spacing:4) {
                        Circle().fill(series.color).frame(width:5,height:5)
                        Text(series.label).lineLimit(1)
                        Spacer(minLength:1)
                        Text(value.map(number) ?? "—").monospacedDigit()
                    }.font(.system(size:9)).foregroundStyle(.secondary)
                }
            }
        }.padding(10).background(Color.primary.opacity(0.035),in:RoundedRectangle(cornerRadius:9))
    }
}
