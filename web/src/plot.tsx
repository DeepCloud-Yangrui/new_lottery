import React, { useEffect, useRef } from "react";
import * as ec from "echarts/core";
import { BarChart, LineChart } from "echarts/charts";
import {
  GridComponent,
  TooltipComponent,
  MarkLineComponent,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
ec.use([
  BarChart,
  LineChart,
  GridComponent,
  TooltipComponent,
  MarkLineComponent,
  CanvasRenderer,
]);
export default function Plot({
  labels,
  values,
  other,
  line = false,
  baseline,
  onPoint,
}: {
  labels: string[];
  values: number[];
  other?: number[];
  line?: boolean;
  baseline?: number;
  onPoint?: (n: number) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const plot = ec.init(ref.current!);
    const series = (data: number[], name: string, c: string) => ({
      name,
      data,
      type: line ? "line" : "bar",
      smooth: false,
      barMaxWidth: 32,
      itemStyle: { color: c, borderRadius: [5, 5, 0, 0] },
      symbolSize: 8,
      areaStyle: line ? { opacity: 0.1 } : undefined,
      markLine: baseline
        ? {
            symbol: "none",
            lineStyle: { color: "#a8baf8", type: "dashed" },
            label: { show: false },
            data: [{ yAxis: baseline }],
          }
        : undefined,
    });
    plot.setOption({
      grid: { top: 18, bottom: 32, left: 45, right: 12 },
      textStyle: { color: "#9aacbe" },
      tooltip: {
        trigger: "axis",
        confine: true,
        backgroundColor: "#101f33",
        textStyle: { color: "#f0f6ff" },
        borderColor: "#385269",
      },
      xAxis: {
        type: "category",
        data: labels,
        axisLine: { show: false },
        axisTick: { show: false },
      },
      yAxis: { type: "value", splitLine: { lineStyle: { color: "#20354a" } } },
      series: [
        series(values, other ? "左侧版本" : "数值", "#58ddc9"),
        ...(other ? [series(other, "右侧版本", "#929dff")] : []),
      ],
    });
    if (onPoint) plot.on("click", (e) => onPoint(e.dataIndex));
    const ro = new ResizeObserver(() => plot.resize());
    ro.observe(ref.current!);
    return () => {
      ro.disconnect();
      plot.dispose();
    };
  }, [labels, values, other, line, baseline, onPoint]);
  return (
    <div
      ref={ref}
      className="chart"
      role="img"
      aria-label={labels.map((t, i) => t + " " + values[i]).join("，")}
    />
  );
}
