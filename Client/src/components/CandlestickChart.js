import React, { useEffect, useRef, useState } from 'react';
import * as d3 from 'd3';

export const AreaChart = ({ data, width = 800, height = 400, priceChange = 0 }) => {
  const svgRef = useRef(null);
  const [tooltipData, setTooltipData] = useState(null);

  useEffect(() => {
    if (!data || data.length === 0) return;

    const svgEl = d3.select(svgRef.current);
    svgEl.selectAll("*").remove();

    // Ensure proper data formatting
    const formattedData = data.map(d => ({
      date: new Date(d.date),
      close: d.close || d.price,  // Use close if available, otherwise price
      open: d.open,
      high: d.high,
      low: d.low,
      volume: d.volume,
      isPrediction: d.isPrediction === true || d.isPrediction === "true"
    }));

    const margin = { top: 20, right: 30, bottom: 50, left: 60 };
    const innerWidth = width - margin.left - margin.right;
    const innerHeight = height - margin.top - margin.bottom;

    // Colors for different sections
    const actualColor = priceChange >= 0 ? '#4ade80' : '#f87171'; // Green for positive, Red for negative
    const predictionColor = '#a8b1b8'; // Light grey that matches the example

    const container = svgEl
      .attr("width", width)
      .attr("height", height)
      .attr("viewBox", `0 0 ${width} ${height}`)
      .append("g")
      .attr("transform", `translate(${margin.left}, ${margin.top})`);

    const xScale = d3.scaleTime()
      .domain(d3.extent(formattedData, d => d.date))
      .range([0, innerWidth]);

    const yScale = d3.scaleLinear()
      .domain([
        d3.min(formattedData, d => d.close) * 0.99,
        d3.max(formattedData, d => d.close) * 1.01
      ])
      .range([innerHeight, 0]);

    // Create gradients
    const defs = container.append("defs");
    
    // Gradient for actual data
    const actualGradient = defs.append("linearGradient")
      .attr("id", "area-gradient-actual")
      .attr("x1", "0").attr("y1", "0")
      .attr("x2", "0").attr("y2", "1");

    actualGradient.append("stop")
      .attr("offset", "0%")
      .attr("stop-color", actualColor)
      .attr("stop-opacity", 0.5);

    actualGradient.append("stop")
      .attr("offset", "100%")
      .attr("stop-color", actualColor)
      .attr("stop-opacity", 0);

    // Gradient for prediction data - very subtle grey
    const predictionGradient = defs.append("linearGradient")
      .attr("id", "area-gradient-prediction")
      .attr("x1", "0").attr("y1", "0")
      .attr("x2", "0").attr("y2", "1");

    predictionGradient.append("stop")
      .attr("offset", "0%")
      .attr("stop-color", predictionColor)
      .attr("stop-opacity", 0.15); // Even more subtle for the area

    predictionGradient.append("stop")
      .attr("offset", "100%")
      .attr("stop-color", predictionColor)
      .attr("stop-opacity", 0);

    const areaGen = d3.area()
      .x(d => xScale(d.date))
      .y0(innerHeight)
      .y1(d => yScale(d.close))
      .curve(d3.curveCatmullRom);

    const lineGen = d3.line()
      .x(d => xScale(d.date))
      .y(d => yScale(d.close))
      .curve(d3.curveCatmullRom);

    // Find the split point
    let splitIndex = formattedData.findIndex(d => d.isPrediction);
    if (splitIndex === -1) splitIndex = formattedData.length;

    const actualData = formattedData.slice(0, splitIndex);
    const predictionData = splitIndex > 0 ? formattedData.slice(splitIndex - 1) : []; // Include last actual point for smooth connection

    // Draw actual data first
    if (actualData.length > 0) {
      // Create the actual area fill
      container.append("path")
        .datum(actualData)
        .attr("d", areaGen)
        .attr("fill", "url(#area-gradient-actual)")
        .attr("opacity", 0)
        .transition()
        .duration(1500)
        .attr("opacity", 1);

      // Create the actual line
      const actualLinePath = container.append("path")
        .datum(actualData)
        .attr("fill", "none")
        .attr("stroke", actualColor)
        .attr("stroke-width", 2.5)
        .attr("d", lineGen);

      const totalLength = actualLinePath.node().getTotalLength();
      actualLinePath
        .attr("stroke-dasharray", totalLength + " " + totalLength)
        .attr("stroke-dashoffset", totalLength)
        .transition()
        .duration(1500)
        .ease(d3.easeCubicInOut)
        .attr("stroke-dashoffset", 0)
        .on("end", () => {
          // Draw prediction data after actual data animation completes
          if (predictionData.length > 0) {
            // Draw prediction area with very subtle opacity
            container.append("path")
              .datum(predictionData)
              .attr("d", areaGen)
              .attr("fill", "url(#area-gradient-prediction)")
              .attr("opacity", 0)
              .transition()
              .duration(800)
              .attr("opacity", 1);

            // Draw prediction line (solid, not dashed, to match the example)
            container.append("path")
              .datum(predictionData)
              .attr("fill", "none")
              .attr("stroke", predictionColor)
              .attr("stroke-width", 2.5)
              .attr("opacity", 0)
              .attr("d", lineGen)
              .transition()
              .duration(800)
              .attr("opacity", 1);
          }
        });

      // Add dots for actual data only (no dots for predictions)
      setTimeout(() => {
        container.selectAll(".dot-actual")
          .data(actualData)
          .enter()
          .append("circle")
          .attr("class", "dot-actual")
          .attr("cx", d => xScale(d.date))
          .attr("cy", d => yScale(d.close))
          .attr("r", 0)
          .attr("fill", actualColor)
          .attr("stroke", "#ffffff")
          .attr("stroke-width", 1.5)
          .transition()
          .delay((d, i) => i * 15)
          .duration(300)
          .attr("r", 3.5);
      }, 1500);
    }

    // X Axis
    const xAxis = container.append("g")
      .attr("transform", `translate(0, ${innerHeight})`)
      .attr("opacity", 0);
      
    xAxis.call(d3.axisBottom(xScale).ticks(6))
      .selectAll("text")
      .attr("fill", "#ccc");
      
    xAxis.transition()
      .duration(1000)
      .attr("opacity", 1);

    // Y Axis
    const yAxis = container.append("g")
      .attr("opacity", 0);
      
    yAxis.call(d3.axisLeft(yScale).ticks(6))
      .selectAll("text")
      .attr("fill", "#ccc");
      
    yAxis.transition()
      .duration(1000)
      .attr("opacity", 1);

    // Labels
    container.append("text")
      .attr("x", innerWidth / 2)
      .attr("y", innerHeight + margin.bottom - 10)
      .attr("text-anchor", "middle")
      .attr("fill", "#fff")
      .attr("opacity", 0)
      .text("Date")
      .transition()
      .delay(1000)
      .duration(800)
      .attr("opacity", 1);

    container.append("text")
      .attr("transform", "rotate(-90)")
      .attr("x", -innerHeight / 2)
      .attr("y", -margin.left + 20)
      .attr("text-anchor", "middle")
      .attr("fill", "#fff")
      .attr("opacity", 0)
      .text("Price")
      .transition()
      .delay(1000)
      .duration(800)
      .attr("opacity", 1);

    // Tooltip line & hover
    const tooltipLine = container.append("line")
      .attr("class", "tooltip-line")
      .attr("stroke", "#ffffff")
      .attr("stroke-width", 1.5)
      .attr("y1", 0)
      .attr("y2", innerHeight)
      .attr("visibility", "hidden");

    container.append("rect")
      .attr("width", innerWidth)
      .attr("height", innerHeight)
      .attr("fill", "none")
      .attr("pointer-events", "all")
      .on("mousemove", (event) => {
        const [mx] = d3.pointer(event);
        const xDate = xScale.invert(mx);
        const bisect = d3.bisector(d => d.date).left;
        const idx = bisect(formattedData, xDate, 1);
        const d0 = formattedData[idx - 1];
        const d1 = formattedData[idx];
        const d = d1 && (xDate - d0.date > d1.date - xDate) ? d1 : d0;
        if (d) {
          const cx = xScale(d.date);
          const cy = yScale(d.close);
          setTooltipData({ ...d, x: cx + margin.left, y: cy + margin.top });

          tooltipLine
            .attr("x1", cx)
            .attr("x2", cx)
            .attr("visibility", "visible");

          container.selectAll(".tooltip-circle").remove();
          container.append("circle")
            .attr("class", "tooltip-circle")
            .attr("cx", cx)
            .attr("cy", cy)
            .attr("r", 6)
            .attr("fill", d.isPrediction ? predictionColor : actualColor)
            .attr("stroke", "#ffffff")
            .attr("stroke-width", 2);
        }
      })
      .on("mouseout", () => {
        setTooltipData(null);
        tooltipLine.attr("visibility", "hidden");
        container.selectAll(".tooltip-circle").remove();
      });

  }, [data, width, height, priceChange]);

  const fmt = n => new Intl.NumberFormat().format(n);

  return (
    <div className="relative w-full h-full bg-gradient-to-b from-gray-900 to-gray-800 rounded-xl p-4 shadow-2xl border border-gray-700">
      <svg ref={svgRef} className="w-full h-full" />
      {tooltipData && (
        <div
          className="absolute bg-gray-800 border border-gray-600 p-2 rounded-lg shadow-lg text-white text-xs w-36 space-y-1 pointer-events-none transition-opacity duration-300"
          style={{ left: tooltipData.x + 15, top: tooltipData.y - 75 }}
        >
          <div className="font-semibold">{tooltipData.date.toLocaleDateString()} {tooltipData.isPrediction && '(Prediction)'}</div>
          <div>Price: {tooltipData.close?.toFixed(2)}</div>
          {!tooltipData.isPrediction && (
            <>
              {tooltipData.open && <div>Open: {tooltipData.open.toFixed(2)}</div>}
              {tooltipData.high && <div>High: {tooltipData.high.toFixed(2)}</div>}
              {tooltipData.low && <div>Low: {tooltipData.low.toFixed(2)}</div>}
              {tooltipData.volume > 0 && <div>Vol: {fmt(tooltipData.volume)}</div>}
            </>
          )}
        </div>
      )}
    </div>
  );
};