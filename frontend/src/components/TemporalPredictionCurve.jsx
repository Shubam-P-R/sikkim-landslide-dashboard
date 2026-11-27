import React from 'react';
import {
  ResponsiveContainer,
  ComposedChart,
  Area,
  Line,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ReferenceLine,
  Legend,
} from 'recharts';
import { Calendar, TrendingUp, CloudRain, AlertTriangle, ShieldCheck } from 'lucide-react';

const TIER_COLORS = {
  Low: { text: 'text-emerald-700', bg: 'bg-emerald-50', border: 'border-emerald-300', fill: '#10b981' },
  Moderate: { text: 'text-amber-700', bg: 'bg-amber-50', border: 'border-amber-300', fill: '#f59e0b' },
  High: { text: 'text-orange-700', bg: 'bg-orange-50', border: 'border-orange-300', fill: '#f97316' },
  Critical: { text: 'text-rose-700', bg: 'bg-rose-50', border: 'border-rose-300', fill: '#f43f5e' },
};

function formatDate(dateStr) {
  if (!dateStr) return '';
  const parts = dateStr.split('-');
  if (parts.length === 3) {
    const d = new Date(parts[0], parts[1] - 1, parts[2]);
    return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
  }
  return dateStr;
}

function formatDayOfWeek(dateStr) {
  if (!dateStr) return '';
  const parts = dateStr.split('-');
  if (parts.length === 3) {
    const d = new Date(parts[0], parts[1] - 1, parts[2]);
    return d.toLocaleDateString('en-US', { weekday: 'short' });
  }
  return '';
}

// Custom Tooltip component
function CustomTooltip({ active, payload, label }) {
  if (active && payload && payload.length) {
    const data = payload[0].payload;
    const tier = data.risk_tier || 'Low';
    const tierMeta = TIER_COLORS[tier] || TIER_COLORS.Low;

    return (
      <div className="bg-white/95 backdrop-blur-sm border border-slate-200 rounded-xl p-3 shadow-xl text-xs space-y-2 z-50 min-w-[210px]">
        <div className="flex justify-between items-center border-b border-slate-100 pb-1.5">
          <span className="font-bold text-slate-800">
            {formatDayOfWeek(data.date)}, {formatDate(data.date)}
          </span>
          <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold border ${tierMeta.bg} ${tierMeta.text} ${tierMeta.border}`}>
            {tier}
          </span>
        </div>

        <div className="space-y-1">
          <div className="flex justify-between items-center">
            <span className="text-slate-500 flex items-center gap-1">
              <TrendingUp className="w-3 h-3 text-indigo-600" /> Landslide Risk:
            </span>
            <span className="font-extrabold text-slate-900 text-sm">
              {data.risk_score_pct.toFixed(1)}%
            </span>
          </div>

          <div className="flex justify-between items-center">
            <span className="text-slate-500 flex items-center gap-1">
              <CloudRain className="w-3 h-3 text-sky-500" /> Daily Forecast Rain:
            </span>
            <span className="font-semibold text-sky-700">
              {data.forecasted_rainfall_mm.toFixed(1)} mm
            </span>
          </div>

          <div className="flex justify-between items-center pt-1 border-t border-slate-100 text-[11px]">
            <span className="text-slate-400">3-Day Antecedent:</span>
            <span className="font-mono text-slate-700">{data.rainfall_3d_mm.toFixed(1)} mm</span>
          </div>

          <div className="flex justify-between items-center text-[11px]">
            <span className="text-slate-400">7-Day Antecedent:</span>
            <span className="font-mono text-slate-700">{data.rainfall_7d_mm.toFixed(1)} mm</span>
          </div>
        </div>
      </div>
    );
  }
  return null;
}

// Custom Dot for Risk Line based on tier
function CustomizedDot(props) {
  const { cx, cy, payload } = props;
  if (cx === undefined || cy === undefined) return null;
  const tier = payload.risk_tier || 'Low';
  const color = (TIER_COLORS[tier] || TIER_COLORS.Low).fill;

  return (
    <circle
      cx={cx}
      cy={cy}
      r={4}
      stroke="#ffffff"
      strokeWidth={2}
      fill={color}
    />
  );
}

export default function TemporalPredictionCurve({ temporalData, loading }) {
  if (loading) {
    return (
      <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm space-y-3">
        <div className="flex items-center space-x-2 text-indigo-700 font-semibold text-sm">
          <Calendar className="w-4 h-4 animate-pulse" />
          <span>Generating Temporal Risk Curve...</span>
        </div>
        <div className="h-44 flex items-center justify-center bg-slate-50 rounded-xl text-slate-400 text-xs animate-pulse">
          Simulating rolling antecedent rainfall & multi-day hazard trajectory...
        </div>
      </div>
    );
  }

  if (!temporalData || temporalData.length === 0) {
    return null;
  }

  // Pre-process chart data
  const chartData = temporalData.map((d) => ({
    ...d,
    dateFormatted: `${formatDayOfWeek(d.date)} ${formatDate(d.date).split(' ')[1] || ''}`,
    risk_score_pct: Number((d.risk_score * 100).toFixed(1)),
  }));

  // Calculate summary stats
  const peakPoint = [...chartData].sort((a, b) => b.risk_score - a.risk_score)[0];
  const maxRainPoint = [...chartData].sort((a, b) => b.forecasted_rainfall_mm - a.forecasted_rainfall_mm)[0];
  const totalRain = chartData.reduce((acc, curr) => acc + curr.forecasted_rainfall_mm, 0);

  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm space-y-3.5">
      {/* Header */}
      <div className="flex justify-between items-start">
        <div>
          <div className="flex items-center space-x-1.5 text-slate-900 font-semibold text-sm">
            <TrendingUp className="w-4 h-4 text-indigo-600" />
            <span>Temporal Risk Curve</span>
          </div>
          <p className="text-[11px] text-slate-500 mt-0.5">
            Next 7-Day Rolling Antecedent Rainfall vs. ML Susceptibility
          </p>
        </div>

        {/* Hazard Threshold Pills */}
        <div className="hidden sm:flex items-center gap-1 text-[9px] font-semibold">
          <span className="px-1.5 py-0.5 rounded bg-emerald-100 text-emerald-800">Low</span>
          <span className="px-1.5 py-0.5 rounded bg-amber-100 text-amber-800">Mod</span>
          <span className="px-1.5 py-0.5 rounded bg-orange-100 text-orange-800">High</span>
          <span className="px-1.5 py-0.5 rounded bg-rose-100 text-rose-800">Crit</span>
        </div>
      </div>

      {/* Main Dual-Axis Chart */}
      <div className="w-full h-52">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart
            data={chartData}
            margin={{ top: 10, right: 10, left: -20, bottom: 0 }}
          >
            <defs>
              <linearGradient id="riskGradient" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#6366f1" stopOpacity={0.35} />
                <stop offset="95%" stopColor="#6366f1" stopOpacity={0.02} />
              </linearGradient>
              <linearGradient id="rainGradient" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#38bdf8" stopOpacity={0.7} />
                <stop offset="100%" stopColor="#0284c7" stopOpacity={0.3} />
              </linearGradient>
            </defs>

            <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />

            <XAxis
              dataKey="dateFormatted"
              tickLine={false}
              axisLine={{ stroke: '#e2e8f0' }}
              tick={{ fontSize: 10, fill: '#64748b' }}
            />

            {/* Left Y-Axis: Risk Score (%) */}
            <YAxis
              yAxisId="left"
              domain={[0, 100]}
              tickLine={false}
              axisLine={false}
              tick={{ fontSize: 10, fill: '#64748b' }}
              unit="%"
            />

            {/* Right Y-Axis: Daily Rainfall (mm) */}
            <YAxis
              yAxisId="right"
              orientation="right"
              domain={[0, (dataMax) => Math.max(30, Math.ceil(dataMax * 1.2))]}
              tickLine={false}
              axisLine={false}
              tick={{ fontSize: 9, fill: '#94a3b8' }}
              unit="mm"
            />

            <Tooltip content={<CustomTooltip />} />

            {/* Critical Threshold 75% */}
            <ReferenceLine
              yAxisId="left"
              y={75}
              stroke="#f43f5e"
              strokeDasharray="3 3"
              strokeWidth={1}
            />

            {/* High Threshold 50% */}
            <ReferenceLine
              yAxisId="left"
              y={50}
              stroke="#f97316"
              strokeDasharray="3 3"
              strokeWidth={1}
            />

            {/* Rainfall Bars on right axis */}
            <Bar
              yAxisId="right"
              dataKey="forecasted_rainfall_mm"
              name="Rain (mm)"
              fill="url(#rainGradient)"
              radius={[4, 4, 0, 0]}
              maxBarSize={22}
            />

            {/* Risk Area & Line on left axis */}
            <Area
              yAxisId="left"
              type="monotone"
              dataKey="risk_score_pct"
              name="Risk Score (%)"
              fill="url(#riskGradient)"
              stroke="#4f46e5"
              strokeWidth={2.5}
              dot={<CustomizedDot />}
              activeDot={{ r: 6, stroke: '#ffffff', strokeWidth: 2, fill: '#4338ca' }}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      {/* Legend & Forecast Highlights */}
      <div className="grid grid-cols-2 gap-2 pt-1 border-t border-slate-100 text-[11px]">
        <div className="bg-indigo-50/70 border border-indigo-100 rounded-lg p-2 flex items-center space-x-2">
          {peakPoint?.risk_score >= 0.75 ? (
            <AlertTriangle className="w-4 h-4 text-rose-600 flex-shrink-0" />
          ) : (
            <ShieldCheck className="w-4 h-4 text-indigo-600 flex-shrink-0" />
          )}
          <div>
            <div className="text-[10px] text-slate-500 font-medium">Peak Risk Outlook</div>
            <div className="font-bold text-slate-800">
              {peakPoint ? `${peakPoint.risk_score_pct}% (${peakPoint.risk_tier})` : 'N/A'}
            </div>
          </div>
        </div>

        <div className="bg-sky-50/70 border border-sky-100 rounded-lg p-2 flex items-center space-x-2">
          <CloudRain className="w-4 h-4 text-sky-600 flex-shrink-0" />
          <div>
            <div className="text-[10px] text-slate-500 font-medium">7-Day Total Rain</div>
            <div className="font-bold text-slate-800">
              {totalRain.toFixed(1)} mm
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
