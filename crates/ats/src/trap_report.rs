//! Standalone pure-Rust HTML + embedded SVG diagnostic report (`trap-report.html`)
//! in sharp, angular Visualis style with English labels and zero external dependencies.

use crate::ss4_policy::{
    RankOrbitSummary, Ss4EscapePolicy, StreamOccupancy, TrapTraceSample, STALL_BUCKET_LABELS,
};
use anyhow::Result;
use std::fmt::Write as _;
use std::path::Path;

pub struct ReportMeta<'a> {
    pub title: &'a str,
    pub experiment_id: Option<&'a str>,
    pub wall_s: f64,
    pub kernel_s: f64,
    pub best_rank: usize,
    pub start_rank: usize,
    pub walkers: u32,
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn render_stacked_occupancy_svg(
    title: &str,
    trace: &[TrapTraceSample],
    pick: fn(&TrapTraceSample) -> &StreamOccupancy,
) -> String {
    let w = 620.0f64;
    let h = 250.0f64;
    let ml = 48.0f64;
    let mr = 16.0f64;
    let mt = 28.0f64;
    let mb = 36.0f64;
    let pw = w - ml - mr;
    let ph = h - mt - mb;

    let mut svg = String::new();
    let _ = writeln!(
        svg,
        r##"<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="{}">"##,
        esc(title)
    );
    let _ = writeln!(svg, r##"<rect x="0" y="0" width="{w}" height="{h}" fill="#0f141c" stroke="#253041" stroke-width="1"/>"##);
    let _ = writeln!(
        svg,
        r##"<text x="{ml}" y="18" fill="#e5edf7" font-size="12" font-weight="600" font-family="ui-monospace, monospace">{}</text>"##,
        esc(title)
    );

    // Horizontal grid lines at 0, 25, 50, 75, 100%
    for p in [0, 25, 50, 75, 100] {
        let y = mt + ph * (1.0 - f64::from(p) / 100.0);
        let _ = writeln!(
            svg,
            r##"<line x1="{ml:.1}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" stroke="#1f2a38" stroke-width="1"/>"##,
            ml + pw
        );
        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{:.1}" text-anchor="end" fill="#8b9bb0" font-size="10" font-family="ui-monospace, monospace">{p}%</text>"##,
            ml - 6.0,
            y + 3.5
        );
    }

    if trace.is_empty() {
        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" fill="#8b9bb0" font-size="12">No samples recorded</text></svg>"##,
            ml + pw / 2.0,
            mt + ph / 2.0
        );
        return svg;
    }

    let max_t = trace
        .iter()
        .map(|s| s.elapsed_s)
        .fold(1.0f64, f64::max)
        .max(1.0);
    let x_of = |t: f64| -> f64 { ml + (t / max_t).clamp(0.0, 1.0) * pw };
    let y_of = |frac: f64| -> f64 { mt + (1.0 - frac.clamp(0.0, 1.0)) * ph };

    // Build stacked cumulative bands (Elliptic Active at bottom from 0% so it is never distorted):
    // Band 0: Elliptic Active O3/O6 (emerald #16a34a)
    // Band 1: Pure Orbit-2 Trap (red #dc2626)
    // Band 2: C32 Funnel (blue #0284c7)
    // Band 3: Other (purple #6b21a8)
    let pts: Vec<(f64, f64, f64, f64, f64)> = if trace.len() == 1 {
        let s = &trace[0];
        let o = pick(s);
        let y1 = o.elliptic_active_frac.clamp(0.0, 1.0);
        let y2 = (y1 + o.trap_r33_frac).clamp(y1, 1.0);
        let y3 = (y2 + o.c32_funnel_frac).clamp(y2, 1.0);
        vec![(0.0, y1, y2, y3, 1.0), (max_t, y1, y2, y3, 1.0)]
    } else {
        trace
            .iter()
            .map(|s| {
                let o = pick(s);
                let y1 = o.elliptic_active_frac.clamp(0.0, 1.0);
                let y2 = (y1 + o.trap_r33_frac).clamp(y1, 1.0);
                let y3 = (y2 + o.c32_funnel_frac).clamp(y2, 1.0);
                (s.elapsed_s, y1, y2, y3, 1.0)
            })
            .collect()
    };

    let mut draw_band = |lo: fn(&(f64, f64, f64, f64, f64)) -> f64,
                         hi: fn(&(f64, f64, f64, f64, f64)) -> f64,
                         fill: &str,
                         stroke: &str| {
        let mut poly = String::new();
        for p in &pts {
            let _ = write!(poly, "{:.1},{:.1} ", x_of(p.0), y_of(hi(p)));
        }
        for p in pts.iter().rev() {
            let _ = write!(poly, "{:.1},{:.1} ", x_of(p.0), y_of(lo(p)));
        }
        let _ = writeln!(
            svg,
            r##"<polygon points="{poly}" fill="{fill}" fill-opacity="0.72" stroke="none"/>"##
        );
        let mut line = String::new();
        for p in &pts {
            let _ = write!(line, "{:.1},{:.1} ", x_of(p.0), y_of(hi(p)));
        }
        let _ = writeln!(
            svg,
            r##"<polyline points="{line}" fill="none" stroke="{stroke}" stroke-width="1.5"/>"##
        );
    };

    draw_band(|_| 0.0, |p| p.1, "#16a34a", "#4ade80");
    draw_band(|p| p.1, |p| p.2, "#dc2626", "#f87171");
    draw_band(|p| p.2, |p| p.3, "#0284c7", "#38bdf8");
    draw_band(|p| p.3, |p| p.4, "#6b21a8", "#c084fc");

    // X-axis ticks
    for i in 0..=4 {
        let t = max_t * (i as f64) / 4.0;
        let x = x_of(t);
        let _ = writeln!(
            svg,
            r##"<line x1="{x:.1}" y1="{:.1}" x2="{x:.1}" y2="{:.1}" stroke="#334155" stroke-width="1"/>"##,
            mt + ph,
            mt + ph + 4.0
        );
        let _ = writeln!(
            svg,
            r##"<text x="{x:.1}" y="{:.1}" text-anchor="middle" fill="#8b9bb0" font-size="10" font-family="ui-monospace, monospace">{t:.0}s</text>"##,
            mt + ph + 16.0
        );
    }

    let _ = writeln!(svg, "</svg>");
    svg
}

fn render_rank_survival_svg(rows: &[RankOrbitSummary]) -> String {
    let w = 1260.0f64;
    let h = 290.0f64;
    let ml = 56.0f64;
    let mr = 58.0f64;
    let mt = 32.0f64;
    let mb = 44.0f64;
    let pw = w - ml - mr;
    let ph = h - mt - mb;

    let mut svg = String::new();
    let _ = writeln!(
        svg,
        r##"<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Elliptic and hyperbolic orbit survival by rank">"##
    );
    let _ = writeln!(svg, r##"<rect x="0" y="0" width="{w}" height="{h}" fill="#0f141c" stroke="#253041" stroke-width="1"/>"##);
    let _ = writeln!(
        svg,
        r##"<text x="{ml}" y="20" fill="#e5edf7" font-size="12" font-weight="600" font-family="ui-monospace, monospace">ELLIPTIC (O3/O6) &amp; HYPERBOLIC (B_HYP_O5) SURVIVAL ACROSS RANKS 36 -&gt; 31</text>"##
    );

    if rows.is_empty() {
        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" fill="#8b9bb0" font-size="12">No rank samples in 36..=31 recorded</text></svg>"##,
            ml + pw / 2.0,
            mt + ph / 2.0
        );
        return svg;
    }

    let max_bar = rows
        .iter()
        .map(|r| r.b_hyp_o5_mean.max(r.elliptic_o36_mean))
        .fold(4.0f64, f64::max)
        .ceil();

    for i in 0..=4 {
        let frac = i as f64 / 4.0;
        let y = mt + ph * (1.0 - frac);
        let lv = max_bar * frac;
        let rv = 100.0 * frac;
        let _ = writeln!(
            svg,
            r##"<line x1="{ml:.1}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" stroke="#1f2a38" stroke-width="1"/>"##,
            ml + pw
        );
        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{:.1}" text-anchor="end" fill="#8b9bb0" font-size="10" font-family="ui-monospace, monospace">{lv:.1}</text>"##,
            ml - 8.0,
            y + 3.5
        );
        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{:.1}" text-anchor="start" fill="#4ade80" font-size="10" font-family="ui-monospace, monospace">{rv:.0}%</text>"##,
            ml + pw + 8.0,
            y + 3.5
        );
    }

    let n = rows.len() as f64;
    let step = pw / n;
    let bw = (step * 0.24).clamp(14.0, 44.0);
    let mut line_pts = String::new();
    let mut trap_pts = String::new();

    for (idx, r) in rows.iter().enumerate() {
        let cx = ml + (idx as f64 + 0.5) * step;
        let h_bhyp = (r.b_hyp_o5_mean / max_bar).clamp(0.0, 1.0) * ph;
        let h_ell = (r.elliptic_o36_mean / max_bar).clamp(0.0, 1.0) * ph;
        let x_bhyp = cx - bw - 3.0;
        let x_ell = cx + 3.0;
        let _ = writeln!(
            svg,
            r##"<rect x="{x_bhyp:.1}" y="{:.1}" width="{bw:.1}" height="{h_bhyp:.1}" fill="#38bdf8" fill-opacity="0.85"/>"##,
            mt + ph - h_bhyp
        );
        let _ = writeln!(
            svg,
            r##"<rect x="{x_ell:.1}" y="{:.1}" width="{bw:.1}" height="{h_ell:.1}" fill="#22c55e" fill-opacity="0.85"/>"##,
            mt + ph - h_ell
        );
        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" fill="#bae6fd" font-size="10" font-family="ui-monospace, monospace">{:.2}</text>"##,
            x_bhyp + bw / 2.0,
            (mt + ph - h_bhyp - 4.0).max(mt + 10.0),
            r.b_hyp_o5_mean
        );
        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" fill="#bbf7d0" font-size="10" font-family="ui-monospace, monospace">{:.2}</text>"##,
            x_ell + bw / 2.0,
            (mt + ph - h_ell - 4.0).max(mt + 10.0),
            r.elliptic_o36_mean
        );
        let _ = writeln!(
            svg,
            r##"<text x="{cx:.1}" y="{:.1}" text-anchor="middle" fill="#e5edf7" font-size="11" font-weight="600" font-family="ui-monospace, monospace">r{} (n={})</text>"##,
            mt + ph + 18.0,
            r.rank,
            r.walkers
        );

        let y_ell_pct = mt + (1.0 - r.elliptic_active_frac.clamp(0.0, 1.0)) * ph;
        let y_trap_pct = mt + (1.0 - r.trap_pure_orb2_frac.clamp(0.0, 1.0)) * ph;
        let _ = write!(line_pts, "{cx:.1},{y_ell_pct:.1} ");
        let _ = write!(trap_pts, "{cx:.1},{y_trap_pct:.1} ");
    }

    let _ = writeln!(
        svg,
        r##"<polyline points="{line_pts}" fill="none" stroke="#4ade80" stroke-width="2.2"/>"##
    );
    let _ = writeln!(
        svg,
        r##"<polyline points="{trap_pts}" fill="none" stroke="#f87171" stroke-width="2.0" stroke-dasharray="6,4"/>"##
    );
    for (idx, r) in rows.iter().enumerate() {
        let cx = ml + (idx as f64 + 0.5) * step;
        let y_ell_pct = mt + (1.0 - r.elliptic_active_frac.clamp(0.0, 1.0)) * ph;
        let y_trap_pct = mt + (1.0 - r.trap_pure_orb2_frac.clamp(0.0, 1.0)) * ph;
        let _ = writeln!(svg, r##"<rect x="{:.1}" y="{:.1}" width="7" height="7" fill="#4ade80" stroke="#0f141c"/>"##, cx - 3.5, y_ell_pct - 3.5);
        let _ = writeln!(svg, r##"<rect x="{:.1}" y="{:.1}" width="7" height="7" fill="#f87171" stroke="#0f141c"/>"##, cx - 3.5, y_trap_pct - 3.5);
    }

    let _ = writeln!(
        svg,
        r##"<text x="{ml}" y="{:.1}" fill="#94a3b8" font-size="10" font-family="ui-monospace, monospace">Bars (left axis): cyan = mean B_hyp_o5, green = mean elliptic_o36 | Lines (right axis): solid green = elliptic-active %, dashed red = pure Orbit-2 trap %</text>"##,
        h - 8.0
    );
    let _ = writeln!(svg, "</svg>");
    svg
}

fn render_stall_hist_svg(policy: &Ss4EscapePolicy) -> String {
    let w = 620.0f64;
    let h = 260.0f64;
    let ml = 54.0f64;
    let mr = 18.0f64;
    let mt = 32.0f64;
    let mb = 52.0f64;
    let pw = w - ml - mr;
    let ph = h - mt - mb;

    let c = &policy.counters;
    let max_cnt = c.stall_hist.iter().copied().max().unwrap_or(1).max(1) as f64;
    let p_str = format!(
        "p50={} | p90={} | p99={} | max={}",
        c.stall_p50.map_or("-".into(), |v| v.to_string()),
        c.stall_p90.map_or("-".into(), |v| v.to_string()),
        c.stall_p99.map_or("-".into(), |v| v.to_string()),
        c.stall_steps_max
    );

    let mut svg = String::new();
    let _ = writeln!(
        svg,
        r##"<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Trap stall steps histogram">"##
    );
    let _ = writeln!(svg, r##"<rect x="0" y="0" width="{w}" height="{h}" fill="#0f141c" stroke="#253041" stroke-width="1"/>"##);
    let _ = writeln!(
        svg,
        r##"<text x="{ml}" y="19" fill="#e5edf7" font-size="11.5" font-weight="600" font-family="ui-monospace, monospace">TRAP STALL DURATION BEFORE ESCAPE ({})</text>"##,
        esc(&p_str)
    );

    for i in 0..=4 {
        let frac = i as f64 / 4.0;
        let y = mt + ph * (1.0 - frac);
        let v = (max_cnt * frac).round() as u64;
        let _ = writeln!(
            svg,
            r##"<line x1="{ml:.1}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" stroke="#1f2a38" stroke-width="1"/>"##,
            ml + pw
        );
        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{:.1}" text-anchor="end" fill="#8b9bb0" font-size="10" font-family="ui-monospace, monospace">{v}</text>"##,
            ml - 6.0,
            y + 3.5
        );
    }

    let step = pw / 12.0;
    let bw = (step * 0.72).max(10.0);
    for (i, label) in STALL_BUCKET_LABELS.iter().enumerate() {
        let cnt = c.stall_hist[i];
        let bh = (cnt as f64 / max_cnt).clamp(0.0, 1.0) * ph;
        let x = ml + (i as f64) * step + (step - bw) / 2.0;
        let y = mt + ph - bh;
        let _ = writeln!(
            svg,
            r##"<rect x="{x:.1}" y="{y:.1}" width="{bw:.1}" height="{bh:.1}" fill="#f59e0b" fill-opacity="0.88"/>"##
        );
        let tx = x + bw / 2.0;
        let ty = mt + ph + 14.0;
        let _ = writeln!(
            svg,
            r##"<text x="{tx:.1}" y="{ty:.1}" text-anchor="end" transform="rotate(-35 {tx:.1} {ty:.1})" fill="#94a3b8" font-size="9" font-family="ui-monospace, monospace">{label}</text>"##
        );
    }

    let _ = writeln!(svg, "</svg>");
    svg
}

fn render_r32_and_filter_svg(policy: &Ss4EscapePolicy) -> String {
    let w = 620.0f64;
    let h = 260.0f64;
    let ml = 168.0f64;
    let mr = 72.0f64;
    let mt = 34.0f64;
    let mb = 24.0f64;
    let pw = w - ml - mr;
    let ph = h - mt - mb;

    let c = &policy.counters;
    let items: [(&str, u64, &str); 7] = [
        ("Plus accepted", c.plus_accepted, "#22c55e"),
        ("Plus rejected", c.plus_rejected, "#ef4444"),
        ("C32 1-plus skipped", c.c32_plus_skipped, "#f59e0b"),
        ("2->4 Bridges injected", c.bridge_2to4_injected, "#38bdf8"),
        ("Continuous E for 100 iterations", c.bridge_2to4_survived_100steps, "#4ade80"),
        ("r32 hits in C32", c.r32_c32_hits, "#a855f7"),
        ("r32 novel + r31 hits", c.r32_novel_hits + c.r31_hits, "#facc15"),
    ];
    let max_v = items
        .iter()
        .map(|x| x.1)
        .max()
        .unwrap_or(1)
        .max(1) as f64;

    let mut svg = String::new();
    let _ = writeln!(
        svg,
        r##"<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Plus filter, bridges, and r32 hit breakdown">"##
    );
    let _ = writeln!(svg, r##"<rect x="0" y="0" width="{w}" height="{h}" fill="#0f141c" stroke="#253041" stroke-width="1"/>"##);
    let _ = writeln!(
        svg,
        r##"<text x="16" y="20" fill="#e5edf7" font-size="11.5" font-weight="600" font-family="ui-monospace, monospace">OPERATOR EFFECTIVENESS &amp; VERIFIED r32/r31 HITS (LOG10 SCALE)</text>"##
    );

    let row_h = ph / (items.len() as f64);
    let log_max = (max_v + 1.0).log10().max(1.0);
    for (idx, &(label, val, color)) in items.iter().enumerate() {
        let y = mt + idx as f64 * row_h + 4.0;
        let bh = (row_h - 10.0).max(12.0);
        let frac = if val == 0 {
            0.0
        } else {
            ((val as f64 + 1.0).log10() / log_max).clamp(0.02, 1.0)
        };
        let bw = frac * pw;
        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{:.1}" text-anchor="end" fill="#cbd5e1" font-size="10.5" font-family="ui-monospace, monospace">{label}</text>"##,
            ml - 10.0,
            y + bh * 0.72
        );
        let _ = writeln!(
            svg,
            r##"<rect x="{ml:.1}" y="{y:.1}" width="{pw:.1}" height="{bh:.1}" fill="#17202d"/>"##
        );
        if bw > 0.0 {
            let _ = writeln!(
                svg,
                r##"<rect x="{ml:.1}" y="{y:.1}" width="{bw:.1}" height="{bh:.1}" fill="{color}" fill-opacity="0.9"/>"##
            );
        }
        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{:.1}" fill="#e5edf7" font-size="10.5" font-weight="600" font-family="ui-monospace, monospace">{val}</text>"##,
            ml + pw + 8.0,
            y + bh * 0.72
        );
    }

    let _ = writeln!(svg, "</svg>");
    svg
}

pub fn render_html(meta: &ReportMeta<'_>, policy: &Ss4EscapePolicy) -> String {
    let c = &policy.counters;
    let last_occ = policy.trace.last().map(|s| &s.overall);
    let trap_pct = last_occ.map_or(0.0, |o| 100.0 * o.trap_r33_frac);
    let c32_pct = last_occ.map_or(0.0, |o| 100.0 * o.c32_funnel_frac);
    let ell_pct = last_occ.map_or(0.0, |o| 100.0 * o.elliptic_active_frac);
    let ell_mean = last_occ.map_or(0.0, |o| o.elliptic_factors_mean);
    let flips_m = if meta.kernel_s > 0.0 {
        c.flips as f64 / meta.kernel_s / 1e6
    } else {
        0.0
    };
    let br_surv_pct = if c.bridge_2to4_injected > 0 {
        100.0 * c.bridge_2to4_survived_100steps as f64 / c.bridge_2to4_injected as f64
    } else {
        0.0
    };
    let plus_tot = c.plus_accepted + c.plus_rejected;
    let plus_acc_pct = if plus_tot > 0 {
        100.0 * c.plus_accepted as f64 / plus_tot as f64
    } else {
        0.0
    };

    let svg_exploit = render_stacked_occupancy_svg(
        "EXPLOIT STREAM — TRAP VS C32 FUNNEL VS ELLIPTIC (%)",
        &policy.trace,
        |s| &s.exploit,
    );
    let svg_escape = render_stacked_occupancy_svg(
        "ESCAPE STREAM — TRAP VS C32 FUNNEL VS ELLIPTIC (%)",
        &policy.trace,
        |s| &s.escape,
    );
    let svg_ranks = render_rank_survival_svg(&policy.latest_by_rank);
    let svg_stall = render_stall_hist_svg(policy);
    let svg_ops = render_r32_and_filter_svg(policy);

    let mut rank_table_rows = String::new();
    for r in &policy.latest_by_rank {
        let _ = writeln!(
            rank_table_rows,
            "<tr><td>r{}</td><td>{}</td><td>{:.2}</td><td>{:.2}</td><td>{:.2}</td><td>{:.2}</td><td>{:.1}%</td><td>{:.1}%</td></tr>",
            r.rank,
            r.walkers,
            r.a_orb2_mean,
            r.b_orb2_mean,
            r.b_hyp_o5_mean,
            r.elliptic_o36_mean,
            100.0 * r.elliptic_active_frac,
            100.0 * r.trap_pure_orb2_frac
        );
    }

    let exp_id = meta.experiment_id.unwrap_or("local-no-visualis");
    format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{title} — Trap &amp; Orbit Telemetry</title>
<style>
  :root {{
    --bg: #080b10;
    --panel: #0f141c;
    --border: #253041;
    --text: #e5edf7;
    --muted: #8b9bb0;
    --green: #22c55e;
    --cyan: #38bdf8;
    --red: #ef4444;
    --amber: #f59e0b;
    --purple: #a855f7;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 20px 24px 40px;
    background: var(--bg);
    color: var(--text);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 13px;
    line-height: 1.45;
  }}
  header {{
    border: 1px solid var(--border);
    background: var(--panel);
    padding: 14px 18px;
    margin-bottom: 16px;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 12px;
  }}
  h1 {{ margin: 0; font-size: 16px; letter-spacing: 0.04em; text-transform: uppercase; }}
  .meta {{ color: var(--muted); font-size: 12px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 10px;
    margin-bottom: 16px;
  }}
  .kpi {{
    border: 1px solid var(--border);
    background: var(--panel);
    padding: 10px 12px;
  }}
  .kpi-label {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
  .kpi-sub {{ color: var(--muted); font-size: 11px; margin-top: 2px; }}
  .section-title {{
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--cyan);
    border-bottom: 1px solid var(--border);
    padding-bottom: 4px;
    margin: 20px 0 10px;
  }}
  .grid-2 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(480px, 1fr));
    gap: 12px;
  }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  .legend {{
    display: flex;
    gap: 18px;
    flex-wrap: wrap;
    margin: 8px 0 4px;
    font-size: 11.5px;
    color: var(--muted);
  }}
  .swatch {{ display: inline-block; width: 10px; height: 10px; margin-right: 6px; vertical-align: middle; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    background: var(--panel);
    border: 1px solid var(--border);
    margin-top: 10px;
  }}
  th, td {{
    border: 1px solid var(--border);
    padding: 6px 10px;
    text-align: right;
  }}
  th {{ background: #141c27; color: var(--muted); font-size: 11px; text-transform: uppercase; }}
  td:first-child, th:first-child {{ text-align: left; }}
</style>
</head>
<body>
<header>
  <h1>{title} — SS4 Trap &amp; Orbit Telemetry</h1>
  <div class="meta">Visualis ID: {exp_id} | Start: r{start} -&gt; Best: r{best} | Walkers: {walkers} (escape {esc_pct:.0}%) | Wall: {wall:.1}s | Kernel: {kern:.1}s</div>
</header>

<section class="kpi-grid">
  <div class="kpi"><div class="kpi-label">Best Verified Rank</div><div class="kpi-val">r{best}</div><div class="kpi-sub">r31 hits: {r31} | novel r32: {r32n}</div></div>
  <div class="kpi"><div class="kpi-label">Kernel Throughput</div><div class="kpi-val">{flips_m:.1} M/s</div><div class="kpi-sub">Total flips: {flips}</div></div>
  <div class="kpi"><div class="kpi-label">Pure Orbit-2 Trap</div><div class="kpi-val" style="color:var(--red)">{trap_pct:.1}%</div><div class="kpi-sub">All A and B factors in orbit 2</div></div>
  <div class="kpi"><div class="kpi-label">C32 Funnel Share</div><div class="kpi-val" style="color:var(--cyan)">{c32_pct:.1}%</div><div class="kpi-sub">r32 C32 hits: {r32c} (B:{r32b} / tau:{r32t})</div></div>
  <div class="kpi"><div class="kpi-label">Elliptic Active</div><div class="kpi-val" style="color:var(--green)">{ell_pct:.1}%</div><div class="kpi-sub">Mean O3/O6 factors: {ell_mean:.2}</div></div>
  <div class="kpi"><div class="kpi-label">2-&gt;4 Bridge Survival</div><div class="kpi-val" style="color:var(--green)">{br_surv_pct:.1}%</div><div class="kpi-sub">{br_surv} / {br_inj} retained E for 100 iterations</div></div>
  <div class="kpi"><div class="kpi-label">Plus Filter Accept</div><div class="kpi-val" style="color:var(--amber)">{plus_acc_pct:.1}%</div><div class="kpi-sub">acc {p_acc} / rej {p_rej} (C32 skip {c32_skip})</div></div>
  <div class="kpi"><div class="kpi-label">Trap Breaks &amp; Tau</div><div class="kpi-val">{tb_tot}</div><div class="kpi-sub">bridge {tb_br} | restart {tb_rs} | tau {tau_rs}</div></div>
</section>

<div class="section-title">1. Trap Occupancy Over Time (Exploit vs Escape Stream)</div>
<div class="legend">
  <span><i class="swatch" style="background:#16a34a"></i>Elliptic Active (Orbits 3 &amp; 6, from 0%)</span>
  <span><i class="swatch" style="background:#dc2626"></i>Pure Orbit-2 Trap (all A and B factors in orbit 2)</span>
  <span><i class="swatch" style="background:#0284c7"></i>C32 Funnel</span>
  <span><i class="swatch" style="background:#6b21a8"></i>Other</span>
</div>
<div class="grid-2">
  {svg_exploit}
  {svg_escape}
</div>

<div class="section-title">2. Elliptic Factor &amp; Hyperbolic Occupancy by Length (36 -&gt; 31)</div>
{svg_ranks}
<table>
  <thead>
    <tr><th>Rank</th><th>Walker snapshots</th><th>Mean A_orb2</th><th>Mean B_orb2</th><th>Mean B_hyp_o5</th><th>Mean elliptic_o36</th><th>Elliptic Active %</th><th>Pure Orbit-2 Trap %</th></tr>
  </thead>
  <tbody>
    {rank_table_rows}
  </tbody>
</table>

<div class="section-title">3. Escape &amp; Plus-Filter Effectiveness</div>
<div class="grid-2">
  {svg_stall}
  {svg_ops}
</div>
<div class="section-title">4. Verified transition records</div>
<p>{captured} saved in discovery.jsonl, {dropped} omitted by per-epoch caps.
Of {elliptic33} elliptic length-33 samples, {pivot33} have a reduction to C32 and {unresolved33} are unresolved.
These are event counts. Repeated states are possible.</p>
</body>
</html>
"##,
        captured=policy.discovery.captured,dropped=policy.discovery.dropped.iter().sum::<u64>(),
        elliptic33=policy.discovery.elliptic33,pivot33=policy.discovery.pivot33,unresolved33=policy.discovery.unresolved33,
        title = esc(meta.title),
        exp_id = esc(exp_id),
        start = meta.start_rank,
        best = meta.best_rank,
        walkers = meta.walkers,
        esc_pct = 100.0 * policy.config.escape_frac,
        wall = meta.wall_s,
        kern = meta.kernel_s,
        r31 = c.r31_hits,
        r32n = c.r32_novel_hits,
        r32c = c.r32_c32_hits,
        r32b = c.r32_c32_b_hits,
        r32t = c.r32_c32_tau_hits,
        flips = c.flips,
        br_surv = c.bridge_2to4_survived_100steps,
        br_inj = c.bridge_2to4_injected,
        p_acc = c.plus_accepted,
        p_rej = c.plus_rejected,
        c32_skip = c.c32_plus_skipped,
        tb_tot = c.trap_breaks_bridge + c.trap_breaks_restart,
        tb_br = c.trap_breaks_bridge,
        tb_rs = c.trap_breaks_restart,
        tau_rs = c.tau_restarts,
    )
}

pub fn write_html(path: &Path, meta: &ReportMeta<'_>, policy: &Ss4EscapePolicy) -> Result<()> {
    let html = render_html(meta, policy);
    crate::core::atomic_write(path, html.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ss4_policy::{
        RankOrbitSummary, Ss4EscapeConfig, Ss4EscapePolicy, StreamOccupancy, TrapCounters,
        TrapTraceSample,
    };

    #[test]
    fn renders_self_contained_svg_html_report() {
        let mut cfg = Ss4EscapeConfig::default();
        cfg.ss4_escape = true;
        let mut pol = Ss4EscapePolicy::new(cfg);
        pol.counters = TrapCounters {
            flips: 1_000_000,
            plus_accepted: 80,
            plus_rejected: 220,
            c32_plus_skipped: 15,
            bridge_2to4_injected: 40,
            bridge_2to4_survived_100steps: 10,
            r32_c32_hits: 2,
            r32_novel_hits: 0,
            r31_hits: 0,
            stall_p50: Some(64),
            stall_p90: Some(256),
            stall_p99: Some(512),
            ..Default::default()
        };
        pol.trace.push(TrapTraceSample {
            time: "2026-12-30T02:00:00.000Z".into(),
            elapsed_s: 15.0,
            kernel_s: 14.0,
            best_rank: 32,
            flips_per_s: 71_428.0,
            overall: StreamOccupancy {
                walkers: 128,
                trap_r33_frac: 0.4,
                c32_funnel_frac: 0.3,
                elliptic_active_frac: 0.25,
                other_frac: 0.05,
                elliptic_factors_mean: 1.2,
            },
            exploit: StreamOccupancy {
                walkers: 32,
                trap_r33_frac: 0.2,
                c32_funnel_frac: 0.8,
                elliptic_active_frac: 0.0,
                other_frac: 0.0,
                elliptic_factors_mean: 0.0,
            },
            escape: StreamOccupancy {
                walkers: 96,
                trap_r33_frac: 0.47,
                c32_funnel_frac: 0.13,
                elliptic_active_frac: 0.33,
                other_frac: 0.07,
                elliptic_factors_mean: 1.6,
            },
            counters: pol.counters.clone(),
        });
        pol.latest_by_rank.push(RankOrbitSummary {
            rank: 33,
            walkers: 64,
            a_orb2_mean: 31.0,
            b_orb2_mean: 30.0,
            b_hyp_o5_mean: 1.2,
            elliptic_o36_mean: 0.8,
            elliptic_active_frac: 0.3,
            trap_pure_orb2_frac: 0.4,
        });
        let html = render_html(
            &ReportMeta {
                title: "Smoke Test",
                experiment_id: Some("ats-smoke-test"),
                wall_s: 300.0,
                kernel_s: 280.0,
                best_rank: 32,
                start_rank: 36,
                walkers: 4096,
            },
            &pol,
        );
        assert!(html.contains("<svg "));
        assert!(html.contains("EXPLOIT STREAM"));
        assert!(html.contains("ESCAPE STREAM"));
        assert!(html.contains("TRAP STALL DURATION BEFORE ESCAPE"));
        assert!(html.contains("ELLIPTIC (O3/O6)"));
        assert!(!html.contains("<script"));
    }
}
