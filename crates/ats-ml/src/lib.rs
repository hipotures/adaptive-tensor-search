use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Exact Evaluation Metrics
// ---------------------------------------------------------------------------

pub fn r2_score(y_true: &[f64], y_pred: &[f64]) -> f64 {
    if y_true.is_empty() {
        return 0.0;
    }
    let mean = y_true.iter().sum::<f64>() / y_true.len() as f64;
    let mut ss_res = 0.0;
    let mut ss_tot = 0.0;
    for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
        let r = yt - yp;
        let t = yt - mean;
        ss_res += r * r;
        ss_tot += t * t;
    }
    if ss_tot <= 1e-12 {
        0.0
    } else {
        1.0 - ss_res / ss_tot
    }
}

pub fn mae_score(y_true: &[f64], y_pred: &[f64]) -> f64 {
    if y_true.is_empty() {
        return 0.0;
    }
    y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
        / y_true.len() as f64
}

fn average_ranks(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && x[order[j]] == x[order[i]] {
            j += 1;
        }
        let avg_r = 0.5 * (i + j - 1) as f64 + 1.0;
        for &idx in &order[i..j] {
            ranks[idx] = avg_r;
        }
        i = j;
    }
    ranks
}

pub fn spearman_rho(y_true: &[f64], y_pred: &[f64]) -> f64 {
    if y_true.len() < 2 {
        return 0.0;
    }
    let rx = average_ranks(y_true);
    let ry = average_ranks(y_pred);
    let mx = rx.iter().sum::<f64>() / rx.len() as f64;
    let my = ry.iter().sum::<f64>() / ry.len() as f64;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for (&a, &b) in rx.iter().zip(ry.iter()) {
        let da = a - mx;
        let db = b - my;
        num += da * db;
        dx2 += da * da;
        dy2 += db * db;
    }
    let denom = (dx2 * dy2).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        num / denom
    }
}

pub fn roc_auc_score(y_true: &[f64], scores: &[f64]) -> f64 {
    let n = y_true.len();
    let n_pos = y_true.iter().filter(|&&v| v > 0.5).count();
    let n_neg = n.saturating_sub(n_pos);
    if n_pos == 0 || n_neg == 0 {
        return 0.5;
    }
    let ranks = average_ranks(scores);
    let sum_pos: f64 = ranks
        .iter()
        .zip(y_true.iter())
        .filter(|(_, &y)| y > 0.5)
        .map(|(&r, _)| r)
        .sum();
    (sum_pos - (n_pos * (n_pos + 1)) as f64 / 2.0) / (n_pos * n_neg) as f64
}

pub fn pr_auc_score(y_true: &[f64], scores: &[f64]) -> f64 {
    let n = y_true.len();
    let n_pos = y_true.iter().filter(|&&v| v > 0.5).count();
    if n_pos == 0 {
        return 0.0;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let mut tp = 0usize;
    let mut ap = 0.0;
    for (k, &idx) in order.iter().enumerate() {
        if y_true[idx] > 0.5 {
            tp += 1;
            ap += tp as f64 / (k + 1) as f64;
        }
    }
    ap / n_pos as f64
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopKMetrics {
    pub k: usize,
    pub precision: f64,
    pub recall: f64,
    pub lift: f64,
}

pub fn top_k_metrics(y_true: &[f64], scores: &[f64], frac: f64) -> TopKMetrics {
    let n = y_true.len();
    if n == 0 {
        return TopKMetrics {
            k: 0,
            precision: 0.0,
            recall: 0.0,
            lift: 0.0,
        };
    }
    let k = ((n as f64 * frac).round() as usize).max(1).min(n);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let tot_pos = y_true.iter().filter(|&&v| v > 0.5).count();
    let tp = order[..k].iter().filter(|&&i| y_true[i] > 0.5).count();
    let prec = tp as f64 / k as f64;
    let rec = if tot_pos > 0 {
        tp as f64 / tot_pos as f64
    } else {
        0.0
    };
    let lift = if tot_pos > 0 {
        prec / (tot_pos as f64 / n as f64)
    } else {
        0.0
    };
    TopKMetrics {
        k,
        precision: (prec * 10000.0).round() / 10000.0,
        recall: (rec * 10000.0).round() / 10000.0,
        lift: (lift * 1000.0).round() / 1000.0,
    }
}

// ---------------------------------------------------------------------------
// Linear System Solver (Gaussian Elimination with Partial Pivoting)
// ---------------------------------------------------------------------------

pub fn solve_linear_system(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for col in 0..n {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for row in (col + 1)..n {
            let v = a[row][col].abs();
            if v > best {
                best = v;
                piv = row;
            }
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        if diag.abs() < 1e-12 {
            continue;
        }
        for row in (col + 1)..n {
            let factor = a[row][col] / diag;
            if factor == 0.0 {
                continue;
            }
            for k in col..n {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let diag = a[row][row];
        if diag.abs() < 1e-12 {
            x[row] = 0.0;
            continue;
        }
        let mut s = b[row];
        for k in (row + 1)..n {
            s -= a[row][k] * x[k];
        }
        x[row] = s / diag;
    }
    x
}

// ---------------------------------------------------------------------------
// Standardized Ridge Regressor (Pure Rust, < 0.2 ms fit)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RidgeRegressor {
    pub alpha: f64,
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
    pub weights: Vec<f64>,
    pub bias: f64,
}

impl RidgeRegressor {
    pub fn fit(x: &[&[f64]], y: &[f64], alpha: f64) -> Self {
        let n = x.len();
        let d = if n > 0 { x[0].len() } else { 0 };
        if n == 0 || d == 0 {
            return Self {
                alpha,
                mean: vec![0.0; d],
                std: vec![1.0; d],
                weights: vec![0.0; d],
                bias: 0.0,
            };
        }
        let mut mean = vec![0.0; d];
        for row in x {
            for j in 0..d {
                mean[j] += row[j];
            }
        }
        for v in &mut mean {
            *v /= n as f64;
        }
        let mut std = vec![0.0; d];
        for row in x {
            for j in 0..d {
                let diff = row[j] - mean[j];
                std[j] += diff * diff;
            }
        }
        for v in &mut std {
            *v = (*v / n as f64).sqrt();
            if *v < 1e-8 {
                *v = 1.0;
            }
        }
        let bias = y.iter().sum::<f64>() / n as f64;

        let mut xtx = vec![vec![0.0; d]; d];
        let mut xty = vec![0.0; d];
        let mut xs = vec![0.0; d];
        for (row, &yi) in x.iter().zip(y.iter()) {
            let yc = yi - bias;
            for j in 0..d {
                xs[j] = (row[j] - mean[j]) / std[j];
            }
            for j in 0..d {
                let xj = xs[j];
                xty[j] += xj * yc;
                for k in j..d {
                    xtx[j][k] += xj * xs[k];
                }
            }
        }
        for j in 0..d {
            xtx[j][j] += alpha;
            for k in (j + 1)..d {
                xtx[k][j] = xtx[j][k];
            }
        }
        let weights = solve_linear_system(xtx, xty);
        Self {
            alpha,
            mean,
            std,
            weights,
            bias,
        }
    }

    pub fn predict_one(&self, row: &[f64]) -> f64 {
        let mut s = self.bias;
        for j in 0..self.weights.len().min(row.len()) {
            s += self.weights[j] * ((row[j] - self.mean[j]) / self.std[j]);
        }
        s
    }

    pub fn predict_batch(&self, x: &[&[f64]]) -> Vec<f64> {
        x.iter().map(|r| self.predict_one(r)).collect()
    }
}

// ---------------------------------------------------------------------------
// L2 Logistic Classifier (IRLS Newton, < 1 ms fit)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogisticL2Classifier {
    pub l2: f64,
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
    pub weights: Vec<f64>, // weights[0] = bias, weights[1..=d] = feature weights
}

impl LogisticL2Classifier {
    pub fn fit(x: &[&[f64]], y: &[f64], l2: f64) -> Self {
        let n = x.len();
        let d = if n > 0 { x[0].len() } else { 0 };
        if n == 0 || d == 0 {
            return Self {
                l2,
                mean: vec![0.0; d],
                std: vec![1.0; d],
                weights: vec![0.0; d + 1],
            };
        }
        let mut mean = vec![0.0; d];
        for row in x {
            for j in 0..d {
                mean[j] += row[j];
            }
        }
        for v in &mut mean {
            *v /= n as f64;
        }
        let mut std = vec![0.0; d];
        for row in x {
            for j in 0..d {
                let diff = row[j] - mean[j];
                std[j] += diff * diff;
            }
        }
        for v in &mut std {
            *v = (*v / n as f64).sqrt();
            if *v < 1e-8 {
                *v = 1.0;
            }
        }

        let mut xs: Vec<Vec<f64>> = Vec::with_capacity(n);
        for row in x {
            let mut r = Vec::with_capacity(d + 1);
            r.push(1.0);
            for j in 0..d {
                r.push((row[j] - mean[j]) / std[j]);
            }
            xs.push(r);
        }

        let mut w = vec![0.0; d + 1];
        let p0 = (y.iter().sum::<f64>() / n as f64).clamp(1e-4, 1.0 - 1e-4);
        w[0] = (p0 / (1.0 - p0)).ln();

        let p_dim = d + 1;
        for _ in 0..18 {
            let mut h = vec![vec![0.0; p_dim]; p_dim];
            let mut grad = vec![0.0; p_dim];
            for (r, &yi) in xs.iter().zip(y.iter()) {
                let mut z = 0.0;
                for j in 0..p_dim {
                    z += r[j] * w[j];
                }
                let prob = 1.0 / (1.0 + (-z.clamp(-20.0, 20.0)).exp());
                let wt = (prob * (1.0 - prob)).clamp(1e-6, 0.25);
                let diff = prob - yi;
                for j in 0..p_dim {
                    let rj = r[j];
                    grad[j] += rj * diff;
                    let w_rj = wt * rj;
                    for k in j..p_dim {
                        h[j][k] += w_rj * r[k];
                    }
                }
            }
            h[0][0] += 1e-6;
            for j in 1..p_dim {
                grad[j] += l2 * w[j];
                h[j][j] += l2 + 1e-6;
            }
            for j in 0..p_dim {
                for k in (j + 1)..p_dim {
                    h[k][j] = h[j][k];
                }
            }
            let step = solve_linear_system(h, grad);
            let mut max_step = 0.0f64;
            for j in 0..p_dim {
                w[j] -= step[j];
                max_step = max_step.max(step[j].abs());
            }
            if max_step < 1e-5 {
                break;
            }
        }

        Self {
            l2,
            mean,
            std,
            weights: w,
        }
    }

    pub fn predict_proba_one(&self, row: &[f64]) -> f64 {
        let mut z = self.weights[0];
        for j in 0..self.mean.len().min(row.len()) {
            z += self.weights[j + 1] * ((row[j] - self.mean[j]) / self.std[j]);
        }
        1.0 / (1.0 + (-z.clamp(-20.0, 20.0)).exp())
    }

    pub fn predict_proba_batch(&self, x: &[&[f64]]) -> Vec<f64> {
        x.iter().map(|r| self.predict_proba_one(r)).collect()
    }
}

// ---------------------------------------------------------------------------
// Ultra-Fast Pure-Rust Pre-Binned Histogram Depth-3 GBDT (< 25 ms fit!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GbdtLoss {
    Mse,
    LogLoss,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FlatTreeNode {
    feat: i16, // -1 = leaf
    bin_thresh: u8,
    thresh: f64,
    left: u16,
    right: u16,
    value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastGbdt {
    pub loss: GbdtLoss,
    pub learning_rate: f64,
    pub init_val: f64,
    trees: Vec<Vec<FlatTreeNode>>,
    pub feature_gain: Vec<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct GbdtParams {
    pub n_estimators: usize,
    pub learning_rate: f64,
    pub max_depth: usize,
    pub min_samples_leaf: usize,
    pub l2_leaf: f64,
    pub n_bins: usize,
    pub loss: GbdtLoss,
}

impl Default for GbdtParams {
    fn default() -> Self {
        Self {
            n_estimators: 45,
            learning_rate: 0.08,
            max_depth: 3,
            min_samples_leaf: 20,
            l2_leaf: 8.0,
            n_bins: 20,
            loss: GbdtLoss::Mse,
        }
    }
}

impl FastGbdt {
    pub fn fit(x: &[&[f64]], y: &[f64], params: GbdtParams) -> Self {
        Self::fit_weighted(x, y, None, params)
    }

    pub fn fit_weighted(
        x: &[&[f64]],
        y: &[f64],
        sample_weights: Option<&[f64]>,
        params: GbdtParams,
    ) -> Self {
        let n = x.len();
        let d = if n > 0 { x[0].len() } else { 0 };
        if n == 0 || d == 0 {
            return Self {
                loss: params.loss,
                learning_rate: params.learning_rate,
                init_val: 0.0,
                trees: Vec::new(),
                feature_gain: vec![0.0; d],
            };
        }

        // Pre-bin column-major for cache-friendly histograms: x_bins[j * n + i]
        let mut thresholds: Vec<Vec<f64>> = Vec::with_capacity(d);
        let mut n_bins_per_feat: Vec<usize> = Vec::with_capacity(d);
        let mut x_bins: Vec<u8> = vec![0u8; d * n];
        let mut col_buf: Vec<f64> = Vec::with_capacity(n);

        for j in 0..d {
            col_buf.clear();
            for row in x {
                col_buf.push(row[j]);
            }
            col_buf.sort_by(|a, b| a.total_cmp(b));
            let mut th = Vec::with_capacity(params.n_bins);
            for b in 1..params.n_bins {
                let q_idx = ((b * n) / params.n_bins).min(n - 1);
                let v = col_buf[q_idx];
                if th.last().map(|&prev| v > prev).unwrap_or(true) {
                    th.push(v);
                }
            }
            // Drop last threshold if equal to max
            if let Some(&last_v) = th.last() {
                if last_v >= col_buf[n - 1] {
                    th.pop();
                }
            }
            let nb = th.len() + 1;
            n_bins_per_feat.push(nb);
            let col_slice = &mut x_bins[j * n..(j + 1) * n];
            if !th.is_empty() {
                for (i, row) in x.iter().enumerate() {
                    let v = row[j];
                    let pos = th.partition_point(|&t| t < v);
                    col_slice[i] = pos as u8;
                }
            }
            thresholds.push(th);
        }

        let w_at = |i: usize| -> f64 {
            sample_weights
                .and_then(|sw| sw.get(i).copied())
                .unwrap_or(1.0)
                .max(1e-6)
        };
        let mut w_sum = 0.0;
        let mut wy_sum = 0.0;
        for (i, &yi) in y.iter().enumerate() {
            let wi = w_at(i);
            w_sum += wi;
            wy_sum += wi * yi;
        }
        let w_mean = if w_sum > 0.0 { wy_sum / w_sum } else { 0.0 };

        let init_val = match params.loss {
            GbdtLoss::Mse => w_mean,
            GbdtLoss::LogLoss => {
                let p0 = w_mean.clamp(1e-4, 1.0 - 1e-4);
                (p0 / (1.0 - p0)).ln()
            }
        };

        let mut pred = vec![init_val; n];
        let mut g = vec![0.0; n];
        let mut h = vec![0.0; n];
        let mut trees: Vec<Vec<FlatTreeNode>> = Vec::with_capacity(params.n_estimators);
        let mut gain_acc = vec![0.0; d];
        let all_idx: Vec<usize> = (0..n).collect();

        for _ in 0..params.n_estimators {
            match params.loss {
                GbdtLoss::Mse => {
                    for i in 0..n {
                        let wi = w_at(i);
                        g[i] = wi * (pred[i] - y[i]);
                        h[i] = wi;
                    }
                }
                GbdtLoss::LogLoss => {
                    for i in 0..n {
                        let wi = w_at(i);
                        let p = 1.0 / (1.0 + (-pred[i].clamp(-20.0, 20.0)).exp());
                        g[i] = wi * (p - y[i]);
                        h[i] = wi * (p * (1.0 - p)).clamp(1e-5, 0.25);
                    }
                }
            }

            let mut nodes: Vec<FlatTreeNode> = Vec::with_capacity(15);
            build_node(
                &x_bins,
                n,
                d,
                &g,
                &h,
                &all_idx,
                0,
                &thresholds,
                &n_bins_per_feat,
                &params,
                &mut gain_acc,
                &mut nodes,
            );

            // Update predictions via binned tree
            for i in 0..n {
                let mut cur = 0usize;
                loop {
                    let nd = &nodes[cur];
                    if nd.feat < 0 {
                        pred[i] += params.learning_rate * nd.value;
                        break;
                    }
                    let b = x_bins[nd.feat as usize * n + i];
                    cur = if b <= nd.bin_thresh {
                        nd.left as usize
                    } else {
                        nd.right as usize
                    };
                }
            }
            trees.push(nodes);
        }

        let tot_gain: f64 = gain_acc.iter().sum();
        if tot_gain > 0.0 {
            for v in &mut gain_acc {
                *v /= tot_gain;
            }
        }

        Self {
            loss: params.loss,
            learning_rate: params.learning_rate,
            init_val,
            trees,
            feature_gain: gain_acc,
        }
    }

    pub fn predict_one(&self, row: &[f64]) -> f64 {
        let mut p = self.init_val;
        for nodes in &self.trees {
            let mut cur = 0usize;
            loop {
                let nd = &nodes[cur];
                if nd.feat < 0 {
                    p += self.learning_rate * nd.value;
                    break;
                }
                let v = row[nd.feat as usize];
                cur = if v <= nd.thresh {
                    nd.left as usize
                } else {
                    nd.right as usize
                };
            }
        }
        match self.loss {
            GbdtLoss::Mse => p,
            GbdtLoss::LogLoss => 1.0 / (1.0 + (-p.clamp(-20.0, 20.0)).exp()),
        }
    }

    pub fn predict_batch(&self, x: &[&[f64]]) -> Vec<f64> {
        x.iter().map(|r| self.predict_one(r)).collect()
    }
}

#[allow(clippy::too_many_arguments)]
fn build_node(
    x_bins: &[u8],
    n_total: usize,
    d: usize,
    g: &[f64],
    h: &[f64],
    idx: &[usize],
    depth: usize,
    thresholds: &[Vec<f64>],
    n_bins_per_feat: &[usize],
    params: &GbdtParams,
    gain_acc: &mut [f64],
    nodes: &mut Vec<FlatTreeNode>,
) -> u16 {
    let mut sum_g = 0.0;
    let mut sum_h = 0.0;
    for &i in idx {
        sum_g += g[i];
        sum_h += h[i];
    }
    let leaf_val = -sum_g / (sum_h + params.l2_leaf);
    let my_idx = nodes.len() as u16;
    nodes.push(FlatTreeNode {
        feat: -1,
        bin_thresh: 0,
        thresh: 0.0,
        left: 0,
        right: 0,
        value: leaf_val,
    });

    if depth >= params.max_depth || idx.len() < 2 * params.min_samples_leaf {
        return my_idx;
    }

    let parent_score = (sum_g * sum_g) / (sum_h + params.l2_leaf);
    let mut best_gain = 1e-6;
    let mut best_feat: i16 = -1;
    let mut best_bin: u8 = 0;
    let mut best_thresh = 0.0;

    let mut hg = [0.0f64; 32];
    let mut hh = [0.0f64; 32];
    let mut hc = [0usize; 32];

    for j in 0..d {
        let nb = n_bins_per_feat[j];
        if nb <= 1 || nb > 32 {
            continue;
        }
        for b in 0..nb {
            hg[b] = 0.0;
            hh[b] = 0.0;
            hc[b] = 0;
        }
        let col = &x_bins[j * n_total..(j + 1) * n_total];
        for &i in idx {
            let b = col[i] as usize;
            hg[b] += g[i];
            hh[b] += h[i];
            hc[b] += 1;
        }
        let mut cg = 0.0;
        let mut ch = 0.0;
        let mut cn = 0usize;
        for b in 0..(nb - 1) {
            cg += hg[b];
            ch += hh[b];
            cn += hc[b];
            let rn = idx.len() - cn;
            if cn < params.min_samples_leaf || rn < params.min_samples_leaf {
                continue;
            }
            let rg = sum_g - cg;
            let rh = sum_h - ch;
            let score = (cg * cg) / (ch + params.l2_leaf) + (rg * rg) / (rh + params.l2_leaf);
            let gain = score - parent_score;
            if gain > best_gain {
                best_gain = gain;
                best_feat = j as i16;
                best_bin = b as u8;
                best_thresh = thresholds[j][b];
            }
        }
    }

    if best_feat < 0 {
        return my_idx;
    }

    gain_acc[best_feat as usize] += best_gain;
    let col = &x_bins[best_feat as usize * n_total..(best_feat as usize + 1) * n_total];
    let mut left_idx = Vec::with_capacity(idx.len());
    let mut right_idx = Vec::with_capacity(idx.len());
    for &i in idx {
        if col[i] <= best_bin {
            left_idx.push(i);
        } else {
            right_idx.push(i);
        }
    }

    let left = build_node(
        x_bins,
        n_total,
        d,
        g,
        h,
        &left_idx,
        depth + 1,
        thresholds,
        n_bins_per_feat,
        params,
        gain_acc,
        nodes,
    );
    let right = build_node(
        x_bins,
        n_total,
        d,
        g,
        h,
        &right_idx,
        depth + 1,
        thresholds,
        n_bins_per_feat,
        params,
        gain_acc,
        nodes,
    );

    let nd = &mut nodes[my_idx as usize];
    nd.feat = best_feat;
    nd.bin_thresh = best_bin;
    nd.thresh = best_thresh;
    nd.left = left;
    nd.right = right;
    my_idx
}
