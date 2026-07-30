function fig16_error_model()
% FIG16  The calibrated error model, and which quantity actually governs it.
%
%   Gate D refits err = sqrt(rho^2 + (c*kappa_F/r)^2) and tests it on held-out
%   cells. It survives on accuracy (median |rel err| <= 10.9 % against a 25 %
%   limit) and misses the +-10 % BIAS limit on one split by 0.85 points, so the
%   pre-registered falsifier is recorded as triggered.
%
%   PANEL (a) COLOURING -- a deliberate departure from the brief. The brief asks
%   for points coloured by held-out split, but the three splits OVERLAP: a cell
%   in the r = 32 test set is also in the by_tol and by_family test sets, so a
%   single point would need several colours. Colouring by quantiser convention
%   instead shows the structure that actually matters -- fixedrange_abs is the
%   group that breaks the model -- and the five held-out split scores are
%   annotated numerically in the panel instead.
%
% Source: GateD_error_model/{data.csv, data_validation.csv, data_bit_scaling.csv,
%         data_r_exponent.csv}. 3240 cells, 5 seeds.

S = figstyle();
res = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', ...
               'D2NN LLM', 'paper', 'v3_results', 'GateD_error_model');
d   = readtable(fullfile(res, 'data.csv'));
val = readtable(fullfile(res, 'data_validation.csv'));
bs  = readtable(fullfile(res, 'data_bit_scaling.csv'));

convs  = {'perprompt_iq', 'perprompt_ap', 'fixedrange_iq', 'fixedrange_abs'};
cdisp  = {'per-prompt I/Q', 'per-prompt amp/ph', 'fixed range (sized)', ...
          'fixed range (absolute)'};
ccol   = [S.col.red; S.col.green; S.col.blue; S.col.ochre];
cmk    = {'o', 's', '^', 'd'};

f = S.fig(S.W2, 4.2);
axs = S.axgrid(f, 2, 2, struct('l', 0.68, 'r', 0.16, 'b', 0.50, ...
                               't', 0.30, 'gx', 0.86, 'gy', 0.70));

% ── (a) predicted against measured, all 3240 cells ─────────────────────
ax = axs(1, 1); hold(ax, 'on');
for i = 1:4
    for b = [4 6 8]
        m = strcmp(d.convention, convs{i}) & d.bits == b;
        v = val(strcmp(val.convention, convs{i}) & val.bits == b & ...
                strcmp(val.predictor, 'kappa_F') & ...
                strcmp(val.split, 'in_sample'), :);
        if isempty(v), continue; end
        c    = v.c(1);
        pred = sqrt(d.residual(m).^2 + (c .* d.kappa_F(m) ./ d.r(m)).^2);
        hh = plot(ax, pred, d.err(m), cmk{i}, 'Color', ccol(i, :), ...
                  'MarkerSize', 1.7, 'LineWidth', 0.35, 'MarkerFaceColor', 'none');
        if b == 8, set(hh, 'DisplayName', cdisp{i}); else, set(hh, 'HandleVisibility', 'off'); end
    end
end
lim = [1e-5 1e3];
plot(ax, lim, lim, '-', 'Color', S.col.black, 'LineWidth', 0.7, ...
     'HandleVisibility', 'off');
set(ax, 'XScale', 'log', 'YScale', 'log', 'XLim', lim, 'YLim', lim, ...
        'XTick', 10.^(-4:2:2), 'YTick', 10.^(-4:2:2));
xlabel(ax, 'predicted relative error', 'Interpreter', 'latex');
ylabel(ax, 'measured relative error', 'Interpreter', 'latex');

% held-out scores for the model AS SPECIFIED
hv = val(strcmp(val.convention, 'perprompt_iq') & val.bits == 8 & ...
         strcmp(val.predictor, 'kappa_F') & ~strcmp(val.split, 'in_sample'), :);
text(ax, 1.6e-5, 3.0e2, sprintf(['held out, per-prompt I/Q, 8 bit:\n' ...
     'median $|$rel err$|$ $\\leq$ %.3f\nlog-corr %.3f--%.3f'], ...
     max(hv.median_abs_rel_err), min(hv.log_corr), max(hv.log_corr)), ...
     'FontName', S.font, 'FontSize', S.fsAnn, 'Color', S.col.black, ...
     'Interpreter', 'latex', 'VerticalAlignment', 'top');
lg = legend(ax, 'Location', 'southeast'); set(lg, 'Box', 'off', ...
     'FontSize', S.fsAnn, 'FontName', S.font, 'ItemTokenSize', [8 5]);
S.ax(ax); S.panel(ax, 'a');

% ── (b) which predictor governs ────────────────────────────────────────
%   The fixedrange_abs group is set apart by a gap and a divider: it is the
%   one convention where NO predictor fits, because the failure there is
%   clipping rather than quantisation.
ax = axs(1, 2); hold(ax, 'on');
rex = readtable(fullfile(res, 'data_r_exponent.csv'));
preds  = {'kappa_F', 'pinv_frob', 'D_frob'};
pdisp  = {'$\kappa_F$', '$\|D^+\|_F$', '$\|D\|_F$'};
pcol   = [S.col.red; S.col.blue; S.col.lgrey];
xpos   = [1 2 3 4.6];                       % gap before fixedrange_abs
M = nan(4, 3);
for i = 1:4
    for p = 1:3
        q = rex(strcmp(rex.convention, convs{i}) & rex.bits == 8 & ...
                strcmp(rex.predictor, preds{p}), :);
        if ~isempty(q), M(i, p) = q.log_mse(1); end
    end
end
% A DOT plot, not bars. log-MSE spans 0.0017 to 1.6, and bars on a log axis
% render the kappa_F values as slivers whose visible length is set by the
% arbitrary baseline rather than by the data -- caught on pass 1.
w = 0.26;
pmk = {'o', 's', 'd'};
for p = 1:3
    for i = 1:4
        x = xpos(i) + (p - 2) * w;
        plot(ax, [x x], [2e-4 M(i, p)], '-', 'Color', [pcol(p, :) 0.55], ...
             'LineWidth', 0.7, 'HandleVisibility', 'off');
        hh = plot(ax, x, M(i, p), pmk{p}, 'Color', pcol(p, :), ...
                  'MarkerFaceColor', pcol(p, :), 'MarkerSize', 4.0);
        if i == 1
            set(hh, 'DisplayName', pdisp{p});
        else
            set(hh, 'HandleVisibility', 'off');
        end
    end
end
plot(ax, [3.8 3.8], [2e-4 6e1], ':', 'Color', S.col.grey, 'LineWidth', 0.7, ...
     'HandleVisibility', 'off');
text(ax, 1.0, 1.3e-2, sprintf('$%.0f\\times$', M(1, 2) / M(1, 1)), ...
     'FontName', S.font, 'FontSize', S.fsAnn, 'Color', S.col.red, ...
     'Interpreter', 'latex', 'HorizontalAlignment', 'center');
text(ax, 4.6, 2.6e1, 'no predictor fits', 'FontName', S.font, ...
     'FontSize', S.fsAnn, 'Color', S.col.grey, 'HorizontalAlignment', 'center');
set(ax, 'YScale', 'log', 'YLim', [2e-4 6e1], 'XLim', [0.4 5.4], ...
        'XTick', xpos, 'XTickLabel', {'p-p I/Q', 'p-p amp/ph', 'fixed', 'abs rail'});
ylabel(ax, 'held-out log-MSE', 'Interpreter', 'latex');
lg = legend(ax, 'Location', 'northwest'); set(lg, 'Box', 'off', ...
     'FontSize', S.fsAnn, 'FontName', S.font, 'ItemTokenSize', [6 5], ...
     'Interpreter', 'latex', 'NumColumns', 3);
S.ax(ax); S.panel(ax, 'b');

% ── (c) bit-depth scaling ──────────────────────────────────────────────
%   c_b is the fitted quantisation coefficient. err ~ 2^-b means slope -1 on
%   log2(c) against b; the absolute rail is flat because clipping does not
%   improve with bit depth.
ax = axs(2, 1); hold(ax, 'on');
bits = [4 6 8];
for i = 1:4
    q = bs(strcmp(bs.convention, convs{i}) & strcmp(bs.predictor, 'kappa_F'), :);
    if isempty(q), continue; end
    y = [q.c_4bit(1) q.c_6bit(1) q.c_8bit(1)];
    plot(ax, bits, y, '-', 'Color', ccol(i, :), 'Marker', cmk{i}, ...
         'MarkerSize', 3.6, 'MarkerFaceColor', ccol(i, :), 'LineWidth', 1.1, ...
         'DisplayName', sprintf('%s  ($\\alpha$ = %.2f)', cdisp{i}, q.alpha_bits(1)));
end
set(ax, 'YScale', 'log', 'XLim', [3.5 8.5], 'XTick', bits, 'YLim', [1.4e-4 1.2e-1]);
xlabel(ax, 'plane bit depth $b$', 'Interpreter', 'latex');
ylabel(ax, 'fitted $c_b$', 'Interpreter', 'latex');
% northeast: the curves fall left-to-right, so the upper-right is the only
% quadrant they leave free (southwest put the legend on the red curve).
lg = legend(ax, 'Location', 'northeast'); set(lg, 'Box', 'off', ...
     'FontSize', S.fsAnn, 'FontName', S.font, 'ItemTokenSize', [11 5], ...
     'Interpreter', 'latex');
S.ax(ax); S.panel(ax, 'c');

% ── (d) clipping against dictionary gain, absolute rail ────────────────
ax = axs(2, 2); hold(ax, 'on');
u = unique(d(:, {'r', 'family', 'tol', 'seed'}), 'rows');   %#ok<NASGU>
m = strcmp(d.convention, 'fixedrange_abs') & d.bits == 8;
sub = d(m, :);
fams  = {'trained_AoA', 'random', 'R1_optimised'};
fdisp = {'trained-AoA', 'random', 'optimised'};
fcol  = [S.col.blue; S.col.ochre; S.col.red];
fmk   = {'s', '^', 'o'};
for i = 1:3
    for j = 1:2
        rr = [16 32];
        k = strcmp(sub.family, fams{i}) & sub.r == rr(j);
        hh = plot(ax, sub.coef_amplification(k), 100 * sub.clip_frac_abs_rail(k), ...
             fmk{i}, 'Color', fcol(i, :), 'MarkerSize', 3.0, 'LineWidth', 0.6, ...
             'MarkerFaceColor', tern(j == 2, fcol(i, :), 'none'));
        if j == 2, set(hh, 'DisplayName', fdisp{i}); else, set(hh, 'HandleVisibility', 'off'); end
    end
end
set(ax, 'XScale', 'log', 'XLim', [1e1 1e7], 'YLim', [-5 108], ...
        'XTick', 10.^(2:2:6), 'YTick', 0:25:100);
xlabel(ax, 'dictionary gain $\|m\|/\|S\|$', 'Interpreter', 'latex');
ylabel(ax, 'DAC words saturated [\%]', 'Interpreter', 'latex');
% Three decimals, not two: 99.997 % rounds to a flat "100.00 %", which would
% read as total saturation rather than as the measured maximum.
text(ax, 1.3e1, 106, sprintf('max %.3f\\%%', 100 * max(sub.clip_frac_abs_rail)), ...
     'FontName', S.font, 'FontSize', S.fsAnn, 'Color', S.col.grey, ...
     'Interpreter', 'latex', 'VerticalAlignment', 'top');
% Right edge, right-aligned: the saturation curve occupies the whole left half
% at every height, so a left-anchored note crossed the data on pass 2.
text(ax, 0.9e7, 62, 'open: $r$ = 16   filled: $r$ = 32', 'FontName', S.font, ...
     'FontSize', S.fsAnn, 'Color', S.col.grey, 'Interpreter', 'latex', ...
     'HorizontalAlignment', 'right', 'VerticalAlignment', 'middle');
lg = legend(ax, 'Location', 'southeast'); set(lg, 'Box', 'off', ...
     'FontSize', S.fsAnn, 'FontName', S.font, 'ItemTokenSize', [8 5]);
S.ax(ax); S.panel(ax, 'd');

S.export(f, 'fig16_error_model');
end


function o = tern(c, a, b)
if c, o = a; else, o = b; end
end
