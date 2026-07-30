function fig15_tolerance_sweep()
% FIG15  Total realisation error has an interior optimum in the solve tolerance.
%
%   The paper's central new result. Evaluating at machine precision -- which is
%   what round 1 did -- lands on the far left of panel (b), where the error is
%   84.0. The minimum of the same curve is 0.124, a factor of 677 lower. The
%   negative r = 32 verdict was an artefact of where the axis was read, not a
%   property of the architecture.
%
%   ERROR DECOMPOSITION. R7 records, per configuration, the noiseless
%   reconstruction residual rho(tau) and the total 8-bit error e(tau). The
%   quantisation term is recovered as sqrt(max(e^2 - rho^2, 0)) -- the same
%   orthogonal split Gate D validated out of sample (median |rel err| <= 10.9 %,
%   log-correlation 0.998-1.000). The clamp at zero matters: at coarse tau the
%   residual dominates and the measured difference goes slightly negative on
%   noise, which would otherwise vanish from a log axis without trace.
%
% Source: R7_regularised_writer/{data.csv, data_headline.csv,
%         data_real_layer_spread.csv}. Synthetic arm, T = 64, 5 seeds.

S = figstyle();
res = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', ...
               'D2NN LLM', 'paper', 'v3_results', 'R7_regularised_writer');
d  = readtable(fullfile(res, 'data.csv'));
hd = readtable(fullfile(res, 'data_headline.csv'));
sp = readtable(fullfile(res, 'data_real_layer_spread.csv'));

fams  = {'trained_AoA', 'random', 'optimised'};
fdisp = {'trained-AoA', 'random', 'optimised'};
fcol  = [S.col.blue; S.col.ochre; S.col.red];
fmk   = {'s', '^', 'o'};

% Synthetic, T = 64, hard truncation: the arm the headline quotes.
base = d(strcmp(d.source, 'synthetic') & d.context_length == 64 & ...
         strcmp(d.reg, 'truncate'), :);

f = S.fig(S.W2, 4.2);
axs = S.axgrid(f, 2, 2, struct('l', 0.62, 'r', 0.14, 'b', 0.46, ...
                               't', 0.30, 'gx', 0.72, 'gy', 0.66));

% ── (a), (b): the three-term decomposition at r = 16 and r = 32 ─────────
rs = [16 32];
for j = 1:2
    ax = axs(1, j); hold(ax, 'on');
    for i = 1:3
        m   = strcmp(base.family, fams{i}) & base.r == rs(j);
        sub = base(m, :);
        [tau, ~, gi] = unique(sub.param);
        % GEOMETRIC mean over seeds, matching data_headline.csv. R7 aggregates
        % these skewed positive quantities geometrically, and an arithmetic
        % mean here would print 0.125 against the paper's canonical 0.124.
        tot = accumarray(gi, sub.q8_iq,         [], @gmean);
        rho = accumarray(gi, sub.recon_rel_err, [], @gmean);
        qz  = sqrt(max(tot.^2 - rho.^2, 0));

        % residual and quantisation term: thin, no marker -- they are the
        % explanation, not the result.
        plot(ax, tau, rho, ':',  'Color', [fcol(i, :) 0.75], 'LineWidth', 0.7, ...
             'HandleVisibility', 'off');
        plot(ax, tau, qz,  '--', 'Color', [fcol(i, :) 0.75], 'LineWidth', 0.7, ...
             'HandleVisibility', 'off');
        % the combination: the curve the reader is meant to follow
        plot(ax, tau, tot, '-', 'Color', fcol(i, :), 'LineWidth', 1.3, ...
             'DisplayName', fdisp{i});
        [mn, k] = min(tot);
        plot(ax, tau(k), mn, fmk{i}, 'Color', fcol(i, :), ...
             'MarkerFaceColor', fcol(i, :), 'MarkerSize', 4.2, ...
             'HandleVisibility', 'off');
    end
    set(ax, 'XScale', 'log', 'YScale', 'log', ...
            'XLim', [1e-13 3e-1], 'XTick', 10.^(-12:3:0));
    if j == 1
        set(ax, 'YLim', [1e-3 1e0]);
        ylabel(ax, 'relative realisation error', 'Interpreter', 'latex');
    else
        set(ax, 'YLim', [4e-2 5e2]);
        ylabel(ax, 'relative realisation error', 'Interpreter', 'latex');
    end
    xlabel(ax, 'solve tolerance $\tau$', 'Interpreter', 'latex');
    title(ax, sprintf('$r = %d$', rs(j)), 'Interpreter', 'latex');
    S.ax(ax); S.panel(ax, char('a' + j - 1));
end

% Panel (b) carries the story, so it is annotated explicitly.
ax = axs(1, 2);
mopt = strcmp(base.family, 'optimised') & base.r == 32;
so   = base(mopt, :);
[tau, ~, gi] = unique(so.param);
tot  = accumarray(gi, so.q8_iq, [], @gmean);
[mn, k] = min(tot);
% Read from data_headline.csv rather than recomputed: that column is the
% canonical machine-precision figure the paper quotes (84.0). Recomputing it
% as a geometric mean over seeds gives 83.9 and would silently disagree.
qmp  = hd.q8_at_machine_prec(strcmp(hd.source, 'synthetic') & hd.r == 32 & ...
                             strcmp(hd.family, 'trained_AoA'));
qmp  = qmp(1);
% left edge, clear of the legend at the right and above the blue plateau
text(ax, 1.6e-13, 2.1e2, sprintf('machine precision: %.1f', qmp), ...
     'FontName', S.font, 'FontSize', S.fsAnn, 'Color', S.col.blue, ...
     'HorizontalAlignment', 'left', 'VerticalAlignment', 'middle');
% below-RIGHT of the minimum: the only quadrant the decomposition curves leave
% empty, and clear of the axis floor that clipped this label on pass 1
text(ax, tau(k) * 9, mn * 0.60, sprintf('%.3f', mn), 'FontName', S.font, ...
     'FontSize', S.fsAnn, 'Color', S.col.red, 'HorizontalAlignment', 'center');
lg = legend(ax, 'Location', 'northeast'); set(lg, 'Box', 'off', ...
     'FontSize', S.fsLeg, 'FontName', S.font, 'ItemTokenSize', [11 6]);

% Key to the three line kinds. Placed in the TOP-left of panel (a): pass 2 put
% it along the bottom, where it sat on the optimised curve at 5.2e-3. Panel (a)
% is flat by design, so the whole upper band is free.
ax = axs(1, 1);
text(ax, 1.5e-13, 8.0e-1, ...
     sprintf(['dotted: residual $\\rho(\\tau)$\n' ...
              'dashed: quantisation\nsolid: total']), ...
     'FontName', S.font, 'FontSize', S.fsAnn, 'Color', S.col.grey, ...
     'Interpreter', 'latex', 'VerticalAlignment', 'top');

% ── (c): hard truncation against Tikhonov, r = 32 ──────────────────────
ax = axs(2, 1); hold(ax, 'on');
tr = zeros(1, 3); tk = zeros(1, 3);
for i = 1:3
    for w = 1:2
        regs = {'truncate', 'tikhonov'};
        m = strcmp(d.source, 'synthetic') & d.context_length == 64 & ...
            strcmp(d.reg, regs{w}) & strcmp(d.family, fams{i}) & d.r == 32;
        sub = d(m, :);
        [~, ~, gi] = unique(sub.param);
        v = min(accumarray(gi, sub.q8_iq, [], @gmean));
        if w == 1, tr(i) = v; else, tk(i) = v; end
    end
end
hb = bar(ax, [tr; tk].', 0.76, 'EdgeColor', 'none');
set(hb(1), 'FaceColor', S.col.grey,  'DisplayName', 'hard truncation');
set(hb(2), 'FaceColor', S.col.green, 'DisplayName', 'Tikhonov');
for i = 1:3
    text(ax, i - 0.19, tr(i), sprintf('%.3f', tr(i)), 'FontName', S.font, ...
         'FontSize', S.fsAnn, 'HorizontalAlignment', 'center', ...
         'VerticalAlignment', 'bottom', 'Color', S.col.black);
    text(ax, i + 0.19, tk(i), sprintf('%.3f', tk(i)), 'FontName', S.font, ...
         'FontSize', S.fsAnn, 'HorizontalAlignment', 'center', ...
         'VerticalAlignment', 'bottom', 'Color', S.col.green);
end
set(ax, 'YScale', 'log', 'YLim', [5e-2 2.2e0], 'XTick', 1:3, ...
        'XTickLabel', fdisp, 'XLim', [0.4 3.6]);
ylabel(ax, 'min-over-$\tau$ 8-bit error', 'Interpreter', 'latex');
lg = legend(ax, 'Location', 'northeast'); set(lg, 'Box', 'off', ...
     'FontSize', S.fsLeg, 'FontName', S.font, 'ItemTokenSize', [11 6]);
S.ax(ax); S.panel(ax, 'c');

% ── (d): real GPT-2 states against synthetic ───────────────────────────
%   The error bar is the ACROSS-LAYER spread, not the seed CI. The real arm's
%   five seeds reuse one deterministic prompt set, so its seed interval is
%   zero-width by construction and would be a lie drawn as a bar.
ax = axs(2, 2); hold(ax, 'on');
syn = zeros(1, 3); rea = zeros(1, 3); lo = zeros(1, 3); hi = zeros(1, 3);
for i = 1:3
    q = hd(strcmp(hd.source, 'synthetic') & hd.r == 32 & ...
           strcmp(hd.family, fams{i}), :);
    syn(i) = q.q8(1);
    q = sp(strcmp(sp.source, 'real') & sp.r == 32 & ...
           strcmp(sp.family, fams{i}), :);
    rea(i) = q.q8(1); lo(i) = q.layer_min(1); hi(i) = q.layer_max(1);
end
for i = 1:3
    plot(ax, [i i], [lo(i) hi(i)], '-', 'Color', S.col.grey, ...
         'LineWidth', 0.8, 'HandleVisibility', 'off');
    h1 = plot(ax, i - 0.16, syn(i), 'o', 'Color', S.col.black, ...
         'MarkerFaceColor', 'w', 'MarkerSize', 4.4, 'LineWidth', 0.9);
    h2 = plot(ax, i + 0.16, rea(i), fmk{i}, 'Color', fcol(i, :), ...
         'MarkerFaceColor', fcol(i, :), 'MarkerSize', 4.4);
    if i == 1
        set(h1, 'DisplayName', 'synthetic'); set(h2, 'DisplayName', 'real GPT-2');
    else
        set([h1 h2], 'HandleVisibility', 'off');
    end
end
set(ax, 'YScale', 'log', 'XTick', 1:3, 'XTickLabel', fdisp, ...
        'XLim', [0.4 3.6], 'YLim', [5e-2 1.2e0]);
ylabel(ax, 'min-over-$\tau$ 8-bit error', 'Interpreter', 'latex');
text(ax, 0.55, 0.86, 'bars: across-layer spread', 'FontName', S.font, ...
     'FontSize', S.fsAnn, 'Color', S.col.grey);
lg = legend(ax, 'Location', 'southwest'); set(lg, 'Box', 'off', ...
     'FontSize', S.fsLeg, 'FontName', S.font, 'ItemTokenSize', [11 6]);
S.ax(ax); S.panel(ax, 'd');

S.export(f, 'fig15_tolerance_sweep');
end


function g = gmean(x)
% Geometric mean; guards the empty and non-positive cases rather than
% returning a silent NaN into a log axis.
x = x(x > 0 & isfinite(x));
if isempty(x), g = NaN; else, g = exp(mean(log(x))); end
end
