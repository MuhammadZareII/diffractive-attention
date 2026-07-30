function fig09_compressibility()
% FIG09  Context-state compressibility: real GPT-2 against synthetic ensembles.
%   (a) M_90/r^2 vs r   (b) M_99/r^2 vs r   (c) PCA spectrum vs the Kronecker
%       prediction.
%
% Source: R3_real_activations/data.csv  (real, GPT-2 small, per layer x head)
%         X4_context_rank/data.csv      (synthetic ensembles, elu+1, T = 64)
%         X4_context_rank/raw.mat       (lam_*, lam_pred_* for panel c)
%
% Real is drawn thick + filled + solid; every synthetic ensemble is thin,
% open-marker and broken, so "real vs synthetic" survives greyscale.
% Real spans r = 16, 32 only -- two points are a direction, not a trend, and
% the figure does not extend them.

S = figstyle();
res = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', ...
               'D2NN LLM', 'paper', 'v3_results');
R3 = readtable(fullfile(res, 'R3_real_activations', 'data.csv'));
X4 = readtable(fullfile(res, 'X4_context_rank', 'data.csv'));
X4 = X4(strcmp(X4.sweep, 'main') & strcmp(X4.feature_map, 'elu1'), :);

ens  = {'iid_gaussian', 'kv_coupled', 'correlated'};
edsp = {'synthetic iid', 'synthetic kv-coupled', 'synthetic correlated'};
ecol = [S.col.grey; S.col.ochre; S.col.blue];
els  = {':', '-.', '--'};
emk  = {'v', '^', 's'};

f = S.fig(S.W2, 2.9);
axs = S.axgrid(f, 1, 3, struct('l', 0.60, 'r', 0.10, 'b', 0.86, 't', 0.26, 'gx', 0.62));

cols = {'M_90_over_r_squared', 'M_99_over_r_squared'};
ttl  = {'$M_{90}/r^2$', '$M_{99}/r^2$'};

for p = 1:2
    ax = axs(p); hold(ax, 'on');
    for e = 1:3
        s = sortrows(X4(strcmp(X4.ensemble, ens{e}), :), 'r');
        plot(ax, s.r, s.(cols{p}), 'Color', ecol(e, :), 'LineStyle', els{e}, ...
             'Marker', emk{e}, 'MarkerSize', 3.2, 'LineWidth', 0.9, ...
             'MarkerFaceColor', 'w', 'DisplayName', edsp{e});
    end
    rr = unique(R3.r);
    mu = arrayfun(@(x) mean(R3.(cols{p})(R3.r == x)), rr);
    lo = arrayfun(@(x) min(R3.(cols{p})(R3.r == x)), rr);
    hi = arrayfun(@(x) max(R3.(cols{p})(R3.r == x)), rr);
    errorbar(ax, rr, mu, mu - lo, hi - mu, 'Color', S.col.red, ...
             'LineStyle', '-', 'Marker', 'o', 'MarkerSize', 4.2, ...
             'MarkerFaceColor', S.col.red, 'LineWidth', 1.6, 'CapSize', 3, ...
             'DisplayName', 'real GPT-2 (min-max over heads)');
    set(ax, 'XScale', 'log', 'XLim', [13 78], 'YLim', [0 1.02]);
    set(ax, 'XTick', [16 32 64], 'XTickLabel', {'16', '32', '64'});
    xlabel(ax, '$r$', 'Interpreter', 'latex');
    ylabel(ax, ttl{p}, 'Interpreter', 'latex');
    S.ax(ax);
    S.panel(ax, char('a' + p - 1));
end

% ── (c) PCA spectrum vs Kronecker prediction ───────────────────────────
ax = axs(3); hold(ax, 'on');
raw = load(fullfile(res, 'X4_context_rank', 'raw.mat'));
pairs = {'kv_coupled_r32', 'correlated_r32'};
pcol  = [S.col.ochre; S.col.blue];
for k = 1:2
    lam  = double(raw.(['lam_' pairs{k}]));       lam  = lam(:) / max(lam(:));
    lamp = double(raw.(['lam_pred_' pairs{k}]));  lamp = lamp(:) / max(lamp(:));
    plot(ax, 1:numel(lam),  lam,  '-',  'Color', pcol(k, :), 'LineWidth', 1.2);
    plot(ax, 1:numel(lamp), lamp, ':',  'Color', pcol(k, :), 'LineWidth', 1.0);
end
set(ax, 'YScale', 'log', 'XLim', [1 1024], 'YLim', [1e-8 2]);
set(ax, 'XTick', [1 256 512 768 1024], 'YTick', 10.^(-8:2:0));
xlabel(ax, 'component index', 'Interpreter', 'latex');
ylabel(ax, 'normalised eigenvalue', 'Interpreter', 'latex');
title(ax, 'synthetic, $r=32$', 'Interpreter', 'latex');
S.ax(ax);
h1 = plot(ax, NaN, NaN, '-', 'Color', S.col.black, 'LineWidth', 1.2);
h2 = plot(ax, NaN, NaN, ':', 'Color', S.col.black, 'LineWidth', 1.0);
lg = legend(ax, [h1 h2], {'measured', 'Kronecker pred.'}, 'Box', 'off', ...
            'Location', 'southwest', 'FontSize', S.fsLeg - 1);
lg.ItemTokenSize = [12 8];
S.panel(ax, 'c');

lgm = legend(axs(1), 'Orientation', 'horizontal', 'Box', 'off', ...
             'FontSize', S.fsLeg - 1);
lgm.ItemTokenSize = [14 8];
set(lgm, 'Units', 'normalized', 'Position', [0.02 0.03 0.96 0.05]);

annotation(f, 'textbox', [0.02 0.115 0.96 0.05], 'String', ...
   ['(c) ochre = kv-coupled, blue = correlated; ' ...
    'the elu+1 feature map breaks the zero-mean assumption the ' ...
    'Kronecker prediction needs'], 'Interpreter', 'tex', 'EdgeColor', 'none', ...
   'FontName', S.font, 'FontSize', S.fsAnn - 0.5, 'Color', S.col.grey, ...
   'VerticalAlignment', 'middle');

S.export(f, 'fig09_compressibility');
close(f);
end
