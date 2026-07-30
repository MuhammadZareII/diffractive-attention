function fig05_predistortion()
% FIG05  Predistortion: exact with a full matrix, broken with a diagonal one.
%   (a) residual after correction, log y. The full r x r C sits at machine
%       precision (~1e-16) for every configuration; the cheap per-mode diagonal
%       correction rises to 0.98. That contrast IS the message.
%   (b) the price of the full correction: noise amplification (dB, left) and
%       gain spread (x, right, log).
%
% Source: X2_cross_frequency/data.csv, K = 5, dispersion = path_delay
%   (the physically standard case) with the resonant case overlaid in (a) to
%   show it is worse. Columns predistort_residual, predistort_residual_diagC,
%   noise_amplification_dB, gain_spread.

S = figstyle();
res = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', ...
               'D2NN LLM', 'paper', 'v3_results');
d = readtable(fullfile(res, 'X2_cross_frequency', 'data.csv'));
d = d(d.K == 5 & d.frac_bw_pct > 0, :);

fams   = {'flat', 'trained', 'random'};
fstyle = {':', '-', '--'};
fname  = {'flat', 'trained-AoA', 'random'};

f = S.fig(S.W2, 3.2);
axs = S.axgrid(f, 1, 2, struct('l', 0.66, 'r', 0.62, 'b', 0.92, 't', 0.26, 'gx', 0.95));

% ── (a) residual: full vs diagonal correction ──────────────────────────
ax = axs(1); hold(ax, 'on');
for ifa = 1:3
    m = strcmp(d.dispersion_model, 'path_delay') & strcmp(d.mask_family, fams{ifa});
    sub = sortrows(d(m, :), 'frac_bw_pct');
    plot(ax, sub.frac_bw_pct, sub.predistort_residual, 'LineStyle', fstyle{ifa}, ...
         'Color', S.col.green, 'LineWidth', 1.1, 'Marker', 'o', ...
         'MarkerSize', 2.6, 'MarkerFaceColor', S.col.green, 'HandleVisibility', 'off');
    plot(ax, sub.frac_bw_pct, sub.predistort_residual_diagC, 'LineStyle', fstyle{ifa}, ...
         'Color', S.col.red, 'LineWidth', 1.1, 'Marker', 's', ...
         'MarkerSize', 2.6, 'MarkerFaceColor', S.col.red, 'HandleVisibility', 'off');
    m2 = strcmp(d.dispersion_model, 'resonant') & strcmp(d.mask_family, fams{ifa});
    s2 = sortrows(d(m2, :), 'frac_bw_pct');
    plot(ax, s2.frac_bw_pct, s2.predistort_residual_diagC, 'LineStyle', fstyle{ifa}, ...
         'Color', S.col.ochre, 'LineWidth', 0.9, 'HandleVisibility', 'off');
end
set(ax, 'XScale', 'log', 'YScale', 'log', 'XLim', [0.08 8], 'YLim', [1e-17 3]);
set(ax, 'XTick', [0.1 0.3 1 3 6], 'XTickLabel', {'0.1','0.3','1','3','6'});
set(ax, 'YTick', 10.^(-16:4:0));
xlabel(ax, '$\Delta f/f_c$ [\%]', 'Interpreter', 'latex');
ylabel(ax, '$\|AC-M_0\|_F/\|M_0\|_F$', 'Interpreter', 'latex');
S.ax(ax);
text(ax, 0.105, 2e-13, ' full $r\times r$ $C$: machine precision', ...
     'Interpreter', 'latex', 'FontSize', S.fsAnn, 'Color', S.col.green, ...
     'VerticalAlignment', 'middle');
text(ax, 0.105, 2e-6, ' diagonal-only $C$ fails', 'Interpreter', 'latex', ...
     'FontSize', S.fsAnn, 'Color', S.col.red, 'VerticalAlignment', 'middle');
text(ax, 1.0, 1e-9, '$\sim$12 decades', 'Interpreter', 'latex', ...
     'FontSize', S.fsAnn, 'Color', S.col.grey, ...
     'HorizontalAlignment', 'center');
S.panel(ax, 'a');

% ── (b) the price: noise amplification and gain spread ─────────────────
ax = axs(2); hold(ax, 'on');
yyaxis(ax, 'left');
for ifa = 1:3
    m = strcmp(d.dispersion_model, 'path_delay') & strcmp(d.mask_family, fams{ifa});
    sub = sortrows(d(m, :), 'frac_bw_pct');
    plot(ax, sub.frac_bw_pct, sub.noise_amplification_dB, 'LineStyle', fstyle{ifa}, ...
         'Color', S.col.blue, 'LineWidth', 1.1, 'Marker', 'o', 'MarkerSize', 2.6, ...
         'MarkerFaceColor', S.col.blue, 'HandleVisibility', 'off');
end
ylabel(ax, 'noise amplification [dB]', 'Interpreter', 'latex');
set(ax, 'YLim', [0 20], 'YColor', S.col.blue);

yyaxis(ax, 'right');
for ifa = 1:3
    m = strcmp(d.dispersion_model, 'path_delay') & strcmp(d.mask_family, fams{ifa});
    sub = sortrows(d(m, :), 'frac_bw_pct');
    plot(ax, sub.frac_bw_pct, sub.gain_spread, 'LineStyle', fstyle{ifa}, ...
         'Color', S.col.ochre, 'LineWidth', 1.1, 'Marker', '^', 'MarkerSize', 2.6, ...
         'MarkerFaceColor', S.col.ochre, 'HandleVisibility', 'off');
end
set(ax, 'YScale', 'log', 'YLim', [0.8 2000], 'YColor', S.col.ochre);
ylabel(ax, 'gain spread $\max\sigma/\min\sigma$', 'Interpreter', 'latex');

set(ax, 'XScale', 'log', 'XLim', [0.08 8]);
set(ax, 'XTick', [0.1 0.3 1 3 6], 'XTickLabel', {'0.1','0.3','1','3','6'});
xlabel(ax, '$\Delta f/f_c$ [\%]', 'Interpreter', 'latex');
S.ax(ax);
S.panel(ax, 'b');

% shared family legend below
hs = gobjects(1, 3);
for ifa = 1:3
    hs(ifa) = plot(axs(1), NaN, NaN, 'LineStyle', fstyle{ifa}, ...
                   'Color', S.col.black, 'LineWidth', 1.0);
end
lg = legend(axs(1), hs, fname, 'Orientation', 'horizontal', 'Box', 'off', ...
            'FontSize', S.fsLeg - 0.5);
lg.ItemTokenSize = [14 8];
set(lg, 'Units', 'normalized', 'Position', [0.02 0.02 0.96 0.05]);
annotation(f, 'textbox', [0.02 0.095 0.96 0.05], 'String', ...
    ['(a) green = full $C$, red = diagonal $C$ (path-delay), ' ...
     'ochre = diagonal $C$ (resonant).   (b) blue = noise, ochre = gain spread.'], ...
    'Interpreter', 'latex', 'EdgeColor', 'none', 'FontName', S.font, ...
    'FontSize', S.fsAnn, 'Color', S.col.grey, 'VerticalAlignment', 'middle');

S.export(f, 'fig05_predistortion');
close(f);
end
