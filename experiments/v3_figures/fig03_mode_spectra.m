function fig03_mode_spectra()
% FIG03  Finite-aperture mode budget.
%   (a) eigenvalue spectra of the propagate-and-truncate operator T'T, one
%       curve per propagation distance, log y.
%   (b) usable modes vs Fresnel number, four clearly distinguished series.
%
% Source: X1_mode_basis/data_spectra.csv (z_mm, mode_index, eigenvalue)
%         X1_mode_basis/data.csv         (z_mm, N_F_half, usable_modes,
%                                         participation_ratio,
%                                         heuristic_1D_2NF,
%                                         heuristic_2D_2NF_squared)
%
% The brief is explicit that (b) must not imply the 1-D heuristic gives the
% 2-D count, so the two heuristics are drawn in grey as reference curves while
% the two MEASURED series carry the palette colours and markers.

S = figstyle();
res = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', ...
               'D2NN LLM', 'paper', 'v3_results');

spec = readtable(fullfile(res, 'X1_mode_basis', 'data_spectra.csv'));
tab  = readtable(fullfile(res, 'X1_mode_basis', 'data.csv'));

f = S.fig(S.W2, 3.0);
axs = S.axgrid(f, 1, 2, struct('l', 0.62, 'r', 0.10, 'b', 0.52, 't', 0.24, 'gx', 0.66));

% ── (a) eigenvalue spectra ─────────────────────────────────────────────
ax = axs(1); hold(ax, 'on');
zs = unique(spec.z_mm, 'stable');
cmap = [S.col.red; S.col.ochre; S.col.green; S.col.blue; ...
        S.col.grey; S.col.black];
lss = {'-', '--', '-.', ':', '-', '--'};
for i = 1:numel(zs)
    m = spec.z_mm == zs(i);
    ev = spec.eigenvalue(m);
    plot(ax, 1:numel(ev), max(ev, 1e-14), 'Color', cmap(i, :), ...
         'LineStyle', lss{i}, 'LineWidth', 1.0, ...
         'DisplayName', sprintf('%g mm', zs(i)));
end
set(ax, 'YScale', 'log', 'XLim', [1 1024], 'YLim', [1e-12 3]);
set(ax, 'XTick', [1 256 512 768 1024], 'YTick', 10.^(-12:3:0));
xlabel(ax, 'mode index $n$', 'Interpreter', 'latex');
ylabel(ax, 'eigenvalue $\lambda_n$ of $T^{H}T$', 'Interpreter', 'latex');
S.ax(ax);
lg = legend(ax, 'Location', 'southwest', 'Box', 'off', 'FontSize', S.fsLeg - 0.5);
lg.ItemTokenSize = [12 8];
title(lg, 'propagation $z$', 'Interpreter', 'latex', 'FontSize', S.fsLeg - 0.5);
S.panel(ax, 'a');

% ── (b) usable modes vs Fresnel number ─────────────────────────────────
ax = axs(2); hold(ax, 'on');
t5 = sortrows(tab(abs(tab.epsilon - 0.05) < 1e-9, :), 'N_F_half');
NF = t5.N_F_half;

% reference heuristics -- grey, no markers, explicitly NOT the 2-D count
plot(ax, NF, t5.heuristic_1D_2NF, '-', 'Color', S.col.grey, ...
     'LineWidth', 0.9, 'DisplayName', '1-axis heuristic $2N_F$');
plot(ax, NF, t5.heuristic_2D_2NF_squared, '--', 'Color', S.col.grey, ...
     'LineWidth', 0.9, 'DisplayName', 'its naive square $(2N_F)^2$');
% measured -- palette colours + markers
plot(ax, NF, t5.usable_modes, '-o', 'Color', S.col.red, ...
     'MarkerFaceColor', S.col.red, 'MarkerSize', 3.4, 'LineWidth', 1.2, ...
     'DisplayName', 'measured usable ($\epsilon=0.05$)');
plot(ax, NF, t5.participation_ratio, '-.^', 'Color', S.col.green, ...
     'MarkerFaceColor', S.col.green, 'MarkerSize', 3.4, 'LineWidth', 1.2, ...
     'DisplayName', 'participation ratio');

set(ax, 'XScale', 'log', 'YScale', 'log');
xlim(ax, [0.7 16]); ylim(ax, [0.7 2000]);
set(ax, 'XTick', [1 2 4 8 16], 'XTickLabel', {'1','2','4','8','16'});
xlabel(ax, 'Fresnel number $N_F=a^2/(\lambda z)$, $a$ = half-aperture', ...
       'Interpreter', 'latex');
ylabel(ax, 'mode count', 'Interpreter', 'latex');
S.ax(ax);
S.href(ax, 1024, '$M_{\mathrm{cell}}=1024$', 'right');
set(findobj(ax, 'Type', 'text'), 'Interpreter', 'latex');
lg = legend(ax, 'Location', 'southeast', 'Box', 'off', ...
            'FontSize', S.fsLeg - 0.5, 'Interpreter', 'latex');
lg.ItemTokenSize = [14 8];
S.panel(ax, 'b');

S.export(f, 'fig03_mode_spectra');
close(f);
end
