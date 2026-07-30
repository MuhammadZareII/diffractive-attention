function fig08_realisation_error()
% FIG08  Realisation error vs plane bit depth, by mask family.
%   The 0.5 criterion is R1's pre-registered falsifier threshold: at r = 16 the
%   optimised stack clears it by two orders of magnitude; at r = 32 no family
%   clears it, and the optimised one misses by 6%.
%
% Source: R1_dictionary_design/data_X3b.csv, constraint == 'bits'.
%   Only trained_AoA / random / optimised were pushed through the X3b suite,
%   so 'flat' is absent here -- that is a property of the data, not an omission.

S = figstyle();
res = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', ...
               'D2NN LLM', 'paper', 'v3_results');
d = readtable(fullfile(res, 'R1_dictionary_design', 'data_X3b.csv'));
d = d(strcmp(d.constraint, 'bits'), :);

fams  = {'trained_AoA', 'random', 'optimised'};
fdisp = {'trained-AoA', 'random', 'optimised'};
fcol  = [S.col.blue; S.col.ochre; S.col.red];
fls   = {'--', '-.', '-'};
fmk   = {'s', '^', 'o'};
rs    = [16 32];

f = S.fig(S.W2, 2.9);
axs = S.axgrid(f, 1, 2, struct('l', 0.66, 'r', 0.10, 'b', 0.78, 't', 0.26, 'gx', 0.70));

for j = 1:2
    ax = axs(j); hold(ax, 'on');
    for i = 1:3
        m = strcmp(d.family, fams{i}) & d.r == rs(j);
        sub = sortrows(d(m, :), 'param');
        plot(ax, sub.param, sub.rel_err, 'Color', fcol(i, :), ...
             'LineStyle', fls{i}, 'Marker', fmk{i}, 'MarkerSize', 3.6, ...
             'MarkerFaceColor', fcol(i, :), 'LineWidth', 1.2, ...
             'DisplayName', fdisp{i});
    end
    set(ax, 'YScale', 'log', 'XLim', [3.4 8.6], 'XTick', [4 6 8]);
    set(ax, 'YLim', [2e-3 40]);
    xlabel(ax, 'plane bit depth', 'Interpreter', 'latex');
    if j == 1
        ylabel(ax, '$\|S_{\mathrm{real}}-S_{\mathrm{tgt}}\|_F/\|S_{\mathrm{tgt}}\|_F$', ...
               'Interpreter', 'latex');
    end
    title(ax, sprintf('$r=%d$', rs(j)), 'Interpreter', 'latex');
    S.ax(ax);
    plot(ax, [3.4 8.6], [0.5 0.5], '-', 'Color', S.col.grey, 'LineWidth', 0.7, ...
         'HandleVisibility', 'off');
    text(ax, 3.5, 0.55, ' 0.5 criterion', 'Interpreter', 'latex', ...
         'FontSize', S.fsAnn, 'Color', S.col.grey, 'VerticalAlignment', 'bottom');
    S.panel(ax, char('a' + j - 1));
end

lg = legend(axs(1), 'Orientation', 'horizontal', 'Box', 'off', ...
            'FontSize', S.fsLeg - 0.5);
lg.ItemTokenSize = [14 8];
set(lg, 'Units', 'normalized', 'Position', [0.02 0.03 0.96 0.05]);

S.export(f, 'fig08_realisation_error');
close(f);
end
