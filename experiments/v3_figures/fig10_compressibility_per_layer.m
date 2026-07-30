function fig10_compressibility_per_layer()
% FIG10  Real GPT-2 compressibility per layer, with the per-head spread.
%   Two things are the point: the dip at layers 2-3, and how WIDE the spread
%   across heads is -- a per-layer mean alone would hide it, so the min-max
%   band and the individual head traces are both drawn.
%
% Source: R3_real_activations/data.csv (288 rows = 2 r x 12 layers x 12 heads)

S = figstyle();
res = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', ...
               'D2NN LLM', 'paper', 'v3_results');
d = readtable(fullfile(res, 'R3_real_activations', 'data.csv'));

rs = [16 32];
f = S.fig(S.W2, 2.9);
axs = S.axgrid(f, 1, 2, struct('l', 0.62, 'r', 0.10, 'b', 0.72, 't', 0.26, 'gx', 0.70));

for j = 1:2
    ax = axs(j); hold(ax, 'on');
    sub = d(d.r == rs(j), :);
    L = unique(sub.layer);

    for q = 1:2
        col = {'M_99_over_r_squared', 'M_90_over_r_squared'};
        cc  = {S.col.red, S.col.blue};
        mu = arrayfun(@(l) mean(sub.(col{q})(sub.layer == l)), L);
        lo = arrayfun(@(l) min(sub.(col{q})(sub.layer == l)),  L);
        hi = arrayfun(@(l) max(sub.(col{q})(sub.layer == l)),  L);
        fill(ax, [L; flipud(L)], [lo; flipud(hi)], cc{q}, 'FaceAlpha', 0.16, ...
             'EdgeColor', 'none', 'HandleVisibility', 'off');
        ls = {'-', '--'};
        mk = {'o', 's'};
        plot(ax, L, mu, ls{q}, 'Color', cc{q}, 'Marker', mk{q}, ...
             'MarkerSize', 3.2, 'MarkerFaceColor', cc{q}, 'LineWidth', 1.3, ...
             'DisplayName', sprintf('$M_{%d}/r^2$', 99*(q==1) + 90*(q==2)));
    end

    set(ax, 'XLim', [-0.4 11.4], 'YLim', [0 0.92], 'XTick', 0:2:11);
    xlabel(ax, 'GPT-2 layer', 'Interpreter', 'latex');
    if j == 1
        ylabel(ax, 'components / $r^2$', 'Interpreter', 'latex');
    end
    title(ax, sprintf('$r=%d$', rs(j)), 'Interpreter', 'latex');
    S.ax(ax);

    % mark the layer 2-3 minimum of the M99 mean
    mu99 = arrayfun(@(l) mean(sub.M_99_over_r_squared(sub.layer == l)), L);
    [~, im] = min(mu99);
    plot(ax, L(im), mu99(im), 'v', 'Color', S.col.black, 'MarkerSize', 4, ...
         'MarkerFaceColor', S.col.black, 'HandleVisibility', 'off');
    text(ax, L(im), mu99(im) - 0.045, sprintf('min at layer %d', L(im)), ...
         'FontName', S.font, 'FontSize', S.fsAnn, 'Color', S.col.black, ...
         'HorizontalAlignment', 'center', 'VerticalAlignment', 'top');
    S.panel(ax, char('a' + j - 1));
end

lg = legend(axs(1), 'Orientation', 'horizontal', 'Box', 'off', ...
            'Interpreter', 'latex', 'FontSize', S.fsLeg - 0.5);
lg.ItemTokenSize = [14 8];
set(lg, 'Units', 'normalized', 'Position', [0.02 0.085 0.96 0.05]);
annotation(f, 'textbox', [0.02 0.012 0.96 0.05], 'String', ...
   'shaded band = min-max across the 12 heads of that layer', ...
   'Interpreter', 'tex', 'EdgeColor', 'none', 'FontName', S.font, ...
   'FontSize', S.fsAnn - 0.5, 'Color', S.col.grey, 'VerticalAlignment', 'middle');

S.export(f, 'fig10_compressibility_per_layer');
close(f);
end
