function fig04_drift_components()
% FIG04  Cross-frequency operator drift, decomposed.
%   One panel per dispersion model; within a panel, colour = Gram component,
%   line style = mask family. The -30 dB reference is v2's V0 kill criterion.
%
% Source: X2_cross_frequency/data.csv, K = 5 rows.
%   columns global_phase_dB, per_mode_phase_dB, sv_spread_dB, offdiag_mixing_dB
%
% Delta f = 0 is EXCLUDED: G is the identity there by construction (the metric
% is G = A(f_c)^+ A(f)), so its dB value is ~-280 and would compress the axis
% to nothing. The caption should state that zero bandwidth is exact.

S = figstyle();
res = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', ...
               'D2NN LLM', 'paper', 'v3_results');
d = readtable(fullfile(res, 'X2_cross_frequency', 'data.csv'));
d = d(d.K == 5 & d.frac_bw_pct > 0, :);

models = {'prop_only', 'path_delay', 'resonant'};
mnames = {'propagation only', '+ path-delay mask', '+ resonant mask (Q=20)'};
fams   = {'flat', 'trained', 'random'};
fstyle = {':', '-', '--'};
fname  = {'flat', 'trained-AoA', 'random'};
comps  = {'global_phase_dB', 'per_mode_phase_dB', 'sv_spread_dB', 'offdiag_mixing_dB'};
cnames = {'global phase', 'per-mode phase', 'sv spread', 'off-diagonal mixing'};
ccol   = [S.col.grey; S.col.blue; S.col.ochre; S.col.red];

f = S.fig(S.W2, 3.4);
axs = S.axgrid(f, 1, 3, struct('l', 0.58, 'r', 0.06, 'b', 1.05, 't', 0.26, 'gx', 0.30));

for im = 1:3
    ax = axs(im); hold(ax, 'on');
    for ic = 1:4
        for ifa = 1:3
            m = strcmp(d.dispersion_model, models{im}) & strcmp(d.mask_family, fams{ifa});
            sub = sortrows(d(m, :), 'frac_bw_pct');
            if isempty(sub), continue; end
            hv = 'off';
            if ifa == 2, hv = 'on'; end     % one legend entry per component
            plot(ax, sub.frac_bw_pct, sub.(comps{ic}), 'LineStyle', fstyle{ifa}, ...
                 'Color', ccol(ic, :), 'LineWidth', 1.0, ...
                 'HandleVisibility', hv, 'DisplayName', cnames{ic});
        end
    end
    set(ax, 'XScale', 'log', 'XLim', [0.08 8], 'YLim', [-65 65]);
    set(ax, 'XTick', [0.1 0.3 1 3 6], 'XTickLabel', {'0.1','0.3','1','3','6'});
    set(ax, 'YTick', -60:20:60);
    xlabel(ax, '$\Delta f/f_c$ [\%]', 'Interpreter', 'latex');
    if im == 1
        ylabel(ax, 'Gram component [dB]', 'Interpreter', 'latex');
    else
        set(ax, 'YTickLabel', []);
    end
    title(ax, mnames{im}, 'Interpreter', 'none');
    S.ax(ax);
    S.href(ax, -30, '', 'left');
    S.panel(ax, char('a' + im - 1), -0.10, 1.04);
end

% Legends go BELOW the panels: with 12 lines per panel there is no interior
% region free of data, and a legend over data is not publishable.
lg = legend(axs(1), 'Orientation', 'horizontal', 'Box', 'off', ...
            'FontSize', S.fsLeg - 0.5);
lg.ItemTokenSize = [14 8];
set(lg, 'Units', 'normalized', 'Position', [0.02 0.115 0.96 0.05]);

ax = axs(3);
hs = gobjects(1, 3);
for ifa = 1:3
    hs(ifa) = plot(ax, NaN, NaN, 'LineStyle', fstyle{ifa}, 'Color', S.col.black, ...
                   'LineWidth', 1.0);
end
lg2 = legend(ax, hs, fname, 'Orientation', 'horizontal', 'Box', 'off', ...
             'FontSize', S.fsLeg - 0.5);
lg2.ItemTokenSize = [14 8];
set(lg2, 'Units', 'normalized', 'Position', [0.02 0.025 0.96 0.05]);
annotation(f, 'textbox', [0.02 0.150 0.96 0.05], 'String', ...
           ['colour = Gram component,   line style = mask family,   ' ...
            'grey line = $-30$ dB (v2 V0 kill criterion)'], 'Interpreter', 'latex', ...
           'EdgeColor', 'none', 'FontName', S.font, 'FontSize', S.fsAnn, ...
           'Color', S.col.grey, 'VerticalAlignment', 'middle');

S.export(f, 'fig04_drift_components');
close(f);
end
