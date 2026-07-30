function fig17_throughput_conditioning()
% FIG17  Conditioning and optical throughput are separate axes.
%
%   The best-conditioned mask families are the lossiest. Across the three
%   PHYSICAL families the throughput spread is 4.7x (trained-AoA 0.755 against
%   optimised 0.161); the flat reference sits at 1.000 by construction, since
%   an unmodulated plane passes all its energy, and it is drawn open and grey
%   because it is a degenerate bound rather than a design.
%
%   METRIC CHOICE. The brief asks for coherence or kappa_F, whichever separates
%   the families more legibly. Both give the SAME family ordering, but kappa_F
%   spans 277 to 1.4e13 -- eleven decades, nine of them contributed by the flat
%   reference alone -- so the four designs pile into one corner. Coherence is
%   bounded and spreads them evenly, so coherence is the axis and kappa_F is
%   carried as marker area (log-scaled) rather than being dropped.
%
%   NO FEASIBLE REGION IS SHADED. The throughput_B >= 0.5 floor used in rounds
%   3-4 was an arbitrary round number with no link budget behind it, so
%   throughput is drawn as a measured axis and never as pass/fail.
%
% Source: R8_mask_objective/data.csv (flat, trained_AoA, random, R1_optimised
%         only -- the R8/R12/R14 optimised arms are excluded, see FIGURE_LOG),
%         cross-checked against R10_throughput_audit/data.csv.

S = figstyle();
res = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', ...
               'D2NN LLM', 'paper', 'v3_results');
d  = readtable(fullfile(res, 'R8_mask_objective', 'data.csv'));

fams  = {'flat', 'trained_AoA', 'random', 'R1_optimised'};
fdisp = {'flat (degenerate)', 'trained-AoA', 'random', 'optimised'};
fcol  = [S.col.lgrey; S.col.blue; S.col.ochre; S.col.red];
fmk   = {'v', 's', '^', 'o'};
rs    = [16 32];

f = S.fig(S.W1, 3.1);
axs = S.axgrid(f, 1, 1, struct('l', 0.62, 'r', 0.16, 'b', 0.52, 't', 0.24));
ax = axs(1); hold(ax, 'on');

kap = sqrt(d.D_frob_sq) .* d.pinv_frob;
lk  = log10(kap);
% Compressed range: the flat reference sits nine decades above the designs in
% kappa_F, so a wide size range made it a blob and the rest indistinguishable.
sz  = @(v) 3.6 + 4.4 * (v - min(lk)) / (max(lk) - min(lk));   % marker area cue

for i = 1:4
    for j = 1:2
        m = strcmp(d.family, fams{i}) & d.r == rs(j);
        if ~any(m), continue; end
        x = mean(d.coherence(m)); y = mean(d.throughput_B(m));
        hh = plot(ax, x, y, fmk{i}, 'Color', fcol(i, :), 'LineWidth', 0.9, ...
             'MarkerSize', sz(mean(lk(m))), ...
             'MarkerFaceColor', tern(j == 2, fcol(i, :), 'w'));
        if j == 2
            set(hh, 'DisplayName', fdisp{i});
        else
            set(hh, 'HandleVisibility', 'off');
        end
    end
end

% the 4.7x spread, across the three physical families only
tA = mean(d.throughput_B(strcmp(d.family, 'trained_AoA')));
tO = mean(d.throughput_B(strcmp(d.family, 'R1_optimised')));
cO = mean(d.coherence(strcmp(d.family, 'R1_optimised')));
plot(ax, [cO - 0.035 cO - 0.035], [tO tA], '-', 'Color', S.col.grey, ...
     'LineWidth', 0.7, 'HandleVisibility', 'off');
for yv = [tO tA]
    plot(ax, cO - 0.035 + [-0.012 0.012], [yv yv], '-', 'Color', S.col.grey, ...
         'LineWidth', 0.7, 'HandleVisibility', 'off');
end
text(ax, cO - 0.048, sqrt(tO * tA), sprintf('%.1f$\\times$', tA / tO), ...
     'FontName', S.font, 'FontSize', S.fsAnn, 'Color', S.col.grey, ...
     'Interpreter', 'latex', 'HorizontalAlignment', 'right', ...
     'VerticalAlignment', 'middle');

set(ax, 'YScale', 'log', 'XLim', [0.44 1.06], 'YLim', [0.11 1.5], ...
        'XTick', 0.5:0.1:1.0, 'YTick', [0.2 0.5 1.0], ...
        'YTickLabel', {'0.2', '0.5', '1.0'});
xlabel(ax, 'mutual coherence $\mu(D)$', 'Interpreter', 'latex');
ylabel(ax, 'optical throughput $\|B\|_F^2/r$', 'Interpreter', 'latex');
% Bottom-RIGHT: the optimised markers and the 4.7x bracket both live at the
% bottom-left, where this note sat on them on pass 1.
text(ax, 1.04, 0.125, ['open: $r$ = 16   filled: $r$ = 32' newline ...
     'marker area $\propto \log \kappa_F$'], 'FontName', S.font, ...
     'FontSize', S.fsAnn, 'Color', S.col.grey, 'Interpreter', 'latex', ...
     'HorizontalAlignment', 'right', 'VerticalAlignment', 'bottom');
lg = legend(ax, 'Location', 'northwest'); set(lg, 'Box', 'off', ...
     'FontSize', S.fsAnn, 'FontName', S.font, 'ItemTokenSize', [8 5]);
S.ax(ax);

S.export(f, 'fig17_throughput_conditioning');
end


function o = tern(c, a, b)
if c, o = a; else, o = b; end
end
