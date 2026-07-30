function fig07_reachable_set()
% FIG07  Bulk and tail conditioning metrics disagree about mask quality.
%
%   MODIFIED FOR v4. The v3 version plotted effective rank, coherence and
%   captured fraction -- all BULK statistics. The tail metrics are now carried
%   alongside and panel (c) makes the reordering explicit.
%
%   WHAT THE DISAGREEMENT ACTUALLY IS. Measured over the four legitimate
%   families, effective rank and kappa_F rank them IDENTICALLY at both r = 16
%   and r = 32; the only reordering is against the scale-DEPENDENT ||m||/||S||,
%   and only at r = 16, where the optimised stack is best on effective rank and
%   third on gain. Panel (c) therefore plots that comparison rather than a
%   bulk-against-tail split, because the latter shows no disagreement in this
%   data and drawing one would be an invention.
%
%   GRID. All values here are grid-128 float64, taken from R8_mask_objective,
%   which is the convention X3/R6/R7 use. The v3 version of this figure and
%   Table 2 of main_v3.tex used grid 64: effective rank agrees to better than
%   0.05 %, but the TAIL does not -- pinv_frob differs by 237 % at r = 32, which
%   is precisely why this figure could not simply be re-labelled.
%
%   NO CONFIDENCE INTERVALS ARE DRAWN, and that is a property of the data. One
%   stack per family was exported at grid 128, so there is no seed spread to
%   report. The grid-64 aggregate does carry CIs, but its 'optimised' row
%   averages three different coherence weights (w = 0, 0.5, 2) and describes no
%   single stack, so borrowing those intervals here would be worse than none.
%
% Source: R8_mask_objective/data.csv, families flat / trained_AoA / random /
%   R1_optimised only. The R8-, R12- and R14-optimised arms are excluded: those
%   runs did not retain their masks and are reported as mis-specified rather
%   than as results.

S = figstyle();
res = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', ...
               'D2NN LLM', 'paper', 'v3_results');
d = readtable(fullfile(res, 'R8_mask_objective', 'data.csv'));

fams  = {'flat', 'trained_AoA', 'random', 'R1_optimised'};
fdisp = {'flat', 'trained-AoA', 'random', 'optimised'};
fcol  = [S.col.lgrey; S.col.blue; S.col.ochre; S.col.red];
rs    = [16 32];

d.kappa_F = sqrt(d.D_frob_sq) .* d.pinv_frob;
val = @(fam, r, col) mean(d.(col)(strcmp(d.family, fam) & d.r == r));

f = S.fig(S.W2, 3.5);
axs = S.axgrid(f, 1, 3, struct('l', 0.60, 'r', 0.14, 'b', 0.92, ...
                               't', 0.30, 'gx', 0.78));

% ══ (a) bulk metrics ═══════════════════════════════════════════════════
ax = axs(1); hold(ax, 'on');
yyaxis(ax, 'left');
for j = 1:2
    er = arrayfun(@(i) val(fams{i}, rs(j), 'effective_rank'), 1:4);
    b = bar(ax, (1:4) + 0.19 * (2 * j - 3), er, 0.34, 'EdgeColor', 'none');
    set(b, 'FaceColor', 'flat', 'CData', fcol, ...
           'FaceAlpha', tern(j == 1, 0.45, 1.0), 'HandleVisibility', 'off');
end
for j = 1:2                                   % the r^2 ceiling
    plot(ax, [0.4 4.6], rs(j)^2 * [1 1], ':', 'Color', S.col.grey, ...
         'LineWidth', 0.7, 'HandleVisibility', 'off');
    % left edge: the random and optimised bars reach these heights on the right
    text(ax, 0.5, rs(j)^2, sprintf('$r^2$ = %d ', rs(j)^2), 'FontName', S.font, ...
         'FontSize', S.fsAnn, 'Color', S.col.grey, 'Interpreter', 'latex', ...
         'HorizontalAlignment', 'left', 'VerticalAlignment', 'bottom');
end
set(ax, 'YScale', 'log', 'YLim', [15 2.2e3], 'YColor', S.col.black);
ylabel(ax, 'effective rank', 'Interpreter', 'latex');
yyaxis(ax, 'right');
for j = 1:2
    ch = arrayfun(@(i) val(fams{i}, rs(j), 'coherence'), 1:4);
    plot(ax, 1:4, ch, 'LineStyle', 'none', 'Marker', tern(j == 1, 'o', 'o'), ...
         'MarkerSize', 4.0, 'Color', S.col.green, ...
         'MarkerFaceColor', tern(j == 2, S.col.green, 'w'), ...
         'HandleVisibility', 'off');
end
set(ax, 'YLim', [0.35 1.05], 'YColor', S.col.green);
ylabel(ax, 'coherence $\mu(D)$', 'Interpreter', 'latex');
yyaxis(ax, 'left');
set(ax, 'XTick', 1:4, 'XTickLabel', fdisp, 'XLim', [0.4 4.6]);
title(ax, 'bulk', 'Interpreter', 'latex');
S.ax(ax); S.panel(ax, 'a');
xtickangle(ax, 30);

% ══ (b) tail metrics ═══════════════════════════════════════════════════
ax = axs(2); hold(ax, 'on');
yyaxis(ax, 'left');
for j = 1:2
    amp = arrayfun(@(i) val(fams{i}, rs(j), 'pinv_frob_over_r'), 1:4);
    b = bar(ax, (1:4) + 0.19 * (2 * j - 3), amp, 0.34, 'EdgeColor', 'none');
    set(b, 'FaceColor', 'flat', 'CData', fcol, ...
           'FaceAlpha', tern(j == 1, 0.45, 1.0), 'HandleVisibility', 'off');
end
set(ax, 'YScale', 'log', 'YLim', [3e1 3e12], 'YTick', 10.^(2:4:12), ...
        'YColor', S.col.black);
ylabel(ax, '$\|m\|/\|S\|$', 'Interpreter', 'latex');
yyaxis(ax, 'right');
for j = 1:2
    kf = arrayfun(@(i) val(fams{i}, rs(j), 'kappa_F'), 1:4);
    plot(ax, 1:4, kf, 'LineStyle', 'none', 'Marker', 'd', 'MarkerSize', 4.0, ...
         'Color', S.col.green, 'MarkerFaceColor', tern(j == 2, S.col.green, 'w'), ...
         'HandleVisibility', 'off');
end
set(ax, 'YScale', 'log', 'YLim', [3e1 3e14], 'YTick', 10.^(2:4:14), ...
        'YColor', S.col.green);
ylabel(ax, '$\kappa_F$', 'Interpreter', 'latex');
yyaxis(ax, 'left');
set(ax, 'XTick', 1:4, 'XTickLabel', fdisp, 'XLim', [0.4 4.6]);
title(ax, 'tail', 'Interpreter', 'latex');
S.ax(ax); S.panel(ax, 'b');
xtickangle(ax, 30);
% right edge: the flat bar fills the whole left of this panel
text(ax, 4.55, 2e12, ['bars: $r$ = 16 pale, $r$ = 32 solid' newline ...
     'markers: right axis'], 'FontName', S.font, 'FontSize', S.fsAnn, ...
     'Color', S.col.grey, 'Interpreter', 'latex', 'VerticalAlignment', 'top', ...
     'HorizontalAlignment', 'right');

% ══ (c) where the two groups actually disagree ═════════════════════════
%   MEASURED, not assumed. Ranking the four families three ways gives:
%
%     r = 16   effective rank   1 optimised  2 random  3 trained  4 flat
%              ||m||/||S||      3 optimised  1 random  2 trained  4 flat   <-- differs
%              kappa_F          1 optimised  2 random  3 trained  4 flat
%     r = 32   all three metrics agree exactly
%
%   So the disagreement is real but narrower than "bulk against tail": it is
%   between the SCALE-INVARIANT metrics and the SCALE-DEPENDENT one, and it is
%   visible only at r = 16. kappa_F is tail-SENSITIVE yet scale-INVARIANT, so it
%   sorts with effective rank at both ranks -- which is the round-4 correction
%   to Finding 3 in miniature, and the reason the panel is drawn this way
%   rather than showing a disagreement that is not in the data.
ax = axs(3); hold(ax, 'on');
er16 = arrayfun(@(i) val(fams{i}, 16, 'effective_rank'), 1:4);
am16 = arrayfun(@(i) val(fams{i}, 16, 'pinv_frob_over_r'), 1:4);
[~, ob] = sort(er16, 'descend');      % scale-invariant: more rank is better
[~, ot] = sort(am16, 'ascend');       % scale-dependent: less gain is better
rb = zeros(1, 4); rt = zeros(1, 4);
rb(ob) = 1:4; rt(ot) = 1:4;
for i = 1:4
    moved = rb(i) ~= rt(i);
    plot(ax, [1 2], [rb(i) rt(i)], '-', 'Color', fcol(i, :), ...
         'LineWidth', tern(moved, 1.6, 0.8), 'Marker', 'o', ...
         'MarkerSize', 4.2, 'MarkerFaceColor', fcol(i, :), ...
         'HandleVisibility', 'off');
    text(ax, 0.94, rb(i), [fdisp{i} ' '], 'FontName', S.font, ...
         'FontSize', S.fsAnn, 'Color', fcol(i, :), ...
         'HorizontalAlignment', 'right', 'VerticalAlignment', 'middle');
end
set(ax, 'XLim', [0.10 2.30], 'YLim', [0.4 4.9], 'YDir', 'reverse', ...
        'XTick', [1 2], 'XTickLabel', {'eff. rank', '$\|m\|/\|S\|$'}, ...
        'YTick', 1:4, 'TickLabelInterpreter', 'latex');
ylabel(ax, 'rank (1 = best)', 'Interpreter', 'latex');
title(ax, 'disagreement, $r = 16$', 'Interpreter', 'latex');
text(ax, 1.5, 4.78, ['$\kappa_F$ ranks with eff.\ rank' newline ...
     'at both $r$; at $r$ = 32 all agree'], 'FontName', S.font, ...
     'FontSize', S.fsAnn, 'Color', S.col.grey, 'Interpreter', 'latex', ...
     'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom');
S.ax(ax); S.panel(ax, 'c');

S.export(f, 'fig07_reachable_set');
end


function o = tern(c, a, b)
if c, o = a; else, o = b; end
end
