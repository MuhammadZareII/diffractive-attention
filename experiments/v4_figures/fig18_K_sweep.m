function fig18_K_sweep()
% FIG18  End-to-end recall at r = 32: the second, independent constraint.
%
%   R11 could not fail -- 163 of 180 runs sat at exactly 1.0000. R13 sweeps the
%   binding count K instead of only the aperture M, and 19 of 40 8-bit cells are
%   informative. The optical path is separated-and-worse in six of them.
%
%   THE MISREADING THIS FIGURE MUST PREVENT. At K = 64 the optical mean reads
%   0.041 against digital's 0.018 -- optical apparently "winning". Both are at
%   1-3x chance, i.e. neither has learnt the task, and the rank-32 state cap
%   binds on BOTH pathways (64 bindings cannot live in a rank-32 matrix). So
%   the floor band is shaded and labelled, exactly as the ceiling band is.
%   Saturation is a property of the cell, not of the optics.
%
%   Panel (c) carries the claim that precision is not the limiter, so its
%   y-axis is fixed to the full [0, 1] range: autoscaling three near-identical
%   values would magnify seed noise into apparent structure.
%
% Source: R13_end_to_end_K_sweep/data_agg.csv. The at_ceiling / at_floor flags
%   are RECOMPUTED here from acc_over_chance and frac_at_ceiling rather than
%   read as booleans, so the figure does not depend on how the CSV writer
%   spelled True/False.

S = figstyle();
res = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', ...
               'D2NN LLM', 'paper', 'v3_results', 'R13_end_to_end_K_sweep');
% bits_label holds '8', '6' and 'none'. readtable's default type detection
% parses the first two as numbers and turns 'none' into NaN, so every string
% comparison silently matched nothing and the first render came out empty.
% The text columns are therefore typed explicitly.
opts = detectImportOptions(fullfile(res, 'data_agg.csv'));
opts = setvartype(opts, {'bits_label', 'mode'}, 'char');
a = readtable(fullfile(res, 'data_agg.csv'), opts);

CEIL = 0.999; FLOORF = 1.5;
a.isceil  = a.frac_at_ceiling > 0.5;
a.isfloor = (a.mean_accuracy .* a.K) < FLOORF;     % acc < FLOORF * chance

KS = [8 16 32 64 128];
MS = [16 64 256 1024];
mcol = [S.col.blue; S.col.green; S.col.ochre; S.col.red];
mmk  = {'s', '^', 'd', 'o'};

f = S.fig(S.W2, 4.2);
axs = S.axgrid(f, 2, 2, struct('l', 0.66, 'r', 0.16, 'b', 0.50, ...
                               't', 0.30, 'gx', 0.86, 'gy', 0.72));

% ══ (a) accuracy against K, spanning both axes of the top row ══════════
delete(axs(1, 2));
p1 = get(axs(1, 1), 'Position'); p2 = [p1(1) p1(2) 0.795 p1(4)];
ax = axs(1, 1); set(ax, 'Position', p2); hold(ax, 'on');

% ── floor and ceiling bands, drawn first so data sits on top ──
xe = [6 11.3 22.6 45.3 90.5 180];
px = []; py = [];
for i = 1:5
    px = [px, xe(i), xe(i + 1)];  %#ok<AGROW>
    py = [py, FLOORF / KS(i), FLOORF / KS(i)];  %#ok<AGROW>
end
patch(ax, [px fliplr(px)], [py 3e-3 * ones(size(py))], S.col.lgrey, ...
      'FaceAlpha', 0.30, 'EdgeColor', 'none', 'HandleVisibility', 'off');
patch(ax, [6 180 180 6], [CEIL CEIL 1.35 1.35], S.col.lgrey, ...
      'FaceAlpha', 0.30, 'EdgeColor', 'none', 'HandleVisibility', 'off');
% chance itself, as a stepped reference
cy = [];
for i = 1:5, cy = [cy, 1 / KS(i), 1 / KS(i)]; end  %#ok<AGROW>
plot(ax, px, cy, '-', 'Color', S.col.grey, 'LineWidth', 0.8, ...
     'HandleVisibility', 'off');

for im = 1:4
    for md = 1:2
        modes = {'optical', 'digital'};
        g = a(a.M == MS(im) & strcmp(a.bits_label, '8') & ...
              strcmp(a.('mode'), modes{md}), :);
        g = sortrows(g, 'K');
        if isempty(g), continue; end
        ls = tern(md == 1, '-', ':');
        he = errorbar(ax, g.K, g.acc_logit, g.acc_logit - g.acc_logit_lo, ...
                 g.acc_logit_hi - g.acc_logit, 'LineStyle', ls, ...
                 'Color', mcol(im, :), 'Marker', mmk{im}, 'MarkerSize', 3.0, ...
                 'MarkerFaceColor', tern(md == 1, mcol(im, :), 'w'), ...
                 'LineWidth', 1.0, 'CapSize', 2.0);
        if md == 1
            set(he, 'DisplayName', sprintf('$M$ = %d', MS(im)));
        else
            set(he, 'HandleVisibility', 'off');
        end
    end
end
set(ax, 'XScale', 'log', 'YScale', 'log', 'XLim', [6 180], 'YLim', [3e-3 1.35], ...
        'XTick', KS, 'XTickLabel', arrayfun(@num2str, KS, 'uni', 0), ...
        'YTick', [0.01 0.1 1], 'YTickLabel', {'0.01', '0.1', '1'});
xlabel(ax, 'key/value count $K$', 'Interpreter', 'latex');
ylabel(ax, 'held-out accuracy', 'Interpreter', 'latex');
text(ax, 7.0, 1.14, 'ceiling -- no information', 'FontName', S.font, ...
     'FontSize', S.fsAnn, 'Color', S.col.grey);
text(ax, 150, 4.2e-3, 'floor -- at chance, no information', 'FontName', S.font, ...
     'FontSize', S.fsAnn, 'Color', S.col.grey, 'HorizontalAlignment', 'right');
text(ax, 34, 0.026, 'chance = 1/$K$', 'FontName', S.font, 'FontSize', S.fsAnn, ...
     'Color', S.col.grey, 'Interpreter', 'latex');
text(ax, 7.0, 5.6e-3, 'solid + filled: optical   dotted + open: digital', ...
     'FontName', S.font, 'FontSize', S.fsAnn, 'Color', S.col.black);
% The curves run top-left to bottom-right, so the upper-right corner is the
% only large free area; a southwest legend landed on the line-style note.
lg = legend(ax, 'Location', 'northeast'); set(lg, 'Box', 'off', ...
     'FontSize', S.fsAnn, 'FontName', S.font, 'ItemTokenSize', [11 5], ...
     'Interpreter', 'latex', 'NumColumns', 1);
S.ax(ax); S.panel(ax, 'a', -0.075, 1.05);

% ══ (b) the optical-digital gap at K = 16 ══════════════════════════════
ax = axs(2, 1); hold(ax, 'on');
gap = nan(1, 4);
for im = 1:4
    o = a(a.K == 16 & a.M == MS(im) & strcmp(a.bits_label, '8') & ...
          strcmp(a.('mode'), 'optical'), :);
    dg = a(a.K == 16 & a.M == MS(im) & strcmp(a.bits_label, '8') & ...
           strcmp(a.('mode'), 'digital'), :);
    if ~isempty(o) && ~isempty(dg), gap(im) = dg.acc_logit(1) - o.acc_logit(1); end
end
for im = 1:4
    bar(ax, im, gap(im), 0.62, 'FaceColor', mcol(im, :), 'EdgeColor', 'none', ...
        'HandleVisibility', 'off');
    text(ax, im, gap(im) + 0.022, sprintf('%.3f', gap(im)), 'FontName', S.font, ...
         'FontSize', S.fsAnn, 'HorizontalAlignment', 'center', ...
         'Color', S.col.black);
end
set(ax, 'XTick', 1:4, 'XTickLabel', ...
        arrayfun(@(m) sprintf('%d\\newline(%d\\times)', m, 1024 / m), MS, 'uni', 0), ...
        'XLim', [0.4 4.6], 'YLim', [0 0.60]);
xlabel(ax, 'coefficients $M$   (compression $r^2/M$)', 'Interpreter', 'latex');
ylabel(ax, 'digital $-$ optical accuracy', 'Interpreter', 'latex');
title(ax, '$K = 16$', 'Interpreter', 'latex');
S.ax(ax); S.panel(ax, 'b');

% ══ (c) bit depth is not the limiter ═══════════════════════════════════
ax = axs(2, 2); hold(ax, 'on');
cells = [16 16; 16 64; 16 256; 32 256; 32 1024];
bl    = {'8', '6', 'none'};
bdisp = {'8 bit', '6 bit', 'none'};
bcol  = [S.col.red; S.col.blue; S.col.grey];
bmk   = {'o', 's', 'd'};
for ib = 1:3
    y = nan(1, size(cells, 1));
    for ic = 1:size(cells, 1)
        g = a(a.K == cells(ic, 1) & a.M == cells(ic, 2) & ...
              strcmp(a.bits_label, bl{ib}) & strcmp(a.('mode'), 'optical'), :);
        if ~isempty(g), y(ic) = g.acc_logit(1); end
    end
    plot(ax, 1:size(cells, 1), y, '-', 'Color', bcol(ib, :), 'Marker', bmk{ib}, ...
         'MarkerSize', 3.6, 'MarkerFaceColor', bcol(ib, :), 'LineWidth', 1.0, ...
         'DisplayName', bdisp{ib});
end
% Fixed full-range axis: the three bit depths agree to ~0.002 and autoscaling
% would turn that agreement into a fake trend.
set(ax, 'YLim', [0 1], 'XLim', [0.5 size(cells, 1) + 0.5], ...
        'XTick', 1:size(cells, 1), 'XTickLabel', ...
        arrayfun(@(i) sprintf('%d,%d', cells(i, 1), cells(i, 2)), ...
                 1:size(cells, 1), 'uni', 0), 'YTick', 0:0.25:1);
xlabel(ax, 'informative cells $(K, M)$', 'Interpreter', 'latex');
ylabel(ax, 'optical accuracy', 'Interpreter', 'latex');
lg = legend(ax, 'Location', 'northwest'); set(lg, 'Box', 'off', ...
     'FontSize', S.fsAnn, 'FontName', S.font, 'ItemTokenSize', [11 5]);
S.ax(ax); S.panel(ax, 'c');

S.export(f, 'fig18_K_sweep');
end


function o = tern(c, a, b)
if c, o = a; else, o = b; end
end
